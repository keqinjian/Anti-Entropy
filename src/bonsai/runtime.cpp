#include "engine.hpp"
#include "execution/draft_index.hpp"
#include "execution/json_filter.hpp"
#include "execution/lanes.hpp"
#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace ae::bonsai {
namespace {
using Clock = std::chrono::steady_clock;
using qwen::Callbacks;
using qwen::Completion;
using qwen::Request;
using qwen::detail::Lanes;

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

constexpr int turn_start = 248045, turn_end = 248046;
constexpr int think_start = 248068, think_end = 248069;

std::string_view trim(std::string_view s) {
    constexpr auto space = " \t\n\r\v\f";
    const auto i = s.find_first_not_of(space);
    return i == s.npos ? std::string_view{} : s.substr(i, s.find_last_not_of(space) - i + 1);
}

// Text subset of Bonsai's embedded Qwen3.5 template. BPE-encode user
// strings literally. Only the formatter may insert control IDs.
std::vector<int> chat(const qwen::Tokenizer& tok, const Request& r, unsigned* checkpoint) {
    std::vector<int> ids;
    auto put = [&](std::string_view text) {
        auto piece = tok.encode(text);
        ids.insert(ids.end(), piece.begin(), piece.end());
    };
    auto begin = [&](std::string_view role) {
        ids.push_back(turn_start);
        put(role);
        put("\n");
    };
    auto end = [&] {
        ids.push_back(turn_end);
        put("\n");
    };
    if (r.messages.empty()) {
        begin("user");
        put(trim(r.prompt));
        end();
    } else {
        const auto& messages = r.messages;
        std::size_t last = messages.size();
        while (last && messages[last - 1].role != "user") --last;
        if (!last) throw std::invalid_argument("missing user query");
        for (std::size_t i = 0; i < messages.size(); ++i) {
            const auto& m = messages[i];
            if (!m.images.empty() || !m.tool_calls.empty())
                throw std::invalid_argument("Bonsai currently supports text only");
            if (!i && (m.role == "system" || m.role == "developer")) begin("system");
            else if (m.role == "user" || m.role == "assistant") begin(m.role);
            else throw std::invalid_argument("invalid Bonsai message role or position");
            if (m.role == "assistant" && (i >= last || r.preserve_thinking)) {
                ids.push_back(think_start);
                const auto reasoning = trim(m.reasoning);
                if (reasoning.empty()) put("\n\n");
                else {
                    put("\n");
                    put(reasoning);
                    put("\n");
                }
                ids.push_back(think_end);
                put("\n\n");
            }
            put(trim(m.content));
            end();
        }
    }
    begin("assistant");
    // A later user turn can omit the generation-only thinking controls.
    // Mark the stable boundary in the actual BPE stream.
    if (checkpoint) *checkpoint = unsigned(ids.size());
    ids.push_back(think_start);
    if (r.effort == qwen::Effort::off) {
        put("\n\n");
        ids.push_back(think_end);
        put("\n\n");
    } else put("\n");
    return ids;
}

std::vector<int> encode(const qwen::Tokenizer& tok, const Request& r, unsigned* checkpoint = nullptr) {
    if (int(!r.messages.empty()) + int(!r.ids.empty()) + int(!r.prompt.empty()) != 1)
        throw std::invalid_argument("supply exactly one prompt, message history or token list");
    if (!r.tools.empty()) throw std::invalid_argument("Bonsai tool templates are not enabled");
    if (r.effort != qwen::Effort::off && r.effort != qwen::Effort::high)
        throw std::invalid_argument("Bonsai supports effort off or high");
    if (r.plain && !r.messages.empty()) throw std::invalid_argument("plain mode requires a prompt");
    if ((r.plain || !r.ids.empty()) && r.effort != qwen::Effort::off)
        throw std::invalid_argument("effort only applies to chat");
    auto ids = !r.ids.empty() ? r.ids : r.plain ? tok.encode(r.prompt) : chat(tok, r, checkpoint);
    for (int id : ids) if (unsigned(id) >= vocab) throw std::invalid_argument("invalid token id");
    return ids;
}
} // namespace

struct Runtime::Impl {
    qwen::Plan settings;
    unsigned slice;
    qwen::Tokenizer tokenizer;
    Engine engine;
    Lanes lanes;
    qwen::detail::Cohorts<Row> cohorts;
    qwen::detail::Cohorts<Row, true> prompts;
    bool force_cpu, cache_chat;

    Impl(const Model& m, const Host& h, const Limits& limits, const Request& r, const Callbacks& cb)
        : settings(plan(m, h, limits, r)), slice(std::min(settings.window, r.prefill_slice)),
          tokenizer(m.parts.front()), engine(m, settings, cb), lanes(settings.parallel),
          prompts(settings.window, slice), force_cpu(r.cpu_sampling),
          cache_chat(settings.prefix_cache && is_27b(m)) {
        if (tokenizer.size() != vocab || tokenizer.decode(turn_start) != "<|im_start|>" ||
            tokenizer.decode(turn_end) != "<|im_end|>" || tokenizer.decode(think_start) != "<think>" ||
            tokenizer.decode(think_end) != "</think>")
            throw std::invalid_argument("unexpected Bonsai chat vocabulary");
        if (cb.on_plan) cb.on_plan(settings);
    }

    Completion run(const Request& r, const Callbacks& cb) {
        unsigned checkpoint = 0;
        auto history = encode(tokenizer, r, cache_chat ? &checkpoint : nullptr);
        qwen::check_context(history.size(), r.max_tokens, settings.context);
        history.reserve(history.size() + r.max_tokens);
        if (cb.on_input) cb.on_input(history);
        qwen::JsonFilter grammar(tokenizer, r);
        Sampler sampler(r.sampling, grammar.active());
        engine.bind();
        Lanes::Lease lease(lanes, history, r.principal);
        auto& saved = lease.history();
        const bool cache = settings.prefix_cache;
        const bool device_draw = !cb.on_sample && !force_cpu && !r.cpu_sampling && !grammar.active()
                                 && !r.sampling.host_selection();
        struct Commit {
            qwen::detail::History& saved;
            bool keep = false;
            ~Commit() { if (!keep) saved.invalidate(); }
        } commit{saved};

        Completion result;
        result.reason = "length";
        result.prompt_tokens = unsigned(history.size());
        result.cached_tokens = cache ? unsigned(lease.matched) : 0;
        if (cache && saved.checkpoint && lease.matched == saved.prompt.size() && lease.matched < history.size())
            result.cached_tokens = unsigned(saved.checkpoint);
        if (checkpoint <= result.cached_tokens) checkpoint = 0;
        std::vector<float> logits;
        const auto start = Clock::now();
        auto first = start;
        std::size_t pos = result.cached_tokens;
        if (cb.on_prefill) cb.on_prefill(history.size(), result.cached_tokens, pos);
        bool initial = true;
        const bool burst = !lease.decoding_on_arrival && history.size() - pos <= settings.window;
        draft::LocalLookup lookup(settings.goal == Goal::decode);
        draft::DraftDepth depth;
        const bool short_auto = settings.adaptive_mtp && settings.mtp == 2;
        auto emit = [&](int id) {
            result.generated.push_back(id);
            if (result.generated.size() == 1) {
                first = Clock::now();
                result.first_ms = ms(start);
            }
            if (tokenizer.is_stop(id)) { result.reason = "stop"; return false; }
            if (cb.emit) cb.emit(tokenizer.decode(id));
            if (result.generated.size() == r.max_tokens) return false;
            history.push_back(id);
            return true;
        };
        while (true) {
            if (cb.cancelled && cb.cancelled()) {
                result.reason = "cancelled";
                break;
            }
            const bool prompt = result.generated.empty();
            // Exact retries get the cached first token immediately. Only
            // if generation continues, replay the small suffix from the
            // single saved GDN state. No second state or KV cache is needed.
            if (initial && !prompt && saved.checkpoint && pos == saved.prompt.size()) {
                Lanes::Turn turn(lanes, lease.slot, true);
                engine.snapshot(lease.slot, true, saved.logits);
                for (auto i = saved.checkpoint; i < pos; i += settings.window) {
                    const auto count = std::min<std::size_t>(settings.window, pos - i);
                    engine.step(lease.slot, int(i), std::span(saved.prompt).subspan(i, count), false, nullptr, {});
                }
                result.history_recomputed = unsigned(pos - saved.checkpoint);
                initial = false;
            }
            auto* scores = prompt && cache ? &saved.logits : device_draw ? nullptr : &logits;
            cuda::Draw draw{r.sampling.temperature, r.sampling.top_p, r.sampling.top_k, 0};
            if (!prompt && (settings.mtp || settings.lookup)) {
                // Keep room for a correction or a bonus token even if every
                // proposal is accepted. Lookups see only committed history.
                const auto limit = unsigned(r.max_tokens - result.generated.size() - 1);
                auto copy = lookup.propose(history, std::min(limit, settings.lookup),
                                           result.prompt_tokens, settings.mtp != 0);
                const bool drafted = copy.empty();
                const auto bound = short_auto ? depth.next() : settings.mtp;
                const int requested = drafted ? int(std::min(bound, limit)) : int(copy.size());
                if (requested) {
                    std::array<int, max_lookup + 1> path{history.back()}, target{};
                    std::ranges::copy(copy, path.begin() + 1);
                    int kept = 0;
                    {
                        Lanes::Turn turn(lanes, lease.slot, true);
                        if (initial && pos == saved.prompt.size()) engine.snapshot(lease.slot, true, saved.logits);
                        initial = false;
                        draft::PrefixConfidence confidence;
                        const auto started = drafted && settings.adaptive_mtp ? Clock::now() : Clock::time_point{};
                        auto* cost = drafted && settings.mtp_cost ? &result.draft_cost : nullptr;
                        auto trial = std::span(path).first(requested + 1);
                        if (cost && short_auto && requested == 2 && !cost->extend(1, confidence)) trial = trial.first(2);
                        const int rows = engine.verify(int(pos), trial, drafted, draw, sampler, scores,
                                                       target.data(), confidence, cost);
                        const auto accepted_before = result.accepted;
                        const int guesses = rows - 1;
                        result.note_verification(rows);
                        if (drafted) result.drafted += guesses;
                        result.proposed += guesses;
                        if (!drafted) {
                            ++result.lookup_batches;
                            result.lookup_proposed += guesses;
                        }
                        while (kept < rows) {
                            int& token = target[kept];
                            if (scores) {
                                auto row = std::span(*scores).subspan(kept * vocab, vocab);
                                token = sampler.sample(row);
                                if (cb.on_sample) cb.on_sample(row, token);
                            } else {
                                if (token < 0) throw std::domain_error("invalid Bonsai verification logit");
                                sampler.commit_draw();
                            }
                            ++kept;
                            if (kept == rows || token != path[kept]) break;
                            ++result.accepted;
                            result.lookup_accepted += !drafted;
                            if (tokenizer.is_stop(token)) break;
                        }
                        result.confidence.record(confidence, guesses, result.accepted-accepted_before);
                        engine.accept(rows, kept, drafted);
                        if (drafted && settings.adaptive_mtp)
                            result.draft_cost.record(guesses, guesses, result.accepted-accepted_before, ms(started), confidence);
                        if (!drafted) lookup.observe(history, std::span(target).first(kept));
                        pos += kept;
                        if (kept != rows) result.repaired += kept;
                        if (short_auto && drafted) depth.observe(guesses, kept);
                    }
                    bool more = true;
                    for (int i = 0; i < kept && more; ++i) {
                        if (cb.cancelled && cb.cancelled()) {
                            result.reason = "cancelled";
                            more = false;
                        } else more = emit(target[i]);
                    }
                    if (!more) break;
                    continue;
                }
                if (short_auto) depth.observe(0, 1);
            }
            if (!scores && !draw.greedy()) {
                auto rng = sampler.preview();
                draw.uniform = Sampler::uniform(rng);
            }
            int id = -1;
            // A complete prompt hit has its scores on the host. Delay the
            // state restore until decode, avoiding the prefill queue entirely.
            if (pos < history.size()) {
                Row row{lease.slot, int(pos), std::span(history).subspan(pos), draw, scores, result,
                        Clock::now(), initial && pos && (pos == saved.prompt.size() || pos == saved.checkpoint)};
                if (prompt) row.checkpoint = checkpoint;
                auto execute = [&](std::span<Row*> rows) {
                    for (auto* ticket : rows) ticket->stats.scheduler_ms += ms(ticket->queued);
                    for (auto* item : rows) {
                        if (item->checkpoint > unsigned(item->position))
                            item->count = std::min(item->count, item->checkpoint - unsigned(item->position));
                    }
                    engine.batch(rows, prompt);
                    if (prompt && rows.size() > 1)
                        for (auto* item : rows) item->stats.packed_prefill_tokens += item->count;
                    if (prompt && cache) {
                        for (auto* item : rows) {
                            const bool save = item->checkpoint ? item->position + item->count == item->checkpoint
                                                               : item->complete();
                            if (save) engine.snapshot(item->slot, false);
                        }
                    }
                };
                if (prompt && settings.batch_decode && settings.parallel > 1) {
                    prompts.submit(lanes, row, execute, burst);
                } else if (!prompt && settings.batch_decode && lease.has_decode_peer()) {
                    cohorts.submit(lanes, row, execute);
                } else {
                    Lanes::Turn turn(lanes, lease.slot, !prompt);
                    const auto limit = turn.active > 1 ? slice : settings.window;
                    row.count = std::min(unsigned(row.input.size()), limit);
                    Row* one = &row;
                    execute({&one, 1});
                }
                initial = false;
                pos += row.count;
                if (prompt) {
                    if (cb.on_prefill) cb.on_prefill(history.size(), result.cached_tokens, pos);
                    auto& chunks = result.prefill_chunks;
                    if (chunks.empty() || chunks.back().first != row.count) chunks.emplace_back(row.count, 1);
                    else ++chunks.back().second;
                }
                if (!row.complete()) continue;
                if (prompt && cache) {
                    saved.prompt = history;
                    saved.principal = r.principal;
                    saved.checkpoint = checkpoint;
                }
                id = row.id;
            }
            if (prompt) result.prompt_ms = ms(start);
            if (scores) {
                id = sampler.sample(*scores);
                if (cb.on_sample) cb.on_sample(*scores, id);
            } else {
                if (id < 0) throw std::domain_error(id == -1 ? "no unmasked tokens" : "invalid logit");
                sampler.commit_draw();
            }
            if (!emit(id)) break;
        }
        if (!result.generated.empty()) result.decode_ms = ms(first);
        if (cache && result.reason != "cancelled") {
            // If a pure cache hit ended at its first token, the live GPU
            // cursor still describes the previous continuation.
            if (!initial) saved.live = std::move(history);
            commit.keep = true;
        }
        return result;
    }
};

Runtime::Runtime(const Model& m, const Host& h, const Limits& l, const Request& r, const Callbacks& cb)
    : impl_(std::make_unique<Impl>(m, h, l, r, cb)) {}
Runtime::~Runtime() = default;
size_t Runtime::input_tokens(const Request& r) const { return encode(impl_->tokenizer, r).size(); }
Completion Runtime::run(const Request& r, const Callbacks& cb) {
    if (r.cpu_int8) throw std::invalid_argument("CPU INT8 requires Flash Next");
    return impl_->run(r, cb);
}

Completion generate(const Model& model, const Host& host, const Limits& limits,
                    const Request& r, const Callbacks& cb) try {
    if (r.plan_only) {
        auto p = plan(model, host, limits, r);
        Weights validate(model, p.mtp != 0, nullptr, cb);
        if (cb.on_plan) cb.on_plan(p);
        return {};
    }
    auto start = Clock::now();
    Runtime runtime(model, host, limits, r, cb);
    auto load = ms(start);
    auto result = runtime.run(r, cb);
    result.load_ms = load;
    return result;
} catch (const Weights::Cancelled&) {
    Completion result;
    result.reason = "cancelled";
    return result;
}

} // namespace ae::bonsai
