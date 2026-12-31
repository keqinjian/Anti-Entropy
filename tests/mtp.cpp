#include "core/resources.hpp"
#include "execution/qwen_mtp.hpp"
#include "execution/draft_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>

namespace {
using namespace ae;
using namespace ae::cuda;
using namespace ae::qwen;

void check_proposals() {
    draft::PrefixConfidence prefix;
    const auto first=prefix.append(.75f,.2f,.6f);
    const auto second=prefix.append(.35f,.3f,.6f);
    if (!first.extend || !first.keep || second.keep || second.extend)
        throw std::runtime_error("draft confidence must include earlier guesses");
    draft::ConfidenceLedger ledger;
    ledger.record(prefix,1,1);
    if (ledger.bins[0][7].accepted!=1 || ledger.bins[1][2].issued!=1 || ledger.bins[1][2].verified!=0 ||
        draft::PrefixConfidence::decile(1.f)!=9)
        throw std::runtime_error("trimmed guesses must not count as misses");

    // The same passage occurs twice. A new copy starts with a short probe,
    // then the target confirms alignment and full windows resume.
    std::array<int,128> source;
    std::iota(source.begin(),source.end(),100);
    std::copy_n(source.begin(),48,source.begin()+56);
    std::vector<int> ids(source.begin(),source.end());
    ids.insert(ids.end(),source.begin()+8,source.begin()+16);
    draft::SourceLookup lookup;
    draft::SourceLookup extended(true);
    auto opening=extended.propose(std::span(ids).first(source.size()+4),15,source.size(),true,true);
    if (opening.size()!=15 || !std::equal(opening.begin(),opening.end(),source.begin()+12))
        throw std::runtime_error("initial source match lost its continuation");
    auto suffix=[&](unsigned width) {
        return draft::DraftContinuation::propose(extended,ids,source.size(),width,.9f);
    };
    if (!suffix(2).empty() || suffix(7).size()!=5 || suffix(7).front()!=source[16])
        throw std::runtime_error("MTP pair did not share a bounded source continuation");
    ids.resize(source.size());
    ids.insert(ids.end(),{301,302,303,304,301,302,303});
    if (suffix(3).size()!=1 || suffix(3).front()!=304)
        throw std::runtime_error("missing request-local continuation");
    ids.resize(source.size()+3);
    if (!suffix(7).empty()) throw std::runtime_error("draft suffix entered committed history");
    ids.resize(source.size());
    ids.insert(ids.end(),source.begin()+8,source.begin()+16);
    std::size_t pos=56+16;
    for (unsigned width:{2,15,15}) {
        const auto guess=lookup.propose(ids,15,source.size(),true,true);
        const auto commit=std::span(source).subspan(pos,width+1);
        if (guess.size()!=width || !std::equal(guess.begin(),guess.end(),commit.begin()))
            throw std::runtime_error("source probe failed to restore a long copy");
        lookup.observe(ids,commit);
        ids.insert(ids.end(),commit.begin(),commit.end());
        pos+=commit.size();
    }
}

Matrix read(BinaryFile& file, const Tensor& t, std::byte* dst) {
    constexpr size_t chunk = 8 * MiB;
    auto block = std::make_unique_for_overwrite<std::byte[]>(chunk);
    for (size_t i = 0; i < t.bytes; i += chunk) {
        auto bytes = std::min(chunk, t.bytes - i);
        file.read(t.offset + i, block.get(), bytes);
        check(cudaMemcpy(dst + i, block.get(), bytes, cudaMemcpyHostToDevice));
    }
    return {dst, encoding(t.type), int(t.dims[0]), int(t.dims[1])};
}

std::vector<float> snapshot(Mtp& mtp, Stream& s, const float* hidden = nullptr) {
    std::vector<float> result(8192 + vocab);
    check(cudaMemcpyAsync(result.data(), hidden ? hidden : mtp.hidden(), 8192 * sizeof(float),
                          cudaMemcpyDeviceToHost, s));
    check(cudaMemcpyAsync(result.data() + 8192, mtp.logits(), vocab * sizeof(float), cudaMemcpyDeviceToHost, s));
    s.wait();
    for (float v : result)
        if (!std::isfinite(v)) throw std::runtime_error("non-finite MTP output");
    return result;
}

void verify(const Model& model, Matrix input, Matrix output, int context, int start) {
    Mtp mtp(model, input, Vocabulary{output}, context);
    Stream stream;
    const int last = start + 11;
    // A reproducible residual fixture from real embedding rows. Compare the
    // full draft path against its cache-only path across a pool boundary.
    std::vector<int> ids(last + 2);
    for (int i = 0; i < int(ids.size()); ++i) ids[i] = 32 + i * 179 % 90000;
    Buffer tokens(ids.size() * sizeof(int)), h((last + 1) * 8192 * sizeof(float));
    auto* prior = h.data<float>();
    auto* next = tokens.data<int>() + 1;
    check(cudaMemcpyAsync(tokens.data(), ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
    decode_rows(input.format, input.data, prior, width, tokens.data<int>(), last + 1, 8192, stream);

    mtp.consume(prior, next, 0, start, stream);
    mtp.checkpoint(stream);
    for (int i = start; i <= last; ++i)
        mtp.step(prior + i * 8192, ids[i+1], i, stream);
    auto expected = snapshot(mtp, stream);
    mtp.restore(stream);
    mtp.consume(prior + start * 8192, next + start, start, last - start, stream);
    mtp.step(prior + last * 8192, ids[last+1], last, stream);
    auto actual = snapshot(mtp, stream);
    if (std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)))
        throw std::runtime_error("cache-only MTP replay differs from full teacher forcing");
    auto top = std::max_element(actual.begin() + 8192, actual.end()) - (actual.begin() + 8192);
    mtp.step(mtp.hidden(), int(top), last + 1, stream);
    auto chained = snapshot(mtp, stream);
    if (chained == actual) throw std::runtime_error("draft did not advance");

    // Both cases cross a four-position index boundary. The new hidden row
    // follows the committed rows, and must seed the next guess as well.
    Buffer positions(3 * sizeof(int));
    const int tail[] = {last - 2, last - 1, last};
    check(cudaMemcpyAsync(positions.data(), tail, sizeof(tail), cudaMemcpyHostToDevice, stream));
    for (int queued : {1, 2}) {
        mtp.restore(stream);
        const int first = last - queued;
        mtp.consume(prior + start * 8192, next + start, start, first - start, stream);
        auto* hidden = mtp.propose(prior + first * 8192, next + first, positions.data<int>() + 2 - queued,
                                   stream, nullptr, queued);
        if (snapshot(mtp, stream, hidden) != expected)
            throw std::runtime_error("queued MTP proposal differs from teacher forcing");
        mtp.step(hidden, int(top), last + 1, stream);
        if (snapshot(mtp, stream) != chained)
            throw std::runtime_error("queued MTP proposal lost the next hidden state");
    }
    std::cout << "bit-exact MTP history ctx=" << context << " pos=" << last
              << " top=" << top << " bytes=" << Mtp::weight_bytes(model)+Mtp::workspace_bytes(context) << '\n';
}
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: ae_mtp_test <Qwen4 first GGUF>");
    ae::require_cuda_host();
    check_proposals();
    Model model;
    auto& shard = model.parts.emplace_back(inspect(argv[1]));
    BinaryFile file(shard.path);
    auto& embedding = shard.at("token_embd.weight");
    auto& output = shard.at("output.weight");
    Buffer common(embedding.bytes + output.bytes);
    auto in = read(file, embedding, common.data());
    auto out = read(file, output, common.data() + embedding.bytes);
    verify(model, in, out, 128, 5);
    verify(model, in, out, 2112, 2045);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
