#include "model.hpp"
#include "codec/ds_expert.cuh"
#include "core/workers.hpp"
#include "core/expert_cache.hpp"
#include "core/expert_pages.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ae::ds {
namespace {
using namespace cuda::ds;
using Byte = std::uint8_t;

// One job per projection, directly into its final DMA range. Each
// participating thread uses its own file position, including on Windows.
void load(Workers& readers, unsigned first, Model& model, const std::string& prefix, Layout layout, Byte* dst) {
    readers.run([&](unsigned lane) {
        for (unsigned i = lane; i < 3; i += readers.size()) {
            constexpr int order[] = {1, 3, 2};
            const auto key = prefix + std::to_string(order[i]);
            auto out = dst + i * matrix_bytes;
            auto read = [&](const std::string& name, std::string_view type, size_t cols, size_t rows) {
                const auto& t = model.tensor(name);
                if (t.type != type || t.dims.size() != 2 || t.dims[0] != cols ||
                    t.dims[1] != rows || t.bytes != cols * rows)
                    throw std::runtime_error("invalid MXFP4 tensor " + name);
                model.raw(name, 0, out, t.bytes, first + lane);
                out += t.bytes;
            };
            if (layout == Layout::interleaved) read(key + ".weight", "U8", 17, matrix_bytes / 17);
            else {
                const int k = i == 2 ? hidden : width, n = i == 2 ? width : hidden;
                read(key + ".weight", "I8", k / 2, n);
                read(key + ".scale", "F8_E8M0", k / 32, n);
            }
        }
    });
}
constexpr int capacity = Experts::window * picks;
constexpr int fanout = 384;
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Bucket {
    Byte* ptr;
    int id, count;
    int index[Experts::window];
};

// One writer publishes complete router rows to both banks. A slow disk
// never stalls attention until the actual routed results are needed.
struct Dispatch {
    std::atomic<int> ready{0};
    int owner[fanout];
    int lane[capacity];
    int rank[capacity];
    int assigned[2]{};
    void publish(int n) {
        ready.store(n, std::memory_order_release);
        ready.notify_all();
    }
    bool wait(int row) {
        for (;;) {
            int n = ready.load(std::memory_order_acquire);
            if (n < 0) return false;
            if (n > row) return true;
            ready.wait(n, std::memory_order_relaxed);
        }
    }
};

struct HostCache {
    ExpertPages directory;
    Byte* pages = nullptr;
    explicit HostCache(size_t budget) : HostCache(int(std::min<size_t>(40*fanout, budget / expert_bytes))) {}
    ~HostCache() { cudaFreeHost(pages); }
private:
    explicit HostCache(int slots) : directory(40*fanout, slots) {
        cuda::check(cudaHostAlloc(reinterpret_cast<void**>(&pages), size_t(slots)*expert_bytes, cudaHostAllocPortable));
    }
};

struct Bank {
    int gpu, id;
    Workers readers;
    ExpertCache slots;
    cuda::Buffer cache;
    cuda::Buffer work{Experts::window * (2 * width + scratch_floats + picks) * sizeof(float)};
    cuda::Buffer tiles{capacity * sizeof(Tile)};
    struct Schedule {
        float mix[capacity];
        Tile jobs[capacity];
    };
    cuda::Pinned schedule{sizeof(Schedule)};
    cuda::Pinned staging{2 * expert_bytes};
    cuda::Pinned result;
    cuda::Event uploaded[2];
    cuda::Stream stream;
    unsigned next = 0;
    HostCache* ram = nullptr;
    ExpertPages::Lease lease[2];
    int ram_hits = 0;
    int loads = 0, early = 0, groups = 0;
    double elapsed = 0, unit_ms = 0;

    Bank(int device, int index, int count, int lanes, bool dual)
        : gpu(device), id(index), readers(lanes), slots(count, 40 * fanout),
          cache(size_t(count) * expert_bytes), result(dual ? capacity * sizeof(Row) : 0) {}

    Byte* address(int slot) { return cache.data<Byte>() + size_t(slot) * expert_bytes; }

    Byte* upload(Model& model, const std::string& prefix, int key, Layout layout) {
        uploaded[next].wait();
        auto& page = lease[next];
        auto host = staging.data<Byte>() + next * expert_bytes;
        if (ram) {
            ram->directory.release(page);
            page = ram->directory.acquire(key);
            if (page.slot >= 0) host = ram->pages + size_t(page.slot)*expert_bytes;
        }
        if (page.hit) ++ram_hits;
        else try {
            load(readers, 1 + id * 3, model, prefix + std::to_string(key % fanout) + ".w", layout, host);
        } catch (...) {
            if (ram) ram->directory.release(page, false);
            throw;
        }
        auto device = address(slots.insert(key));
        cuda::check(cudaMemcpyAsync(device, host, expert_bytes, cudaMemcpyHostToDevice, stream));
        uploaded[next].record(stream);
        next ^= 1;
        ++loads;
        return device;
    }

    void run(Model& model, int layer, std::span<const Row> x, std::span<const Experts::Selection> routes,
             std::span<Row> output, Dispatch& plan, bool dual) {
        cuda::check(cudaSetDevice(gpu));
        const int n = int(x.size()), base = layer * fanout;
        const auto prefix = "layers." + std::to_string(layer) + ".ffn.experts.";
        auto& [mix, jobs] = *schedule.data<Schedule>();
        auto input = work.data<float>();
        auto out = input + n * width;
        auto mid = out + n * width;
        auto partial = mid + n * picks * hidden;
        auto weights = partial + n * picks * width;
        Bucket buckets[capacity];
        int index[fanout]{}, count = 0;
        loads = early = groups = ram_hits = 0;
        slots.begin_wave(n);
        // With fewer slots, gather all hits first, then recycle in waves.
        const bool stream_in = n * picks <= slots.size();
        Layout layout{};
        Clock::time_point start;
        for (int t = 0; t < n; ++t) {
            if (!plan.wait(t)) return;
            if (!t) {
                start = Clock::now();
                const auto& first = model.tensor(prefix + std::to_string(routes[0].ids[0]) + ".w1.weight");
                layout = first.type == "U8" ? Layout::interleaved : Layout::official;
            }
            for (int k = 0; k < picks; ++k) {
                const int pos = t * picks + k;
                const int e = routes[t].ids[k];
                // Keep a common clock and reuse history when a miss changes
                // owner. Only the local bank pins or replaces physical slots.
                if (plan.lane[pos] != id) {
                    slots.observe(base + e);
                    continue;
                }
                if (!index[e]) {
                    const int slot = slots.find(base + e);
                    auto ptr = slot < 0 ? nullptr : address(slot);
                    if (!ptr && stream_in && n > 1) {
                        if (plan.ready.load(std::memory_order_relaxed) < n) ++early;
                        ptr = upload(model, prefix, base + e, layout);
                    }
                    buckets[count] = {ptr, e, 0, {}};
                    index[e] = ++count;
                } else slots.find(base + e);
                auto& b = buckets[index[e] - 1];
                b.index[b.count++] = pos;
                mix[pos] = routes[t].weights[k];
            }
        }
        if (!count) { elapsed = 0; return; }
        cuda::check(cudaMemcpyAsync(input, x.data(), x.size_bytes(), cudaMemcpyHostToDevice, stream));
        if (!dual) cuda::check(cudaMemcpyAsync(weights, mix, n * picks * sizeof(float), cudaMemcpyHostToDevice, stream));
        if (!stream_in) std::partition(buckets, buckets + count, [](const auto& b) { return b.ptr != nullptr; });
        for (int first = 0; first < count; first += slots.size()) {
            if (first) slots.begin_wave(n);
            int end = std::min(count, first + slots.size());
            int singles = 0, pairs = 0, quads = 0;
            for (int i = first; i < end; ++i) {
                auto& b = buckets[i];
                if (!b.ptr) b.ptr = upload(model, prefix, base + b.id, layout);
                singles += b.count % 2;
                pairs += b.count / 2 % 2;
                quads += b.count / 4;
            }
            auto one = jobs + groups, two = one + singles, four = two + pairs;
            for (int i = first; i < end; ++i) {
                const auto& b = buckets[i];
                for (int j = 0; j < b.count;) {
                    const int left = b.count - j;
                    const int take = left >= 4 ? 4 : left >= 2 ? 2 : 1;
                    auto tile = take == 4 ? four++ : take == 2 ? two++ : one++;
                    tile->expert = b.ptr;
                    for (int k = 0; k < take; ++k) {
                        int pos = b.index[j++];
                        tile->index[k] = pos;
                        tile->dst[k] = plan.rank[pos];
                    }
                }
            }
            const int size = singles + pairs + quads;
            auto device = tiles.data<Tile>() + groups;
            cuda::check(cudaMemcpyAsync(device, jobs + groups, size * sizeof(Tile), cudaMemcpyHostToDevice, stream));
            grouped(device, singles, pairs, quads, layout, input, mid, partial, stream);
            groups += size;
        }
        if (dual) {
            cuda::check(cudaMemcpyAsync(result.data(), partial, plan.assigned[id] * sizeof(Row), cudaMemcpyDeviceToHost, stream));
        } else {
            combine(weights, partial, out, n, stream);
            cuda::check(cudaMemcpyAsync(output.data(), out, output.size_bytes(), cudaMemcpyDeviceToHost, stream));
        }
        cuda::check(cudaGetLastError());
        stream.wait();
        if (ram) for (auto& page : lease) ram->directory.release(page);
        elapsed = ms(start);
        // Decode observes complete miss service, including the host read,
        // DMA and execution. Never train on time spent waiting for routes.
        if (n == 1 && loads) {
            const double sample = elapsed / loads;
            unit_ms = unit_ms ? std::lerp(unit_ms, sample, 0.0625) : sample;
        }
    }
};

struct DeviceScope {
    int prior;
    explicit DeviceScope(int id) {
        cuda::check(cudaGetDevice(&prior));
        cuda::check(cudaSetDevice(id));
    }
    ~DeviceScope() { cudaSetDevice(prior); }
};

std::unique_ptr<Bank> create_bank(int device, int index, int count, int readers, bool dual) {
    if (count < picks || count > 40 * fanout) throw std::invalid_argument("expected 6..15360 expert slots");
    DeviceScope active(device);
    size_t free = 0, total = 0;
    cuda::check(cudaMemGetInfo(&free, &total));
    const size_t reserve = (index ? size_t{1} : size_t{10}) << 30;
    if (free < reserve || size_t(count) > (free - reserve) / expert_bytes)
        throw std::invalid_argument("insufficient free VRAM for expert cache and working space");
    return std::make_unique<Bank>(device, index, count, readers, dual);
}
} // namespace

struct Experts::Impl {
    Workers pool;
    std::unique_ptr<HostCache> ram;
    std::unique_ptr<Bank> banks[2];

    Impl(int slots, int readers, ExpertDevice helper) : pool(helper.slots ? 3 : 2) {
        int primary;
        cuda::check(cudaGetDevice(&primary));
        if (readers < 1 || readers > 3) throw std::invalid_argument("expert readers must be 1, 2 or 3");
        if ((helper.gpu != -1 || helper.slots) && (helper.gpu < 0 || helper.gpu == primary || helper.slots < picks))
            throw std::invalid_argument("specify a distinct expert GPU with at least six slots");
        banks[0] = create_bank(primary, 0, slots, readers, helper.slots != 0);
        if (helper.slots) banks[1] = create_bank(helper.gpu, 1, helper.slots, readers, true);
        if (helper.ram_bytes >= expert_bytes) {
            ram = std::make_unique<HostCache>(helper.ram_bytes);
            for (auto& b : banks) if (b) b->ram = ram.get();
        }
    }
    ~Impl() {
        if (banks[1]) {
            int primary = banks[0]->gpu;
            cudaSetDevice(banks[1]->gpu);
            banks[1].reset();
            cudaSetDevice(primary);
        }
    }
};

Experts::Experts(int slots, int readers, ExpertDevice helper)
    : impl(std::make_unique<Impl>(slots, readers, helper)) {}
Experts::~Experts() = default;

void Experts::run(Model& model, int layer, std::span<const Row> x,
                  std::span<const Selection> routes, std::span<Row> output,
                  const std::function<void(int)>& route, const std::function<void()>& shared) {
    auto& banks = impl->banks;
    const bool dual = bool(banks[1]);
    Dispatch plan;
    int pending[2]{};
    const double a = banks[0]->unit_ms, b = dual ? banks[1]->unit_ms : 0;
    const bool measured = x.size() == 1 && a && b;
    for (int e = 0; e < fanout; ++e) {
        int key = layer * fanout + e;
        plan.owner[e] = !dual || banks[0]->slots.contains(key) ? 0 :
                        banks[1]->slots.contains(key) ? 1 : -1;
    }
    Clock::time_point joined;
    impl->pool.run([&](unsigned worker) {
        if (worker) {
            banks[worker - 1]->run(model, layer, x, routes, output, plan, dual);
            return;
        }
        try {
            for (int t = 0; t < int(x.size()); ++t) {
                route(t);
                for (int k = 0; k < picks; ++k) {
                    auto& owner = plan.owner[routes[t].ids[k]];
                    if (owner < 0) {
                        if (measured) owner = int((pending[1] + 1) * b < (pending[0] + 1) * a);
                        else owner = pending[0] == pending[1] ? (layer + t) % 2 : int(pending[1] < pending[0]);
                        ++pending[owner];
                    }
                    int pos = t * picks + k;
                    plan.lane[pos] = owner;
                    plan.rank[pos] = plan.assigned[owner]++;
                }
                plan.publish(t + 1);
            }
            shared();
            joined = Clock::now();
        } catch (...) {
            plan.publish(-1);
            throw;
        }
    });
    if (dual) {
        // Sum in original pick order, independent of placement and arrival.
        for (int t = 0; t < int(x.size()); ++t) {
            output[t].fill(0);
            for (int k = 0; k < picks; ++k) {
                const int p = t * picks + k;
                auto src = banks[plan.lane[p]]->result.data<float>() + plan.rank[p] * width;
                for (int i = 0; i < width; ++i)
                    output[t][i] = std::fma(routes[t].weights[k], src[i], output[t][i]);
            }
        }
        traffic.helper_picks += plan.assigned[1];
        traffic.return_bytes += x.size_bytes() * picks;
        traffic.helper_loads += banks[1]->loads;
    } else traffic.return_bytes += x.size_bytes();
    traffic.wait_ms += ms(joined);
    double busy = 0;
    for (const auto& b : banks) if (b) {
        traffic.loaded += b->loads;
        traffic.ram_hits += b->ram_hits;
        traffic.file_bytes += size_t(b->loads - b->ram_hits) * expert_bytes;
        traffic.upload_bytes += size_t(b->loads) * expert_bytes;
        traffic.hits += plan.assigned[b->id] - b->loads;
        traffic.tiles += b->groups;
        traffic.early_loads += b->early;
        busy = std::max(busy, b->elapsed);
    }
    traffic.elapsed_ms += busy;
}
} // namespace ae::ds
