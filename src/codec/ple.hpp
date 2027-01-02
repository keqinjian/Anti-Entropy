#pragma once
#include "core/binary_file.hpp"
#include "codec/sparse_rows.hpp"
#include "planner/inspect.hpp"
#include <array>
#include <memory>

namespace ae {
using RowIds = std::array<int,16>;
using Packed = std::array<unsigned char,136>;
using Tile = std::array<Packed,16>;
using Expanded = std::array<float,2048>;
void expand(const Tile&, Expanded&);

namespace qwen { class PleIndex; }
class ReadView;
class Workers;
class PleTable {
    BinaryFile file_;
    std::shared_ptr<ReadView> view_;
    const Tensor& table_;
    size_t stride_;
    size_t window_=0;
#if defined(_WIN32) || defined(__linux__)
    static constexpr unsigned max_readers=4;
    unsigned readers_=1,hint_steps_=0;
    std::unique_ptr<Workers> crew_;
    void gather_parallel(const qwen::PleIndex&,std::span<const int> history,std::span<Tile> dst);
#endif
    struct Row { int id,offset; };
    std::vector<Row> pending_;
    codec::SparseRows<sizeof(Packed)> slots_;
public:
    // File rows can be narrower than the canonical Q8 rows in RAM and on the wire.
    static size_t source_stride(const Tensor&);
    static constexpr size_t row_bytes=decltype(slots_)::stride;
    static constexpr size_t base_rows=4096;
    struct Stats {
        uint64_t rows{}, hits{}, page_spans{};
        double read_ms{};
    };
    Stats stats;
    explicit PleTable(const Model&, size_t slots=base_rows, size_t mapping=0, unsigned readers=1);
    // Schedulers may read independently. Share only the immutable mapping.
    PleTable(const Model&, const PleTable& source);
    ~PleTable();
    void read(const RowIds&, Tile&);
    size_t scan_rows(size_t tile) const {
        // Split the same RAM quota between the read-only view, sorted
        // offsets and the packed rows consumed by successive GPU tiles.
        return window_/2/(sizeof(Tile)+16*sizeof(Row))/tile*tile;
    }
    void gather(const qwen::PleIndex&,std::span<const int> history,std::span<Tile> dst);
private:
    void read_row(int id,Packed&,Stats&);
};

void bench_ple(const Host&, const Limits&, const Model&, std::span<const int> tokens);
}
