#pragma once

#include "backends/cpu_projection.hpp"
#include "codec/ple.hpp"
#include "model/qwen4_cpu_weights.hpp"
#include <memory>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace ae::qwen {

// Synchronous original-GGUF reader for a validated CPU text binding. The
// model, bound descriptors and caller-owned buffers outlive this reader.
// No full decoded matrix, private worker pool, mapping, page lock or implicit
// growth beyond the packed stripe. A submitter owns this reader and its crew.
// All CpuTensor descriptors must come from the same immutable CpuWeights
// binding that was used to load any resident arenas; this is a caller
// precondition (offsets are not re-derived from tensor names in hot paths).
class CpuWeightReader {
public:
    struct Stats {
        std::uint64_t file_bytes=0,file_reads=0,resident_bytes=0,ple_rows=0,ple_hits=0;
    };
    CpuWeightReader(const Model&,std::span<std::uint8_t> packed,Workers* workers=nullptr,Crew crew={},
                    const PleIndex* validated_index=nullptr);
    // Optional explicit packed core arena. Publish only after complete load.
    void load_core(const CpuWeights&,std::span<std::uint8_t> arena,
                   const std::function<bool()>& cancelled={});
    void load_experts(const CpuWeights&,std::span<std::uint8_t> arena,
                      const std::function<bool()>& cancelled={});
    void project(const CpuTensor&,std::size_t rows,std::span<const float> input,
                 std::span<float> output,std::optional<unsigned> expert={});
    void vector(const CpuTensor&,std::span<float> output);
    void embed(const CpuTensor&,std::span<const int> ids,std::span<float> output);
    void ple_rows(std::span<const int> history,std::size_t rows,std::span<float> output);
    const Stats& stats() const { return stats_; }
private:
    const Model& model_;
    std::span<std::uint8_t> packed_;
    Workers* workers_;
    Crew crew_;
    std::vector<std::unique_ptr<BinaryFile>> files_;
    std::span<const std::uint8_t> core_,routed_;
    std::unique_ptr<PleTable> ple_;
    const PleIndex* index_;
    Stats stats_;
    BinaryFile& file(const CpuTensor&);
    bool resident(const CpuTensor&) const;
    void load_bank(std::span<const CpuTensor> tensors,std::uint64_t expected,
                   std::span<std::uint8_t> arena,std::span<const std::uint8_t>& bank,
                   std::uint64_t CpuTensor::*offset_field,bool experts,const std::function<bool()>&);
    // Borrowed span invalidated by the next streamed read.
    std::span<const std::uint8_t> read(const CpuTensor&,std::uint64_t offset,std::size_t bytes);
    void file_read(const CpuTensor&,std::uint64_t offset,std::span<std::uint8_t>);
};

} // namespace ae::qwen
