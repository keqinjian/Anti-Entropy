#include "execution/qwen_cpu_reader.hpp"
#include "execution/qwen.hpp"
#include "execution/qwen_observe.hpp"
#include <algorithm>
#include <functional>
#include <limits>
#include <stdexcept>

namespace ae::qwen {
namespace {
std::size_t extent(std::uint64_t n) {
    if (n>std::numeric_limits<std::size_t>::max()) throw std::invalid_argument("CPU weight extent exceeds address space");
    return std::size_t(n);
}
std::size_t product(std::size_t a,std::size_t b) {
    if (b && a>std::numeric_limits<std::size_t>::max()/b) throw std::invalid_argument("CPU weight extent overflow");
    return a*b;
}
bool overlaps(std::span<const std::byte> a,std::span<const std::byte> b) {
    if (a.empty() || b.empty()) return false;
    const std::less<const std::byte*> less;
    return less(a.data(),b.data()+b.size()) && less(b.data(),a.data()+a.size());
}
void disjoint(std::span<const std::byte> scratch,std::span<const float> in,std::span<float> out) {
    if (overlaps(scratch,std::as_bytes(in)) || overlaps(scratch,std::as_bytes(out)) ||
        overlaps(std::as_bytes(in),std::as_bytes(out)))
        throw std::invalid_argument("CPU weight reader buffers overlap");
}
struct Matrix {
    std::size_t cols,channels,row_bytes,matrix_bytes;
    std::uint64_t base;
};
Matrix matrix(const CpuTensor& bound,std::optional<unsigned> expert) {
    if (!bound.owner || !bound.tensor) throw std::invalid_argument("CPU weight binding missing tensor");
    const auto& t=*bound.tensor;
    if ((expert ? t.dims.size()!=3 : t.dims.empty() || t.dims.size()>2) || !t.dims[0])
        throw std::invalid_argument("CPU matrix rank/shape mismatch");
    const auto cols=extent(t.dims[0]),channels=t.dims.size()==1 ? 1 : extent(t.dims[1]);
    const auto row=cpu::projection_row_bytes(t.type,cols),bytes=product(row,channels);
    const auto count=expert ? extent(t.dims[2]) : 1u;
    if (!channels || !count || (expert && *expert>=count) || bound.row_bytes!=row || bound.matrix_bytes!=bytes ||
        t.bytes!=product(bytes,count)) throw std::invalid_argument("CPU matrix binding/size mismatch");
    return {cols,channels,row,bytes,expert?std::uint64_t(*expert)*bytes:0};
}
}

CpuWeightReader::CpuWeightReader(const Model& model,std::span<std::uint8_t> packed,Workers* workers,Crew crew,const PleIndex* index)
    :model_(model),packed_(packed),workers_(workers),crew_(crew),index_(index) {
    if (model.parts.empty() || packed.empty() || (!workers && (crew.begin || crew.end)) ||
        (workers && (crew.begin>=(crew.end?crew.end:workers->size()) || crew.end>workers->size())))
        throw std::invalid_argument("invalid CPU weight reader budget or crew");
    files_.reserve(model.parts.size());
    for (const auto& part:model.parts) files_.push_back(std::make_unique<BinaryFile>(part.path));
}
BinaryFile& CpuWeightReader::file(const CpuTensor& bound) {
    if (!bound.owner || !bound.tensor) throw std::invalid_argument("CPU weight binding missing tensor");
    // Only shards from the validated, immutable model. Check membership
    // without a full tensor-table scan in the projection path.
    for (std::size_t i=0;i<model_.parts.size();++i) if (bound.owner==&model_.parts[i]) {
        const auto& tensors=bound.owner->tensors;
        const std::less<const Tensor*> less;
        if (tensors.empty() || less(bound.tensor,tensors.data()) ||
            !less(bound.tensor,tensors.data()+tensors.size()))
            throw std::invalid_argument("CPU weight descriptor not in its shard");
        return *files_[i];
    }
    throw std::invalid_argument("CPU weight descriptor outside model");
}
void CpuWeightReader::file_read(const CpuTensor& bound,std::uint64_t offset,std::span<std::uint8_t> dst) {
    auto& source=file(bound);
    const auto& t=*bound.tensor;
    constexpr auto max=std::uint64_t(std::numeric_limits<std::int64_t>::max());
    if (offset>t.bytes || dst.size()>t.bytes-offset || t.offset>max || t.bytes>max-t.offset)
        throw std::invalid_argument("CPU weight file range outside tensor");
    if (!dst.empty()) {
        observe::measure(&observe::Timing::file_read,[&]{source.read(t.offset+offset,dst.data(),dst.size());});
        stats_.file_bytes+=dst.size(); ++stats_.file_reads;
    }
}
void CpuWeightReader::load_bank(std::span<const CpuTensor> tensors,std::uint64_t expected,
                                std::span<std::uint8_t> arena,std::span<const std::uint8_t>& bank,
                                std::uint64_t CpuTensor::*offset_field,bool experts,
                                const std::function<bool()>& cancelled) {
    if (!bank.empty() || arena.size()!=expected || overlaps(std::as_bytes(arena),std::as_bytes(packed_)) ||
        overlaps(std::as_bytes(arena),std::as_bytes(core_)) || overlaps(std::as_bytes(arena),std::as_bytes(routed_)))
        throw std::invalid_argument("CPU resident arena does not match plan");
    std::size_t offset=0;
    for (const auto& t:tensors) {
        file(t);
        const auto bytes=extent(t.tensor->bytes);
        if (t.*offset_field!=offset || bytes>arena.size()-offset ||
            (experts ? t.tensor->dims.size()!=3 || t.core_offset!=CpuTensor::not_core
                     : t.tensor->dims.size()>2 || t.routed_offset!=CpuTensor::not_core))
            throw std::invalid_argument("CPU resident descriptor differs from plan");
        offset+=bytes;
    }
    if (offset!=arena.size()) throw std::invalid_argument("CPU resident bytes differ from plan");
    for (const auto& t:tensors) {
        const auto bytes=extent(t.tensor->bytes);
        for (std::size_t begin=0;begin<bytes;) {
            if (cancelled && cancelled()) throw LoadCancelled();
            const auto n=std::min(packed_.size(),bytes-begin);
            file_read(t,begin,arena.subspan(extent(t.*offset_field)+begin,n));
            begin+=n;
        }
    }
    if (cancelled && cancelled()) throw LoadCancelled();
    bank=arena;
}
void CpuWeightReader::load_core(const CpuWeights& weights,std::span<std::uint8_t> arena,
                                const std::function<bool()>& cancelled) {
    load_bank(weights.core_tensors,weights.storage.core,arena,core_,&CpuTensor::core_offset,false,cancelled);
}
void CpuWeightReader::load_experts(const CpuWeights& weights,std::span<std::uint8_t> arena,
                                    const std::function<bool()>& cancelled) {
    load_bank(weights.routed_tensors,weights.storage.routed,arena,routed_,&CpuTensor::routed_offset,true,cancelled);
}
bool CpuWeightReader::resident(const CpuTensor& t) const {
    return (!core_.empty() && t.core_offset!=CpuTensor::not_core) ||
           (!routed_.empty() && t.routed_offset!=CpuTensor::not_core);
}
std::span<const std::uint8_t> CpuWeightReader::read(const CpuTensor& bound,std::uint64_t offset,std::size_t bytes) {
    file(bound);
    const auto& t=*bound.tensor;
    if (offset>t.bytes || bytes>t.bytes-offset) throw std::invalid_argument("CPU weight slice outside tensor");
    if (resident(bound)) {
        const bool core=bound.core_offset!=CpuTensor::not_core;
        const auto bank=core?core_:routed_;
        const auto at=extent(core?bound.core_offset:bound.routed_offset);
        if (at>bank.size() || t.bytes>bank.size()-at) throw std::invalid_argument("CPU resident tensor outside arena");
        stats_.resident_bytes+=bytes;
        return bank.subspan(at+extent(offset),bytes);
    }
    if (bytes>packed_.size()) throw std::invalid_argument("CPU weight stripe exceeds staging budget");
    auto dst=packed_.first(bytes);
    file_read(bound,offset,dst);
    return dst;
}
void CpuWeightReader::project(const CpuTensor& bound,std::size_t rows,std::span<const float> input,
                              std::span<float> output,std::optional<unsigned> expert) {
    file(bound);
    const auto m=matrix(bound,expert);
    if (input.size()!=product(rows,m.cols) || output.size()!=product(rows,m.channels))
        throw std::invalid_argument("CPU projection activation shape mismatch");
    disjoint(std::as_bytes(packed_),input,output);
    disjoint(std::as_bytes(core_),input,output);
    disjoint(std::as_bytes(routed_),input,output);
    if (!rows) return;
    if (resident(bound)) {
        const auto data=read(bound,m.base,m.matrix_bytes);
        observe::measure(&observe::Timing::matrix,[&]{
            cpu::project({bound.tensor->type,m.cols,m.channels,data},rows,input,output,workers_,crew_);
        });
        return;
    }
    const auto stripe=packed_.size()/m.row_bytes;
    if (!stripe) throw std::invalid_argument("CPU staging cannot hold one projection row");
    for (std::size_t first=0;first<m.channels;) {
        const auto count=std::min(stripe,m.channels-first);
        auto weights=read(bound,m.base+first*m.row_bytes,count*m.row_bytes);
        observe::measure(&observe::Timing::matrix,[&]{
            cpu::project_strided({bound.tensor->type,m.cols,count,weights},rows,input,output.subspan(first),m.channels,workers_,crew_);
        });
        first+=count;
    }
}
void CpuWeightReader::vector(const CpuTensor& bound,std::span<float> output) {
    file(bound);
    const auto& t=*bound.tensor;
    if ((t.type!="F32" && t.type!="F16" && t.type!="BF16") || t.dims.empty() || t.dims.size()>2)
        throw std::invalid_argument("CPU norm/conv vector requires dense FP storage");
    std::size_t count=1;
    for (auto n:t.dims) count=product(count,extent(n));
    const auto scalar=cpu::projection_row_bytes(t.type,1);
    if (!count || output.size()!=count || t.bytes!=product(count,scalar))
        throw std::invalid_argument("CPU dense vector extent mismatch");
    disjoint(std::as_bytes(packed_),{},output);
    disjoint(std::as_bytes(core_),{},output);
    disjoint(std::as_bytes(routed_),{},output);
    if (resident(bound)) {
        cpu::decode_projection_row(t.type,read(bound,0,extent(t.bytes)),output);
        return;
    }
    const auto stripe=packed_.size()/scalar;
    if (!stripe) throw std::invalid_argument("CPU staging cannot hold one dense value");
    for (std::size_t first=0;first<count;) {
        const auto n=std::min(stripe,count-first);
        cpu::decode_projection_row(t.type,read(bound,first*scalar,n*scalar),output.subspan(first,n));
        first+=n;
    }
}
void CpuWeightReader::embed(const CpuTensor& bound,std::span<const int> ids,std::span<float> output) {
    file(bound);
    const auto m=matrix(bound,{});
    if (m.cols!=std::size_t(width) || output.size()!=product(ids.size(),m.cols))
        throw std::invalid_argument("CPU embedding extent mismatch");
    if (overlaps(std::as_bytes(ids),std::as_bytes(output)) || overlaps(std::as_bytes(ids),std::as_bytes(packed_)))
        throw std::invalid_argument("CPU embedding buffers overlap");
    disjoint(std::as_bytes(packed_),{},output);
    disjoint(std::as_bytes(core_),{},output);
    disjoint(std::as_bytes(routed_),{},output);
    for (int id:ids) if (id<0 || std::size_t(id)>=m.channels) throw std::invalid_argument("CPU token outside embedding table");
    if (!ids.empty() && m.row_bytes>packed_.size()) throw std::invalid_argument("CPU staging cannot hold one embedding row");
    for (std::size_t r=0;r<ids.size();++r)
        cpu::decode_projection_row(bound.tensor->type,read(bound,std::uint64_t(ids[r])*m.row_bytes,m.row_bytes),
                                   output.subspan(r*m.cols,m.cols));
}
void CpuWeightReader::ple_rows(std::span<const int> history,std::size_t rows,std::span<float> output) {
    if (rows>history.size() || output.size()!=product(rows,std::size_t(width)) ||
        overlaps(std::as_bytes(history),std::as_bytes(output)))
        throw std::invalid_argument("CPU PLE history or output extent mismatch");
    if (!rows) return;
    disjoint(std::as_bytes(packed_),{},output);
    disjoint(std::as_bytes(core_),{},output);
    disjoint(std::as_bytes(routed_),{},output);
    const auto begin=history.size()-rows;
    // The PLE address depends on only current token and two predecessors.
    for (int id:history.subspan(begin>2?begin-2:0))
        if (unsigned(id)>=unsigned(vocab)) throw std::invalid_argument("CPU PLE token id out of range");
    if (!index_) throw std::invalid_argument("CPU PLE requires the validated bound index");
    if (!ple_) ple_=std::make_unique<PleTable>(model_,0,0,1);
    const auto stride=PleTable::source_stride(model_.find("per_layer_token_embd.weight"));
    Tile packed;
    Expanded expanded;
    for (std::size_t r=0;r<rows;++r) {
        auto before=ple_->stats;
        observe::measure(&observe::Timing::ple_read,[&]{ple_->read(index_->ple_rows(history.first(begin+r+1)),packed);});
        expand(packed,expanded);
        std::copy(expanded.begin(),expanded.end(),output.begin()+r*width);
        const auto misses=(ple_->stats.rows-before.rows)-(ple_->stats.hits-before.hits);
        stats_.ple_rows+=ple_->stats.rows-before.rows;
        stats_.ple_hits+=ple_->stats.hits-before.hits;
        stats_.file_reads+=misses;
        stats_.file_bytes+=misses*stride;
    }
}

} // namespace ae::qwen
