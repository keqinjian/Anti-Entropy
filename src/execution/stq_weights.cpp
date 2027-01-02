#include "execution/stq_weights.hpp"
#include "execution/stq_weights.cuh"
#include "backends/memory.hpp"
#include "codec/fp16.hpp"
#include "core/read_view.hpp"
#include "model/stq.hpp"
#include <nlohmann/json.hpp>
#include <deque>
#include <cstdlib>

namespace ae::stq {
using projection::Matrix;
using projection::Format;

struct Weights::Impl {
    std::map<std::string,Matrix,std::less<>> table;
    std::deque<cuda::Buffer> storage;
    int chunk, width=0;
    cublasHandle_t handle{};

    const std::byte* upload(const void* ptr,size_t bytes) {
        auto* dst=storage.emplace_back(bytes).data();
        cuda::check(cudaMemcpy(dst,ptr,bytes,cudaMemcpyHostToDevice));
        return dst;
    }

    // v3 indexes the compact pool and zero-byte placeholders in the same list.
    void dense(const Container& file) {
        const auto section=file.at("dense");
        ReadView view(BinaryFile(file.path()),section.offset,section.bytes);
        const auto* raw=upload(view.data(),section.bytes);
        std::istringstream index(file.read("dense.index"));
        std::string line,name;
        if (!std::getline(index,line) || !line.starts_with("# dense index v3"))
            throw std::runtime_error("expected STQ dense index v3");
        while (std::getline(index,line)) {
            if (line.empty() || line.front()=='#') continue;
            std::istringstream record(line);
            int type,cols,rows;
            size_t unused,offset,bytes;
            if (!(record>>name>>unused>>type>>offset>>bytes>>unused>>unused>>cols>>rows))
                throw std::runtime_error("invalid STQ dense index record");
            if (!bytes) continue;
            if (!rows) rows=1;
            const size_t count=size_t(cols)*rows;
            if ((type!=2 && type!=4 && type!=5) || rows<=0 || cols<=0 ||
                offset%4 || offset>section.bytes || bytes>section.bytes-offset ||
                bytes!=count*(type==2?4:2))
                throw std::runtime_error("invalid STQ dense tensor: "+name);
            const void* data=raw+offset;
            if (type!=2) {
                const auto* src=reinterpret_cast<const uint16_t*>(view.data()+offset);
                std::vector<float> expanded(count);
                for (size_t i=0;i<count;++i)
                    expanded[i]=type==4?std::bit_cast<float>(unsigned(src[i])<<16):fp16::scale(src[i]);
                data=upload(expanded.data(),count*sizeof(float));
            }
            table.emplace(name,Matrix{rows,cols,Format::F32,data,nullptr,raw+offset});
        }
    }

    void packed(const Container& file,const nlohmann::json& meta,std::string_view key,Format fmt) {
        const auto section=file.at(key);
        ReadView view(BinaryFile(file.path()),section.offset,section.bytes);
        const auto* base=upload(view.data(),section.bytes);
        const bool hc=fmt==Format::E4M3;
        const auto& source=meta.at(key);
        if (source.at("scale")!=(hc?"bf16":"fp32"))
            throw std::runtime_error("unsupported STQ row scale");
        auto add=[&](const std::string& name,const nlohmann::json& t) {
            if (name.starts_with("mtp.") || table.contains(name)) return;
            const int rows=t.at(hc?"rows":"out"),cols=t.at(hc?"cols":"in");
            const size_t offset=key=="head_i8"?0:t.at(hc?"codes":"offset").get<size_t>();
            const size_t scales=t.at(hc?"scales":"scales_offset");
            if (rows<=0 || cols<=0 || cols%4 || cols>projection::tile_elements ||
                offset%4 || offset>section.bytes || size_t(rows)*cols>section.bytes-offset ||
                scales%4 || scales>section.bytes || size_t(rows)*(hc?2:4)>section.bytes-scales)
                throw std::runtime_error("invalid STQ packed tensor: "+name);
            table.emplace(name,Matrix{rows,cols,fmt,base+offset,base+scales,base+offset});
            width=std::max(width,cols);
        };
        if (key=="head_i8") add("output.weight",source);
        else for (const auto& [name,t]:source.at("tensors").items()) add(name,t);
    }

    void prepare_panels() {
        const auto* value=std::getenv("AE_STQ_PANELS_MIB");
        if (!value || chunk<=8) return;
        const size_t budget=size_t(std::max(0,std::atoi(value)))<<20;
        std::vector<Matrix*> plan;
        size_t used=0;
        // Cache exact, unscaled codes. Keep the compact original for decode.
        // Prefer the FP8 matrices, whose conversions cost more per byte.
        for (auto format:{Format::E4M3,Format::I8}) {
            for (auto& [name,w]:table) {
                if (w.format!=format || name=="output.weight") continue;
                size_t bytes=size_t(w.rows)*w.cols*sizeof(uint16_t);
                if (bytes>budget-used) continue;
                plan.push_back(&w);
                used+=bytes;
            }
        }
        auto* dst=storage.emplace_back(used).data();
        for (Matrix* w:plan) {
            projection::prepare_panel(*w,dst);
            w->panel=dst;
            dst+=size_t(w->rows)*w->cols*sizeof(uint16_t);
        }
    }

    Impl(const Container& file,int max_rows):chunk(std::clamp(max_rows,1,4096)) {
        dense(file);
        auto meta=nlohmann::json::parse(file.read("meta"));
        packed(file,meta,"dense_i8",Format::I8);
        packed(file,meta,"hc_fp8",Format::E4M3);
        packed(file,meta,"head_i8",Format::I8);
        prepare_panels();
        size_t bytes=chunk>8?(projection::tile_elements+size_t(chunk)*width)*sizeof(uint16_t):0;
        storage.emplace_back(bytes);
        cuda::check(cudaStreamSynchronize(nullptr));
        if (cublasCreate(&handle)!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STQ cuBLAS init failed");
    }
    ~Impl() { cublasDestroy(handle); }

    const Matrix& lookup(std::string_view name) const {
        auto it=table.find(name);
        if (it==table.end()) throw std::runtime_error("missing STQ matrix: "+std::string(name));
        return it->second;
    }
};

Weights::Weights(const Container& file,int max_rows):impl_(std::make_unique<Impl>(file,max_rows)) {}
Weights::~Weights()=default;
int Weights::rows(std::string_view name) const { return impl_->lookup(name).rows; }
int Weights::cols(std::string_view name) const { return impl_->lookup(name).cols; }
bool Weights::contains(std::string_view name) const { return impl_->table.contains(name); }
const void* Weights::raw(std::string_view name) const { return impl_->lookup(name).original; }
const Matrix& Weights::matrix(std::string_view name) const { return impl_->lookup(name); }
const float* Weights::get(std::string_view name) const {
    const auto& w=impl_->lookup(name);
    if (w.format!=Format::F32) throw std::runtime_error("packed STQ matrix requires mul: "+std::string(name));
    return static_cast<const float*>(w.data);
}

void Weights::mul(std::string_view name,const float* x,float* y,int n,cudaStream_t stream,int pitch) const {
    const auto& w=impl_->lookup(name);
    if (!pitch) pitch=w.rows;
    if (pitch<w.rows) throw std::runtime_error("invalid STQ projection pitch: "+std::string(name));
    for (int start=0;start<n;start+=impl_->chunk)
        projection::project(w,x+size_t(start)*w.cols,y+size_t(start)*pitch,
                            std::min(impl_->chunk,n-start),pitch,impl_->storage.back().data(),impl_->handle,stream);
}
void Weights::pair(std::string_view a,std::string_view b,const float* x,float* y,float* z,
                   int n,cudaStream_t stream,int pitch) const {
    if (n<=8 && projection::pair(impl_->lookup(a),impl_->lookup(b),x,y,z,n,pitch,stream)) return;
    mul(a,x,y,n,stream,pitch);
    mul(b,x,z,n,stream,pitch);
}
void Weights::mul_half(std::string_view name,const void* x,float* y,int n,cudaStream_t stream) const {
    const auto& w=impl_->lookup(name);
    if (w.format==Format::F32 || impl_->chunk<=8)
        throw std::runtime_error("expected STQ packed prefill projection");
    auto* src=static_cast<const uint16_t*>(x);
    for (int start=0;start<n;start+=impl_->chunk)
        projection::project_half(w,src+size_t(start)*w.cols,y+size_t(start)*w.rows,
                                 std::min(impl_->chunk,n-start),impl_->storage.back().data(),impl_->handle,stream);
}
} // namespace ae::stq
