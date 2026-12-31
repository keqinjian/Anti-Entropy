#include "codec/ple.hpp"
#include "codec/sparse_views.hpp"
#include "core/workers.hpp"
#include "model/qwen_text.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#ifdef AE_CUDA
#include "backends/memory.hpp"
#include "codec/ple.cuh"
#endif

namespace ae {
namespace {
constexpr auto name="per_layer_token_embd.weight";
float fp16(unsigned bits) {
    unsigned mag=bits&32767, exponent=mag>>10;
    if (!exponent) return float(int(mag)) * (bits&32768 ? -0x1p-24f : 0x1p-24f);
    unsigned rebias=exponent==31 ? 224 : 112;
    return std::bit_cast<float>(((bits&32768)<<16) | ((mag+(rebias<<10))<<13));
}
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::micro>(Clock::now()-start).count();
}
}

void expand(const Tile& tile,Expanded& dst) {
    size_t index=0;
    for (const auto& row : tile)
        for (int b=0;b<136;b+=34) {
            float scale=fp16(row[b] | (unsigned(row[b+1])<<8));
            for (int j=0;j<32;++j) dst[index++]=scale * std::bit_cast<int8_t>(row[b+2+j]);
        }
}

PleTable::~PleTable()=default;

PleTable::PleTable(const Model& m,size_t slots,size_t mapping,unsigned readers)
    : file_(m.owner(name).path), table_(m.find(name)), slots_(slots) {
    if (table_.type!="Q8_0" || table_.dims.size()!=2 || table_.dims[0]!=128)
        throw std::runtime_error("expected Q8_0 PLE rows of width 128");
    if (mapping>=table_.bytes) view_=std::make_shared<ReadView>(file_,table_.offset,table_.bytes);
    else window_=mapping;
#ifdef _WIN32
    readers_=std::clamp(readers,1u,4u);
#else
    (void)readers;
#endif
}

PleTable::PleTable(const Model& m,const PleTable& source)
    : file_(m.owner(name).path),view_(source.view_),table_(source.table_),slots_(source.slots_.size()) {}

void PleTable::read(const RowIds& ids,Tile& dst) {
    for (int j=0;j<16;++j) {
        auto id=ids[j];
        if (id<0 || uint64_t(id)>=table_.dims[1]) throw std::out_of_range("PLE row");
        ++stats.rows;
        if (slots_.get(id,dst[j].data())) {
            ++stats.hits;
            continue;
        }
        auto offset=table_.offset+sizeof(Packed)*id;
        if (view_) std::memcpy(dst[j].data(),view_->data()+sizeof(Packed)*id,sizeof(Packed));
        else file_.read(offset,dst[j].data(),sizeof(Packed));
        stats.page_spans+=1+((offset%4096+sizeof(Packed))>4096);
        slots_.put(id,dst[j].data());
    }
}

void PleTable::gather(const qwen::PleIndex& index,std::span<const int> history,std::span<Tile> dst) {
    const auto begin=history.size()-dst.size();
    auto ids_at=[&](size_t i) { return index.ple_rows(history.first(begin+i+1)); };
#ifdef _WIN32
    if (view_ && dst.size()<=16) {
        // A cold mapped read can block on every page. Gather just this
        // step's misses and interleave each token's heads across readers.
        const auto start=Clock::now();
        if (!hint_steps_) {
            for (size_t i=0;i<dst.size();++i) read(ids_at(i),dst[i]);
        } else {
            --hint_steps_;
            std::array<RowIds,16> block;
            std::array<const std::byte*,256> misses;
            unsigned count=0;
            for (size_t i=0;i<dst.size();++i) {
                block[i]=ids_at(i);
                for (size_t j=0;j<block[i].size();++j) {
                    const int id=block[i][j];
                    if (unsigned(id)>=table_.dims[1] || slots_.contains(id)) continue;
                    size_t k=0;
                    while (k<i && block[k][j]!=id) ++k;
                    if (k==i) misses[count++]=view_->data()+sizeof(Packed)*id;
                }
            }
            const unsigned team=std::min(readers_,(count+3)/4);
            auto prefetch=[&](unsigned lane) {
                codec::RowHints hints;
                for (unsigned i=lane;i<count;i+=team) hints.add(misses[i],sizeof(Packed));
                hints.flush();
            };
            if (team>1) {
                if (!crew_) crew_=std::make_unique<Workers>(readers_);
                crew_->run(prefetch,{0,team});
            } else if (team) prefetch(0);
            // Workers only hint immutable mapped pages. Preserve cache
            // replacement, errors and accounting in the original order.
            for (size_t i=0;i<dst.size();++i) read(block[i],dst[i]);
        }
        if (elapsed(start)>180) hint_steps_=8;
        return;
    }
    if (view_ && dst.size()>=64) {
        // Hot full mappings cost less to read than to prefetch. Sample
        // throughout the request in case only the chat template is warm.
        size_t lo=0;
        while (lo<dst.size()) {
            const auto end=std::min(lo+32,dst.size());
            const auto start=Clock::now();
            for (;lo<end;++lo) read(ids_at(lo),dst[lo]);
            if (elapsed(start)>150) break;  // 512 rows, microseconds
        }
        // Compute each ID once. Keep cache collisions in token order.
        std::array<RowIds,16> block;
        for (;lo<dst.size();lo+=block.size()) {
            const auto n=std::min(block.size(),dst.size()-lo);
            codec::RowHints hints;
            for (size_t i=0;i<n;++i) {
                block[i]=ids_at(lo+i);
                for (int id:block[i]) if (unsigned(id)<table_.dims[1])
                    hints.add(view_->data()+sizeof(Packed)*id,sizeof(Packed));
            }
            hints.flush();
            for (size_t i=0;i<n;++i) read(block[i],dst[lo+i]);
        }
        return;
    }
#endif
    if (!window_ || dst.size()<64) {
        for (size_t i=0;i<dst.size();++i) read(ids_at(i),dst[i]);
        return;
    }
    pending_.clear();
    pending_.reserve(dst.size()*16);
    stats.rows+=dst.size()*16;
    for (int i=0;i<int(dst.size());++i) {
        auto ids=ids_at(i);
        for (int j=0;j<16;++j) {
            const int id=ids[j];
            if (unsigned(id)>=table_.dims[1]) throw std::out_of_range("PLE row");
            if (slots_.get(id,dst[i][j].data())) ++stats.hits;
            else pending_.push_back({id,16*i+j});
        }
    }
    std::ranges::sort(pending_,{},&Row::id);
    codec::sparse_views(file_,table_.offset,table_.bytes,sizeof(Packed),std::span(pending_),window_/2,
        [&](Row r,const std::byte* src) {
            auto* row=dst[r.offset/16][r.offset%16].data();
            std::memcpy(row,src,sizeof(Packed));
            slots_.put(r.id,row);
            const auto off=table_.offset+uint64_t(r.id)*sizeof(Packed);
            stats.page_spans+=1+(off%4096+sizeof(Packed)>4096);
        });
}

void bench_ple(const Host& host,const Limits& limits,const Model& model,std::span<const int> tokens) {
    if (tokens.empty()) throw std::runtime_error("empty replay");
    qwen::PleIndex index(model.parts.front());
    PleTable table(model);
    std::vector<Tile> tiles(tokens.size());
    for (int pass=0;pass<2;++pass) {
        auto start=Clock::now();
        table.stats={};
        for (size_t i=0;i<tokens.size();++i) {
            Tile tile;
            table.read(index.ple_rows(tokens.first(i+1)),tile);
            if (pass && tile!=tiles[i]) throw std::runtime_error("cache mismatch");
            tiles[i]=tile;
        }
        auto us=elapsed(start);
        const auto n=table.stats.rows,hits=table.stats.hits,pages=table.stats.page_spans;
        std::cout << "{\"table_pass\":" << pass << ",\"rows\":" << n << ",\"hits\":" << hits
                  << ",\"file_bytes\":" << (n-hits)*sizeof(Packed)
                  << ",\"page_spans_4k\":" << pages << ",\"us\":" << us << "}\n";
    }
    std::vector<Expanded> ref(tokens.size());
    auto start=Clock::now();
    for (size_t i=0;i<tiles.size();++i) expand(tiles[i],ref[i]);
    std::cout << "{\"cpu_expand_us\":" << elapsed(start) << ",\"tokens\":" << tokens.size() << "}\n";
#ifdef AE_CUDA
    if (host.devices.empty()) return;
    using namespace cuda;
    const auto& d=host.devices.front();
    const auto cap=gpu_budget(d,limits.caps.front(),limits.reserve);
    for (bool compact : {false,true}) {
        const size_t wire=compact ? sizeof(Tile) : sizeof(Expanded);
        const size_t device=sizeof(Expanded)+(compact?wire:0);
        if (device>cap || wire>limits.pinned) throw std::runtime_error("need 10368 device and 8192 pinned bytes for paired test");
        Stream stream;
        Pinned staging(wire);
        Buffer memory(device);
        auto* out=memory.data<float>();
        auto* raw=memory.data()+sizeof(Expanded);
        auto send=[&](size_t i) {
            if (compact) {
                std::memcpy(staging.data(),&tiles[i],wire);
                check(cudaMemcpyAsync(raw,staging.data(),wire,cudaMemcpyHostToDevice,stream));
                expand_ple(raw,out,stream);
            } else {
                expand(tiles[i],*staging.data<Expanded>());
                check(cudaMemcpyAsync(out,staging.data(),wire,cudaMemcpyHostToDevice,stream));
            }
            stream.wait();
        };
        for (size_t i=0;i<tiles.size();++i) {
            send(i);
            Expanded result;
            check(cudaMemcpy(&result,out,sizeof(result),cudaMemcpyDeviceToHost));
            if (std::memcmp(&result,&ref[i],sizeof(result))) throw std::runtime_error("GPU row mismatch");
        }
        const size_t reps=std::max<size_t>(1,512/tiles.size());
        start=Clock::now();
        for (size_t r=0;r<reps;++r) for (size_t i=0;i<tiles.size();++i) send(i);
        double us=elapsed(start);
        std::cout << "{\"path\":\"" << (compact?"compact_upload":"cpu_expand_upload")
                  << "\",\"wire_per_token\":" << wire << ",\"device_peak\":" << device
                  << ",\"pinned_peak\":" << wire << ",\"completions\":" << tiles.size()*reps
                  << ",\"us_per_token\":" << us/(tiles.size()*reps) << ",\"bit_exact\":true}\n";
    }
#endif
}
}
