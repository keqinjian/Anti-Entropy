#include "codec/ple.hpp"
#if defined(_M_X64) || defined(__x86_64__)
#include "backends/cpu_features.hpp"
#include <tmmintrin.h>
#endif
#include "codec/sparse_views.hpp"
#include "core/workers.hpp"
#include "flash/grids.hpp"
#include "model/qwen_text.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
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
constexpr size_t iq4_bytes=4*18;

// IQ4_NL already uses a half scale per 32 columns. Its signed codebook
// values fit in Q8 exactly, so no floating point rescaling is necessary.
#if defined(_M_X64) || defined(__x86_64__)
#if defined(__GNUC__)
__attribute__((target("ssse3")))
#endif
void unpack_iq4(const std::byte* src,Packed& dst) {
    // A complete IQ4_NL lookup table fits in a single shuffle register.
    static constexpr auto table=[] {
        std::array<int8_t,16> codes{};
        for (int i=0;i<16;++i) codes[i]=int8_t(flash::grid::iq4[i]);
        return codes;
    }();
    const auto lut=std::bit_cast<__m128i>(table);
    const auto mask=_mm_set1_epi8(15);
    for (int b=0;b<4;++b) {
        auto* out=dst.data()+34*b;
        std::memcpy(out,src+18*b,2);
        const auto pair=_mm_loadu_si128(reinterpret_cast<const __m128i*>(src+18*b+2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out+2),_mm_shuffle_epi8(lut,_mm_and_si128(pair,mask)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out+18),_mm_shuffle_epi8(lut,_mm_and_si128(_mm_srli_epi16(pair,4),mask)));
    }
}
#endif

void pack_row(const std::byte* src,size_t stride,Packed& dst) {
    if (stride==sizeof(Packed)) {
        std::memcpy(dst.data(),src,sizeof(Packed));
        return;
    }
#if defined(_M_X64) || defined(__x86_64__)
    static const bool simd=cpu::supports_avx2();
    if (simd) return unpack_iq4(src,dst);
#endif
    for (int b=0;b<4;++b) {
        const auto* block=reinterpret_cast<const unsigned char*>(src)+18*b;
        auto* out=dst.data()+34*b;
        std::memcpy(out,block,2);
        for (int i=0;i<16;++i) {
            const auto pair=block[2+i];
            out[2+i]=static_cast<unsigned char>(flash::grid::iq4[pair&15]);
            out[18+i]=static_cast<unsigned char>(flash::grid::iq4[pair>>4]);
        }
    }
}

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

size_t PleTable::source_stride(const Tensor& tensor) {
    if (tensor.dims.size()!=2 || tensor.dims[0]!=128) return 0;
    if (tensor.type=="Q8_0") return sizeof(Packed);
    if (tensor.type=="IQ4_NL") return iq4_bytes;
    return 0;
}

PleTable::PleTable(const Model& m,size_t slots,size_t mapping,unsigned readers)
    : file_(m.owner(name).path), table_(m.find(name)), stride_(source_stride(table_)), slots_(slots) {
    if (!stride_) throw std::runtime_error("expected Q8_0 or IQ4_NL PLE rows of width 128");
    if (mapping>=table_.bytes) view_=std::make_shared<ReadView>(file_,table_.offset,table_.bytes);
    else window_=mapping;
#ifdef __linux__
    if (view_) view_->random_access();
#endif
#if defined(_WIN32) || defined(__linux__)
    readers_=std::clamp(readers,1u,max_readers);
    if (const auto* cap=std::getenv("AE_PLE_READERS"); cap && *cap>='1' && *cap<='4')
        readers_=std::min(readers_,unsigned(*cap-'0'));
#else
    (void)readers;
#endif
}

PleTable::PleTable(const Model& m,const PleTable& source)
    : file_(m.owner(name).path),view_(source.view_),table_(source.table_),
      stride_(source.stride_),slots_(source.slots_.size()) {}

void PleTable::read_row(int id,Packed& dst,Stats& count) {
    if (id<0 || uint64_t(id)>=table_.dims[1]) throw std::out_of_range("PLE row");
    ++count.rows;
    if (slots_.get(id,dst.data())) {
        ++count.hits;
        return;
    }
    const auto offset=table_.offset+stride_*id;
    if (view_) pack_row(view_->data()+stride_*id,stride_,dst);
    else if (stride_==sizeof(Packed)) file_.read(offset,dst.data(),sizeof(Packed));
    else {
        std::array<std::byte,iq4_bytes> raw;
        file_.read(offset,raw.data(),raw.size());
        pack_row(raw.data(),raw.size(),dst);
    }
    count.page_spans+=1+(offset%4096+stride_>4096);
    slots_.put(id,dst.data());
}

void PleTable::read(const RowIds& ids,Tile& dst) {
    for (int j=0;j<16;++j) read_row(ids[j],dst[j],stats);
}

#if defined(_WIN32) || defined(__linux__)
void PleTable::gather_parallel(const qwen::PleIndex& index,std::span<const int> history,std::span<Tile> dst) {
    // Give each cache slot one owner. Colliding rows keep their
    // original order even when page faults finish out of order.
    if (!crew_) crew_=std::make_unique<Workers>(readers_);
    std::array<RowIds,256> ids;
    std::array<Stats,max_readers> counts{};
    const auto begin=history.size()-dst.size();
    for (size_t lo=0;lo<dst.size();lo+=ids.size()) {
        const auto n=std::min(ids.size(),dst.size()-lo);
        for (size_t i=0;i<n;++i) ids[i]=index.ple_rows(history.first(begin+lo+i+1));
        crew_->run([&](unsigned lane) {
            const size_t first=slots_.size()*lane/readers_,end=slots_.size()*(lane+1)/readers_;
            auto local=counts[lane];
            std::array<Row,256> rows;
            size_t count=0;
            codec::RowHints hints;
            auto flush=[&] {
                hints.flush();
                for (size_t i=0;i<count;++i) {
                    const auto [id,at]=rows[i];
                    read_row(id,dst[lo+at/16][at%16],local);
                }
                count=0;
            };
            for (int i=0;i<int(n);++i) for (int j=0;j<16;++j) {
                const int id=ids[i][j];
                const auto slot=slots_.slot(id);
                if (slot<first || slot>=end) continue;
                if (unsigned(id)<table_.dims[1] && !slots_.contains(id))
                    hints.add(view_->data()+stride_*id,stride_);
                rows[count++]={id,16*i+j};
                if (count==rows.size()) flush();
            }
            if (count) flush();
            counts[lane]=local;
        });
    }
    for (const auto& c:counts) {
        stats.rows+=c.rows;
        stats.hits+=c.hits;
        stats.page_spans+=c.page_spans;
    }
}
#endif

void PleTable::gather(const qwen::PleIndex& index,std::span<const int> history,std::span<Tile> dst) {
    const auto begin=history.size()-dst.size();
    auto ids_at=[&](size_t i) { return index.ple_rows(history.first(begin+i+1)); };
#if defined(_WIN32) || defined(__linux__)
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
                    if (k==i) misses[count++]=view_->data()+stride_*id;
                }
            }
            const unsigned team=std::min(readers_,(count+3)/4);
            auto prefetch=[&](unsigned lane) {
                codec::RowHints hints;
                for (unsigned i=lane;i<count;i+=team) hints.add(misses[i],stride_);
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
            // Linux hints cost a syscall per row. Allow a microsecond per
            // mapped row before switching the rest of the tile to readahead.
#ifdef __linux__
            constexpr int cold_us=512;
#else
            constexpr int cold_us=150;
#endif
            if (elapsed(start)>cold_us) break;
        }
        if (readers_>1 && slots_.size() && dst.size()-lo>=96)
            return gather_parallel(index,history,dst.subspan(lo));
        // Compute each ID once. Keep cache collisions in token order.
        std::array<RowIds,16> block;
        for (;lo<dst.size();lo+=block.size()) {
            const auto n=std::min(block.size(),dst.size()-lo);
            codec::RowHints hints;
            for (size_t i=0;i<n;++i) {
                block[i]=ids_at(lo+i);
                for (int id:block[i]) if (unsigned(id)<table_.dims[1])
                    hints.add(view_->data()+stride_*id,stride_);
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
    if (pending_.empty()) return;
    std::ranges::sort(pending_,{},&Row::id);
    // Split the existing view budget between independent ranges. Only
    // workers write destination rows, only the caller updates cache slots.
    unsigned team=1;
#if defined(_WIN32) || defined(__linux__)
    if (pending_.size()>=1024 && window_/2/readers_>=2*ReadView::alignment()) team=readers_;
#endif
    const auto* mode=std::getenv("AE_PLE_HINTS");
    const bool hints=!mode || *mode!='0';
    auto at=[&](Row r)->Packed& { return dst[r.offset/16][r.offset%16]; };
    auto read_range=[&](unsigned lane) {
        const size_t begin=pending_.size()*lane/team,end=pending_.size()*(lane+1)/team;
        auto rows=std::span(pending_).subspan(begin,end-begin);
        int last=-1;
        codec::sparse_views(file_,table_.offset,table_.bytes,stride_,rows,window_/2/team,
            [&](Row r,const std::byte* src) {
                if (r.id!=last) pack_row(src,stride_,at(r));
                last=r.id;
            },hints);
    };
#if defined(_WIN32) || defined(__linux__)
    if (team>1) {
        if (!crew_) crew_=std::make_unique<Workers>(readers_);
        crew_->run(read_range);
    } else
#endif
        read_range(0);
    Row previous{-1,0};
    for (auto r:pending_) {
        if (r.id==previous.id) {
            at(r)=at(previous);
            ++stats.hits;
            continue;
        }
        previous=r;
        slots_.put(r.id,at(r).data());
        const auto off=table_.offset+uint64_t(r.id)*stride_;
        stats.page_spans+=1+(off%4096+stride_>4096);
    }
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
                  << ",\"file_bytes\":" << (n-hits)*PleTable::source_stride(model.find(name))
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
