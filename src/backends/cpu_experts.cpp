#include "cpu_experts.hpp"
#include "cpu_experts.detail.hpp"
#include "cpu_features.hpp"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#endif

namespace ae::cpu {
namespace {
using namespace detail;

// The next reader of each complete cache line is the DMA engine. Avoid
// fetching the old pinned bytes or displacing CPU data with this stripe.
void copy_projection(std::byte* dst,const std::byte* src,size_t bytes) {
#if defined(_M_X64) || defined(__x86_64__)
    if ((reinterpret_cast<std::uintptr_t>(dst)|bytes)%64==0) {
        for (size_t i=0;i<bytes;i+=64) {
            for (size_t j=0;j<64;j+=16)
                _mm_stream_si128(reinterpret_cast<__m128i*>(dst+i+j),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(src+i+j)));
        }
        _mm_sfence();
        return;
    }
#endif
    std::memcpy(dst,src,bytes);
}

struct Scalar {
    template<int N,int Cols>
    static Result apply(const Byte* w,const float* x,const float* z) {
        // Follow the CUDA warp's lane order and binary reduction tree.
        float a[32]{}, b[32]{};
        for (int i=0;i<Cols;i+=256,w+=qbytes) {
            const float d=scale(w);
            for (int p=0;p<8;++p) {
                for (int l=0;l<32;++l) {
                    const int lo=w[p/4*64+p%2*32+l]>>(p/2%2*4);
                    const int hi=w[128+p/4*32+l]>>(p%4*2);
                    const int q=(lo&15)+((hi&3)<<4)-32;
                    const float f=d*std::bit_cast<std::int8_t>(w[192+p*2+l/16])*q;
                    a[l]=std::fma(f,x[i+p*32+l],a[l]);
                    if constexpr (N==2) b[l]=std::fma(f,z[i+p*32+l],b[l]);
                }
            }
        }
        for (int step=16;step;step/=2)
            for (int l=0;l<step;++l) {
                a[l]+=a[l+step];
                if constexpr (N==2) b[l]+=b[l+step];
            }
        return {a[0],b[0]};
    }
};
}

struct ExpertPool::Impl {
    const bool avx2=supports_avx2();
    const Kernels kernels=avx2 ? avx2_kernels() : make_kernels<Scalar>();
    std::vector<std::thread> workers;
    std::vector<Batch> batches;
    std::vector<float> mid;
    std::barrier<> projected;
    std::atomic<unsigned> epoch{0}, remaining{0};
    std::atomic<unsigned> next[2]{};
    bool stopping=false;
    const Kernel *first=nullptr,*second=nullptr;

    struct Transfer {
        std::span<const int> ids;
        const std::byte* src;
        std::byte* dst;
        size_t bytes;
        const Read* read;
    } transfer{};
    std::vector<std::exception_ptr> errors;

    explicit Impl(unsigned count) : projected(count),errors(count+1) {
        if (!count) throw std::invalid_argument("CPU expert pool requires at least one worker");
        workers.reserve(count);
        try {
            for (unsigned i=0;i<count;++i) workers.emplace_back([this,i]{worker(i+1);});
        } catch (...) {
            stop();
            throw;
        }
    }

    ~Impl() { wait(); stop(); }

    void launch() {
        epoch.fetch_add(1,std::memory_order_release);
        epoch.notify_all();
    }

    void stop() {
        stopping=true;
        launch();
        for (auto& t:workers) t.join();
    }

    void phase(int index,const Kernel* functions) {
        for (;;) {
            const unsigned task=next[index].fetch_add(1,std::memory_order_relaxed);
            if (task>=batches.size()*tiles) return;
            const auto& p=batches[task/tiles];
            functions[std::min(p.size,3)-1](p,task%tiles);
        }
    }

    void gather(unsigned lane) {
        for (;;) {
            const auto i=next[0].fetch_add(1,std::memory_order_relaxed);
            if (i>=transfer.ids.size()) return;
            auto* dst=transfer.dst+i*transfer.bytes;
            if (transfer.read) {
                try { (*transfer.read)(lane,transfer.ids[i],dst); }
                catch (...) { errors[lane]=std::current_exception(); return; }
            } else copy_projection(dst,transfer.src+transfer.ids[i]*transfer.bytes,transfer.bytes);
        }
    }

    void worker(unsigned lane) {
        unsigned seen=0;
        for (;;) {
            epoch.wait(seen,std::memory_order_acquire);
            seen=epoch.load(std::memory_order_relaxed);
            if (stopping) return;
            if (!first) gather(lane);
            else {
                phase(0,first);
                if (second) {
                    projected.arrive_and_wait();
                    phase(1,second);
                }
            }
            if (remaining.fetch_sub(1)==1) remaining.notify_one();
        }
    }

    void wait() {
        while (unsigned n=remaining.load(std::memory_order_acquire))
            remaining.wait(n,std::memory_order_acquire);
    }

    void start(const Kernel* initial=nullptr,const Kernel* follow=nullptr) {
        first=initial;
        second=follow;
        next[0]=0;
        next[1]=0;
        remaining=static_cast<unsigned>(workers.size());
        launch();
    }

    enum class Mode { routed, gates, down };
    void submit(Mode mode,std::span<const ExpertJob> jobs,const float* x,float* y,std::span<const int> inputs={}) {
        wait();
        // Only full routed jobs need an intermediate buffer and a barrier.
        std::size_t full=0;
        if (mode==Mode::routed) {
            for (const auto& job:jobs) if (job.down) full+=job.order.size();
            mid.resize(full*hidden);
        }
        batches.clear();
        const int limit=avx2 && mode!=Mode::routed ? max_batch : 2;
        float* hidden_row=mid.data();
        for (const auto& job:jobs) {
            auto order=job.order;
            while (!order.empty()) {
                auto& p=batches.emplace_back();
                if (mode!=Mode::down) {
                    p.gate=static_cast<const Byte*>(job.gate);
                    p.up=static_cast<const Byte*>(job.up);
                }
                if (mode!=Mode::gates) p.down=static_cast<const Byte*>(job.down);
                p.size=std::min(limit,int(order.size()));
                for (int j=0;j<p.size;++j) {
                    const int pick=order.front();
                    p.y[j]=y+pick*(mode==Mode::gates?hidden:width);
                    if (mode==Mode::down) {
                        // Batch::mid is writable for the fused path. The
                        // standalone Down kernel only reads these rows.
                        p.mid[j]=const_cast<float*>(x+pick*hidden);
                    } else {
                        p.x[j]=x+(inputs.empty()?pick/8:inputs[pick])*width;
                        if (p.down) {
                            p.mid[j]=hidden_row;
                            hidden_row+=hidden;
                        } else p.mid[j]=p.y[j]+(inputs.empty()?1:inputs.size())*hidden;
                    }
                    order=order.subspan(1);
                }
            }
        }
        if (!batches.empty())
            start(mode==Mode::down?kernels.second:kernels.first,full?kernels.second:nullptr);
    }
};

ExpertPool::ExpertPool(unsigned workers) : impl_(std::make_unique<Impl>(workers)) {}
ExpertPool::~ExpertPool()=default;
void ExpertPool::submit(std::span<const ExpertJob> jobs,const float* x,float* y) {
    impl_->submit(Impl::Mode::routed,jobs,x,y);
}
void ExpertPool::submit_gates(std::span<const ExpertJob> jobs,std::span<const int> inputs,const float* x,float* y) {
    impl_->submit(Impl::Mode::gates,jobs,x,y,inputs);
}
void ExpertPool::submit_down(std::span<const ExpertJob> jobs,const float* mid,float* y) {
    impl_->submit(Impl::Mode::down,jobs,mid,y);
}
bool ExpertPool::ready() const {
    return impl_->remaining.load(std::memory_order_acquire)==0;
}
void ExpertPool::wait() {
    // The submitter has finished queuing transfers. Claim any remaining
    // tiles while the workers drain. Only fused jobs have a fixed barrier.
    if (impl_->first && !impl_->second) impl_->phase(0,impl_->first);
    impl_->wait();
}
void ExpertPool::drain() noexcept { impl_->wait(); }
void ExpertPool::gather(std::span<const int> ids,const std::byte* src,std::byte* dst,size_t bytes,const Read& read) {
    if (ids.empty()) return;
    wait();
    if (read) std::fill(impl_->errors.begin(),impl_->errors.end(),nullptr);
    impl_->transfer={ids,src,dst,bytes,read?&read:nullptr};
    impl_->start();
    impl_->gather(0);
    wait();
    impl_->transfer={};
    if (read) for (auto& error:impl_->errors) if (error) std::rethrow_exception(error);
}
bool ExpertPool::uses_avx2() const { return impl_->avx2; }
}
