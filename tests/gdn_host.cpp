// Standalone CPU numerical/state reference; no model, CUDA or GPU needed.
// Build gdn_host.cpp (portable scalar/dispatch) and gdn_host_avx2.cpp
// separately, using -ffp-contract=off for both and -mavx2 -mfma only for
// the latter on x86. Link them with this file and -pthread, then execute.
#include "backends/gdn_host.hpp"
#include "backends/cpu_features.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using ae::cpu::GdnInput;
using ae::cpu::GdnShape;
using ae::cpu::GdnState;
using ae::cpu::GdnWeights;
using ae::cpu::gdn_host;
using ae::cpu::gdn_host_fused;

void check(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

// Independent shape constants from the fused file contract.
template<unsigned H>
struct Sample {
    static constexpr unsigned dim=128, qk=16*dim, values=H*dim, channels=2*qk+values, cols=channels+values;
    unsigned rows;
    std::vector<float> input, gates, conv, decay, bias, norm;
    std::vector<float> history=std::vector<float>(3*channels), memory=std::vector<float>(values*dim);
    explicit Sample(unsigned n) : rows(n), input(n*cols), gates(n*2*H), conv(4*channels),
                                 decay(H), bias(H), norm(dim) {}
    GdnWeights weights() const { return {conv,decay,bias,norm}; }
    GdnState state() { return {history,memory}; }
    void fill() {
        std::mt19937 r(0x724bd);
        auto generate=[&](auto& v,float scale,float shift=0) {
            for (auto& a:v) a=shift+scale*float(int(r()%2001)-1000)/1000.f;
        };
        generate(input,1.2f);
        generate(gates,3);
        generate(conv,.35f);
        generate(decay,.45f,-.55f);
        generate(bias,.2f);
        generate(norm,.4f,1);
        generate(history,.5f);
        generate(memory,.04f);
        // Distinct negative, positive and saturated gating cases.
        input[channels]=-25.f;
        input[channels+1]=25.f;
        gates[H]=25.f; // positive softplus branch
        gates[H+1]=-25.f;
    }
};

static_assert(GdnShape<32>::channels==8192 && GdnShape<32>::fused_columns==12288 &&
              GdnShape<32>::fused_gates==64 && GdnShape<32>::values==4096);
static_assert(GdnShape<32>::history_floats==24576 && GdnShape<32>::matrix_floats==524288 &&
              GdnShape<32>::state_bytes==2195456);
static_assert(GdnShape<48>::channels==10240 && GdnShape<48>::fused_columns==16384 &&
              GdnShape<48>::values==6144);

bool identical(std::span<const float> a, std::span<const float> b) {
    if (a.size()!=b.size()) return false;
    for (std::size_t i=0;i<a.size();++i)
        if (std::bit_cast<std::uint32_t>(a[i])!=std::bit_cast<std::uint32_t>(b[i])) return false;
    return true;
}

struct Oracle {
    std::vector<double> output, history, memory;
};

double logistic(double x) { return 1.0/(1.0+std::exp(-x)); }

// Frozen independent scalar oracle. Shift raw history explicitly instead of
// using a ring; use double throughout, with no host backend math helpers.
template<unsigned H>
Oracle reference(const Sample<H>& s) {
    using F=Sample<H>;
    Oracle result{{}, {s.history.begin(),s.history.end()}, {s.memory.begin(),s.memory.end()}};
    result.output.resize(s.rows*F::values);
    std::vector<double> qkv(F::channels);
    for (unsigned r=0;r<s.rows;++r) {
        for (unsigned c=0;c<F::channels;++c) {
            const double raw=s.input[r*F::cols+c];
            const auto* tap=s.conv.data()+c*4;
            double a=0;
            for (unsigned t=0;t<3;++t) a+=double(tap[t])*result.history[t*F::channels+c];
            a+=double(tap[3])*raw;
            qkv[c]=a*logistic(a);
            result.history[c]=result.history[F::channels+c];
            result.history[F::channels+c]=result.history[2*F::channels+c];
            result.history[2*F::channels+c]=raw;
        }
        for (unsigned g=0;g<32;++g) {
            auto* row=qkv.data()+g*F::dim;
            double squares=0;
            for (unsigned d=0;d<F::dim;++d) squares+=row[d]*row[d];
            const double inv=1/std::sqrt(squares+1e-6);
            for (unsigned d=0;d<F::dim;++d) row[d]*=inv;
        }
        for (unsigned h=0;h<H;++h) {
            const unsigned group=h%16;
            const auto* q=qkv.data()+group*F::dim;
            const auto* k=qkv.data()+F::qk+group*F::dim;
            const auto* v=qkv.data()+2*F::qk+h*F::dim;
            const double alpha=double(s.gates[r*2*H+H+h])+s.bias[h];
            const double beta=logistic(s.gates[r*2*H+h]);
            const double softplus=alpha>20 ? alpha : std::log1p(std::exp(alpha));
            const double decay=std::exp(double(s.decay[h])*softplus);
            auto* y=result.output.data()+r*F::values+h*F::dim;
            double squares=0;
            for (unsigned j=0;j<F::dim;++j) {
                auto* m=result.memory.data()+(h*F::dim+j)*F::dim;
                double prediction=0;
                for (unsigned d=0;d<F::dim;++d) prediction+=m[d]*k[d];
                const double delta=(v[j]-decay*prediction)*beta;
                double output=0;
                for (unsigned d=0;d<F::dim;++d) {
                    m[d]=decay*m[d]+delta*k[d];
                    output+=q[d]*m[d];
                }
                y[j]=output/std::sqrt(double(F::dim));
                squares+=y[j]*y[j];
            }
            for (unsigned j=0;j<F::dim;++j)
                y[j]=y[j]/std::sqrt(squares/F::dim+1e-6)*s.norm[j]*
                     logistic(s.input[r*F::cols+F::channels+h*F::dim+j]);
        }
    }
    return result;
}

struct Error { double maximum=0, relative=0; };

Error close(std::span<const float> actual,std::span<const double> expected) {
    check(actual.size()==expected.size(),"reference shape mismatch");
    Error error;
    double squares=0,scale=0;
    for (std::size_t i=0;i<actual.size();++i) {
        check(std::isfinite(actual[i]),"nonfinite host GDN result");
        const double delta=double(actual[i])-expected[i];
        error.maximum=std::max(error.maximum,std::abs(delta));
        squares+=delta*delta;
        scale+=expected[i]*expected[i];
    }
    error.relative=std::sqrt(squares/std::max(scale,1e-24));
    check(error.relative<=1e-5 && error.maximum<=1e-5,"host GDN numerical tolerance exceeded");
    return error;
}

template<unsigned H>
void compare_reference() {
    using F=Sample<H>;
    const unsigned n=5;
    Sample<H> initial(n);
    initial.fill();
    auto expected=reference(initial);
    auto full=initial, chunks=initial, accelerated=initial;
    ae::Workers one(1), several(4);
    std::vector<float> y(n*F::values), tiled(n*F::values), scratch(n*F::channels);
    gdn_host_fused<H>(full.input,full.gates,full.weights(),full.state(),y,scratch,one);
    const auto state_error=close(full.memory,expected.memory);
    const auto whole_error=close(y,expected.output);
    double max_row_error=0;
    for (unsigned i=0;i<n*H;++i) {
        const auto row=close(std::span(y).subspan(i*F::dim,F::dim),
                             std::span(expected.output).subspan(i*F::dim,F::dim));
        max_row_error=std::max(max_row_error,row.relative);
    }
    for (unsigned c=0;c<full.history.size();++c)
        check(double(full.history[c])==expected.history[c],"raw history ordering mismatch");
    unsigned at=0;
    for (unsigned count:{1u,2u,2u}) {
        gdn_host_fused<H>(std::span(chunks.input).subspan(at*F::cols,count*F::cols),
                          std::span(chunks.gates).subspan(at*2*H,count*2*H),chunks.weights(),chunks.state(),
                          std::span(tiled).subspan(at*F::values,count*F::values),scratch,several,{1,4});
        at+=count;
    }
    check(identical(y,tiled) && identical(full.history,chunks.history) &&
          identical(full.memory,chunks.memory),"tile or worker count changed committed state");

    const auto cpu_step=ae::cpu::gdn_host_step();
    check(ae::cpu::gdn_host_step(false)==ae::cpu::detail::gdn_step_reference,
          "explicit scalar fallback not honored");
    check(cpu_step==(ae::cpu::supports_avx2() ? ae::cpu::detail::gdn_step_avx2 : ae::cpu::detail::gdn_step_reference),
          "incorrect host ISA dispatch");
    std::vector<float> accelerated_y(y.size());
    at=0;
    for (unsigned count:{2u,1u,2u}) {
        gdn_host_fused<H>(std::span(accelerated.input).subspan(at*F::cols,count*F::cols),
                          std::span(accelerated.gates).subspan(at*2*H,count*2*H),
                          accelerated.weights(),accelerated.state(),
                          std::span(accelerated_y).subspan(at*F::values,count*F::values),scratch,several,{},cpu_step);
        at+=count;
    }
    check(identical(y,accelerated_y) && identical(full.history,accelerated.history) &&
          identical(full.memory,accelerated.memory),"host ISA candidate changed scalar FMA state");

    // The separate Flash-like planes must have exactly the same sigmoid
    // reference recurrence as fused projections. This does not compare
    // with the existing Flash CPU arithmetic, which has a different order.
    auto split=initial;
    std::vector<float> qkv(n*F::channels),z(n*F::values),beta(n*H),alpha(n*H),split_y(n*F::values);
    for (unsigned r=0;r<n;++r) {
        std::copy_n(initial.input.data()+r*F::cols,F::channels,qkv.data()+r*F::channels);
        std::copy_n(initial.input.data()+r*F::cols+F::channels,F::values,z.data()+r*F::values);
        std::copy_n(initial.gates.data()+r*2*H,H,beta.data()+r*H);
        std::copy_n(initial.gates.data()+r*2*H+H,H,alpha.data()+r*H);
    }
    gdn_host<H>({n,{qkv,F::channels},{z,F::values},{beta,H},{alpha,H}},split.weights(),split.state(),
                split_y,scratch,several);
    check(identical(y,split_y) && identical(full.history,split.history) &&
          identical(full.memory,split.memory),"split and fused GDN plane contract differs");
    std::cout << H << " heads: output relL2=" << whole_error.relative << " max=" << whole_error.maximum
              << ", state relL2=" << state_error.relative << " max=" << state_error.maximum
              << ", worst output head relL2=" << max_row_error
              << ", ISA candidate bit-identical (" << (ae::cpu::supports_avx2() ? "AVX2/FMA" : "scalar fallback") << ")\n";
}

// A hand-computable sparse outer product identifies both the head mapping
// (head 16 shares query/key with head 0) and value/key matrix orientation.
void impulse() {
    using F=Sample<32>;
    F sample(1);
    std::fill(sample.norm.begin(),sample.norm.end(),1.f);
    for (unsigned c=0;c<F::channels;++c) sample.conv[4*c+3]=1;
    sample.input[7]=1;
    sample.input[F::qk+7]=2;
    sample.input[2*F::qk+3]=.75f;
    sample.input[2*F::qk+16*F::dim+4]=-.5f;
    ae::Workers workers(2);
    std::vector<float> output(F::values),scratch(F::channels);
    gdn_host_fused<32>(sample.input,sample.gates,sample.weights(),sample.state(),output,scratch,workers);
    const double k=2*logistic(2), normalized=k/std::sqrt(k*k+1e-6);
    const auto expected0=.75*logistic(.75)*.5*normalized;
    const auto expected16=-.5*logistic(-.5)*.5*normalized;
    check(std::abs(sample.memory[3*F::dim+7]-expected0)<1e-6,"head zero outer product");
    check(std::abs(sample.memory[(16*F::dim+4)*F::dim+7]-expected16)<1e-6,"head grouping");
    unsigned nonzero=0;
    for (float x:sample.memory) nonzero+=x!=0;
    check(nonzero==2,"unrelated matrix cells changed");
    check(output[3]>0 && output[16*F::dim+4]<0,"projected output or sign mismatch");
    check(identical(std::span(sample.history).last(F::channels),std::span(sample.input).first(F::channels)),
          "history retained filtered instead of raw input");
}

// The backend advances a private sequence in place. Snapshot/replay is the
// safe reference when a speculative suffix is discarded; a shorter token
// cursor alone cannot undo recurrence or raw convolution history.
void prefix_and_shapes() {
    using F=Sample<32>;
    F initial(5);
    initial.fill();
    ae::Workers workers(3);
    std::vector<float> scratch(initial.rows*F::channels), out(initial.rows*F::values);
    auto run=[&](F& x,unsigned offset,unsigned count) {
        gdn_host_fused<32>(std::span(x.input).subspan(offset*F::cols,count*F::cols),
                           std::span(x.gates).subspan(offset*64,count*64),x.weights(),x.state(),
                           std::span(out).subspan(offset*F::values,count*F::values),scratch,workers);
    };
    auto committed=initial, baseline=initial;
    run(committed,0,2);
    const auto snapshot=committed;
    auto trial=committed;
    run(trial,2,3);
    check(!identical(trial.memory,snapshot.memory),"test did not advance trial state");
    check(identical(committed.memory,snapshot.memory) && identical(committed.history,snapshot.history),
          "trial changed committed sequence");
    // A failed shape does not mutate the state. Restore snapshot and replay
    // only one accepted token, then compare with a fresh three-token run.
    auto invalid=[&](auto&& operation) {
        bool rejected=false;
        try { operation(); } catch (const std::invalid_argument&) { rejected=true; }
        check(rejected,"invalid GDN spans accepted");
        check(identical(committed.history,snapshot.history) && identical(committed.memory,snapshot.memory),
              "invalid GDN input mutated state");
    };
    const auto qkvz=std::span(committed.input), gates=std::span(committed.gates);
    invalid([&]{gdn_host_fused<32>(qkvz.first(1),gates,committed.weights(),committed.state(),out,scratch,workers);});
    invalid([&]{gdn_host_fused<32>(qkvz,gates.first(64),committed.weights(),committed.state(),out,scratch,workers);});
    invalid([&]{gdn_host_fused<32>(qkvz,gates,committed.weights(),committed.state(),out,std::span(scratch).first(1),workers);});
    invalid([&]{gdn_host_fused<32>(qkvz,gates,committed.weights(),committed.state(),std::span(out).first(1),scratch,workers);});
    auto w=committed.weights(); w.bias=w.bias.first(1);
    invalid([&]{gdn_host_fused<32>(qkvz,gates,w,committed.state(),out,scratch,workers);});
    auto state=committed.state();state.matrix=state.matrix.first(1);
    invalid([&]{gdn_host_fused<32>(qkvz,gates,committed.weights(),state,out,scratch,workers);});
    invalid([&]{gdn_host_fused<32>(qkvz,gates,committed.weights(),committed.state(),out,scratch,workers,{2,2});});
    invalid([&]{gdn_host<32>({std::numeric_limits<std::size_t>::max(),{qkvz,F::cols},{},{},{}},
                               committed.weights(),committed.state(),out,scratch,workers);});
    invalid([&]{gdn_host_fused<32>(qkvz,gates,committed.weights(),committed.state(),out,scratch,workers,{},nullptr);});
    run(committed,2,0);
    check(identical(committed.memory,snapshot.memory) && identical(committed.history,snapshot.history),
          "empty tile changed recurrent state");
    committed=snapshot;
    run(committed,2,1);
    const auto accepted=std::vector<float>(out.begin()+2*F::values,out.begin()+3*F::values);
    run(baseline,0,3);
    check(identical(committed.memory,baseline.memory) && identical(committed.history,baseline.history) &&
          identical(accepted,std::span(out).subspan(2*F::values,F::values)),
          "accepted prefix replay differs from cold execution");
}
} // namespace

int main() try {
    impulse();
    compare_reference<32>();
    compare_reference<48>();
    prefix_and_shapes();
    std::cout << "Host GDN numerical, layout, state and boundary checks passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
