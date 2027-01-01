#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <string>

namespace ae::cuda::bunny {

// Optional local measurements. The caller owns arithmetic and resource checks.
// A miss leaves its existing heuristic in charge.
void load();
std::string binding(int device);
int hc(int n,cudaStream_t stream);
// Bit n admits the optional packed HC copy for n-row graph verification.
unsigned hc_panel_rows(int device);
// Per-call saving in ns for the two and three row graph, zero if native won.
struct LayoutGain {
    int two=-1,three=-1;
    bool measured() const { return two>=0 && three>=0; }
    unsigned rows() const { return (two>0 ? 4u : 0u) | (three>0 ? 8u : 0u); }
};
struct IQGains {
    LayoutGain gate,down,q5,q4,iq4,q6;
    int win5=-1,win6=-1,half5=-1,half6=-1;
    int prefill_gate=0; // ns saved over IQ3_P per 2048-row gate/up, all routed experts
};
IQGains iq_gains(int device);
// Resolution happens once per stage before graph capture.
int verify_input(int m,int n);
int q8(int m,int n,bool retained,std::size_t scratch,cudaStream_t stream);

} // namespace ae::cuda::bunny
