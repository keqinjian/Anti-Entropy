#pragma once
#include <cstddef>

namespace ae::draft::df {
using Data=const std::byte*;
struct Side { Data norm,projection,base; };
struct Layer {
    Side attn,ffn;
    Data q,k,v,o,qn,kn,gate,up,down;
};
struct Source {
    Data fc,norm,final,selector,previous,next,head,scales,embed;
    int mask;
    float theta,eps;
    Layer layers[5];
    bool host_tables=false;
};
}
