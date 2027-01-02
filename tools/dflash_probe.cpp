#include "execution/dflash.hpp"
#include <iostream>
#include <chrono>

int main(int argc,char** argv) try {
    if (argc!=3) throw std::runtime_error("usage: dflash_probe STQ.basalt taps.f32");
    ae::draft::DFlash model{ae::stq::Container(argv[1])};
    ae::BinaryFile data(argv[2]);
    struct { int32_t first,count,anchor; } h;
    data.read(0,&h,sizeof h);
    if (unsigned(h.count)>2048) throw std::runtime_error("invalid tap count");
    std::vector<float> x(h.count*10240);
    if (!x.empty()) data.read(sizeof h,x.data(),x.size()*sizeof(float));
    auto start=std::chrono::steady_clock::now();
    auto ids=model.propose(x,h.first,h.anchor);
    std::cout<<"first "<<h.first<<" count "<<h.count<<" anchor "<<h.anchor<<" proposals";
    for (int token:ids) std::cout<<' '<<token;
    std::cout<<" seconds "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
