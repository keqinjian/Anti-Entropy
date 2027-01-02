#include "backends/memory.hpp"
#include "codec/batch.cuh"
#include "codec/gated.cuh"
#include "flash/quant.hpp"
#include "reference/quant_probe/fixture.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ae::cuda;
using ae::flash::quant::Codec;
constexpr int cols = 768, rows = 12, tokens = 9;

// Independent CPU unpack, followed by the same 32-lane FMA and shuffle order.
float dot(const float* w, const float* x) {
    float sum[32]{};
    for (int i = 0; i < cols; ++i) sum[i % 32] = std::fma(w[i], x[i], sum[i % 32]);
    for (int step = 16; step; step /= 2)
        for (int i = 0; i < step; ++i) sum[i] += sum[i + step];
    return sum[0];
}

void verify(const Codec& codec) {
    const auto type = encoding(codec.name);
    const int pitch = cols / codec.width * codec.bytes;
    if (row_bytes(type, cols) != pitch) throw std::runtime_error("wrong GGUF stride");

    // Three superblocks per row exercise both alignments of the 98/110-byte blocks.
    std::vector<std::uint8_t> data(rows * pitch);
    std::vector<float> decoded(rows * cols), x(tokens * cols), expected(tokens * rows);
    std::uint32_t state = 42;
    for (auto& b : data) {
        state = 1664525u * state + 1013904223u;
        b = std::uint8_t(state >> 24);
    }
    for (int i = 0; i < rows * cols / int(codec.width); ++i) {
        auto* b = data.data() + i * codec.bytes;
        b[1] = i % 7 == 0 ? 0 : i % 2 ? 0xa5 : 0x21;
        if (type == Encoding::Q4_K || type == Encoding::Q5_K) b[3] = 0x24;
        codec.decode(b, decoded.data() + i * codec.width);
    }
    for (int i = 0; i < int(x.size()); ++i) x[i] = float(i * 37 % 257 - 128) / 79.f;
    for (int t = 0; t < tokens; ++t)
        for (int r = 0; r < rows; ++r)
            expected[t * rows + r] = dot(decoded.data() + r * cols, x.data() + t * cols);

    Buffer bank(data.size()), inputs(x.size() * sizeof(float)), output(decoded.size() * sizeof(float));
    check(cudaMemcpy(bank.data(), data.data(), data.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(inputs.data(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    auto* y = output.data<float>();
    auto* src = inputs.data<float>();
    check(cudaMemset(y, 0xff, decoded.size() * sizeof(float)));
    auto compare = [&](const char* op, int count, auto reference) {
        std::vector<float> actual(count);
        check(cudaMemcpy(actual.data(), y, count * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < count; ++i)
            if (std::bit_cast<unsigned>(actual[i]) != std::bit_cast<unsigned>(reference(i)))
                throw std::runtime_error(std::string(codec.name) + " " + op + " mismatch at " + std::to_string(i));
        check(cudaMemset(y, 0xff, count * sizeof(float)));
    };
    std::vector<int> mapping(257 + rows, tokens);
    mapping[0] = 0;
    std::iota(mapping.begin() + 257, mapping.end(), 0);
    Buffer ids(mapping.size() * sizeof(int));
    check(cudaMemcpy(ids.data(), mapping.data(), mapping.size() * sizeof(int), cudaMemcpyHostToDevice));
    auto* order = ids.data<int>() + 257;
    decode_rows(type, bank.data(), y, cols, order, rows, cols, nullptr);
    compare("decode", rows * cols, [&](int i) { return decoded[i]; });
    for (int n : {3, tokens}) {
        matmul(type, bank.data(), src, y, cols, rows, n, nullptr);
        compare("matmul", n * rows, [&](int i) { return expected[i]; });
    }
    grouped(type, bank.data(), src, y, cols, rows, tokens, ids.data<int>(), order, nullptr, 1, nullptr);
    compare("grouped", tokens * rows, [&](int i) { return expected[i]; });

    // Two four-row experts in eight-row slots. A CPU-owned route yields zero.
    constexpr int route[] = {1, 0, -1};
    check(cudaMemcpy(order, route, sizeof(route), cudaMemcpyHostToDevice));
    matvec(type, bank.data(), src, y, cols, 4, nullptr, 3, order, cols, 4, 8 * pitch);
    compare("slot matvec", 12, [&](int i) {
        const int slot = route[i / 4];
        return slot < 0 ? 0.f : expected[(i / 4) * rows + slot * 8 + i % 4];
    });
    std::cout << codec.name << " OK\n";
}

// Independent logical-code fixture; raw FP32 paths, no packed/approximate math.
void probe(quant_probe::Format format) {
    namespace qp=quant_probe;
    const qp::Fixture fixture(format);
    const auto type=encoding(qp::name(format));
    qp::require(row_bytes(type,qp::cols)==std::size_t(qp::cols/256*qp::bytes(format)),"probe row pitch");
    constexpr int width=qp::cols,channels=qp::rows,bank_rows=qp::slots*channels;
    constexpr int capacity=8*8*channels+channels;
    constexpr float untouched=123456789.f;
    Buffer weights(fixture.encoded.size()),input(fixture.inputs.size()*sizeof(float));
    Buffer output(capacity*sizeof(float)),embeddings((bank_rows+1)*width*sizeof(float));
    Buffer ids((bank_rows+257+256+64)*sizeof(int));
    auto* y=output.data<float>();
    auto* x=input.data<float>();
    auto* order=ids.data<int>();
    auto* offsets=order+bank_rows;
    auto* slot_map=offsets+257;
    auto* grouped_order=slot_map+256;
    check(cudaMemcpy(weights.data(),fixture.encoded.data(),fixture.encoded.size(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(x,fixture.inputs.data(),fixture.inputs.size()*sizeof(float),cudaMemcpyHostToDevice));
    auto read=[&](int count) {
        std::vector<float> result(count);
        check(cudaMemcpy(result.data(),y,count*sizeof(float),cudaMemcpyDeviceToHost));
        return result;
    };
    auto reset=[&](int count) {
        std::vector<float> poison(count,untouched);
        check(cudaMemcpy(y,poison.data(),count*sizeof(float),cudaMemcpyHostToDevice));
    };
    // Reverse the whole bank across odd/even superblock alignment.
    std::vector<int> gather(bank_rows);
    for (int i=0;i<bank_rows;++i) gather[i]=bank_rows-1-i;
    check(cudaMemcpy(order,gather.data(),gather.size()*sizeof(int),cudaMemcpyHostToDevice));
    std::vector<float> decoded((bank_rows+1)*width,untouched);
    check(cudaMemcpy(embeddings.data(),decoded.data(),decoded.size()*sizeof(float),cudaMemcpyHostToDevice));
    decode_rows(type,weights.data(),embeddings.data<float>(),width,order,bank_rows,width,nullptr);
    check(cudaMemcpy(decoded.data(),embeddings.data(),decoded.size()*sizeof(float),cudaMemcpyDeviceToHost));
    qp::Metrics unpack;
    for (int r=0;r<bank_rows;++r)
        for (int i=0;i<width;++i)
            unpack.exact(decoded[r*width+i],fixture.decoded[gather[r]*width+i]);
    for (int i=bank_rows*width;i<int(decoded.size());++i)
        qp::require(decoded[i]==untouched,"decode_rows wrote outside output");
    unpack.report(qp::name(format),"CUDA decode_rows (gather row, column)",width);
    auto reference=[&](int row,int token) {
        return qp::dot(fixture.decoded.data()+row*width,fixture.inputs.data()+token*width);
    };
    std::array<int,256> slots;
    slots.fill(-1);
    for (int s=0;s<qp::slots;++s) slots[qp::expert_ids[s]]=s;
    check(cudaMemcpy(slot_map,slots.data(),sizeof(slots),cudaMemcpyHostToDevice));
    for (int n : {1,2,4,8}) {
        reset(capacity);
        matmul(type,weights.data(),x,y,width,channels,n,nullptr);
        auto actual=read(capacity);
        qp::Metrics dense;
        for (int t=0;t<n;++t)
            for (int r=0;r<channels;++r)
                dense.projection(actual[t*channels+r],reference(r,t),t*channels+r);
        for (int i=n*channels;i<capacity;++i)
            qp::require(actual[i]==untouched,"dense wrote outside output");
        dense.report(qp::name(format),"CUDA matmul n="+std::to_string(n)+" (token, channel)",channels);
        // Permuted physical slots, repeated generic route ranks, nonresident expert.
        constexpr int ranks=8,skipped=19;
        std::vector<int> route_slot(n*ranks);
        std::array<std::vector<int>,256> buckets;
        for (int t=0;t<n;++t)
            for (int k=0;k<ranks;++k) {
                const int s=(k==3 || k==7) ? -1 : (t+k/2)%qp::slots;
                const int id=s<0 ? skipped : qp::expert_ids[s];
                route_slot[t*ranks+k]=s;
                buckets[id].push_back(t*ranks+k);
            }
        std::array<int,257> starts{};
        std::vector<int> permutation;
        for (int id=0;id<256;++id) {
            starts[id]=int(permutation.size());
            permutation.insert(permutation.end(),buckets[id].begin(),buckets[id].end());
        }
        starts[256]=int(permutation.size());
        check(cudaMemcpy(offsets,starts.data(),sizeof(starts),cudaMemcpyHostToDevice));
        check(cudaMemcpy(grouped_order,permutation.data(),permutation.size()*sizeof(int),cudaMemcpyHostToDevice));
        for (bool mixed : {false,true}) {
            if (mixed && format==qp::Format::Q6_K) continue;
            reset(capacity);
            if (mixed)
                grouped_iq(type,weights.data(),x,y,width,channels,n*ranks,offsets,grouped_order,slot_map,ranks,nullptr);
            else
                grouped(type,weights.data(),x,y,width,channels,n*ranks,offsets,grouped_order,slot_map,ranks,nullptr);
            actual=read(capacity);
            qp::Metrics routed;
            for (int i=0;i<n*ranks;++i)
                for (int r=0;r<channels;++r) {
                    const auto got=actual[i*channels+r];
                    if (route_slot[i]<0) qp::require(got==untouched,"nonresident route wrote output");
                    else routed.projection(got,reference(route_slot[i]*channels+r,i/ranks),i*channels+r);
                }
            for (int i=n*ranks*channels;i<capacity;++i)
                qp::require(actual[i]==untouched,"grouped wrote outside output");
            const std::string operation=mixed ? "CUDA grouped_iq" : "CUDA grouped";
            routed.report(qp::name(format),operation+" n="+std::to_string(n)+" (route index, channel)",channels);
        }
    }
}
}

int main() try {
    for (auto name : {"IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL", "Q4_K", "Q5_K"}) {
        const auto* codec = ae::flash::quant::codecs;
        const auto* end = std::end(ae::flash::quant::codecs);
        while (codec != end && codec->name != name) ++codec;
        if (codec == end) throw std::runtime_error("missing CPU decoder");
        verify(*codec);
    }
    for (auto f : quant_probe::formats) probe(f);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
