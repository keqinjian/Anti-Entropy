#include "backends/cpu_ple.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace ae::cpu {
namespace {
constexpr float eps=1e-6f;
constexpr std::size_t period=9;

std::size_t multiply(std::size_t a,std::size_t b) {
    if (b && a>std::numeric_limits<std::size_t>::max()/b)
        throw std::invalid_argument("PLE shape overflow");
    return a*b;
}

bool overlap(std::span<const float> a,std::span<const float> b) {
    if (a.empty() || b.empty()) return false;
    const std::less<const float*> less;
    return less(a.data(),b.data()+b.size()) && less(b.data(),a.data()+a.size());
}

float squares(std::span<const float> row) {
    float sum=0;
    for (float x:row) sum+=x*x;
    return sum;
}

float inv_rms(float sum,float width) {
    return 1.f/std::sqrt(sum/width+eps);
}

float sigmoid(float x) { return 1.f/(1.f+std::exp(-x)); }
}

void apply_ple(PleShape shape,std::size_t start,std::size_t rows,
               std::span<float> residual,std::span<const float> key,
               std::span<const float> value,PleWeights w,std::span<float> history) {
    const auto [width,streams]=shape;
    if (!width || !streams) throw std::invalid_argument("PLE empty shape");
    const auto stride=multiply(width,streams);
    const auto batch=multiply(rows,stride);
    if (start>std::numeric_limits<std::size_t>::max()-rows ||
        residual.size()!=batch || key.size()!=batch || value.size()!=multiply(rows,width) ||
        history.size()!=multiply(period,stride) || w.conv.size()!=multiply(4,stride) ||
        w.norm_key.size()!=stride || w.norm_query.size()!=stride || w.norm_conv.size()!=stride)
        throw std::invalid_argument("PLE span/position mismatch");
    if (overlap(residual,history)) throw std::invalid_argument("PLE writable overlap");
    for (auto read:std::array{key,value,w.norm_key,w.norm_query,w.norm_conv,w.conv})
        if (overlap(residual,read) || overlap(history,read))
            throw std::invalid_argument("PLE writable overlap");

    const float size=float(width), score_scale=1.f/std::sqrt(size);
    auto slot=start%period;
    for (std::size_t row=0;row<rows;++row,slot=(slot+1)%period) {
        auto v=value.subspan(row*width,width);
        // The projection is shared by all streams; its sum of squares is
        // independent of their gates. Each stream still has its own scale.
        const float vv=squares(v)/size;
        for (std::size_t stream=0;stream<streams;++stream) {
            const auto col=stream*width, at=row*stride+col;
            auto h=residual.subspan(at,width);
            auto k=key.subspan(at,width);
            const float ks=inv_rms(squares(k),size), qs=inv_rms(squares(h),size);
            float score=0;
            for (std::size_t i=0;i<width;++i)
                score+=(k[i]*ks*w.norm_key[col+i])*(h[i]*qs*w.norm_query[col+i]);
            score*=score_scale;
            const float gate=score==0.f ? .5f :
                sigmoid(std::copysign(std::sqrt(std::max(std::abs(score),eps)),score));
            const float scale=1.f/std::sqrt(vv*gate*gate+eps);
            auto oldest=history.subspan(slot*stride+col,width);
            auto middle=history.subspan((slot+3)%period*stride+col,width);
            auto recent=history.subspan((slot+6)%period*stride+col,width);
            for (std::size_t i=0;i<width;++i) {
                const float gated=v[i]*gate;
                const float current=gated*scale*w.norm_conv[col+i];
                const auto c=w.conv.subspan(4*(col+i),4);
                // Read lag nine before writing its slot. Other channels and
                // streams have independent histories.
                const float sum=oldest[i]*c[0]+middle[i]*c[1]+recent[i]*c[2]+current*c[3];
                oldest[i]=current;
                h[i]+=gated+sum*sigmoid(sum);
            }
        }
    }
}
} // namespace ae::cpu
