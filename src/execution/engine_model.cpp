#include "execution/engine_model.hpp"
#include "execution/engine.hpp"
#include "bonsai/runtime.hpp"
#include "flash/runtime.hpp"
#include <algorithm>
#include <stdexcept>

namespace ae {

namespace detail {
Family identify(const Model& model) {
    if (flash::matches(model)) return Family::flash_next;
    if (bonsai::supports(model)) return Family::bonsai;
    if (!model.parts.empty()) {
        const auto& meta=model.parts.front().meta;
        auto arch=meta.find("general.architecture");
        if (arch!=meta.end() && arch->second=="qwen4exp") {
            if (auto layers=meta.find("qwen4exp.block_count"); layers!=meta.end() && layers->second=="41")
                return Family::qwen4;
            throw std::invalid_argument("unsupported qwen4exp architecture or layer count");
        }
    }
    throw std::invalid_argument("unsupported model: expected Qwen4 35B A3B, Flash Next Q8G or Ternary Bonsai 2B / 27B");
}

} // namespace detail

using detail::Family;
using detail::identify;

ModelFeatures features(const Model& model) {
    const auto family=identify(model);
    if (family==Family::flash_next) return {"qwen3.8-flash-next-q8g",true,true,false,true,true};
    if (family==Family::bonsai)
        return {bonsai::is_27b(model) ? "ternary-bonsai-2.5-27b" : "ternary-bonsai-2-2b",false,false,false};
    return {"qwen4-35b-a3b",true,true,true};
}

bool has_native_draft(const Model& model,const Request& r) {
    const auto family=identify(model);
    if (family==Family::bonsai) return r.parallel==1 && !r.batch_decode && bonsai::has_nextn(model);
    return family==Family::qwen4 && std::ranges::any_of(model.parts,[](const auto& part) {
        return std::ranges::any_of(part.tensors,[](const auto& t) { return t.name=="blk.40.nextn.hnorm.weight"; });
    });
}

} // namespace ae
