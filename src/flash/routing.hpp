#pragma once

namespace ae::flash {
inline constexpr unsigned experts=512, active=10;
struct Pick { unsigned expert; float weight; };
} // namespace ae::flash
