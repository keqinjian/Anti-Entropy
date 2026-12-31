#pragma once

namespace ae {
struct RankedToken { float logit; int id; };
inline constexpr unsigned rank_limit = 64;
}
