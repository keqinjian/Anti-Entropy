#pragma once

namespace ae { struct Model; }

namespace ae::detail {

// Model identity depends only on metadata, not the generation runtime.
enum class Family { qwen4, bonsai, flash_next };
Family identify(const Model&);

} // namespace ae::detail
