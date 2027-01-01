#include "flash/chat.hpp"
#include "flash/runtime_state.hpp"

#include <iostream>

namespace {
using ae::flash::detail::validate_input;
using ae::qwen::Request;
using ae::qwen::Effort;

bool accepts(const Request& r) {
    try {
        validate_input(r);
        return true;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

bool input_contract() {
    Request prompt;
    prompt.prompt="example";
    Request tokens;
    tokens.ids={1,2};
    Request messages;
    messages.messages.emplace_back();
    messages.messages.back().role="user";
    messages.messages.back().content="example";
    if (accepts(Request{}) || !accepts(prompt) || !accepts(tokens) || !accepts(messages)) return false;
    auto r=prompt;
    r.ids=tokens.ids;
    if (accepts(r)) return false;
    r=prompt;
    r.messages=messages.messages;
    if (accepts(r)) return false;
    r=tokens;
    r.messages=messages.messages;
    if (accepts(r)) return false;
    r=prompt;
    r.plain=true;
    if (!accepts(r)) return false;
    r.effort=Effort::low;
    if (accepts(r)) return false;
    r=tokens;
    r.effort=Effort::low;
    if (accepts(r)) return false;
    r=messages;
    r.plain=true;
    if (accepts(r)) return false;
    r=prompt;
    r.tools={"{}"};
    r.effort=Effort::low;
    if (!accepts(r)) return false;
    r=messages;
    r.tools={"{}"};
    if (!accepts(r)) return false;
    r=tokens;
    r.tools={"{}"};
    return !accepts(r);
}

bool layout_contract() {
    ae::qwen::Plan old{};
    old.context=4096;
    old.window=512;
    old.prefix_cache=true;
    old.stages.emplace_back();
    old.stages.back().end=ae::flash::layers;
    auto next=old;
    using ae::flash::reusable_layout;
    if (!reusable_layout(old,next,512)) return false;
    next.window=256;
    if (!reusable_layout(old,next,512) || reusable_layout(next,old,256)) return false;
    next.cpu_gate_slots=4;
    next.cpu_gate_workers=2;
    if (reusable_layout(old,next,512) || reusable_layout(next,old,512)) return false;
    old.cpu_gate_slots=4;
    old.cpu_gate_workers=2;
    if (!reusable_layout(old,next,512)) return false;
    next.cpu_gate_slots=8;
    if (reusable_layout(old,next,512)) return false;
    next.cpu_gate_slots=4;
    next.cpu_gate_workers=3;
    if (reusable_layout(old,next,512)) return false;
    next.cpu_gate_workers=2;
    --next.stages.front().end;
    return !reusable_layout(old,next,512);
}
} // namespace

int main() {
    if (!input_contract()) {
        std::cerr<<"Flash input contract mismatch\n";
        return 1;
    }
    if (!layout_contract()) {
        std::cerr<<"Flash runtime layout reuse mismatch\n";
        return 1;
    }
}
