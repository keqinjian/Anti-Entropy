#pragma once
#include "execution/request_io.hpp"
#include "model/qwen4_profile.hpp"

namespace ae::qwen {

inline std::vector<int> encode(const Tokenizer& tok,const Request& r) {
    validate_input(r);
    auto ids=r.ids;
    if (r.plain && ids.empty()) ids=tok.encode(r.prompt);
    else if (!r.messages.empty()) ids=tok.chat(r.messages,r.effort,r.tools,r.preserve_thinking);
    else if (ids.empty()) {
        const Message user{"user",r.prompt,{}};
        ids=tok.chat({&user,1},r.effort,r.tools,r.preserve_thinking);
    }
    check_ids(ids,vocab);
    return ids;
}

} // namespace ae::qwen
