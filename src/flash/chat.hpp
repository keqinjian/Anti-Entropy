#pragma once

#include "execution/qwen.hpp"

namespace ae::flash::detail {
inline void validate_input(const qwen::Request& r) {
    const int inputs=int(!r.messages.empty())+int(!r.prompt.empty())+int(!r.ids.empty());
    if (inputs!=1) throw std::invalid_argument("supply exactly one prompt, message history or token list");
    if ((r.plain || !r.ids.empty()) && r.effort!=qwen::Effort::off)
        throw std::invalid_argument("effort only applies to chat");
    if ((!r.tools.empty() || !r.messages.empty()) && (r.plain || !r.ids.empty()))
        throw std::invalid_argument("Flash messages and tools require chat input");
}

inline std::string_view trim(std::string_view text) {
    constexpr std::string_view spaces=" \t\r\n\f\v";
    const auto first=text.find_first_not_of(spaces);
    return first==text.npos ? std::string_view{} : text.substr(first,text.find_last_not_of(spaces)-first+1);
}

// Qwen3.8 Flash Next uses its own GGUF template. Only its framing may
// insert control IDs. Content, function definitions and values are literal.
inline std::vector<int> chat(const qwen::Tokenizer& tokenizer,const qwen::Request& r) {
    constexpr int start=248045,end=248046,tool=248058,end_tool=248059,
                  response=248066,end_response=248067,think=248068,end_think=248069;
    if (tokenizer.decode(start)!="<|im_start|>" || tokenizer.decode(end)!="<|im_end|>" ||
        tokenizer.decode(tool)!="<tool_call>" || tokenizer.decode(end_tool)!="</tool_call>" ||
        tokenizer.decode(response)!="<tool_response>" || tokenizer.decode(end_response)!="</tool_response>" ||
        tokenizer.decode(think)!="<think>" || tokenizer.decode(end_think)!="</think>")
        throw std::invalid_argument("unexpected Flash chat token ids");

    std::vector<int> tokens;
    auto append=[&](std::string_view piece) {
        const auto ids=tokenizer.encode(piece);
        tokens.insert(tokens.end(),ids.begin(),ids.end());
    };
    auto finish=[&] {
        tokens.push_back(end);
        append("\n");
    };
    auto role=[&](std::string_view name,std::string_view text={}) {
        tokens.push_back(start);
        append(std::string(name)+"\n"+std::string(trim(text)));
    };
    auto call=[&](std::string_view body) {
        tokens.push_back(tool);
        append(body);
        tokens.push_back(end_tool);
    };

    const auto ordered=qwen::ordered_history(r.messages);
    auto messages=std::span(ordered);
    for (const auto* m:messages)
        if (!m->images.empty()) throw std::invalid_argument("Flash does not support images");
    std::string system;
    while (!messages.empty() && (messages.front()->role=="system" || messages.front()->role=="developer")) {
        const auto text=trim(messages.front()->content);
        if (!text.empty()) {
            if (!system.empty()) system+='\n';
            system+=text;
        }
        messages=messages.subspan(1);
    }
    std::string instruction;
    if (r.effort!=qwen::Effort::off)
        instruction=r.effort==qwen::Effort::low
            ? "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."
            : "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
    if (!r.tools.empty() || !system.empty() || !instruction.empty()) {
        if (!instruction.empty() && (!r.tools.empty() || !system.empty())) instruction+="\n\n";
        if (!r.tools.empty()) {
            instruction+="# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for (const auto& definition:r.tools) instruction+="\n"+definition;
            instruction+="\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:";
            tokens.push_back(start);
            append("system\n"+instruction+"\n\n");
            call("\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                 "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\n"
                 "multiple lines\n</parameter>\n</function>\n");
            append("\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: "
                   "an inner <function=...></function> block must be nested within ");
            call({});
            std::string tail=" XML tags\n- Required parameters MUST be specified\n"
                   "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                   "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                   "</IMPORTANT>";
            if (!system.empty()) tail+="\n\n"+system;
            append(tail);
        } else role("system",instruction+system);
        finish();
    }
    if (r.messages.empty()) {
        role("user",r.prompt);
        finish();
    } else {
        if (messages.empty() || (messages.back()->role!="user" && messages.back()->role!="tool"))
            throw std::invalid_argument("Flash chat requires a final user question or tool result");
        auto last_user=messages.size();
        for (std::size_t i=0;i<messages.size();++i)
            if (messages[i]->role=="user") last_user=i;
        for (std::size_t i=0;i<messages.size();++i) {
            const auto& m=*messages[i];
            if (m.role=="tool") {
                // A parallel set of returns is one user turn in call order.
                role("user");
                for (;;) {
                    tokens.push_back(response);
                    append("\n"+std::string(trim(messages[i]->content))+"\n");
                    tokens.push_back(end_response);
                    if (i+1==messages.size() || messages[i+1]->role!="tool") break;
                    ++i;
                    append("\n");
                }
            } else if (m.role=="assistant") {
                auto content=std::string(trim(m.content));
                if (!content.empty() && !m.tool_calls.empty()) content+="\n\n";
                if (r.preserve_thinking || i>last_user) {
                    role("assistant");
                    tokens.push_back(think);
                    append("\n"+std::string(trim(m.reasoning))+"\n");
                    tokens.push_back(end_think);
                    append("\n\n"+content);
                } else {
                    tokens.push_back(start);
                    append("assistant\n"+content);
                }
                bool first=true;
                for (const auto& fn:m.tool_calls) {
                    if (!first) append("\n");
                    std::string body="\n<function="+fn.name+">\n";
                    for (const auto& [key,value]:fn.arguments)
                        body+="<parameter="+key+">\n"+value+"\n</parameter>\n";
                    call(body+"</function>\n");
                    first=false;
                }
            } else if (m.role=="user") role("user",m.content);
            else throw std::invalid_argument("Flash expects system and developer messages at the beginning");
            finish();
        }
    }
    role("assistant");
    tokens.push_back(think);
    if (r.effort==qwen::Effort::off) {
        append("\n\n");
        tokens.push_back(end_think);
        append("\n\n");
    } else append("\n");
    return tokens;
}
} // namespace ae::flash::detail
