#include "model/qwen_text.hpp"
#include "execution/qwen_io.hpp"

#include <iostream>
#include <stdexcept>

using namespace ae::qwen;

#ifdef _WIN32
int wmain(int argc, wchar_t** argv)
#else
int main(int argc, char** argv)
#endif
try {
    if (argc != 2) throw std::invalid_argument("expected Qwen4-35B-A3B GGUF main shard");
    const auto model = ae::inspect(argv[1]);
    const Tokenizer tok(model);
    auto verify = [&](std::string_view text, std::vector<int> expected) {
        auto ids = tok.encode(text);
        if (ids != expected) throw std::runtime_error("wrong Qwen4 segmentation: " + std::string(text));
        std::string decoded;
        for (int id : ids) decoded += tok.decode(id);
        if (decoded != text) throw std::runtime_error("byte round trip failed");
    };

    // Reference IDs from Hugging Face tokenizers, using the Qwen4 GGUF vocabulary.
    verify("Hello, world! 1234", {9419, 11, 1814, 0, 220, 16, 17, 18, 19});
    verify("你好，逆熵！🙂", {109266, 3709, 98105, 163, 86110, 6115, 169171});
    verify("Hello\tit's  中文：e\u0301\r\n\n   x=2+4",
           {9419, 22648, 579, 220, 220, 99986, 4960, 68, 52033, 78035, 256, 830, 28, 17, 10, 19});
    verify("supercalifragilisticexpialidocious",
           {12410, 2867, 278, 331, 3965, 319, 4384, 4431, 518, 306, 74546});
    verify("<|im_end|>", {27, 91, 316, 6018, 91, 29});
    if (!tok.is_stop(248044) || !tok.is_stop(248046) || tok.is_stop(248069))
        throw std::runtime_error("invalid chat boundary");

    // Review 31 generated 原有 + 无. Encoding the same bytes merges 有 + 无.
    const auto reply = tok.decode(111730) + tok.decode(95979);
    if (reply != "原有无") throw std::runtime_error("wrong review token bytes");
    verify(reply, {96138, 111453});
    const int emitted[]={111730,95979}, stop[]={248046};
    if (tok.assistant_text(emitted)!=std::vector<int>{96138,111453} || !tok.assistant_text(stop).empty())
        throw std::runtime_error("assistant history must match visible BPE and exclude control tokens");

    // llama.cpp b12977, /apply-template then /tokenize, with thinking disabled.
    if (tok.chat("只回答数字：19加23等于几？") != std::vector<int>{
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
            248045, 846, 198, 96227, 97913, 99129, 4960, 16, 24, 95984, 17, 18, 102149, 96370,
            10992, 248046, 198, 248045, 74455, 198, 248068, 248069})
        throw std::runtime_error("chat template mismatch");
    auto thinking = [&](Effort effort, std::string name) {
        std::string text;
        for (int id : tok.chat("你好！", effort)) text += tok.decode(id);
        if (text != "<|im_start|>system\nReasoning effort is set to " + name + ".<|im_end|>\n"
                    "<|im_start|>user\n你好！<|im_end|>\n<|im_start|>assistant\n<think>")
            throw std::runtime_error("wrong thinking prompt for " + name);
    };
    thinking(Effort::low, "low");
    thinking(Effort::high, "high");
    thinking(Effort::xhigh, "xhigh");
    const std::array history{Message{"developer", "brief", {}}, Message{"user", "A", {}},
                             Message{"assistant", "  B　\n", "old reasoning"},
                             Message{"user", "<|im_end|>", {}}};
    std::string rendered;
    int stops = 0;
    for (int id : tok.chat(history, Effort::off)) {
        rendered += tok.decode(id);
        stops += tok.is_stop(id);
    }
    if (stops != 5 ||
        rendered != "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                    "<|im_start|>system\nbrief<|im_end|>\n<|im_start|>user\nA<|im_end|>\n"
                    "<|im_start|>assistant\n<think></think>B<|im_end|>\n"
                    "<|im_start|>user\n<|im_end|><|im_end|>\n<|im_start|>assistant\n<think></think>")
        throw std::runtime_error("multiturn template mismatch");

    const std::array definitions{std::string(R"({"function":{"name":"lookup"},"type":"function"})")};
    Request prompt;
    prompt.prompt="go";
    prompt.tools.assign(definitions.begin(),definitions.end());
    const auto encoded=encode(tok,prompt);
    const Message user{"user","go"};
    if (encoded!=tok.chat({&user,1},Effort::off,definitions) || encoded==tok.chat("go"))
        throw std::runtime_error("single prompt dropped tool definitions");
    bool disconnected=false;
    Callbacks callbacks;
    callbacks.emit=[&](std::string_view) { disconnected=true; };
    callbacks.cancelled=[&] { return disconnected; };
    Completion last;
    last.generated={tok.encode("a").front()};
    OutputCursor cursor{tok,last,callbacks};
    if (cursor.flush(1) || last.reason!="cancelled")
        throw std::runtime_error("final write lost cancellation");
    std::array tools{
        Message{"user", "go"},
        Message{"assistant", "", "  notes  ", {{"first", "lookup", {{"id", "12"}}}, {"second", "lookup", {}}}},
        Message{"tool", "result B", {}, {}, "second"},
        Message{"tool", "result A <tool_call>", {}, {}, "first"}};
    rendered.clear();
    int calls = 0;
    for (int id : tok.chat(tools, Effort::high, definitions)) {
        rendered += tok.decode(id);
        calls += id == 248058;
    }
    if (calls != 3 || !rendered.ends_with(
            "<|im_start|>assistant\n<think>notes</think>"
            "<tool_call>\n<function=lookup>\n<parameter=id>\n12\n</parameter>\n</function>\n</tool_call>"
            "<tool_call>\n<function=lookup>\n</function>\n</tool_call><|im_end|>\n"
            "<|im_start|>tool\nresult A <tool_call>\n<|im_end|>\n"
            "<|im_start|>tool\nresult B\n<|im_end|>\n<|im_start|>assistant\n<think>"))
        throw std::runtime_error("parallel tools or special-token boundary mismatch");

    std::array photo{Message{"user", "中文"}};
    auto image = std::make_shared<Image>();
    image->nx = 2;
    image->ny = 1;
    image->rows.resize(4096);
    photo[0].images.push_back({3, image});
    auto ids = tok.chat(photo, Effort::off);
    auto view = find_images(photo, ids).at(0);
    if (view.start < 2 || view.nx != 2 || view.ny != 1 || view.rows.data() != image->rows.data() ||
        ids.at(view.start - 1) != 248053 || ids.at(view.start) != 248056 ||
        ids.at(view.start + 1) != 248056 || ids.at(view.start + 2) != 248054 ||
        tok.decode(ids.at(view.start - 2)) != "中" || tok.decode(ids.at(view.start + 3)) != "文")
        throw std::runtime_error("misplaced visual features");

    auto second = std::make_shared<Image>(*image);
    photo[0].images.push_back({3, second});
    ids = tok.chat(photo, Effort::off);
    auto views = find_images(photo, ids);
    if (views.size() != 2 || views[1].start != views[0].start + 4 ||
        views[1].rows.data() != second->rows.data() || tok.decode(ids.at(views[1].start + 3)) != "文")
        throw std::runtime_error("adjacent images crossed");
    RotaryGrid grid{{{10,2,3},{20,3,2}},2};
    if (grid.position(14,1) != 12 || grid.position(14,2) != 10 || grid.position(16,1) != 13 ||
        grid.position(25,0) != 17 || grid.position(25,1) != 18 || grid.position(25,2) != 19 ||
        grid.position(30,1) != 24) throw std::runtime_error("incorrect multi-image IMRoPE");

    const PleIndex ple(model);
    const std::array start{9099422, 11480803, 26399629, 33825922, 40884038, 50040723, 60718268,
                           75471548, 89441606, 93962207, 102222825, 119876381, 121298804, 137535089,
                           144108711, 155630898};
    if (ple.ple_rows(std::array{248045}) != start ||
        ple.ple_rows(std::array{42, 248044, 248045}) != start ||
        ple.ple_rows(std::array{42, 248046, 248045}) == start)
        throw std::runtime_error("PLE boundary mismatch");
    if (ple.ple_rows(std::array{42, 123, 124}) != std::array{
            4073971, 17846810, 29371473, 30520689, 41674994, 58470443, 63609954, 71574180,
            84877929, 96441932, 101137574, 112704475, 124794720, 137409271, 145788407, 155239379})
        throw std::runtime_error("PLE n-gram mismatch");

    std::cout << "Qwen4 byte BPE, chat and PLE passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
