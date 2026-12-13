// The Qwen3 example's file readers, on the CPU. The tokenizer must give the ids Hugging Face's `tokenizers` library
// gives for the same file: tests/data/tiny_tokenizer.json, whose merges include pairs that the pre-tokenizer must keep
// apart ("1 2", "o" + space), and the real Qwen3 file if it has been downloaded. Broken tokenizer.json and safetensors
// files must come back as errors.
#include "gpu_test.hpp"
#include "../examples/qwen3/safetensors.hpp"
#include "../examples/qwen3/tokenizer.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <string>
#include <vector>

namespace {

bool ok = true;

void report(bool pass, const std::string& what) {
    std::println("{} {}", pass ? "ok  " : "FAIL", what);
    ok &= pass;
}

struct Encoding {
    std::string text;
    std::vector<int> ids;
};

void check_tokenizer(const std::string& path, const std::vector<Encoding>& cases) {
    auto tok = qwen3::Tokenizer::load(path);
    if (!tok) return report(false, tok.error());
    for (const auto& [text, want] : cases) {
        const std::vector<int> got = tok->encode(text);
        std::string back;
        for (int id : got) back += tok->decode(id);
        report(got == want && back == text,
               std::format("{:?}: ids {}, want {}; decodes to {:?}", text, got, want, back));
    }
}

std::string temp_file(const std::string& bytes) {
    const std::string path = (std::filesystem::temp_directory_path() / "plgpu_qwen3_files_test").string();
    std::ofstream(path, std::ios::binary) << bytes;
    return path;
}

void rejects_tokenizer(const std::string& what, const std::string& bytes) {
    auto tok = qwen3::Tokenizer::load(temp_file(bytes));
    report(!tok, "tokenizer, " + what + ": " + (tok ? "accepted" : tok.error()));
}

// A safetensors file: the header's length, the header, the data.
std::string tensors(const std::string& header, const std::string& data) {
    const auto n = std::bit_cast<std::array<char, 8>>(std::uint64_t(header.size()));
    return std::string(n.begin(), n.end()) + header + data;
}

void rejects_tensors(const std::string& what, const std::string& bytes) {
    auto st = qwen3::SafeTensors::open(temp_file(bytes));
    report(!st, "safetensors, " + what + ": " + (st ? "accepted" : st.error()));
}

}  // namespace

int main() {
    check_tokenizer(PLGPU_TEST_DATA_DIR "/tiny_tokenizer.json",
                    {{"hello world", {259, 262, 111, 114, 108, 100}},
                     {"hello  world   ", {259, 32, 262, 111, 114, 108, 100, 267, 32}},
                     {"o w 12 1 2", {111, 262, 32, 49, 50, 32, 49, 32, 50}},
                     {"it's they're don'T", {105, 116, 264, 32, 116, 257, 121, 272, 32, 100, 111, 110, 39, 84}},
                     {"hello!\n\nhello\n  hello", {259, 33, 268, 259, 10, 32, 32, 259}},
                     {"a<|end|>hello<|end|>x!", {97, 281, 259, 282, 33}},
                     {"été café, café", {276, 116, 276, 32, 99, 97, 277, 44, 32, 99, 97, 277}},
                     {"\r\n \t x..", {13, 10, 32, 9, 32, 120, 280}},
                     {"", {}}});
    const std::string real = PLGPU_QWEN3_DIR "/tokenizer.json";
    if (std::filesystem::exists(real)) {
        check_tokenizer(real, {{"hello  world   ", {14990, 220, 1879, 262}},
                               {"it's they're don'T", {275, 594, 807, 2299, 1513, 17323}},
                               {"hello!\n\nhello\n  hello", {14990, 2219, 14990, 198, 220, 23811}},
                               {"\r\n \t x..", {319, 7018, 856, 496}},
                               {"<|im_start|>user\nWhat is 123 + 456?<|im_end|>\n",
                                {151644, 872, 198, 3838, 374, 220, 16, 17, 18, 488, 220, 19, 20, 21, 30, 151645, 198}},
                               {"def f(x):\n    return x**2  # café",
                                {750, 282, 2075, 982, 262, 470, 856, 334, 17, 220, 671, 51950}},
                               {"你好，世界", {108386, 3837, 99489}}});
    } else {
        std::println("skip {} isn't there", real);
    }

    const std::string html = "<!DOCTYPE html><html><body>404: not found</body></html>";
    rejects_tokenizer("an HTML page", html);
    rejects_tokenizer("empty", "");
    rejects_tokenizer("no id", R"({"model":{"vocab":{"a":0},"merges":[]},"added_tokens":[{"content":"x"}]})");
    rejects_tokenizer("negative id", R"({"model":{"vocab":{"a":-1},"merges":[]},"added_tokens":[]})");
    rejects_tokenizer("huge id", R"({"model":{"vocab":{"a":1e15},"merges":[]},"added_tokens":[]})");
    rejects_tokenizer("merge of numbers", R"({"model":{"vocab":{"a":0},"merges":[[1,2]]},"added_tokens":[]})");
    rejects_tokenizer("bad \\u escape", R"({"model":{"vocab":{"\u00zz":0},"merges":[]},"added_tokens":[]})");
    rejects_tokenizer("200000 nested arrays", std::string(200000, '['));

    rejects_tensors("an HTML page", html);
    rejects_tensors("empty", "");
    rejects_tensors("header cut short", tensors(R"({"a":{}})", "").substr(0, 12));
    rejects_tensors("offsets that aren't numbers",
                    tensors(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":["x","y"]}})", "1234"));
    rejects_tensors("data past the end of the file",
                    tensors(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", "1234"));
    rejects_tensors("end before begin", tensors(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}})", "1234"));

    // Two tensors, read back: F32 1.5, and BF16 -2 (0xc000) and 1 (0x3f80).
    auto st = qwen3::SafeTensors::open(temp_file(tensors(R"({"__metadata__":{"format":"pt"},)"
                                                         R"("a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
                                                         R"("b":{"dtype":"BF16","shape":[2],"data_offsets":[4,8]}})",
                                                         std::string("\0\0\xc0\x3f\0\xc0\x80\x3f", 8))));
    report(st && st->read("a", {1}) == std::vector{1.5f} && st->read("b", {2}) == std::vector{-2.0f, 1.0f},
           "safetensors: F32 and BF16 values");
    report(st && !st->read("a", {2}) && !st->read("c", {1}), "safetensors: wrong shape and missing tensor are errors");

    std::filesystem::remove(temp_file(""));
    return plgpu_test::finish(ok);
}
