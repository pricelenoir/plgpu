// The LLM example's file readers, on the CPU. The tokenizer must give the ids Hugging Face's `tokenizers` library
// gives for the same file: tests/data/tiny_tokenizer.json, whose merges include pairs that the pre-tokenizer must keep
// apart ("1 2", "o" + space), and the real files if they have been downloaded. Broken tokenizer.json and safetensors
// files must come back as errors.
#include "gpu_test.hpp"
#include "../examples/llm/model.hpp"
#include "../examples/llm/tokenizer.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = plgpu_kernels;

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
    auto tok = llm::Tokenizer::load(path);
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
    const std::string path = (std::filesystem::temp_directory_path() / "plgpu_llm_files_test").string();
    std::ofstream(path, std::ios::binary) << bytes;
    return path;
}

void rejects_tokenizer(const std::string& what, const std::string& bytes) {
    auto tok = llm::Tokenizer::load(temp_file(bytes));
    report(!tok, "tokenizer, " + what + ": " + (tok ? "accepted" : tok.error()));
}

// A safetensors file: the header's length, the header, the data.
std::string tensors(const std::string& header, const std::string& data) {
    const auto n = std::bit_cast<std::array<char, 8>>(std::uint64_t(header.size()));
    return std::string(n.begin(), n.end()) + header + data;
}

void rejects_tensors(const std::string& what, const std::string& bytes) {
    auto st = llm::SafeTensors::open(temp_file(bytes));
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
    auto check_real = [](const std::string& path, const std::vector<Encoding>& cases) {
        if (std::filesystem::exists(path)) return check_tokenizer(path, cases);
        std::println("skip {} isn't there", path);
    };
    check_real(PLGPU_MODELS_DIR "/qwen3-0.6b/tokenizer.json",
               {{"hello  world   ", {14990, 220, 1879, 262}},
                {"it's they're don'T", {275, 594, 807, 2299, 1513, 17323}},
                {"hello!\n\nhello\n  hello", {14990, 2219, 14990, 198, 220, 23811}},
                {"\r\n \t x..", {319, 7018, 856, 496}},
                {"<|im_start|>user\nWhat is 123 + 456?<|im_end|>\n",
                 {151644, 872, 198, 3838, 374, 220, 16, 17, 18, 488, 220, 19, 20, 21, 30, 151645, 198}},
                {"def f(x):\n    return x**2  # café", {750, 282, 2075, 982, 262, 470, 856, 334, 17, 220, 671, 51950}},
                {"你好，世界", {108386, 3837, 99489}}});
    // Numbers in pieces of up to 3 digits, and whole pieces that are tokens.
    check_real(PLGPU_MODELS_DIR "/llama-3.2-1b/tokenizer.json",
               {{"hello  world   ", {15339, 220, 1917, 262}},
                {"it's they're don'T", {275, 596, 814, 2351, 1541, 17773}},
                {"hello!\n\nhello\n  hello", {15339, 2268, 15339, 198, 220, 24748}},
                {"<|start_header_id|>user<|end_header_id|>\n\nWhat is 123 + 4567?<|eot_id|>",
                 {128006, 882, 128007, 271, 3923, 374, 220, 4513, 489, 220, 10961, 22, 30, 128009}},
                {"abc12345def 1", {13997, 4513, 1774, 755, 220, 16}},
                {"antidisestablishmentarianism", {519, 85342, 34500, 479, 8997, 2191}},
                {"你好，世界", {57668, 53901, 3922, 102616}}});

    // Llama's rescaled RoPE frequencies, from Hugging Face's transformers: unchanged, blended and 32 times slower
    // pairs.
    const auto f = llm::Llama32::rope_frequencies();
    bool same = f.size() == 32;
    for (const auto& [i, want] : {std::pair{1, 0.663601279},
                                  {14, 0.00321144611},
                                  {15, 0.00129054801},
                                  {16, 0.000429556705},
                                  {17, 9.70828623e-05},
                                  {18, 1.94616387e-05},
                                  {31, 9.41830649e-08}}) {
        same = same && std::abs(f[std::size_t(i)] / want - 1) < 1e-6;
    }
    report(same, "Llama 3.2's RoPE frequencies");

    // q4 blocks: never further from the weights than the plain scale (largest magnitude at -8), and far closer when one
    // weight stands out.
    std::mt19937 rng(3);
    std::normal_distribution<float> normal;
    double ours = 0, plain = 0;
    bool never_worse = true;
    for (int trial = 0; trial < 1000; ++trial) {
        float w[k::kQuantBlock], peak = 0;
        int levels[k::kQuantBlock];
        for (float& x : w) x = normal(rng) * (trial % 2 ? 0.01f : 1.0f);
        if (trial % 3 == 0) w[trial % k::kQuantBlock] *= 5;
        for (float x : w) peak = std::abs(x) > std::abs(peak) ? x : peak;
        const float scale = k::quantize_q4_block(w, levels);
        double a = 0, b = 0;
        for (int i = 0; i < k::kQuantBlock; ++i) {
            if (levels[i] < -8 || levels[i] > 7) never_worse = false;
            a += std::pow(double(w[i]) - double(scale) * levels[i], 2);
            b += std::pow(
                double(w[i]) - double(peak) / -8 * std::clamp(std::round(double(w[i]) / peak * -8), -8.0, 7.0), 2);
        }
        never_worse = never_worse && a <= b * (1 + 1e-5);
        ours += a / (peak * peak), plain += b / (peak * peak);
    }
    report(never_worse && ours < 0.9 * plain,
           std::format("q4 blocks: {:.2f} of the plain scale's squared error", ours / plain));
    const std::vector<float> odd{0.0f, 1.0f, -2.0f, 0.5f, 0.25f};
    const auto packed = k::quantize_values<k::Format::q4>(odd);
    bool close =
        k::quantize_values<k::Format::q4>(std::vector<float>(40, 0.0f)).w == std::vector<unsigned char>(20, 0x88);
    for (std::size_t i = 0; i < odd.size(); ++i) {
        const int level = (packed.w[i / 2] >> (i % 2 * 4) & 15) - 8;
        close = close && std::abs(float(level) * packed.scales[0].to_float() - odd[i]) < 0.15f;
    }
    report(close, "q4: zeros, and a last block of 5 weights");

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
    auto st = llm::SafeTensors::open(temp_file(tensors(R"({"__metadata__":{"format":"pt"},)"
                                                       R"("a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
                                                       R"("b":{"dtype":"BF16","shape":[2],"data_offsets":[4,8]}})",
                                                       std::string("\0\0\xc0\x3f\0\xc0\x80\x3f", 8))));
    report(st && st->read("a", {1}) == std::vector{1.5f} && st->read("b", {2}) == std::vector{-2.0f, 1.0f},
           "safetensors: F32 and BF16 values");
    report(st && !st->read("a", {2}) && !st->read("c", {1}), "safetensors: wrong shape and missing tensor are errors");

    // A checkpoint in two files.
    const std::string dir = temp_file("") + ".dir";
    std::filesystem::create_directory(dir);
    for (const char* name : {"a", "b"}) {
        std::ofstream(dir + "/" + name + ".safetensors", std::ios::binary)
            << tensors(std::string(R"({")") + name + R"(":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
                       std::string(name[0] == 'a' ? "\0\0\xc0\x3f" : "\0\0\0\xc0", 4));
    }
    auto split = llm::SafeTensors::open(dir);
    report(split && split->read("a", {1}) == std::vector{1.5f} && split->read("b", {1}) == std::vector{-2.0f},
           "safetensors: tensors split over two files");
    std::filesystem::remove_all(dir);
    report(!llm::SafeTensors::open(dir), "safetensors: a missing directory is an error");

    std::filesystem::remove(temp_file(""));
    return plgpu_test::finish(ok);
}
