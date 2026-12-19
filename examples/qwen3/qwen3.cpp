// Generate text with Qwen3-0.6B on plgpu's kernels.
//
//   qwen3 <model dir> "prompt" [--format q4|q8|bf16] [--backend metal|webgpu|opencl|cuda] [--tokens N] [--depth D]
//         [--raw] [--ids] [--no-prefill] [--warmup]
//
// The backends are the ones this build has; the default is the first of them.
// The default format is q8: q4 is faster and takes half the memory, but gets more answers wrong.
//
// <model dir> holds Hugging Face's Qwen/Qwen3-0.6B files: model.safetensors and tokenizer.json. The prompt is wrapped
// in Qwen3's chat template with thinking off (--raw: fed as is). Greedy decoding, stopping at <|im_end|> or after N
// tokens (default 200). Each token runs on the GPU: embedding, 28 layers, lm_head and argmax, with up to D (default 4)
// tokens in flight. The prompt runs as one prefill submission (GEMMs and flash attention), which also samples the first
// token; --no-prefill runs it through the decode step one token at a time instead. --ids prints the prompt's and the
// output's token ids (to compare with tools/qwen3_reference.py). --warmup runs the prompt a few times untimed
// first, until the GPU's clocks are up; without it, the prompt's time is a cold process's first GPU work.
#ifdef PLGPU_HAVE_METAL
#include <plgpu/metal_runtime.hpp>
#endif
#ifdef PLGPU_HAVE_WEBGPU
#include <plgpu/webgpu_runtime.hpp>
#endif
#ifdef PLGPU_HAVE_OPENCL
#include <plgpu/opencl_runtime.hpp>
#endif
#ifdef PLGPU_HAVE_CUDA
#include <plgpu/cuda_runtime.hpp>
#endif

#include "../../kernels/prefill_block.hpp"
#include "model.hpp"
#include "tokenizer.hpp"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <expected>
#include <format>
#include <print>
#include <string>
#include <system_error>
#include <vector>

namespace {

namespace k = plgpu_kernels;
using S = qwen3::Shape;
using Clock = std::chrono::steady_clock;

struct Options {
    std::string dir, prompt, format = "q8", backend;
    int tokens = 200, depth = 4;
    bool raw = false, ids = false, prefill = true, warmup = false;
};

constexpr int kImEnd = 151645, kEndOfText = 151643;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

// Weight bytes read per token: the 28 layers' four projections plus the lm_head, in format F (values + scales).
template <k::Format F>
double weight_bytes_per_token() {
    const double per_layer = double(S::kQkv) * S::kModel + double(S::kModel) * S::kHeads * S::kHeadDim +
                             2.0 * S::kInter * S::kModel + double(S::kModel) * S::kInter;
    const double params = S::kLayers * per_layer + double(S::kVocab) * S::kModel;
    return params * k::kBytesPerWeight<F>;
}

template <k::Format F, template <auto> class KernelT, k::PrefillConfig kP, class Device>
int generate(const Device& dev, const Options& o, const qwen3::Tokenizer& tok, const std::vector<int>& prompt) {
    const int p = int(prompt.size());
    if (p == 0 || p >= k::kDecodeMaxLen) {
        std::println(stderr, "the prompt is {} tokens; it needs at least 1 and the context holds {}", p,
                     k::kDecodeMaxLen);
        return 1;
    }
    const int max_tokens = p + std::min(o.tokens, k::kDecodeMaxLen - p);
    auto t0 = Clock::now();
    auto kernels = k::load_token_kernels<KernelT, F, S, kP.kv_cache>(dev);
    if (!kernels) {
        std::println(stderr, "kernel load failed: {}", kernels.error());
        return 1;
    }
    auto prefill_kernels = k::load_prefill_kernels<KernelT, F, S, kP>(dev);
    if (!prefill_kernels) {
        std::println(stderr, "kernel load failed: {}", prefill_kernels.error());
        return 1;
    }
    auto model = qwen3::load<F, kP.kv_cache>(dev, o.dir, max_tokens);
    if (!model) {
        std::println(stderr, "{}", model.error());
        return 1;
    }
    std::println(stderr, "loaded in {:.1f} s ({}, {})", seconds_since(t0), o.format, o.backend);

    std::vector<int> init(std::size_t(max_tokens) + 1, -1);
    std::copy(prompt.begin(), prompt.end(), init.begin());
    dev.upload(model->tokens, init);

    // Token t runs at position t; prompt tokens before the last one don't sample (their successor is known).
    k::Submissions in_flight(dev, o.depth);
    auto ok = [](const std::expected<void, std::string>& r) {
        if (!r) std::println(stderr, "decoding failed: {}", r.error());
        return r.has_value();
    };
    auto submit = [&](int t) {
        return ok(in_flight.submit(
            [&](auto& batch) { return k::encode_token<F>(batch, *kernels, *model, t, t, t >= p - 1); }));
    };

    // Prefill activations and f32 weight scratch (~180 MB for a full context): setup, like the model, so not timed.
    auto buffers = k::make_prefill_buffers<S, kP>(dev, o.prefill ? p : 1);
    // Writes the caches and tokens[p] the same way each time, so a warm-up run changes nothing.
    auto run_prompt = [&] {
        if (o.prefill) {
            // The whole prompt in one submission; it also writes tokens[p], the first generated token.
            auto batch = dev.batch();
            if (auto e = k::encode_prefill<F>(batch, *prefill_kernels, *kernels, *model, buffers, p); !e) {
                std::println(stderr, "prefill encode failed: {}", e.error());
                return false;
            }
            if (auto e = batch.run(); !e) {
                std::println(stderr, "prefill failed: {}", e.error());
                return false;
            }
            return true;
        }
        for (int t = 0; t < p - 1; ++t) {
            if (!submit(t)) return false;
        }
        return ok(in_flight.wait_all());
    };
    for (int i = 0; o.warmup && i < 5; ++i) {
        if (!run_prompt()) return 1;
    }
    t0 = Clock::now();
    if (!run_prompt()) return 1;
    const double prompt_s = seconds_since(t0);

    // Generate in chunks, reading the tokens back after each to print them and look for the end. The prefill has
    // already written tokens[p], so the first chunk may have nothing to submit.
    constexpr int kChunk = 16;
    std::vector<int> out;
    bool done = false;
    t0 = Clock::now();
    const int first_step = o.prefill ? p : p - 1;
    int t = first_step;
    do {
        const int end = std::min(t + kChunk, max_tokens - 1);
        for (; t < end; ++t) {
            if (!submit(t)) return 1;
        }
        if (!ok(in_flight.wait_all())) return 1;
        const std::vector<int> ids = dev.download(model->tokens);
        for (int i = p + int(out.size()); i <= t && !done; ++i) {
            const int id = ids[std::size_t(i)];
            out.push_back(id);
            done = id == kImEnd || id == kEndOfText;
            if (!done && !o.ids) std::fputs(tok.decode(id).c_str(), stdout);
        }
        std::fflush(stdout);
    } while (t < max_tokens - 1 && !done);
    const double gen_s = seconds_since(t0);
    if (o.ids) {
        std::print("prompt:");
        for (int id : prompt) std::print(" {}", id);
        std::print("\noutput:");
        for (int id : out) std::print(" {}", id);
    }
    std::println("");
    std::fflush(stdout);  // the text before the stats on stderr
    // Decode steps run: not the prefill's token, but also the steps a chunk ran past the end marker.
    const int steps = t - first_step;
    const std::string speed =
        steps == 0 ? "no decode steps"
                   : std::format("{:.1f} tokens/s ({:.2f} ms/token, {:.0f} MB of weights read per token)",
                                 steps / gen_s, gen_s / steps * 1e3, weight_bytes_per_token<F>() / 1e6);
    std::println(stderr, "prompt: {} tokens, {:.1f} tokens/s | generated: {} tokens, {}", p,
                 (o.prefill ? p : p - 1) / prompt_s, out.size(), speed);
    return 0;
}

template <template <auto> class KernelT, k::PrefillConfig C, class Device>
int generate_any(const std::expected<Device, std::string>& dev, const Options& o, const qwen3::Tokenizer& tok,
                 const std::vector<int>& prompt) {
    if (!dev) {
        std::println(stderr, "{}", dev.error());
        return 1;
    }
    if (o.format == "q4") return generate<k::Format::q4, KernelT, C>(*dev, o, tok, prompt);
    if (o.format == "q8") return generate<k::Format::q8, KernelT, C>(*dev, o, tok, prompt);
    if (o.format == "bf16") return generate<k::Format::bf16, KernelT, C>(*dev, o, tok, prompt);
    std::println(stderr, "unknown --format {} (q4, q8 or bf16)", o.format);
    return 1;
}

// A whole number of at least 1, or 0 if `s` isn't one.
int parse_count(const std::string& s) {
    int n = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    return ec == std::errc() && end == s.data() + s.size() && n >= 1 ? n : 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--format") {
            o.format = value();
        } else if (a == "--backend") {
            o.backend = value();
        } else if (a == "--tokens") {
            o.tokens = parse_count(value());
        } else if (a == "--depth") {
            o.depth = parse_count(value());
        } else if (a == "--raw") {
            o.raw = true;
        } else if (a == "--no-prefill") {
            o.prefill = false;
        } else if (a == "--warmup") {
            o.warmup = true;
        } else if (a == "--ids") {
            o.ids = true;
        } else {
            positional.push_back(a);
        }
    }
    if (positional.size() != 2) {
        std::println(stderr,
                     "usage: qwen3 <model dir> \"prompt\" [--format q4|q8|bf16] [--backend metal|webgpu|opencl|cuda] "
                     "[--tokens N] [--depth D] [--raw] [--ids] [--no-prefill] [--warmup]");
        return 2;
    }
    if (o.tokens == 0 || o.depth == 0) {
        std::println(stderr, "--tokens and --depth take a whole number of at least 1");
        return 2;
    }
    o.dir = positional[0];
    o.prompt = positional[1];

    auto tok = qwen3::Tokenizer::load(o.dir + "/tokenizer.json");
    if (!tok) {
        std::println(stderr, "{}", tok.error());
        return 1;
    }
    const std::string text =
        o.raw ? o.prompt
              : "<|im_start|>user\n" + o.prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const std::vector<int> prompt = tok->encode(text);

    // Whether to run on this backend: the one asked for, or the first if none was.
    auto chosen = [&](const char* name) {
        if (o.backend.empty()) o.backend = name;
        return o.backend == name;
    };
#ifdef PLGPU_HAVE_METAL
    namespace mr = plgpu::metal_runtime;
    if (chosen("metal")) return generate_any<mr::Kernel, k::kMetalPrefill>(mr::Device::create(), o, *tok, prompt);
#endif
#ifdef PLGPU_HAVE_CUDA
    namespace cu = plgpu::cuda_runtime;
    if (chosen("cuda")) return generate_any<cu::Kernel, k::kCudaPrefill>(cu::Device::create(), o, *tok, prompt);
#endif
#ifdef PLGPU_HAVE_WEBGPU
    namespace wr = plgpu::webgpu_runtime;
    if (chosen("webgpu")) return generate_any<wr::Kernel, k::kWebGpuPrefill>(wr::Device::create(), o, *tok, prompt);
#endif
#ifdef PLGPU_HAVE_OPENCL
    namespace cr = plgpu::opencl_runtime;
    if (chosen("opencl")) return generate_any<cr::Kernel, k::kOpenClPrefill>(cr::Device::create(), o, *tok, prompt);
#endif
    std::println(stderr, "this build has no --backend {}", o.backend);
    return 2;
}
