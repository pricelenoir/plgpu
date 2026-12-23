// Generate text with Qwen3 (0.6B, 4B or 8B) or Llama 3.2 1B on plgpu's kernels.
//
//   llm <model dir> ["prompt"] [--format q4|q8|bf16] [--backend metal|webgpu|opencl|cuda] [--tokens N] [--depth D]
//       [--temperature T [--top-k K] [--top-p P] [--seed S]] [--raw] [--ids] [--no-prefill] [--warmup]
//       [--cache] [--context N]
//
// Without a prompt, it reads messages from standard input, one per line, and answers each in one conversation of up to
// N tokens (--context, default 4096), which sets the KV caches' size.
//
// The backends are the ones this build has; the default is the first of them.
// The default format is q8: q4 is faster and takes half the memory, but gets more answers wrong.
//
// <model dir> holds Hugging Face's files: tokenizer.json and the weights (.safetensors, one file or several). The
// prompt is sent as a user message in the model's chat format, Qwen3 with thinking off (--raw: fed as is). Generation
// stops at the model's end token or after N tokens (default 200). It always takes the likeliest token, unless
// --temperature is given (0.7 is a usual value; higher is more varied): then it draws from the K likeliest (default 40,
// at most 64), cut to the fewest whose probabilities reach P (default 0.95). The seed is printed, and --seed repeats a
// run. Each token runs on the GPU: embedding, layers, lm_head and sampling, with up to D (default 4) tokens in flight.
// The prompt runs as a prefill (GEMMs and flash attention), which also samples the first token; --no-prefill runs it
// through the decode step one token at a time instead. --ids prints the prompt's and the output's token ids (to compare
// with tools/llm_reference.py). --warmup runs the prompt a few times untimed first, until the GPU's clocks are up;
// without it, the prompt's time is a cold process's first GPU work. --cache keeps the converted weights in the model's
// directory (plgpu-<format>.cache, as large as the weights in that format), so that later runs with --cache load
// faster.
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

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <expected>
#include <format>
#include <iostream>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string>
#include <system_error>
#include <vector>

#include <unistd.h>

namespace {

namespace k = plgpu_kernels;
using Clock = std::chrono::steady_clock;

struct Options {
    std::string dir, format = "q8", backend;
    std::optional<std::string> prompt;  // none: a conversation
    int tokens = 200, depth = 4, context = 4096;
    bool raw = false, ids = false, prefill = true, warmup = false, cache = false;
    k::Sampling sampling;
};

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

// Weight bytes read per token: the layers' four projections plus the lm_head, in format F (values + scales).
template <class S, k::Format F>
double weight_bytes_per_token() {
    const double per_layer = double(S::kQkv) * S::kModel + double(S::kModel) * S::kHeads * S::kHeadDim +
                             2.0 * S::kInter * S::kModel + double(S::kModel) * S::kInter;
    const double params = S::kLayers * per_layer + double(S::kVocab) * S::kModel;
    return params * k::kBytesPerWeight<F>;
}

// Answer o.prompt, or without one, each line of stdin as the next message of one conversation.
template <class S, k::Format F, template <auto> class KernelT, k::PrefillConfig kP, class Device>
int generate(const Device& dev, const Options& o, const llm::Tokenizer& tok) {
    auto message = [&](const std::string& text) { return o.raw ? text : S::kChatBefore + text + S::kChatAfter; };
    std::vector<int> history;  // the conversation's tokens so far, the message to answer included
    // Add a message. False if the conversation then has no room for an answer.
    auto add = [&](const std::string& text, int room) {
        history.append_range(tok.encode(text));
        if (!history.empty() && int(history.size()) < room) return true;
        std::println(stderr, "the text is {} tokens; it needs at least 1 and fewer than {}", history.size(), room);
        return false;
    };
    if (o.prompt && !add(S::kTextStart + message(*o.prompt), S::kMaxContext)) return 1;
    const int max_tokens =
        std::min(o.prompt ? int(history.size()) + std::min(o.tokens, S::kMaxContext) : o.context, S::kMaxContext);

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
    auto model =
        llm::load<S, F, kP.kv_cache>(dev, o.dir, max_tokens, k::prefill_rows(max_tokens), o.cache ? o.format : "");
    if (!model) {
        std::println(stderr, "{}", model.error());
        return 1;
    }
    std::println(stderr, "loaded {} in {:.1f} s ({}, {})", S::kName, seconds_since(t0), o.format, o.backend);
    model->sampling = o.sampling;
    if (o.sampling.temperature > 0.0f) std::println(stderr, "seed: {}", o.sampling.seed);

    k::Submissions in_flight(dev, o.depth);
    auto ok = [](const std::expected<void, std::string>& r) {
        if (!r) std::println(stderr, "decoding failed: {}", r.error());
        return r.has_value();
    };
    int cached = 0;  // the KV caches hold history[0 .. cached)

    // Generate the answer to history, add it and print it.
    auto answer = [&] {
        const int p = int(history.size()), limit = p + std::min(o.tokens, max_tokens - p);
        std::vector<int> tokens = history;
        tokens.resize(std::size_t(max_tokens) + 1, -1);
        dev.upload(model->tokens, tokens);
        // Token t runs at position t; prompt tokens before the last one don't sample (their successor is known).
        auto submit = [&](int t) {
            return ok(in_flight.submit(
                [&](auto& batch) { return k::encode_token<F>(batch, *kernels, *model, t, t, t >= p - 1); }));
        };
        // The prefill starts at a whole block of rows, so the last cached tokens may run again.
        const int start = o.prefill ? cached / k::kPrefillRows * k::kPrefillRows : cached;
        // Prefill activations and weight scratch: setup, like the model, so not timed.
        std::optional buffers = k::make_prefill_buffers<S, kP>(dev, o.prefill ? p : 1);
        // Writes the caches and tokens[p] the same way each time, so a warm-up run changes nothing.
        auto run_prompt = [&] {
            if (o.prefill) {
                // It also writes tokens[p], the first generated token.
                return ok(k::run_prefill<F>(dev, *prefill_kernels, *kernels, *model, *buffers, p, start));
            }
            for (int t = start; t < p - 1; ++t) {
                if (!submit(t)) return false;
            }
            return ok(in_flight.wait_all());
        };
        for (int i = 0; o.warmup && i < 5; ++i) {
            if (!run_prompt()) return false;
        }
        auto t0 = Clock::now();
        if (!run_prompt()) return false;
        const double prompt_s = seconds_since(t0);
        buffers.reset();  // up to 0.3 MB per row

        // Generate in chunks, reading the tokens back after each to print them and look for the end. The prefill has
        // already written tokens[p], so the first chunk may have nothing to submit.
        constexpr int kChunk = 16;
        std::vector<int> out;
        bool done = false;
        t0 = Clock::now();
        const int first_step = o.prefill ? p : p - 1;
        int t = first_step;
        do {
            const int end = std::min(t + kChunk, limit - 1);
            for (; t < end; ++t) {
                if (!submit(t)) return false;
            }
            if (!ok(in_flight.wait_all())) return false;
            const std::vector<int> ids = dev.download(model->tokens);
            for (int i = p + int(out.size()); i <= t && !done; ++i) {
                const int id = ids[std::size_t(i)];
                out.push_back(id);
                done = std::ranges::contains(S::kEnd, id);
                if (!done && !o.ids) std::fputs(tok.decode(id).c_str(), stdout);
            }
            std::fflush(stdout);
        } while (t < limit - 1 && !done);
        const double gen_s = seconds_since(t0);
        if (o.ids) {
            std::print("prompt:");
            for (int id : history) std::print(" {}", id);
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
                                     steps / gen_s, gen_s / steps * 1e3, weight_bytes_per_token<S, F>() / 1e6);
        std::println(stderr, "prompt: {} tokens, {:.1f} tokens/s | generated: {} tokens, {}", p - start,
                     (o.prefill ? p - start : p - 1 - start) / prompt_s, out.size(), speed);

        history.append_range(std::span(out).first(out.size() - done));  // kTurnEnd spells the end token
        cached = std::min(t, int(history.size()));
        return true;
    };

    if (o.prompt) return answer() ? 0 : 1;
    const bool terminal = isatty(STDIN_FILENO);
    std::string line;
    while (true) {
        if (terminal) std::print(stderr, "> ");
        if (!std::getline(std::cin, line)) return 0;
        if (line.empty()) continue;
        const std::string before = history.empty() ? S::kTextStart : o.raw ? "" : S::kTurnEnd;
        if (!add(before + message(line), max_tokens) || !answer()) return 1;
    }
}

template <template <auto> class KernelT, k::PrefillConfig C, class Device>
int generate_any(const std::expected<Device, std::string>& dev, const Options& o, const llm::Tokenizer& tok) {
    if (!dev) {
        std::println(stderr, "{}", dev.error());
        return 1;
    }
    const auto status = llm::with_model(o.dir, [&]<class S> {
        if (o.format == "q4") return generate<S, k::Format::q4, KernelT, C>(*dev, o, tok);
        if (o.format == "q8") return generate<S, k::Format::q8, KernelT, C>(*dev, o, tok);
        if (o.format == "bf16") return generate<S, k::Format::bf16, KernelT, C>(*dev, o, tok);
        std::println(stderr, "unknown --format {} (q4, q8 or bf16)", o.format);
        return 1;
    });
    if (!status) std::println(stderr, "{}", status.error());
    return status.value_or(1);
}

// The number `s` spells, or nothing if it isn't one T holds.
template <class T>
std::optional<T> parse_number(const std::string& s) {
    T n = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    return ec == std::errc() && end == s.data() + s.size() ? std::optional(n) : std::nullopt;
}
// A whole number of at least 1, or 0 if `s` isn't one.
int parse_count(const std::string& s) { return std::max(parse_number<int>(s).value_or(0), 0); }

}  // namespace

int main(int argc, char** argv) {
    Options o;
    std::vector<std::string> positional;
    std::optional<float> temperature, top_p = o.sampling.top_p;
    std::optional<unsigned> seed = std::random_device{}();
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
        } else if (a == "--context") {
            o.context = parse_count(value());
        } else if (a == "--temperature") {
            temperature = parse_number<float>(value()).value_or(-1.0f);
        } else if (a == "--top-k") {
            o.sampling.top_k = parse_count(value());
        } else if (a == "--top-p") {
            top_p = parse_number<float>(value());
        } else if (a == "--seed") {
            seed = parse_number<unsigned>(value());
        } else if (a == "--raw") {
            o.raw = true;
        } else if (a == "--no-prefill") {
            o.prefill = false;
        } else if (a == "--warmup") {
            o.warmup = true;
        } else if (a == "--cache") {
            o.cache = true;
        } else if (a == "--ids") {
            o.ids = true;
        } else {
            positional.push_back(a);
        }
    }
    if (positional.empty() || positional.size() > 2) {
        std::println(stderr,
                     "usage: llm <model dir> [\"prompt\"] [--format q4|q8|bf16] [--backend metal|webgpu|opencl|cuda] "
                     "[--tokens N] [--depth D] [--temperature T [--top-k K] [--top-p P] [--seed S]] [--raw] [--ids] "
                     "[--no-prefill] [--warmup] [--cache] [--context N]");
        return 2;
    }
    if (o.tokens == 0 || o.depth == 0 || o.context == 0) {
        std::println(stderr, "--tokens, --depth and --context take a whole number of at least 1");
        return 2;
    }
    const float temp = temperature.value_or(0.0f);
    if (!(temp >= 0.0f && temp <= 100.0f) || o.sampling.top_k < 1 || o.sampling.top_k > k::kTopCandidates || !top_p ||
        !(*top_p > 0.0f && *top_p <= 1.0f) || !seed) {
        std::println(
            stderr, "--temperature takes 0 to 100, --top-k 1 to {}, --top-p above 0 and up to 1, --seed a whole number",
            k::kTopCandidates);
        return 2;
    }
    o.sampling = {.temperature = temp, .top_k = o.sampling.top_k, .top_p = *top_p, .seed = *seed};
    o.dir = positional[0];
    if (positional.size() == 2) o.prompt = positional[1];

    auto tok = llm::Tokenizer::load(o.dir + "/tokenizer.json");
    if (!tok) {
        std::println(stderr, "{}", tok.error());
        return 1;
    }

    // Whether to run on this backend: the one asked for, or the first if none was.
    auto chosen = [&](const char* name) {
        if (o.backend.empty()) o.backend = name;
        return o.backend == name;
    };
#ifdef PLGPU_HAVE_METAL
    namespace mr = plgpu::metal_runtime;
    if (chosen("metal")) return generate_any<mr::Kernel, k::kMetalPrefill>(mr::Device::create(), o, *tok);
#endif
#ifdef PLGPU_HAVE_CUDA
    namespace cu = plgpu::cuda_runtime;
    if (chosen("cuda")) return generate_any<cu::Kernel, k::kCudaPrefill>(cu::Device::create(), o, *tok);
#endif
#ifdef PLGPU_HAVE_WEBGPU
    namespace wr = plgpu::webgpu_runtime;
    if (chosen("webgpu")) return generate_any<wr::Kernel, k::kWebGpuPrefill>(wr::Device::create(), o, *tok);
#endif
#ifdef PLGPU_HAVE_OPENCL
    namespace cr = plgpu::opencl_runtime;
    if (chosen("opencl")) return generate_any<cr::Kernel, k::kOpenClPrefill>(cr::Device::create(), o, *tok);
#endif
    std::println(stderr, "this build has no --backend {}", o.backend);
    return 2;
}
