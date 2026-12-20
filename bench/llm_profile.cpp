// Where a token's time goes (Qwen3-0.6B or Llama 3.2 1B, real weights, Metal), and a 376-token prefill's. Per format:
// GPU time per token (32 tokens at position 400 in one submission), CPU time to encode one token, and each kernel's
// in-context share: the submission's time minus its time without every dispatch of that kernel, interleaved over 8
// rounds. Then the same breakdown for one prefill submission.
// --webgpu profiles q4 and bf16 on the WebGPU runtime instead. WebGPU times are wall clock around submit
// and wait (timestamp queries are optional there), so its token numbers include the CPU's encode and submit.
// --no-bounds-checks (with --webgpu) turns off naga's runtime bounds checks, to measure their share. That's undefined
// behavior on any out-of-bounds access: a measurement, not a configuration.
// --cuda profiles every format on the CUDA runtime, also wall clock. --opencl profiles q4 and bf16 on the OpenCL
// runtime, also wall clock, with the CLI's half configuration.
// --no-subgroups (with --webgpu) reduces through workgroup memory instead of subgroup operations.
// Run: build/default/llm_profile third_party/qwen3-0.6b [--webgpu [--no-bounds-checks] [--no-subgroups] | --opencl |
// --cuda]. Without a flag it uses the first runtime of Metal and CUDA that the build has.
#include "bench_util.hpp"

#include "runtimes.hpp"

#include "../examples/llm/model.hpp"
#include "../kernels/prefill_block.hpp"

#include <map>

using namespace plgpu_bench;
namespace k = plgpu_kernels;

// Forwards every dispatch except those of the kernel named `skip` ("" skips none).
template <class Device>
struct Skip {
    using Groups = typename Device::Groups;
    typename Device::Batch& b;
    std::string_view skip;
    std::vector<std::string>* names = nullptr;
    template <auto K, class Count>
    std::expected<void, std::string> forward(const auto& kernel, const plgpu::args_of<K>& args, Count n) {
        constexpr std::string_view name = plgpu::kernel_name<K>();
        if (names) names->emplace_back(name);
        return name == skip ? std::expected<void, std::string>{} : b.dispatch(kernel, args, n);
    }
#ifdef PLGPU_HAVE_METAL
    template <auto K, bool C, class Count>
    std::expected<void, std::string> dispatch(const plgpu::metal_runtime::Kernel<K, C>& kernel,
                                              const plgpu::args_of<K>& args, Count n) {
        return forward<K>(kernel, args, n);
    }
#endif
    template <template <auto> class KernelT, auto K, class Count>
        requires(!plgpu_test::kIsMetal<Device>)
    std::expected<void, std::string> dispatch(const KernelT<K>& kernel, const plgpu::args_of<K>& args, Count n) {
        return forward<K>(kernel, args, n);
    }
};

// Metal: the command buffer's GPU time; the others: wall clock around submit and wait.
double seconds_of(const auto& t) {
    if constexpr (requires { t.gpu_seconds; }) {
        return t.gpu_seconds;
    } else {
        return t.seconds;
    }
}

constexpr int kTokens = 32, kPos = 400, kPrompt = 376;

// Per-kernel in-context time of whatever `encode(batch)` encodes: the whole submission's GPU time minus the time
// without every dispatch of one kernel, interleaved over 8 rounds, divided by `per`.
template <class Device, class Encode>
void breakdown(const Device& dev, const char* what, Encode&& encode, double per, double cpu_encode) {
    std::vector<std::string> names;
    auto time = [&](std::string_view skip) {
        auto b = dev.batch();
        Skip<Device> s{b, skip};
        encode(s);
        auto r = or_die(b.run());
        return seconds_of(r) / per;
    };
    {
        auto b = dev.batch();
        Skip<Device> s{b, "", &names};
        encode(s);
    }
    std::map<std::string, int> count;
    std::vector<std::string> kinds;
    for (const auto& n : names) {
        if (count[n]++ == 0) kinds.push_back(n);
    }
    for (int w = 0; w < 5; ++w) time("");
    std::vector<double> full;
    std::map<std::string, std::vector<double>> without;
    for (int r = 0; r < 8; ++r) {
        full.push_back(time(""));
        for (const auto& kind : kinds) without[kind].push_back(time(kind));
    }
    const double total = median(full);
    std::println("{}: {} dispatches; GPU {:.0f} µs [{:.0f}-{:.0f}], CPU encode {:.0f} µs", what, names.size(),
                 total * 1e6, *std::min_element(full.begin(), full.end()) * 1e6,
                 *std::max_element(full.begin(), full.end()) * 1e6, cpu_encode * 1e6);
    for (const auto& kind : kinds) {
        const double d = total - median(without[kind]);
        const double n = count[kind] / per;  // dispatches per token, or per prefill
        std::println("  {:<28} x{:<3} {:8.0f} µs  ({:6.1f} µs each)", kind, n, d * 1e6, d * 1e6 / n);
    }
}

template <class S, k::Format F, template <auto> class KernelT, k::PrefillConfig kP, class Device>
void profile_format(const Device& dev, const char* dir) {
    auto kn = or_die(k::load_token_kernels<KernelT, F, S, kP.kv_cache>(dev));
    auto pk = or_die(k::load_prefill_kernels<KernelT, F, S, kP>(dev));
    auto m = or_die(llm::load<S, F, kP.kv_cache>(dev, dir, kPos + kTokens + 1));
    const char* name = plgpu::kernel_name<k::gemv_decode<F>>() + 12;
    // Generation: 32 tokens at positions 400.., per token.
    auto tokens = [&](auto& b) {
        for (int t = 0; t < kTokens; ++t) {
            or_die(k::encode_token<F>(b, kn, m, kPos + t, kPos + t));
        }
    };
    // CPU encode time of one token in its own batch, as generation submits it (on WebGPU, a 32-token batch costs 3.5x
    // more per token, 24.7 vs. 7.0 ms: each batch keeps every dispatch's bind group and uniform buffers alive).
    std::vector<double> enc;
    for (int r = 0; r < 20; ++r) {
        enc.push_back(wall_seconds([&] {
            auto b = dev.batch();
            or_die(k::encode_token<F>(b, kn, m, kPos, kPos));
        }));
    }
    breakdown(dev, std::format("{} token", name).c_str(), tokens, kTokens, median(enc));
    // Prefill of a 376-token prompt (token ids 0..; the speed doesn't depend on them), whole submission.
    dev.upload(m.tokens, std::vector<int>(std::size_t(kPos + kTokens + 2), 100));
    auto pb = k::make_prefill_buffers<S, kP>(dev, kPrompt);
    auto prefill = [&](auto& b) { or_die(k::encode_prefill<F>(b, pk, kn, m, pb, kPrompt)); };
    breakdown(dev, std::format("{} prefill of {} tokens", name, kPrompt).c_str(), prefill, 1.0, 0.0);
}

template <k::Format F, template <auto> class KernelT, k::PrefillConfig kP, class Device>
void profile(const Device& dev, const char* dir) {
    or_die(llm::with_model(dir, [&]<class S> {
        profile_format<S, F, KernelT, kP>(dev, dir);
        return 0;
    }));
}

int main(int argc, char** argv) {
    using k::Format;
    const std::string_view backend = argc > 2 ? argv[2] : "";
    bool unchecked = false, subgroups = true, bad = argc < 2 || (argc > 3 && backend != "--webgpu");
    for (int i = 3; i < argc; ++i) {
        const std::string_view flag = argv[i];
        unchecked |= flag == "--no-bounds-checks";
        subgroups &= flag != "--no-subgroups";
        bad |= flag != "--no-bounds-checks" && flag != "--no-subgroups";
    }
#ifdef PLGPU_HAVE_METAL
    if (!bad && backend.empty()) {
        namespace mr = plgpu::metal_runtime;
        const auto dev = or_die(mr::Device::create());
        profile<Format::q4, mr::Kernel, k::kMetalPrefill>(dev, argv[1]);
        profile<Format::q8, mr::Kernel, k::kMetalPrefill>(dev, argv[1]);
        profile<Format::bf16, mr::Kernel, k::kMetalPrefill>(dev, argv[1]);
        return 0;
    }
#endif
#ifdef PLGPU_HAVE_CUDA
    if (!bad && (backend.empty() || backend == "--cuda")) {
        namespace cu = plgpu::cuda_runtime;
        const auto dev = or_die(cu::Device::create());
        profile<Format::q4, cu::Kernel, k::kCudaPrefill>(dev, argv[1]);
        profile<Format::q8, cu::Kernel, k::kCudaPrefill>(dev, argv[1]);
        profile<Format::bf16, cu::Kernel, k::kCudaPrefill>(dev, argv[1]);
        return 0;
    }
#endif
#ifdef PLGPU_HAVE_OPENCL
    if (!bad && backend == "--opencl") {
        namespace cr = plgpu::opencl_runtime;
        const auto dev = or_die(cr::Device::create());
        profile<Format::q4, cr::Kernel, k::kOpenClPrefill>(dev, argv[1]);
        profile<Format::bf16, cr::Kernel, k::kOpenClPrefill>(dev, argv[1]);
        return 0;
    }
#endif
#ifdef PLGPU_HAVE_WEBGPU
    if (!bad && backend == "--webgpu") {
        namespace wr = plgpu::webgpu_runtime;
        const auto dev = or_die(wr::Device::create({.subgroups = subgroups, .bounds_checks = !unchecked}));
        profile<Format::q4, wr::Kernel, k::kWebGpuPrefill>(dev, argv[1]);
        profile<Format::bf16, wr::Kernel, k::kWebGpuPrefill>(dev, argv[1]);
        return 0;
    }
#endif
    die("usage: llm_profile <model dir> [--webgpu [--no-bounds-checks] [--no-subgroups] | --opencl | --cuda], with a "
        "backend this build has");
}
