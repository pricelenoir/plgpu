// One decode step per weight format, at cache lengths 64 and 1024.
//
// Working set: the bench cycles through enough distinct layers (each with its own weights and KV cache) that every
// step reads its weights from DRAM, as a 28-layer model would. With one layer, q4's 7.9 MB and q8's 14 MB of weights
// stay in the M1 Pro's system-level cache across steps, which flatters them against a DRAM speed of light.
// SoL = (weight bytes + 2 * L * 512 * 4 KV bytes) / 200 GB/s.
#include "bench_util.hpp"
#include "block_harness.hpp"
#include "gemv_harness.hpp"

#include <plgpu/metal_runtime.hpp>
#include <plgpu/webgpu_runtime.hpp>

#include "../kernels/decode_block.hpp"

#include <cmath>
#include <cstdlib>
#include <print>
#include <vector>

namespace {

using namespace plgpu_test;
using namespace plgpu_bench;
namespace k = plgpu_kernels;
namespace mr = plgpu::metal_runtime;
namespace wr = plgpu::webgpu_runtime;
using S = BlockShape;

constexpr double kParams = double(S::kModel) * (S::kQkv + S::kModel + 2 * S::kInter) + double(S::kInter) * S::kModel;
constexpr int kStepsPerSubmission = 50;

// Layers whose weights add up to >= 160 MB: past the SLC, so each step streams its weights from DRAM.
template <Format F>
constexpr int layers() {
    return int(160e6 / (kParams * k::kBytesPerWeight<F>)) + 1;
}

template <Format F>
struct MetalLayer {
    decltype(k::make_decode_buffers<F>(std::declval<const mr::Device&>())) b;
};

template <Format F>
std::vector<MetalLayer<F>> make_layers(const mr::Device& dev) {
    std::vector<MetalLayer<F>> out;
    for (int l = 0; l < layers<F>(); ++l) {
        out.push_back({k::make_decode_buffers<F>(dev)});
        for (const auto* w : {&out.back().b.w_qkv, &out.back().b.w_o, &out.back().b.w_gu, &out.back().b.w_down}) {
            fill_pattern(w->w);
            fill_pattern(w->scales);
        }
    }
    return out;
}

// Median GPU seconds per step over `rounds` submissions of kStepsPerSubmission steps each, cycling through layers.
template <class Encode>
double gpu_per_step(const mr::Device& dev, Encode&& encode, int n_layers) {
    auto b = dev.batch();
    for (int s = 0; s < kStepsPerSubmission; ++s) {
        or_die(encode(b, s % n_layers));
    }
    auto run = or_die(b.run());
    return run.gpu_seconds / kStepsPerSubmission;
}

// Forwards only the `want`-th dispatch of whatever is encoded through it, so one dispatch of the step can be timed
// alone with the step's real buffers and arguments.
struct OnlyNth {
    using Groups = mr::Device::Groups;
    mr::Device::Batch& b;
    int want;
    int seen = 0;
    template <auto K, class Count>
    std::expected<void, std::string> dispatch(const mr::Kernel<K>& kernel, const plgpu::args_of<K>& args, Count n) {
        return seen++ == want ? b.dispatch(kernel, args, n) : std::expected<void, std::string>{};
    }
};

// Forwards every dispatch except the `skip`-th: step time minus this is dispatch `skip`'s cost *in context*, with the
// clocks and caches of a full step. "Alone" timings of small DRAM-bound dispatches overstated them up to 3x once 50
// identical ones ran back to back.
struct AllBut {
    using Groups = mr::Device::Groups;
    mr::Device::Batch& b;
    int skip;
    int seen = 0;
    template <auto K, class Count>
    std::expected<void, std::string> dispatch(const mr::Kernel<K>& kernel, const plgpu::args_of<K>& args, Count n) {
        return seen++ != skip ? b.dispatch(kernel, args, n) : std::expected<void, std::string>{};
    }
};

template <Format F>
void bench_format(const mr::Device& md, const wr::Device& wd) {
    auto kn = or_die(k::load_decode_kernels<mr::Kernel, F>(md));
    auto ls = make_layers<F>(md);
    const int n_layers = int(ls.size());
    auto wk = or_die(k::load_decode_kernels<wr::Kernel, F>(wd));
    auto wb = k::make_decode_buffers<F>(wd);

    for (int len : {64, 1024}) {
        const int pos = len - 1;
        const double sol = (kParams * k::kBytesPerWeight<F> + 2.0 * len * 512 * 4) / kSpecBandwidth;
        auto encode = [&](auto& b, int l) { return k::encode_decode_step<F>(b, kn, ls[l].b, pos); };
        for (int w = 0; w < 3; ++w) gpu_per_step(md, encode, n_layers);  // warm-up: clocks ramp, pages map
        std::vector<double> tn;
        for (int r = 0; r < 7; ++r) tn.push_back(gpu_per_step(md, encode, n_layers));
        std::sort(tn.begin(), tn.end());
        // WebGPU: wall time of one step per submission (no GPU timestamps in this runtime).
        std::vector<double> ww;
        for (int r = 0; r < 13; ++r) {
            ww.push_back(wall_seconds([&] {
                auto b = wd.batch();
                or_die(k::encode_decode_step<F>(b, wk, wb, pos));
                or_die(b.run());
            }));
        }
        std::println(
            "{:<5} L={:<5} x{:<2} layers  SoL {}  step {} [{:.1f}-{:.1f}] ({:4.1f}% SoL)  WebGPU 1-step wall {}",
            plgpu::kernel_name<k::gemv_decode<F>>() + 12, len, n_layers, us(sol), us(median(tn)), tn.front() * 1e6,
            tn.back() * 1e6, 100 * sol / median(tn), us(median(ww)));
    }

    // Per-dispatch breakdown of the step at L = 1024: each dispatch alone, 50 per submission (cycling layers),
    // interleaved across dispatches, 6 rounds.
    const int pos = 1023;
    int count = 0;
    {
        auto b = md.batch();
        OnlyNth probe{b, -1};
        (void)k::encode_decode_step<F>(probe, kn, ls[0].b, pos);
        count = probe.seen;
        (void)b.run();
    }
    std::vector<std::vector<double>> t(count);
    for (int round = 0; round < 7; ++round) {
        for (int i = 0; i < count; ++i) {
            const double g = gpu_per_step(
                md,
                [&](auto& b, int l) {
                    OnlyNth only{b, i};
                    return k::encode_decode_step<F>(only, kn, ls[l].b, pos);
                },
                n_layers);
            if (round > 0) t[i].push_back(g);
        }
    }
    double total = 0;
    std::print("      L=1024 per dispatch (µs), alone:");
    for (int i = 0; i < count; ++i) {
        total += median(t[i]);
        std::print(" {:.1f}", median(t[i]) * 1e6);
    }
    std::println("  sum {}", us(total));

    // In context: full step minus the step without dispatch i, interleaved, 9 rounds.
    std::vector<std::vector<double>> without(count);
    std::vector<double> full;
    for (int round = 0; round < 10; ++round) {
        const double f =
            gpu_per_step(md, [&](auto& b, int l) { return k::encode_decode_step<F>(b, kn, ls[l].b, pos); }, n_layers);
        if (round > 0) full.push_back(f);
        for (int i = 0; i < count; ++i) {
            const double g = gpu_per_step(
                md,
                [&](auto& b, int l) {
                    AllBut skip{b, i};
                    return k::encode_decode_step<F>(skip, kn, ls[l].b, pos);
                },
                n_layers);
            if (round > 0) without[i].push_back(g);
        }
    }
    const double step = median(full);
    std::print("      L=1024 per dispatch (µs), in context (step {:.1f} minus step without it):", step * 1e6);
    double sum = 0;
    for (int i = 0; i < count; ++i) {
        sum += step - median(without[i]);
        std::print(" {:.1f}", (step - median(without[i])) * 1e6);
    }
    std::println("  sum {}", us(sum));
}

// Wall time per token of the chained decode loop (64 steps from position 960, so L ~ 1024), with 1, 2, 3, 8 and 32
// steps in flight, against the GPU time of the same 64 steps in one submission. One layer of weights: this measures
// CPU/GPU overlap, not bandwidth.
template <Format F, template <auto> class KernelT, class Device>
void loop_bench(const char* backend, const Device& dev) {
    auto kernels = or_die(k::load_decode_kernels<KernelT, F>(dev));
    auto b = k::make_decode_buffers<F>(dev);
    constexpr int kSteps = 64, kPos0 = 960;
    // GPU-only reference (Metal): the 64 chained steps in one submission.
    double gpu = 0;
    if constexpr (requires { dev.batch().run()->gpu_seconds; }) {
        std::vector<double> g;
        for (int r = 0; r < 5; ++r) {
            auto batch = dev.batch();
            for (int t = 0; t < kSteps; ++t) {
                const bool even = t % 2 == 0;
                or_die(k::encode_decode_step<F>(batch, kernels, b, kPos0 + t, even ? b.x : b.y, even ? b.y : b.x));
            }
            auto run = or_die(batch.run());
            g.push_back(run.gpu_seconds / kSteps);
        }
        gpu = median(g);
    }
    std::print("{:<7} {:<5} wall per token:", backend, plgpu::kernel_name<k::gemv_decode<F>>() + 12);
    std::vector<std::vector<double>> w(5);
    const int depths[] = {1, 2, 3, 8, 32};
    for (int round = 0; round < 6; ++round) {
        for (int d = 0; d < 5; ++d) {
            const double s =
                wall_seconds([&] { or_die(k::decode_loop<F>(dev, kernels, b, kPos0, kSteps, depths[d])); });
            if (round > 0) w[d].push_back(s / kSteps);
        }
    }
    for (int d = 0; d < 5; ++d) std::print("  depth {} {}", depths[d], us(median(w[d])));
    if (gpu > 0) std::print("   (GPU time per step {})", us(gpu));
    std::println("");
}

}  // namespace

int main() {
    const auto md = or_die(mr::Device::create());
    const auto wd = or_die(wr::Device::create());
    std::println(
        "decode step: d=1024, 16/8 heads x 64, MLP 3072, {:.1f} M weights. Metal GPU time per step, median "
        "[min-max] of 7 interleaved submissions of {} steps",
        kParams / 1e6, kStepsPerSubmission);
    std::println("7 dispatches, in order: qkv, append, scores, values, o+res, gu, down+silu+res");
    if (std::getenv("PLGPU_LOOP_ONLY") == nullptr) {
        // PLGPU_FORMAT=q4 (an enumerator name) benchmarks one format.
        const char* only = std::getenv("PLGPU_FORMAT");
        template for (constexpr auto e : kFormats) {
            if (!only || std::string_view(only) == std::meta::identifier_of(e)) bench_format<([:e:])>(md, wd);
        }
    }
    if (std::getenv("PLGPU_STEP_ONLY")) return 0;
    std::println("decode loop: 64 chained steps from position 960, one submission per step");
    loop_bench<Format::q4, mr::Kernel>("Metal", md);
    loop_bench<Format::f32, mr::Kernel>("Metal", md);
    loop_bench<Format::q4, wr::Kernel>("WebGPU", wd);
    loop_bench<Format::f32, wr::Kernel>("WebGPU", wd);
    return 0;
}
