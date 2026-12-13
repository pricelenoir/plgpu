// silu_mul benchmark on the Metal GPU: time per dispatch and % of the bandwidth speed of light.
//
// What's measured (all medians):
//   - GPU time, one dispatch per command buffer: GPUEndTime - GPUStartTime. This includes the GPU-side cost of
//     starting a command buffer, which is what a single isolated kernel pays.
//   - GPU time per dispatch, amortized: K dispatches back to back in one command buffer, divided by K.
//   - CPU round trip: wall clock around encode + commit + waitUntilCompleted for one dispatch. It's what a
//     decode step pays each time the CPU waits for the GPU.
//   - For the bandwidth-bound size, effective bandwidth = bytes moved / GPU time.
// Baselines: hand-written MSL silu_mul, a `copy` kernel and an `add` kernel (silu_mul's access pattern, no math).
#include "bench_util.hpp"
#include "silu_mul_harness.hpp"

#include <plgpu/metal_runtime.hpp>
#include <plgpu/plgpu.hpp>

#include "../kernels/silu_mul.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <print>
#include <string>
#include <vector>

namespace {

namespace mr = plgpu::metal_runtime;
using namespace plgpu_test;
using namespace plgpu_bench;

constexpr const char* kSiluMulMsl = plgpu::compile<plgpu::metal, plgpu_kernels::silu_mul>();

constexpr const char* kAddMsl = R"(
#include <metal_stdlib>
using namespace metal;
kernel void add(device float* dst [[buffer(0)]], device const float* a [[buffer(1)]],
                device const float* b [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  dst[gid] = a[gid] + b[gid];
}
)";

}  // namespace

int main() {
    const auto dev = or_die(mr::Device::create());
    std::println("device: {}", dev.name());

    // Runtime MSL compile cost: the price of shipping source instead of a precompiled binary.
    double first_compile = 0;
    std::vector<double> repeat_compiles;
    std::expected<mr::Pipeline, std::string> generated = std::unexpected(std::string());
    first_compile = wall_seconds([&] { generated = dev.pipeline(kSiluMulMsl, "silu_mul"); });
    const mr::Pipeline pso = or_die(std::move(generated));
    for (int i = 0; i < 10; ++i) {
        repeat_compiles.push_back(wall_seconds([&] { (void)dev.pipeline(kSiluMulMsl, "silu_mul"); }));
    }
    // Metal caches compiled shaders by source, on disk and across processes, so "first" above may be a cache hit.
    // A unique comment makes the source new to the cache, which forces a real, cold compile.
    std::vector<double> cold_compiles;
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    for (int i = 0; i < 5; ++i) {
        const std::string unique = std::string(kSiluMulMsl) + "// nonce " + std::to_string(nonce + i) + "\n";
        cold_compiles.push_back(wall_seconds([&] { (void)dev.pipeline(unique, "silu_mul"); }));
    }
    std::println(
        "runtime MSL compile (newLibraryWithSource + pipeline): first {:.2f} ms, repeated median {:.2f} ms, "
        "cold (unique source) median {:.2f} ms",
        first_compile * 1e3, median(repeat_compiles) * 1e3, median(cold_compiles) * 1e3);

    auto handwritten = or_die(dev.pipeline(kHandwrittenMsl, "silu_mul_handwritten"));
    auto copy = or_die(dev.pipeline(kCopyMsl, "copy"));
    auto add = or_die(dev.pipeline(kAddMsl, "add"));

    struct Size {
        int n;
        int singles, batches, batch_size;
    };
    for (const Size size : {Size{4, 500, 15, 1000}, Size{4096, 50, 5, 10}}) {
        const Problem p = Problem::make(dev, size.n, 3072);
        const double bytes = 12.0 * static_cast<double>(p.elements());
        const double sol = bytes / kSpecBandwidth;
        std::println("\nn={} inter=3072: {} elements, {:.3f} MB moved, speed of light {} at 200 GB/s", size.n,
                     p.elements(), bytes / 1e6, us(sol));
        std::println("  {:<22} {:>14} {:>14} {:>14} {:>10} {:>10}", "kernel", "GPU 1/cmdbuf", "GPU amortized",
                     "CPU roundtrip", "GB/s", "% SoL");

        // Baselines at the same traffic: copy moves 8 B/element, add moves 12 B/element (like silu_mul).
        const auto copy_elems = static_cast<std::size_t>(bytes / 8);
        const auto add_elems = static_cast<std::size_t>(bytes / 12);
        const mr::Buffer dst = dev.buffer(copy_elems * 4), src = dev.buffer(copy_elems * 4),
                         src2 = dev.buffer(copy_elems * 4);
        const mr::Binding copy_args[] = {mr::Binding::of(dst), mr::Binding::of(src)};
        const mr::Binding add_args[] = {mr::Binding::of(dst), mr::Binding::of(src), mr::Binding::of(src2)};

        auto silu = [&](const mr::Pipeline& pso) {
            return DispatchFn([&p, &dev, &pso](int repeat) { return or_die(p.run(dev, pso, repeat)).gpu_seconds; });
        };
        auto plain = [&](const mr::Pipeline& pso, std::span<const mr::Binding> args, std::size_t elems) {
            return DispatchFn([&dev, &pso, args, elems](int repeat) {
                return or_die(dev.dispatch(pso, args, elems, repeat)).gpu_seconds;
            });
        };
        // The same generated kernel, bound by reflection (Device::load + typed dispatch) instead of by hand.
        auto act = dev.buffer<float>(p.elements());
        auto gate_up = dev.buffer<float>(2 * p.elements());
        plgpu_test::fill_inputs(gate_up.span());
        auto typed_kernel = or_die(dev.load<plgpu_kernels::silu_mul>());
        const plgpu_kernels::SiluMulArgs typed_args{.act = act, .gate_up = gate_up, .n = size.n, .inter = 3072};
        auto typed = DispatchFn([&](int repeat) {
            return or_die(dev.dispatch(typed_kernel, typed_args, p.elements(), repeat)).gpu_seconds;
        });

        const char* names[] = {"plgpu silu_mul", "plgpu, typed", "hand-written", "copy (8 B/elem)", "add (12 B/elem)"};
        const auto stats = measure(
            {silu(pso), typed, silu(handwritten), plain(copy, copy_args, copy_elems), plain(add, add_args, add_elems)},
            size.singles, size.batches, size.batch_size);
        for (std::size_t k = 0; k < stats.size(); ++k) {
            const Stats& s = stats[k];
            std::println("  {:<22} {:>14} {:>14} {:>14} {:>10.1f} {:>9.1f}%", names[k], us(s.gpu_single),
                         us(s.gpu_amortized), us(s.round_trip), bytes / s.gpu_amortized / 1e9,
                         100.0 * sol / s.gpu_amortized);
        }
    }
    return 0;
}
