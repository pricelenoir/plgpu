// GEMM benchmark: plgpu-generated gemm<BM, BN, BK, Threads> vs. the hand-written simdgroup GEMM, as TFLOPS and % of
// the compute speed of light.
//
// Speed of light: bench_util's kPeakFlops, ~5.3 TFLOPS. A GEMM does 2*m*n*k FLOPs.
// Kernels are measured interleaved (bench_util.hpp).
#include "bench_util.hpp"

#include <plgpu/metal_runtime.hpp>
#include <plgpu/tensor.hpp>

#include "../kernels/attention.hpp"
#include "../kernels/gemm.hpp"
#include "../kernels/prefill_block.hpp"
#include "../kernels/q4_gemm.hpp"

#include <print>
#include <random>

namespace {

namespace mr = plgpu::metal_runtime;
using namespace plgpu_bench;

constexpr unsigned char kGemmMslBytes[] = {
#embed "../tests/kernels/gemm_simdgroup.metal" suffix(, )  // #embed resolves relative to this file, not -I
    '\0'};

template <int BM, int BN, int BK, int T>
DispatchFn plgpu_gemm(const mr::Device& dev, const mr::Kernel<plgpu_kernels::gemm<BM, BN, BK, T>>& kernel,
                      const mr::TypedBuffer<float>& c, const mr::TypedBuffer<float>& a, const mr::TypedBuffer<float>& b,
                      int size) {
    return [&dev, &kernel, &c, &a, &b, size](int repeat) {
        const unsigned s = unsigned(size);
        return or_die(dev.dispatch(kernel, {.c = c, .a = a, .b = b, .m = size, .n = size, .k = size},
                                   mr::Device::Groups{s / BN, s / BM, 1}, repeat))
            .gpu_seconds;
    };
}

// silu(x * w^T + bias) from plain math (plgpu/tensor.hpp) vs. the hand-written GEMM and epilogue it replaces.
constexpr auto project_math(plgpu::tensor<2> x, plgpu::tensor<2> w, plgpu::tensor<1> bias) {
    auto v = matmul(x, w) + bias;
    return v / (1 + exp(-v));
}
void math_section(const mr::Device& dev) {
    constexpr int M = 384, N = 3072, K = 1024;
    auto x = dev.buffer<float>(M * K), w = dev.buffer<float>(N * K), bias = dev.buffer<float>(N);
    auto z = dev.buffer<float>(M * N), y = dev.buffer<float>(M * N);
    for (auto* b : {&x, &w, &bias}) fill_pattern(*b);
    auto gemm = or_die(dev.load<plgpu_kernels::gemm_wt<64, 64, 16, 256, plgpu_kernels::Precision::f32>>());
    auto silu = or_die(dev.load<plgpu_kernels::bias_silu>());
    auto math = or_die(dev.load<plgpu::plan<project_math>>());
    const auto grid = plgpu::plan_groups<project_math>(dev, M, N);
    const auto stats = measure(
        {[&](int r) {
             return or_die(dev.dispatch(gemm, {.c = z, .a = x, .w = w, .m = M, .n = N, .k = K}, grid, r)).gpu_seconds;
         },
         [&](int r) {
             return or_die(dev.dispatch(silu, {.y = y, .z = z, .bias = bias, .n = N}, M * N, r)).gpu_seconds;
         },
         [&](int r) {
             return or_die(
                        dev.dispatch(math, {.out = y, .x = x, .w = w, .bias = bias, .m = M, .n = N, .k = K}, grid, r))
                 .gpu_seconds;
         }},
        30, 10, 10);
    std::println("\nsilu(x w^T + bias), {}x{}x{}: gemm_wt {} + bias_silu {}, from plain math {}", M, N, K,
                 us(stats[0].gpu_amortized), us(stats[1].gpu_amortized), us(stats[2].gpu_amortized));
}

// The unfused q4 GEMM + bias + SiLU at the transformer block's gate projection (M=256, K=1024, N=3072), interleaved:
// the one-time dequantize, the GEMM on the f32 copy (Wᵀ), the epilogue, and the plain f32 gemm for reference. Then the
// fused kernel (q4 dequantized while staged, bias as a 2-D gather) in two configurations. Then the half path: the Metal
// prefill's GEMM (gemm_panels on half X and half dequantized weights, 64x32x32, 64 threads, plus its dequantize pass)
// and the same on rows (gemm_wt) against the fused kernel with half X, which needs no weight scratch.
void q4_gemm_section(const mr::Device& dev) {
    constexpr int M = 256, K = 1024, N = 3072, BM = 64, BN = 64, BK = 16, T = 256;
    auto dq = or_die(dev.load<plgpu_kernels::dequant_q4>());
    auto bt = or_die(dev.load<plgpu_kernels::gemm_wt<BM, BN, BK, T, plgpu_kernels::Precision::f32>>());
    auto epi = or_die(dev.load<plgpu_kernels::bias_silu>());
    auto plain = or_die(dev.load<plgpu_kernels::gemm<BM, BN, BK, T>>());
    auto fused32 = or_die(dev.load<plgpu_kernels::gemm_q4_bias_silu<BM, BN, 32, T>>());
    auto fused16 = or_die(dev.load<plgpu_kernels::gemm_q4_bias_silu<BM, BN, 16, T>>());
    constexpr auto kHalf = plgpu_kernels::Precision::f16;
    auto bt_half = or_die(dev.load<plgpu_kernels::gemm_wt<BM, BN, 16, 128, kHalf>>());
    auto panels_half = or_die(dev.load<plgpu_kernels::gemm_panels<BM, 32, 32, 64, kHalf>>());
    auto dq_panels = or_die(dev.load<plgpu_kernels::dequant_panels<plgpu_kernels::Format::q4, kHalf, 32>>());
    auto fused_h32_64 = or_die(dev.load<plgpu_kernels::gemm_q4_bias_silu<BM, 32, 32, 64, kHalf>>());
    auto fused_h16_64 = or_die(dev.load<plgpu_kernels::gemm_q4_bias_silu<BM, 32, 16, 64, kHalf>>());
    auto fused_h16_256 = or_die(dev.load<plgpu_kernels::gemm_q4_bias_silu<BM, BN, 16, T, kHalf>>());
    auto fused_h16 = or_die(dev.load<plgpu_kernels::gemm_q4_bias_silu<BM, BN, 16, 128, kHalf>>());
    auto fused_h32_256 = or_die(dev.load<plgpu_kernels::gemm_q4_bias_silu<BM, BN, 32, T, kHalf>>());
    auto x = dev.buffer<float>(M * K), wf = dev.buffer<float>(std::size_t(N) * K), z = dev.buffer<float>(M * N);
    auto y = dev.buffer<float>(M * N), bias = dev.buffer<float>(N), wt = dev.buffer<float>(std::size_t(K) * N);
    auto wq = dev.buffer<std::uint8_t>(std::size_t(N) * K / 2);
    auto scales = dev.buffer<plgpu_kernels::scale_t>(std::size_t(N) * K / 32);
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : x.span()) v = dist(rng);
    for (float& v : wt.span()) v = dist(rng);
    for (auto& b : wq.span()) b = static_cast<std::uint8_t>(rng());
    for (auto& v : scales.span()) v = plgpu::bf16::from_float(0.01f * (1.0f + dist(rng)));
    auto xh = dev.buffer<plgpu::half>(M * K), wh = dev.buffer<plgpu::half>(std::size_t(N) * K);
    for (auto& v : xh.span()) v = plgpu::half::from_float(dist(rng));
    for (auto& v : wh.span()) v = plgpu::half::from_float(dist(rng));
    auto run = [](auto r) { return or_die(std::move(r)).gpu_seconds; };
    auto fused_half = [&](const auto& kernel, std::size_t columns) {
        return [&, columns](int r) {
            return run(dev.dispatch(kernel, {.y = y, .x = xh, .w = wq, .scales = scales, .bias = bias, .n = N, .k = K},
                                    mr::Device::Groups{N / columns, M / BM, 1}, r));
        };
    };
    const int count = N * K;
    const auto stats = measure(
        {[&](int r) {
             return run(dev.dispatch(dq, {.wf = wf, .w = wq, .scales = scales, .count = count},
                                     std::size_t(count / plgpu_kernels::kDequantBlock), r));
         },
         [&](int r) {
             return run(dev.dispatch(bt, {.c = z, .a = x, .w = wf, .m = M, .n = N, .k = K},
                                     mr::Device::Groups{M / BM, N / BN, 1}, r));
         },
         [&](int r) { return run(dev.dispatch(epi, {.y = y, .z = z, .bias = bias, .n = N}, std::size_t(M) * N, r)); },
         [&](int r) {
             return run(dev.dispatch(plain, {.c = z, .a = x, .b = wt, .m = M, .n = N, .k = K},
                                     mr::Device::Groups{N / BN, M / BM, 1}, r));
         },
         [&](int r) {
             return run(dev.dispatch(fused32, {.y = y, .x = x, .w = wq, .scales = scales, .bias = bias, .n = N, .k = K},
                                     mr::Device::Groups{N / BN, M / BM, 1}, r));
         },
         [&](int r) {
             return run(dev.dispatch(fused16, {.y = y, .x = x, .w = wq, .scales = scales, .bias = bias, .n = N, .k = K},
                                     mr::Device::Groups{N / BN, M / BM, 1}, r));
         },
         [&](int r) {
             return run(dev.dispatch(bt_half, {.c = z, .a = xh, .w = wh, .m = M, .n = N, .k = K},
                                     mr::Device::Groups{M / BM, N / BN, 1}, r));
         },
         fused_half(fused_h16_256, BN), fused_half(fused_h16, BN), fused_half(fused_h32_256, BN),
         fused_half(fused_h32_64, 32), fused_half(fused_h16_64, 32),
         [&](int r) {
             return run(dev.dispatch(panels_half, {.c = z, .a = xh, .w = wh, .m = M, .n = N, .k = K},
                                     mr::Device::Groups{M / BM, N / 32, 1}, r));
         },
         [&](int r) {
             return run(dev.dispatch(dq_panels, {.wf = wh, .w = wq, .scales = scales, .count = count, .k = K},
                                     std::size_t(count / plgpu_kernels::kDequantWeightsBlock), r));
         }},
        20, 10, 10);
    const double flops = 2.0 * M * N * K;
    std::println("\nq4 GEMM workaround, M={} K={} N={}: {:.2f} GFLOP, speed of light {}", M, K, N, flops / 1e9,
                 us(flops / kPeakFlops));
    const char* names[] = {
        "dequant_q4 (once, at load)",   "gemm_wt (64x64x16x256)",           "bias_silu epilogue",
        "plain f32 gemm (reference)",   "fused q4 + bias + silu 64x64x32",  "fused q4 + bias + silu 64x64x16",
        "half gemm_wt (64x64x16x128)",  "fused half 64x64x16x256",          "fused half 64x64x16x128",
        "fused half 64x64x32x256",      "fused half 64x32x32x64",           "fused half 64x32x16x64",
        "half gemm_panels 64x32x32x64", "dequant_panels q4 (once a prompt)"};
    for (std::size_t i = 0; i < stats.size(); ++i) {
        std::println("  {:<30} {:>14} {:>14}  {}", names[i], us(stats[i].gpu_single), us(stats[i].gpu_amortized),
                     i != 0 && i != 2 && i + 1 != stats.size()
                         ? std::format("{:.2f} TFLOPS", flops / stats[i].gpu_amortized / 1e12)
                         : "");
    }
}

}  // namespace

int main() {
    const auto dev = or_die(mr::Device::create());
    std::println("device: {}; compute speed of light {:.2f} TFLOPS", dev.name(), kPeakFlops / 1e12);
    auto hand = or_die(dev.pipeline(reinterpret_cast<const char*>(kGemmMslBytes), "gemm_simdgroup"));
    auto g32 = or_die(dev.load<plgpu_kernels::gemm<32, 32, 32, 128>>());
    auto g64 = or_die(dev.load<plgpu_kernels::gemm<64, 64, 32, 256>>());

    for (int size : {1024, 2048}) {
        const std::size_t elems = std::size_t(size) * size;
        auto a = dev.buffer<float>(elems), b = dev.buffer<float>(elems), c = dev.buffer<float>(elems);
        std::mt19937 rng(size);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (float& v : a.span()) v = dist(rng);
        for (float& v : b.span()) v = dist(rng);
        const unsigned s = unsigned(size);
        const mr::Binding hb[] = {mr::Binding::of(c),    mr::Binding::of(a),    mr::Binding::of(b),
                                  mr::Binding::value(s), mr::Binding::value(s), mr::Binding::value(s)};
        const auto stats = measure(
            {[&](int r) { return or_die(dev.dispatch_groups(hand, hb, {s / 32, s / 32, 1}, 128, r)).gpu_seconds; },
             plgpu_gemm<32, 32, 32, 128>(dev, g32, c, a, b, size),
             plgpu_gemm<64, 64, 32, 256>(dev, g64, c, a, b, size)},
            20, 5, size == 1024 ? 10 : 3);
        const double flops = 2.0 * size * size * size;
        std::println("\n{0}x{0}x{0}: {1:.1f} GFLOP, speed of light {2}", size, flops / 1e9, us(flops / kPeakFlops));
        std::println("  {:<30} {:>14} {:>14} {:>10} {:>9}", "kernel", "GPU 1/cmdbuf", "GPU amortized", "TFLOPS",
                     "% SoL");
        const char* names[] = {"hand-written (32x32x32, 128)", "plgpu gemm_32_32_32_128", "plgpu gemm_64_64_32_256"};
        for (std::size_t i = 0; i < stats.size(); ++i) {
            std::println("  {:<30} {:>14} {:>14} {:>10.2f} {:>8.1f}%", names[i], us(stats[i].gpu_single),
                         us(stats[i].gpu_amortized), flops / stats[i].gpu_amortized / 1e12,
                         100.0 * flops / kPeakFlops / stats[i].gpu_amortized);
        }
    }
    math_section(dev);
    q4_gemm_section(dev);
    return 0;
}
