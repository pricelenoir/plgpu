// The unfused q4 GEMM + bias + SiLU (dequant_q4 once, gemm_wt, bias_silu) vs. a double CPU reference built from
// the dequantized weights.
// Shapes: 64x160x96 with 32x32x32 blocks (n*k = 15360 isn't a multiple of dequant_q4's 2048: a masked tail), and
// 128x512x256 with 64x64x16 blocks.
// The fused gemm_q4_bias_silu against the same reference, on Metal, OpenCL, the CUDA emulator and (when built with it)
// WebGPU.
#include "gemv_harness.hpp"
#include "gpu_test.hpp"
#include "row_kernels_harness.hpp"

#include <plgpu/metal_runtime.hpp>
#include <plgpu/opencl_runtime.hpp>
#ifdef PLGPU_TEST_WEBGPU
#include <plgpu/webgpu_runtime.hpp>
#endif
#ifdef PLGPU_CUDA_EMU_CXX
#include "cuda_emu/runtime.hpp"
#endif

#include "../kernels/gemm.hpp"
#include "../kernels/q4_gemm.hpp"

#include <cmath>
#include <print>
#include <span>
#include <string>
#include <vector>

namespace {

namespace k = plgpu_kernels;
using namespace plgpu_test;

// silu(x [m, kk] · wᵀ [n, kk] + bias [n]) in double.
std::vector<double> reference(std::span<const float> x, std::span<const float> w, std::span<const float> bias, int m,
                              int kk, int n) {
    std::vector<double> ref(std::size_t(m) * n);
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
            double v = bias[c];
            for (int q = 0; q < kk; ++q) v += double(x[std::size_t(r) * kk + q]) * w[std::size_t(c) * kk + q];
            ref[std::size_t(r) * n + c] = v / (1.0 + std::exp(-v));
        }
    }
    return ref;
}

template <int BM, int BN, int BK, int T>
bool check(const mr::Device& dev, int m, int kk, int n) {
    auto dq = dev.load<k::dequant_q4>();
    auto gemm = dev.load<k::gemm_wt<BM, BN, BK, T, k::Precision::f32>>();
    auto epi = dev.load<k::bias_silu>();
    if (!dq || !gemm || !epi) {
        std::println("FAIL load: {}", !dq ? dq.error() : !gemm ? gemm.error() : epi.error());
        return false;
    }
    Weights<k::Format::q4> w = make_weights<k::Format::q4>(dev, n, kk, unsigned(m + n + kk));
    auto x = dev.buffer<float>(std::size_t(m) * kk), bias = dev.buffer<float>(n);
    auto wf = dev.buffer<float>(std::size_t(n) * kk);
    auto z = dev.buffer<float>(std::size_t(m) * n), y = dev.buffer<float>(std::size_t(m) * n);
    fill_uniform(x.span(), -1.0f, 1.0f, 7);
    fill_uniform(bias.span(), -0.5f, 0.5f, 8);

    const int count = n * kk;
    bool ok = true;
    auto step = [&](auto r, const char* what) {
        if (!r) std::println("FAIL {}: {}", what, r.error());
        ok &= r.has_value();
    };
    step(dev.dispatch(*dq, {.wf = wf, .w = w.w, .scales = w.scales, .count = count},
                      std::size_t((count + k::kDequantBlock - 1) / k::kDequantBlock)),
         "dequant_q4");
    bool exact = true;
    for (int i = 0; i < count; ++i) exact &= wf.span()[i] == w.dequantized[i];
    std::println("{} dequant_q4 {}x{}: bit-exact with the CPU dequantization", exact ? "ok  " : "FAIL", n, kk);
    ok &= exact;

    step(dev.dispatch(*gemm, {.c = z, .a = x, .w = wf, .m = m, .n = n, .k = kk},
                      mr::Device::Groups{std::size_t(n / BN), std::size_t(m / BM), 1}),
         "gemm_wt");
    step(dev.dispatch(*epi, {.y = y, .z = z, .bias = bias, .n = n}, std::size_t(m) * n), "bias_silu");

    const double err = max_scaled_error(y.span(), reference(x.span(), w.dequantized, bias.span(), m, kk, n));
    const bool pass = err <= 1e-5;
    std::println("{} q4 gemm + bias + silu {}x{}x{} ({}x{}x{}x{}): scaled err {:.2e}", pass ? "ok  " : "FAIL", m, kk, n,
                 BM, BN, BK, T, err);
    return ok && pass;
}

// The fused kernel on device `dev` (Metal or WebGPU), compared with the double reference from the CPU dequantization.
template <template <auto> class KernelT, class Device, int BM, int BN, int BK, int T>
bool check_fused(const Device& dev, const char* backend, int m, int kk, int n) {
    auto fused = dev.template load<k::gemm_q4_bias_silu<BM, BN, BK, T>>();
    if (!fused) {
        std::println("FAIL {} load: {}", backend, fused.error());
        return false;
    }
    const auto h = quantize<k::Format::q4>(n, kk, unsigned(m + n + kk));
    const std::vector<float> wv = dequantize(h, std::size_t(n) * kk);
    const auto xv = random_floats(std::size_t(m) * kk, -1.0f, 1.0f, 7), biasv = random_floats(n, -0.5f, 0.5f, 8);
    auto x = uploaded(dev, xv), bias = uploaded(dev, biasv), w = uploaded(dev, h.w), scales = uploaded(dev, h.scales);
    auto y = dev.template buffer<float>(std::size_t(m) * n);
    const auto r = dev.dispatch(*fused, {.y = y, .x = x, .w = w, .scales = scales, .bias = bias, .n = n, .k = kk},
                                typename Device::Groups{.x = std::size_t(n / BN), .y = std::size_t(m / BM)});
    if (!r) {
        std::println("FAIL {} dispatch: {}", backend, r.error());
        return false;
    }
    const double err = max_scaled_error(dev.download(y), reference(xv, wv, biasv, m, kk, n));
    const bool pass = err <= 1e-5;
    std::println("{} {} fused q4 gemm + bias + silu {}x{}x{} ({}x{}x{}x{}): scaled err {:.2e}", pass ? "ok  " : "FAIL",
                 backend, m, kk, n, BM, BN, BK, T, err);
    return pass;
}

}  // namespace

int main() {
    const auto dev = unwrap(mr::Device::create(), "Metal device");
    bool ok = check<32, 32, 32, 128>(dev, 64, 160, 96);
    ok &= check<64, 64, 16, 256>(dev, 128, 512, 256);
    ok &= check_fused<mr::Kernel, mr::Device, 32, 32, 32, 128>(dev, "Metal", 64, 160, 96);
    ok &= check_fused<mr::Kernel, mr::Device, 64, 64, 32, 256>(dev, "Metal", 128, 512, 256);
    namespace cr = plgpu::opencl_runtime;
    const auto cd = unwrap(cr::Device::create(), "OpenCL device");
    ok &= check_fused<cr::Kernel, cr::Device, 32, 32, 32, 128>(cd, "OpenCL", 64, 160, 96);
    ok &= check_fused<cr::Kernel, cr::Device, 64, 64, 32, 256>(cd, "OpenCL", 128, 512, 256);
#ifdef PLGPU_TEST_WEBGPU
    namespace wr = plgpu::webgpu_runtime;
    const auto wd = unwrap(wr::Device::create(), "WebGPU device");
    ok &= check_fused<wr::Kernel, wr::Device, 32, 32, 32, 128>(wd, "WebGPU", 64, 160, 96);
    ok &= check_fused<wr::Kernel, wr::Device, 64, 64, 32, 256>(wd, "WebGPU", 128, 512, 256);
#endif
#ifdef PLGPU_CUDA_EMU_CXX
    namespace ce = plgpu::cuda_emu;  // The CUDA output, compiled to PTX and run on a CPU emulator
    const auto ed = unwrap(ce::Device::create(), "CUDA emulator");
    ok &= check_fused<ce::Kernel, ce::Device, 32, 32, 32, 128>(ed, "CUDA (emulator)", 64, 160, 96);
    ok &= check_fused<ce::Kernel, ce::Device, 64, 64, 32, 256>(ed, "CUDA (emulator)", 128, 512, 256);
#endif
    return finish(ok);
}
