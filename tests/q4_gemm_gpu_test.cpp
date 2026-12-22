// The unfused q4 GEMM + bias + SiLU (dequant_q4 once, gemm_wt, bias_silu) vs. a double CPU reference built from
// the dequantized weights.
// Shapes: 64x160x96 with 32x32x32 blocks (n*k = 15360 isn't a multiple of dequant_q4's 2048: a masked tail), and
// 128x512x256 with 64x64x16 blocks.
// The fused gemm_q4_bias_silu against the same reference; with half activations (both dot operands half), against a
// reference from the same half-rounded values. gemm_stored (W in q4, q8 or bf16, dequantized while staged) against a
// reference from half-rounded values. On every runtime the program links.
#include "backends.hpp"
#include "gemv_harness.hpp"
#include "gpu_test.hpp"
#include "row_kernels_harness.hpp"

#include "../kernels/gemm.hpp"
#include "../kernels/prefill_block.hpp"
#include "../kernels/q4_gemm.hpp"

#include <cmath>
#include <print>
#include <span>
#include <string>
#include <type_traits>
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

template <int BM, int BN, int BK, int T, class Device>
bool check(const Device& dev, const char* backend, int m, int kk, int n) {
    auto dq = dev.template load<k::dequant_q4>();
    auto gemm = dev.template load<k::gemm_wt<BM, BN, BK, T, k::Precision::f32>>();
    auto epi = dev.template load<k::bias_silu>();
    if (!dq || !gemm || !epi) {
        std::println("FAIL {} load: {}", backend, !dq ? dq.error() : !gemm ? gemm.error() : epi.error());
        return false;
    }
    const int count = n * kk;
    const auto h = quantize<k::Format::q4>(n, kk, unsigned(m + n + kk));
    const std::vector<float> wv = dequantize(h, std::size_t(count));
    const auto xv = random_floats(std::size_t(m) * kk, -1.0f, 1.0f, 7), biasv = random_floats(n, -0.5f, 0.5f, 8);
    auto w = uploaded(dev, h.w), scales = uploaded(dev, h.scales), x = uploaded(dev, xv), bias = uploaded(dev, biasv);
    auto wf = dev.template buffer<float>(std::size_t(count));
    auto z = dev.template buffer<float>(std::size_t(m) * n), y = dev.template buffer<float>(std::size_t(m) * n);

    bool ok = true;
    auto step = [&](auto r, const char* what) {
        if (!r) std::println("FAIL {} {}: {}", backend, what, r.error());
        ok &= r.has_value();
    };
    step(dev.dispatch(*dq, {.wf = wf, .w = w, .scales = scales, .count = count},
                      std::size_t((count + k::kDequantBlock - 1) / k::kDequantBlock)),
         "dequant_q4");
    const bool exact = dev.download(wf) == wv;
    std::println("{} {} dequant_q4 {}x{}: bit-exact with the CPU dequantization", exact ? "ok  " : "FAIL", backend, n,
                 kk);
    ok &= exact;

    step(dev.dispatch(*gemm, {.c = z, .a = x, .w = wf, .m = m, .n = n, .k = kk},
                      typename Device::Groups{std::size_t(m / BM), std::size_t(n / BN), 1}),
         "gemm_wt");
    step(dev.dispatch(*epi, {.y = y, .z = z, .bias = bias, .n = n}, std::size_t(m) * n), "bias_silu");

    const double err = max_scaled_error(dev.download(y), reference(xv, wv, biasv, m, kk, n));
    const bool pass = err <= 1e-5;
    std::println("{} {} q4 gemm + bias + silu {}x{}x{} ({}x{}x{}x{}): scaled err {:.2e}", pass ? "ok  " : "FAIL",
                 backend, m, kk, n, BM, BN, BK, T, err);
    return ok && pass;
}

// v rounded to half and back, as a half dot operand holds it.
std::vector<float> rounded_to_half(std::vector<float> v) {
    for (float& x : v) x = plgpu::half::from_float(x).to_float();
    return v;
}

// The fused kernel on device `dev`, compared with the double reference from the CPU dequantization. With P = f16, x is
// uploaded as half and the reference uses x and w rounded to half, so only the float accumulation's order differs.
template <int BM, int BN, int BK, int T, k::Precision P = k::Precision::f32, class Device>
bool check_fused(const Device& dev, const char* backend, int m, int kk, int n) {
    constexpr bool kHalf = P == k::Precision::f16;
    auto fused = dev.template load<k::gemm_q4_bias_silu<BM, BN, BK, T, P>>();
    if (!fused) {
        std::println("FAIL {} load: {}", backend, fused.error());
        return false;
    }
    const auto h = quantize<k::Format::q4>(n, kk, unsigned(m + n + kk));
    std::vector<float> wv = dequantize(h, std::size_t(n) * kk);
    auto xv = random_floats(std::size_t(m) * kk, -1.0f, 1.0f, 7);
    const auto biasv = random_floats(n, -0.5f, 0.5f, 8);
    std::vector<k::precision_t<P>> xp(xv.size());
    if constexpr (kHalf) {
        xv = rounded_to_half(std::move(xv));
        wv = rounded_to_half(std::move(wv));
        for (std::size_t i = 0; i < xv.size(); ++i) xp[i] = plgpu::half::from_float(xv[i]);
    } else {
        xp = xv;
    }
    auto x = uploaded(dev, xp), bias = uploaded(dev, biasv), w = uploaded(dev, h.w), scales = uploaded(dev, h.scales);
    auto y = dev.template buffer<float>(std::size_t(m) * n);
    const auto r = dev.dispatch(*fused, {.y = y, .x = x, .w = w, .scales = scales, .bias = bias, .n = n, .k = kk},
                                typename Device::Groups{.x = std::size_t(n / BN), .y = std::size_t(m / BM)});
    if (!r) {
        std::println("FAIL {} dispatch: {}", backend, r.error());
        return false;
    }
    const double err = max_scaled_error(dev.download(y), reference(xv, wv, biasv, m, kk, n));
    const bool pass = err <= 1e-5;
    std::println("{} {} fused q4 gemm + bias + silu {}x{}x{} ({}x{}x{}x{}{}): scaled err {:.2e}",
                 pass ? "ok  " : "FAIL", backend, m, kk, n, BM, BN, BK, T, kHalf ? ", half" : "", err);
    return pass;
}

// gemm_stored, which dequantizes W in format F while staging it, against x · wᵀ in double from the same half-rounded
// values.
template <k::Format F, int BM, int BN, int BK, int T, class Device>
bool check_stored(const Device& dev, const char* backend, int m, int kk, int n) {
    auto gemm = dev.template load<k::gemm_stored<F, BM, BN, BK, T, k::Precision::f16>>();
    if (!gemm) {
        std::println("FAIL {} load: {}", backend, gemm.error());
        return false;
    }
    const auto h = quantize<F>(n, kk, unsigned(m + n + kk));
    const auto wv = rounded_to_half(dequantize(h, std::size_t(n) * kk));
    const auto xv = rounded_to_half(random_floats(std::size_t(m) * kk, -1.0f, 1.0f, 7));
    std::vector<plgpu::half> xh(xv.size());
    for (std::size_t i = 0; i < xv.size(); ++i) xh[i] = plgpu::half::from_float(xv[i]);
    std::vector<double> ref(std::size_t(m) * n);
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
            for (int q = 0; q < kk; ++q)
                ref[std::size_t(r) * n + c] += double(xv[std::size_t(r) * kk + q]) * wv[std::size_t(c) * kk + q];
        }
    }
    auto x = uploaded(dev, xh), w = uploaded(dev, h.w), y = dev.template buffer<float>(std::size_t(m) * n);
    k::GemmStoredArgs<F, k::Precision::f16> args{.c = y, .a = x, .w = w, .scales = {}, .m = m, .n = n, .k = kk};
    auto scales = uploaded(dev, h.scales.empty() ? std::vector<k::scale_t>(1) : h.scales);
    k::bind_scales<F>(args, scales);
    const auto r = dev.dispatch(*gemm, args, typename Device::Groups{std::size_t(m / BM), std::size_t(n / BN), 1});
    if (!r) {
        std::println("FAIL {} dispatch: {}", backend, r.error());
        return false;
    }
    const double err = max_scaled_error(dev.download(y), ref);
    const bool pass = err <= 1e-5;
    std::println("{} {} gemm_stored {} {}x{}x{} ({}x{}x{}x{}): scaled err {:.2e}", pass ? "ok  " : "FAIL", backend,
                 plgpu::kernel_name<k::gemv_decode<F>>() + 12, m, kk, n, BM, BN, BK, T, err);
    return pass;
}

}  // namespace

int main() {
    return finish(on_every_backend([]<template <auto> class KernelT>(const char* name, const auto& dev) {
        bool ok = check<32, 32, 32, 128>(dev, name, 64, 160, 96);
        ok &= check<64, 64, 16, 256>(dev, name, 128, 512, 256);
        ok &= check_fused<32, 32, 32, 128>(dev, name, 64, 160, 96);
        ok &= check_fused<64, 64, 32, 256>(dev, name, 128, 512, 256);
        if constexpr (!kIsWebGpu<std::remove_cvref_t<decltype(dev)>>) {  // WGSL has no half
            ok &= check_fused<32, 32, 32, 128, k::Precision::f16>(dev, name, 64, 160, 96);
            ok &= check_fused<64, 64, 32, 256, k::Precision::f16>(dev, name, 128, 512, 256);
            // the CUDA prefill's shape: tensor cores, each step's weights as one wide load
            ok &= check_stored<k::Format::q4, 64, 128, 32, 256>(dev, name, 128, 96, 256);
            ok &= check_stored<k::Format::q8, 64, 128, 32, 256>(dev, name, 128, 96, 256);
            ok &= check_stored<k::Format::bf16, 64, 128, 32, 256>(dev, name, 128, 96, 256);
        }
        return ok;
    }));
}
