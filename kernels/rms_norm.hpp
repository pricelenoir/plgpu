// rms_norm: y[r, i] = x[r, i] * rsqrt(mean_i x[r, i]^2 + eps) * weight[i]. The normalization in Llama/Qwen
// blocks (Zhang & Sennrich, "Root Mean Square Layer Normalization", arXiv 1910.07467).
// Hand-written baseline: tests/kernels/rms_norm_handwritten.metal.
#pragma once

#include <plgpu/plgpu.hpp>

#include "precision.hpp"

namespace plgpu_kernels {

template <Precision P = Precision::f32>
struct RmsNormArgsT {
    plgpu::out<precision_t<P>> y;  // [rows, n]
    plgpu::in<float> x;            // [rows, n]
    plgpu::in<float> weight;       // [n]
    plgpu::uniform<int> n;
    plgpu::uniform<float> eps;
};
using RmsNormArgs = RmsNormArgsT<>;

inline constexpr int kRmsNormBlock = 1024;  // tile length: 4 elements per thread

// One program (a threadgroup of 256 threads) per row. The row is swept in tiles of 1024 positions; the last tile's
// positions past n are masked off. The first sweep accumulates squares (the loop carry is a whole tile, so the
// adds stay per-thread), then one reduction gives the row's sum. The second sweep normalizes.
template <Precision P>
constexpr void rms_norm_body(plgpu::program<256>& t, const RmsNormArgsT<P>& p) {
    auto base = t.program_id() * p.n;  // the row's first element
    auto sumsq = t.for_range(0, p.n, kRmsNormBlock, t.zeros<float, kRmsNormBlock>(), [&](auto off, auto acc) {
        auto idx = off + t.arange<kRmsNormBlock>();
        auto x = t.load(p.x, base + idx, idx < p.n, 0.0f);
        return acc + x * x;
    });
    auto rstd = plgpu::rsqrt(plgpu::sum(sumsq) / p.n + p.eps);
    t.for_range(0, p.n, kRmsNormBlock, [&](auto off) {
        auto idx = off + t.arange<kRmsNormBlock>();
        auto in_row = idx < p.n;
        auto x = t.load(p.x, base + idx, in_row, 0.0f);
        auto w = t.load(p.weight, idx, in_row, 0.0f);
        t.store(p.y, base + idx, to_precision<P>(x * rstd * w), in_row);
    });
}

constexpr void rms_norm(plgpu::program<256>& t, const RmsNormArgs& p) { rms_norm_body(t, p); }
// Half output, for the prefill's half GEMM inputs.
constexpr void rms_norm_half(plgpu::program<256>& t, const RmsNormArgsT<Precision::f16>& p) { rms_norm_body(t, p); }

}  // namespace plgpu_kernels
