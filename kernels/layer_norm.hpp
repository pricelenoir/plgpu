// layer_norm: y[r, i] = (x[r, i] - mean_r) * rsqrt(var_r + eps) * weight[i] + bias[i], over rows of length n.
// The normalization in GPT-2/BERT-style blocks (Ba, Kiros & Hinton, "Layer Normalization", arXiv 1607.06450).
//
// The variance is always the centered form, sum((x - mean)^2). The one-pass E[x^2] - mean^2 loses ~3e-4 when |mean| >>
// std. Hand-written baseline: tests/kernels/layer_norm_handwritten.metal.
#pragma once

#include <plgpu/plgpu.hpp>

namespace plgpu_kernels {

struct LayerNormArgs {
    plgpu::out<float> y;      // [rows, n]
    plgpu::in<float> x;       // [rows, n]
    plgpu::in<float> weight;  // [n]
    plgpu::in<float> bias;    // [n]
    plgpu::uniform<int> n;
    plgpu::uniform<float> eps;
};

inline constexpr int kLayerNormBlock = 1024;  // swept tile length: 4 elements per thread at 256 threads

// Any row length. One program per row, three sweeps: mean; sum((x - mean)^2); normalize.
// - Reads x three times; the 2nd and 3rd reads come from cache.
// - The centered term is re-masked: masked-off lanes load 0, and 0 - mean would add mean^2 each to the variance. The
//   tracer rejects the version without where().
template <int T, int V>
constexpr void layer_norm_sweeps(plgpu::program<T, V>& t, const LayerNormArgs& p) {
    constexpr int B = kLayerNormBlock;
    auto base = t.program_id() * p.n;
    auto s = t.for_range(0, p.n, B, t.template zeros<float, B>(), [&](auto off, auto acc) {
        auto idx = off + t.template arange<B>();
        return acc + t.load(p.x, base + idx, idx < p.n, 0.0f);
    });
    auto mean = plgpu::named("mean", plgpu::sum(s) / p.n);
    auto ss = t.for_range(0, p.n, B, t.template zeros<float, B>(), [&](auto off, auto acc) {
        auto idx = off + t.template arange<B>();
        auto in_row = idx < p.n;
        auto d = plgpu::where(in_row, t.load(p.x, base + idx, in_row, 0.0f) - mean, 0.0f);
        return acc + d * d;
    });
    auto rstd = plgpu::named("rstd", plgpu::rsqrt(plgpu::sum(ss) / p.n + p.eps));
    t.for_range(0, p.n, B, [&](auto off) {
        auto idx = off + t.template arange<B>();
        auto in_row = idx < p.n;
        auto x = t.load(p.x, base + idx, in_row, 0.0f);
        auto w = t.load(p.weight, idx, in_row, 0.0f);
        auto b = t.load(p.bias, idx, in_row, 0.0f);
        t.store(p.y, base + idx, (x - mean) * rstd * w + b, in_row);
    });
}

constexpr void layer_norm(plgpu::program<256>& t, const LayerNormArgs& p) { layer_norm_sweeps(t, p); }

// The same body with packed 4-wide loads. It's as fast as V = 1, not faster: V = 1 already coalesces f32 row kernels.
constexpr void layer_norm_v4(plgpu::program<256, 4>& t, const LayerNormArgs& p) { layer_norm_sweeps(t, p); }

// Rows up to 4096 (softmax's shape). The whole row is one tile held in registers, so x is read once. Fastest at n =
// 4096, but at n = 1024, 3/4 of the 1024 threads hold only masked lanes (38% SoL): pick `layer_norm` for short rows.
inline constexpr int kLayerNormMaxRow = 4096;
constexpr void layer_norm_row(plgpu::program<1024>& t, const LayerNormArgs& p) {
    t.require(p.n <= kLayerNormMaxRow, "n <= 4096 (the row is one tile)");
    auto base = t.program_id() * p.n;
    auto idx = t.arange<kLayerNormMaxRow>();
    auto in_row = idx < p.n;
    auto x = t.load(p.x, base + idx, in_row, 0.0f);
    auto mean = plgpu::named("mean", plgpu::sum(x) / p.n);
    auto d = plgpu::where(in_row, x - mean, 0.0f);
    auto rstd = plgpu::named("rstd", plgpu::rsqrt(plgpu::sum(d * d) / p.n + p.eps));
    auto w = t.load(p.weight, idx, in_row, 0.0f);
    auto b = t.load(p.bias, idx, in_row, 0.0f);
    t.store(p.y, base + idx, d * rstd * w + b, in_row);
}

}  // namespace plgpu_kernels
