// Inputs, weights and a double-precision CPU reference for the transformer block, plus upload_block for any runtime's
// device.
#pragma once

#include "../kernels/transformer_block.hpp"

#include <plgpu/metal_runtime.hpp>
#if __has_include(<webgpu/webgpu.h>)  // only targets that link wgpu-native see its headers
#include <plgpu/webgpu_runtime.hpp>
#define PLGPU_HAVE_WEBGPU 1
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

namespace plgpu_test {

using plgpu_kernels::BlockShape;

struct HostBlock {
    std::vector<float> x, norm1, w_qkv, w_o, norm2, w_gu, w_down, cos_table, sin_table;
};

// Deterministic inputs at realistic scales: weights uniform with variance 1/fan_in (so activations stay O(1)),
// norm gains near 1, RoPE tables with theta = 1e6 (Qwen3's rope_theta).
inline HostBlock make_host_block(unsigned seed = 2026) {
    using S = BlockShape;
    std::mt19937 rng(seed);
    auto uniform = [&](std::size_t n, float a) {
        std::uniform_real_distribution<float> d(-a, a);
        std::vector<float> v(n);
        for (float& f : v) f = d(rng);
        return v;
    };
    auto fan = [](int n) { return std::sqrt(3.0f / float(n)); };  // uniform(-a, a) has variance a^2 / 3
    HostBlock h;
    h.x = uniform(std::size_t(S::kTokens) * S::kModel, 1.0f);
    h.norm1 = uniform(S::kModel, 0.2f);
    h.norm2 = uniform(S::kModel, 0.2f);
    for (float& g : h.norm1) g += 1.0f;
    for (float& g : h.norm2) g += 1.0f;
    h.w_qkv = uniform(std::size_t(S::kModel) * S::kQkv, fan(S::kModel));
    h.w_o = uniform(std::size_t(S::kHeads) * S::kHeadDim * S::kModel, fan(S::kHeads * S::kHeadDim));
    h.w_gu = uniform(std::size_t(S::kModel) * 2 * S::kInter, fan(S::kModel));
    h.w_down = uniform(std::size_t(S::kInter) * S::kModel, fan(S::kInter));
    plgpu_kernels::RopeTables rope = plgpu_kernels::rope_tables(1e6, S::kHeadDim, S::kTokens);
    h.cos_table = std::move(rope.cos);
    h.sin_table = std::move(rope.sin);
    return h;
}

// Every intermediate the block produces, in double, for per-kernel checks.
struct RefBlock {
    std::vector<double> xn, qkv, q, k, scores, probs, attn, h, act, y;
};

inline RefBlock reference_block(const HostBlock& in) {
    using S = BlockShape;
    constexpr int kT = S::kTokens, kD = S::kModel, kH = S::kHeads, kKv = S::kKvHeads, kHd = S::kHeadDim;
    constexpr int kQ = kH * kHd, kK = kKv * kHd, kI = S::kInter;
    auto rms_norm = [&](const std::vector<double>& x, const std::vector<float>& g) {
        std::vector<double> y(x.size());
        for (int t = 0; t < kT; ++t) {
            double ss = 0;
            for (int i = 0; i < kD; ++i) ss += x[std::size_t(t) * kD + i] * x[std::size_t(t) * kD + i];
            const double r = 1.0 / std::sqrt(ss / kD + S::kEps);
            for (int i = 0; i < kD; ++i) y[std::size_t(t) * kD + i] = x[std::size_t(t) * kD + i] * r * g[i];
        }
        return y;
    };
    auto matmul = [&](const std::vector<double>& a, const std::vector<float>& w, int m, int kk, int n) {
        std::vector<double> c(std::size_t(m) * n, 0.0);
        for (int i = 0; i < m; ++i) {
            for (int p = 0; p < kk; ++p) {
                const double av = a[std::size_t(i) * kk + p];
                const float* wr = w.data() + std::size_t(p) * n;
                double* cr = c.data() + std::size_t(i) * n;
                for (int j = 0; j < n; ++j) cr[j] += av * wr[j];
            }
        }
        return c;
    };
    RefBlock r;
    const std::vector<double> x(in.x.begin(), in.x.end());
    r.xn = rms_norm(x, in.norm1);
    r.qkv = matmul(r.xn, in.w_qkv, kT, kD, S::kQkv);
    auto rope = [&](int heads, int col0) {
        std::vector<double> out(std::size_t(kT) * heads * kHd);
        const int half = kHd / 2;
        for (int t = 0; t < kT; ++t) {
            for (int h = 0; h < heads; ++h) {
                for (int i = 0; i < half; ++i) {
                    const double x0 = r.qkv[std::size_t(t) * S::kQkv + col0 + h * kHd + i];
                    const double x1 = r.qkv[std::size_t(t) * S::kQkv + col0 + h * kHd + i + half];
                    const double c = in.cos_table[std::size_t(t) * half + i],
                                 s = in.sin_table[std::size_t(t) * half + i];
                    out[std::size_t(t) * heads * kHd + h * kHd + i] = x0 * c - x1 * s;
                    out[std::size_t(t) * heads * kHd + h * kHd + i + half] = x1 * c + x0 * s;
                }
            }
        }
        return out;
    };
    r.q = rope(kH, 0);
    r.k = rope(kKv, kQ);
    r.scores.assign(std::size_t(kH) * kT * kT, 0.0);
    r.probs.assign(r.scores.size(), 0.0);
    r.attn.assign(std::size_t(kT) * kQ, 0.0);
    const double scale = 1.0 / std::sqrt(double(kHd));
    for (int h = 0; h < kH; ++h) {
        const int g = h / (kH / kKv);
        for (int s = 0; s < kT; ++s) {
            double* sc = r.scores.data() + (std::size_t(h) * kT + s) * kT;
            for (int j = 0; j < kT; ++j) {
                double d = 0;
                for (int e = 0; e < kHd; ++e)
                    d += r.q[std::size_t(s) * kQ + h * kHd + e] * r.k[std::size_t(j) * kK + g * kHd + e];
                sc[j] = d;
            }
            double m = -INFINITY;
            for (int j = 0; j <= s; ++j) m = std::max(m, sc[j] * scale);
            double sum = 0;
            double* pr = r.probs.data() + (std::size_t(h) * kT + s) * kT;
            for (int j = 0; j <= s; ++j) sum += pr[j] = std::exp(sc[j] * scale - m);
            for (int j = 0; j <= s; ++j) pr[j] /= sum;
            for (int e = 0; e < kHd; ++e) {
                double o = 0;
                for (int j = 0; j <= s; ++j) o += pr[j] * r.qkv[std::size_t(j) * S::kQkv + kQ + kK + g * kHd + e];
                r.attn[std::size_t(s) * kQ + h * kHd + e] = o;
            }
        }
    }
    const auto o = matmul(r.attn, in.w_o, kT, kQ, kD);
    r.h.resize(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r.h[i] = x[i] + o[i];
    const auto hn = rms_norm(r.h, in.norm2);
    const auto gu = matmul(hn, in.w_gu, kT, kD, 2 * kI);
    r.act.resize(std::size_t(kT) * kI);
    for (int t = 0; t < kT; ++t) {
        for (int j = 0; j < kI; ++j) {
            const double gt = gu[std::size_t(t) * 2 * kI + j], up = gu[std::size_t(t) * 2 * kI + kI + j];
            r.act[std::size_t(t) * kI + j] = gt / (1.0 + std::exp(-gt)) * up;
        }
    }
    const auto mlp = matmul(r.act, in.w_down, kT, kI, kD);
    r.y.resize(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r.y[i] = r.h[i] + mlp[i];
    return r;
}

template <class Device, class Buffers>
void upload_block(const Device& dev, const Buffers& b, const HostBlock& h) {
    dev.upload(b.x, h.x);
    dev.upload(b.norm1, h.norm1);
    dev.upload(b.w_qkv, h.w_qkv);
    dev.upload(b.w_o, h.w_o);
    dev.upload(b.norm2, h.norm2);
    dev.upload(b.w_gu, h.w_gu);
    dev.upload(b.w_down, h.w_down);
    dev.upload(b.cos_table, h.cos_table);
    dev.upload(b.sin_table, h.sin_table);
}

}  // namespace plgpu_test
