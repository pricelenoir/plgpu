// rope: rotary position embedding (Su et al., "RoFormer", arXiv 2104.09864), in the half-split "rotate_half"
// convention used by Llama and Qwen in Hugging Face transformers. For token s, head h and pair i < half:
//
//   x0 = x[s, h, i]      x1 = x[s, h, i + half]
//   y[s, h, i]        = x0 * cos(s, i) - x1 * sin(s, i)
//   y[s, h, i + half] = x1 * cos(s, i) + x0 * sin(s, i)
//
// where cos/sin(s, i) = cos/sin(s * theta^(-2i / head_dim)) come from host-built tables [S, half], the usual
// "rope cache". The input is read from columns [col0, col0 + heads * head_dim) of a row-major [S, ld_in] matrix
// (the fused QKV output), so the same kernel rotates q and k. One thread per (token, head, pair).
// pos0 / out_row0 shift the table row and the output row, for decode: rotate at position p and append straight into the
// KV cache. ld_row / ld_col place the output, so the K cache can be stored transposed (dimension-major), which makes
// the decode attention loads contiguous.
#pragma once

#include <plgpu/plgpu.hpp>

#include "precision.hpp"

#include <cmath>
#include <vector>

namespace plgpu_kernels {

// P: the output's precision (the prefill's flash attention reads half q and k on Metal).
template <Precision P = Precision::f32>
struct RopeArgsT {
    plgpu::out<precision_t<P>> y;  // [S, heads * head_dim]
    plgpu::in<float> x;            // [S, ld_in]; this kernel reads columns col0 ..
    plgpu::in<float> cos_table;    // [S, head_dim / 2]
    plgpu::in<float> sin_table;    // [S, head_dim / 2]
    plgpu::uniform<int> heads;
    plgpu::uniform<int> half_dim;  // head_dim / 2
    plgpu::uniform<int> ld_in;
    plgpu::uniform<int> col0;
    plgpu::uniform<int> pos0;      // position of input row 0: cos/sin table row = s + pos0 (decode: the step)
    plgpu::uniform<int> out_row0;  // output row of input row 0 (decode: append into the KV cache at the step)
    plgpu::uniform<int> ld_row;    // output element (row, col) is at row * ld_row + col * ld_col:
    plgpu::uniform<int> ld_col;    //   row-major: (heads * head_dim, 1); the decode K cache, transposed: (1, max_len)
};
using RopeArgs = RopeArgsT<>;

template <Precision P>
constexpr void rope_body(plgpu::ctx& t, const RopeArgsT<P>& p) {
    auto gid = t.global_id();
    auto per_token = p.heads * p.half_dim;
    auto s = gid / per_token;
    auto rem = gid % per_token;
    auto h = rem / p.half_dim;
    auto i = rem % p.half_dim;
    auto head_dim = p.half_dim * 2;
    auto in0 = s * p.ld_in + p.col0 + h * head_dim + i;
    auto x0 = t.load(p.x, in0);
    auto x1 = t.load(p.x, in0 + p.half_dim);
    auto c = t.load(p.cos_table, (s + p.pos0) * p.half_dim + i);
    auto sn = t.load(p.sin_table, (s + p.pos0) * p.half_dim + i);
    auto out_row = (s + p.out_row0) * p.ld_row;
    auto col = h * head_dim + i;
    t.store(p.y, out_row + col * p.ld_col, to_precision<P>(x0 * c - x1 * sn));
    t.store(p.y, out_row + (col + p.half_dim) * p.ld_col, to_precision<P>(x1 * c + x0 * sn));
}

constexpr void rope(plgpu::ctx& t, const RopeArgs& p) { rope_body(t, p); }
// Half output (not WGSL), for the prefill's attention inputs.
constexpr void rope_half(plgpu::ctx& t, const RopeArgsT<Precision::f16>& p) { rope_body(t, p); }

// Each pair's rotation per position, in radians: theta^(-2i / head_dim).
inline std::vector<double> rope_frequencies(double theta, int head_dim) {
    std::vector<double> f;
    for (int i = 0; i < head_dim / 2; ++i) f.push_back(std::pow(theta, -2.0 * i / head_dim));
    return f;
}

// The host-built tables, [positions, head_dim / 2] each: angle(s, i) = s * frequencies[i].
struct RopeTables {
    std::vector<float> cos, sin;
};
inline RopeTables rope_tables(const std::vector<double>& frequencies, int positions) {
    RopeTables t;
    for (int s = 0; s < positions; ++s) {
        for (double f : frequencies) {
            t.cos.push_back(float(std::cos(s * f)));
            t.sin.push_back(float(std::sin(s * f)));
        }
    }
    return t;
}
inline RopeTables rope_tables(double theta, int head_dim, int positions) {
    return rope_tables(rope_frequencies(theta, head_dim), positions);
}

}  // namespace plgpu_kernels
