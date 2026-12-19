// flash_attention: causal attention in one kernel (Dao et al., "FlashAttention", arXiv 2205.14135).
//
// One program per (block of BQ queries, head). It walks the key/value blocks up to its last query (causal), keeping
// per query row a running max m, a running sum l and an output accumulator O:
//   s     = q · kᵀ * scale, masked to keys <= query          (a dot, then elementwise math on its result)
//   m_new = max(m, row_max(s));   p = exp(s - m_new)
//   l     = l * exp(m - m_new) + row_sum(p)
//   O     = O * exp(m - m_new) + p · v                       (p feeds a second dot)
// and writes O / l at the end. The S x S score matrix never touches memory.
//
// The emitter picks the layouts: q, kᵀ and v are staged; the dot results are simdgroup fragments, converted to the rows
// layout for the elementwise math; p is converted back to staged for p · v; m, l are column vectors (one per-thread
// value per row); O lives in the rows layout. That's the MSL plan; WGSL keeps every 2-D tile in one rows layout. When
// BQ = 8 x simdgroups (each simdgroup owns 8 query rows), the rows layout is the fragments' own registers: no
// threadgroup round trips for the scores, and p feeds p · v straight from registers.
#pragma once

#include <plgpu/plgpu.hpp>

#include "attention.hpp"
#include "precision.hpp"

#include <limits>
#include <tuple>

namespace plgpu_kernels {

// P: q, k and v's precision. Half makes staging and fragments half the size; the softmax and accumulation stay in
// float.
template <Precision P = Precision::f32>
struct FlashArgsT {
    plgpu::out<precision_t<P>> out;  // [S, heads * HD]: half too when P is (the o GEMM's input)
    plgpu::in<precision_t<P>> q;     // [S, ldq]: head h at columns h * HD
    plgpu::in<precision_t<P>> k;     // [S, ldk]: kv head g at columns g * HD
    plgpu::in<precision_t<P>> v;     // [S, ldv]: kv head g at columns v_col0 + g * HD
    plgpu::uniform<int> ldq;
    plgpu::uniform<int> ldk;
    plgpu::uniform<int> ldv;
    plgpu::uniform<int> ldo;
    plgpu::uniform<int> v_col0;
    plgpu::uniform<int> group;  // query heads per kv head (GQA)
    plgpu::uniform<float> scale;
};
using FlashArgs = FlashArgsT<>;

template <Precision P = Precision::f32>
FlashArgsT<P> flash_args(const AttentionShape& s, plgpu::out<precision_t<P>> out, plgpu::in<precision_t<P>> q,
                         plgpu::in<precision_t<P>> k, plgpu::in<precision_t<P>> v) {
    return {.out = out,
            .q = q,
            .k = k,
            .v = v,
            .ldq = s.ldq(),
            .ldk = s.ldk(),
            .ldv = s.ldv,
            .ldo = s.ldq(),
            .v_col0 = s.v_col0,
            .group = s.group(),
            .scale = s.scale()};
}

// Prob: the precision of the probabilities in p . v. Halves let CUDA run that product on its tensor cores.
template <int BQ, int BK, int HD, int T, Precision Prob = Precision::f32, Precision P>
constexpr void flash_attention_block(plgpu::program<T>& t, const FlashArgsT<P>& p) {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    // Rows that start at multiples of 8 values let CUDA copy blocks of halves 16 bytes at a time.
    t.require(p.ldq % 8 == 0, "ldq is a multiple of 8");
    t.require(p.ldk % 8 == 0, "ldk is a multiple of 8");
    t.require(p.ldv % 8 == 0, "ldv is a multiple of 8");
    t.require(p.v_col0 % 8 == 0, "v_col0 is a multiple of 8");
    auto q0 = t.program_id(0) * BQ;
    auto head = t.program_id(1);
    auto g = head / p.group;
    auto q = t.template load_block<BQ, HD>(p.q, q0, head * HD, p.ldq);
    auto k_col = g * HD, v_col = p.v_col0 + g * HD;  // outside the loop, so the K and V staging copies fuse
    auto init =
        std::tuple{t.template full<BQ, 1>(kNegInf), t.template full<BQ, 1>(0.0f), t.template zeros<float, BQ, HD>()};
    auto [m, l, o] = t.for_range(0, q0 + BQ, BK, init, [&](auto k0, auto m, auto l, auto o) {
        // K and V are loaded together so the emitter stages them in one copy loop, between one pair of barriers.
        auto kt = t.template load_block_transposed<HD, BK>(p.k, k0, k_col, p.ldk);
        auto v = t.template load_block<BK, HD>(p.v, k0, v_col, p.ldv);
        auto s = plgpu::dot(q, kt, t.template zeros<float, BQ, BK>());
        auto causal = k0 + t.template col_index<BQ, BK>() <= q0 + t.template row_index<BQ, BK>();
        auto sc = plgpu::where(causal, s * p.scale, kNegInf);
        auto m_new = plgpu::max(m, plgpu::row_max(sc));
        auto pr = plgpu::exp(sc - m_new);
        auto alpha = plgpu::exp(m - m_new);
        return std::tuple{m_new, l * alpha + plgpu::row_sum(pr),
                          o * alpha + plgpu::dot(to_precision<Prob>(pr), v, t.template zeros<float, BQ, HD>())};
    });
    t.store_block(p.out, q0, head * HD, p.ldo, to_precision<P>(o / l));
}

// The default, the fastest on Metal: 64 queries x 32 keys per step, head size 64, 256 threads (8 simdgroups, 8 query
// rows each, so the register path applies), exactly 32 KB of threadgroup memory.
inline constexpr int kFlashQueries = 64;
constexpr void flash_attention(plgpu::program<256>& t, const FlashArgs& p) {
    flash_attention_block<kFlashQueries, 32, 64, 256>(t, p);
}

// WebGPU's default at head dim 64. In WGSL, the default above declares ~42 KB of workgroup memory (WGSL also stages p
// for p · v), past the 32 KB limit the emitters enforce. 64 queries x 16 keys (29.9 KB) is the fastest within the
// limit. Same kFlashQueries, so dispatch grids don't change.
constexpr void flash_attention_webgpu(plgpu::program<256>& t, const FlashArgs& p) {
    flash_attention_block<kFlashQueries, 16, 64, 256>(t, p);
}

// Head dim 128 (Qwen3's prefill). The best configuration differs per backend, so it's a parameter; prefill_block.hpp's
// PrefillConfigs hold the choices.
template <int BQ, int BK, int T, Precision P, Precision Prob = Precision::f32>
constexpr void flash_attention_hd128(plgpu::program<T>& t, const FlashArgsT<P>& p) {
    flash_attention_block<BQ, BK, 128, T, Prob>(t, p);
}

// Other configurations, for the sweeps. 32x16x256 and 16x32x128 convert layouts through threadgroup memory;
// 32x16x128, 64x16x256 and 32x32x128 meet the register-path condition (BQ = 8 x simdgroups). Each fits in 32 KB of
// threadgroup memory.
constexpr void flash_attention_32_16_256(plgpu::program<256>& t, const FlashArgs& p) {
    flash_attention_block<32, 16, 64, 256>(t, p);
}
constexpr void flash_attention_16_32_128(plgpu::program<128>& t, const FlashArgs& p) {
    flash_attention_block<16, 32, 64, 128>(t, p);
}
constexpr void flash_attention_32_16_128(plgpu::program<128>& t, const FlashArgs& p) {
    flash_attention_block<32, 16, 64, 128>(t, p);
}
constexpr void flash_attention_64_16_256(plgpu::program<256>& t, const FlashArgs& p) {
    flash_attention_block<64, 16, 64, 256>(t, p);
}
constexpr void flash_attention_32_32_128(plgpu::program<128>& t, const FlashArgs& p) {
    flash_attention_block<32, 32, 64, 128>(t, p);
}

}  // namespace plgpu_kernels
