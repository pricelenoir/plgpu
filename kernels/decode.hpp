// Decode-step attention kernels: appending this token's k and v to the KV cache, and attention for the one new token
// over the cache.
//
// The KV caches are stored *transposed*, dimension-major: element (position j, dim c) is at c * max_len + j. For a
// fixed dimension, consecutive positions are contiguous, so threads holding consecutive keys load consecutive
// addresses (coalesced). With row-major caches, each thread would walk its own row, 2 KB apart.
//
// Why these shapes: one token's attention is latency-bound, not bandwidth-bound (one program per head took ~55 us at
// cache length 64 *and* 1024). So every program is one simdgroup (its reductions are a single simd_sum/simd_max), the
// scores are spread over many programs, and the loops run to pos + 1 rather than the cache's full length.
#pragma once

#include <plgpu/plgpu.hpp>

#include "precision.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <tuple>
#include <utility>

namespace plgpu_kernels {

inline constexpr int kDecodeMaxLen = 1024;  // KV cache positions
// The head dimension is a template parameter of every kernel here (64 for BlockShape, 128 for Qwen3), compile-time so
// the dot products unroll during tracing.

// Per-head RMSNorm of q and k (Qwen3's QK-norm): y = x * rsqrt(mean(x^2) + eps) * g for each q head (g = q_weight) and
// k head (g = k_weight) of qkv; v heads are copied. One one-simdgroup program per head of qkv, q, k and v heads all
// included: heads + 2 kv_heads programs per token. For a prefill, qkv holds T rows back to back and T times as many
// programs run; the head within its row is the program index modulo heads + 2 kv_heads. It writes a second buffer
// because WebGPU rejects one buffer bound as both read-only and writable storage in a dispatch.
struct QkNormArgs {
    plgpu::out<float> y;        // [q | k | v], like qkv
    plgpu::in<float> qkv;       // the fused projection's output
    plgpu::in<float> q_weight;  // [head_dim]
    plgpu::in<float> k_weight;  // [head_dim]
    plgpu::uniform<int> heads;  // query heads; then kv_heads k heads, then v heads
    plgpu::uniform<int> kv_heads;
    plgpu::uniform<float> eps;
};

template <int HeadDim>
constexpr void qk_norm(plgpu::program<32>& t, const QkNormArgs& p) {
    auto i = t.program_id();                  // the head across all rows
    auto h = i % (p.heads + 2 * p.kv_heads);  // the head within its row
    auto d = t.arange<HeadDim>();
    auto x = t.load(p.qkv, i * HeadDim + d);
    auto rstd = plgpu::rsqrt(plgpu::sum(x * x) / float(HeadDim) + p.eps);
    auto g = plgpu::where(h < p.heads, t.load(p.q_weight, d), t.load(p.k_weight, d));
    t.store(p.y, i * HeadDim + d, plgpu::where(h < p.heads + p.kv_heads, x * rstd * g, x));
}

// Append this step's k (rotated) and v to the transposed caches, at column pos. One thread per v element
// (kv_dim = kv_heads * head_dim of them); the first kv_dim / 2 threads also rotate one K pair (RoPE's rotate_half
// convention, rope.hpp). The other threads compute a K pair too, from in-bounds columns of qkv, but don't store it:
// a masked store is cheaper and simpler than a second kernel.
// P: the caches' precision (half on Metal). All math is f32; values convert at the cache's loads and stores.
template <Precision P = Precision::f32>
struct DecodeAppendArgsT {
    plgpu::out<precision_t<P>> k_cache;  // [kv_dim, max_len], transposed
    plgpu::out<precision_t<P>> v_cache;  // [kv_dim, max_len], transposed
    plgpu::in<float> qkv;                // this step's fused projection: [q | k | v]
    plgpu::in<float> cos_table;          // [max_len, head_dim / 2]
    plgpu::in<float> sin_table;
    plgpu::uniform<int> pos;
    plgpu::uniform<int> k_col;  // column of k in qkv (= heads * head_dim); v follows at k_col + kv_dim
    plgpu::uniform<int> kv_dim;
    plgpu::uniform<int> max_len;
};

template <int HeadDim, Precision P = Precision::f32>
constexpr void decode_append(plgpu::ctx& t, const DecodeAppendArgsT<P>& p) {
    t.require(p.pos < p.max_len, "pos < max_len (the KV cache is full)");
    constexpr int kHalf = HeadDim / 2;
    auto i = t.global_id();
    t.store(p.v_cache, i * p.max_len + p.pos, to_precision<P>(t.load(p.qkv, p.k_col + p.kv_dim + i)));
    auto pair = i % kHalf;
    auto c0 = (i / kHalf) * HeadDim + pair;  // the pair's first dimension within k
    auto x0 = t.load(p.qkv, p.k_col + c0);
    auto x1 = t.load(p.qkv, p.k_col + c0 + kHalf);
    auto c = t.load(p.cos_table, p.pos * kHalf + pair);
    auto s = t.load(p.sin_table, p.pos * kHalf + pair);
    auto rotating = i < p.kv_dim / 2;
    t.store(p.k_cache, c0 * p.max_len + p.pos, to_precision<P>(x0 * c - x1 * s), rotating);
    t.store(p.k_cache, (c0 + kHalf) * p.max_len + p.pos, to_precision<P>(x1 * c + x0 * s), rotating);
}

// GQA (grouped-query attention): kDecodeGroup query heads share each KV head. One program serves a whole group, so
// each K and V row is read once per step, not once per query head: at L = 1024 the caches are 2 MB each, ~10 us of
// DRAM time apiece, and per-head programs read them twice.
inline constexpr int kDecodeGroup = 2;

// scores[h, j] = scale * rope(q_h) . k_j for the group's query heads h and cached positions j <= pos. Grid: (key
// block, KV head); one simdgroup per program, one key per thread, so a program covers 32 keys and the host dispatches
// ceil((pos + 1) / 32) blocks per KV head. Each program rotates its query heads' q straight from the fused qkv output
// (every lane reads the same address, a broadcast), so q needs no RoPE dispatch or buffer. The dot product walks the
// HeadDim / 2 rotated pairs as a runtime loop with an 8-way trace-time-unrolled body: 16 independent K loads per
// iteration, each coalesced across the simdgroup (consecutive keys are contiguous in the transposed cache). A full
// 32-pair unroll exceeded GCC's constexpr operation limit in the WGSL emitter.
inline constexpr int kScoreKeys = 32;
inline constexpr int kScoreUnroll = 8;
inline constexpr float kScoreFloor = -1e30f;  // below any real score: masked lanes' value in a max
template <Precision P = Precision::f32>
struct DecodeScoresArgsT {
    plgpu::out<float> scores;     // [heads, max_len]; only j <= pos is written
    plgpu::out<float> block_max;  // [heads, max_len / 32]: each key block's max score, for decode_values
    plgpu::in<float> qkv;         // q_h at columns h * head_dim ..
    plgpu::in<precision_t<P>> k;  // [kv_heads * head_dim, max_len]: the K cache, transposed
    plgpu::in<float> cos_table;
    plgpu::in<float> sin_table;
    plgpu::uniform<int> pos;
    plgpu::uniform<int> max_len;
    plgpu::uniform<float> scale;
};

template <int HeadDim, Precision P = Precision::f32>
constexpr void decode_scores(plgpu::program<32>& t, const DecodeScoresArgsT<P>& p) {
    static_assert(kDecodeGroup == 2, "decode_scores spells out a group of 2 query heads");
    constexpr int kHalf = HeadDim / 2;
    auto g = t.program_id(1);
    auto kv_row = g * HeadDim;
    auto q_col = g * (kDecodeGroup * HeadDim);                       // the group's first query head
    auto j = t.program_id(0) * kScoreKeys + t.arange<kScoreKeys>();  // < max_len: blocks never pass the cache's end
    auto dots =
        t.for_range(0, kHalf, kScoreUnroll, std::tuple{t.zeros<float, kScoreKeys>(), t.zeros<float, kScoreKeys>()},
                    [&](auto i0, auto a0, auto a1) {
                        for (int u = 0; u < kScoreUnroll; ++u) {
                            auto i = i0 + u;
                            auto c = t.load(p.cos_table, p.pos * kHalf + i);
                            auto s = t.load(p.sin_table, p.pos * kHalf + i);
                            auto k0 = from_precision<P>(t.load(p.k, (kv_row + i) * p.max_len + j));
                            auto k1 = from_precision<P>(t.load(p.k, (kv_row + i + kHalf) * p.max_len + j));
                            auto rotated_dot = [&](int head) {  // rope(q_head) . k over dimensions i and i + half
                                auto q0 = t.load(p.qkv, q_col + head * HeadDim + i);
                                auto q1 = t.load(p.qkv, q_col + head * HeadDim + i + kHalf);
                                return (q0 * c - q1 * s) * k0 + (q1 * c + q0 * s) * k1;
                            };
                            a0 = a0 + rotated_dot(0);
                            a1 = a1 + rotated_dot(1);
                        }
                        return std::tuple{a0, a1};
                    });
    auto a0 = std::get<0>(dots), a1 = std::get<1>(dots);
    auto h0 = g * kDecodeGroup;
    auto live = j <= p.pos;
    auto s0 = a0 * p.scale, s1 = a1 * p.scale;
    t.store(p.scores, h0 * p.max_len + j, s0, live);
    t.store(p.scores, (h0 + 1) * p.max_len + j, s1, live);
    // The block's max per head, so decode_values needn't re-read the rows to find it.
    t.require(p.max_len % kScoreKeys == 0, "max_len % 32 == 0");
    auto blocks = p.max_len / kScoreKeys, b = t.program_id(0);
    t.store(p.block_max, h0 * blocks + b, plgpu::max(plgpu::where(live, s0, kScoreFloor)));
    t.store(p.block_max, (h0 + 1) * blocks + b, plgpu::max(plgpu::where(live, s1, kScoreFloor)));
}

// out[h, d] = sum_j softmax_j(scores[h, j]) * v(j, d) over j <= pos, for the group's query heads h: the softmax fused
// into the weighted sum. Grid: (block of kValueDims dims, KV head); one simdgroup per program.
// Pass 1: each head's row max, from decode_scores' key-block maxima (re-reading both score rows was 27% of the kernel).
// Pass 2: e_h = exp(s_h - max_h), and running sums of e_h and of e_h * v_d. Each V tile is loaded once and used by both
// heads; a scores row is 4 KB at most and stays in cache. Then
// out = (sum e v) / (sum e); no normalized probabilities are ever stored.
// Each pass runs whole tiles unmasked, then one masked tail tile (gemv_rows' structure): a masked load is a select
// per element, and this kernel is bound by per-element work.
// Measured alternatives (L = 1024, V from DRAM; V alone is 10.5 us at 200 GB/s): this shape 21.5 us; masked every tile
// 24.5 us; 4 dims per program 26 us; 256-wide tiles 33-45 us; a one-pass online softmax (running max with rescaling, 12
// tile carries) 55 us.
inline constexpr int kValueDims = 2;
inline constexpr int kValueTile = 128;  // 4 positions per thread per step
template <Precision P = Precision::f32>
struct DecodeValuesArgsT {
    plgpu::out<float> out;        // [heads * head_dim]
    plgpu::in<float> scores;      // [heads, max_len]
    plgpu::in<float> block_max;   // [heads, max_len / 32]: decode_scores' key-block maxima
    plgpu::in<precision_t<P>> v;  // [kv_heads * head_dim, max_len]: the V cache, transposed
    plgpu::uniform<int> pos;
    plgpu::uniform<int> max_len;
};

template <int HeadDim, Precision P = Precision::f32>
constexpr void decode_values(plgpu::program<32>& t, const DecodeValuesArgsT<P>& p) {
    constexpr int kG = kDecodeGroup, kDims = kValueDims, kT = kValueTile;
    static_assert(kG == 2, "decode_values spells out a group of 2 query heads");
    auto g = t.program_id(1);
    auto d0 = t.program_id(0) * kDims;
    auto row = [&](int head) { return (g * kG + head) * p.max_len; };  // the query head's scores row
    auto n = p.pos + 1;
    auto whole = n / kT * kT;
    // A scores tile at positions j, masked (fill) only in the tail.
    auto score = [&](int head, const plgpu::value& j, const plgpu::value* ok, float fill) {
        return ok ? t.load(p.scores, row(head) + j, *ok, fill) : t.load(p.scores, row(head) + j);
    };

    // Each head's row max from decode_scores' key-block maxima: ceil(n / 32) values, one tile at max_len <= 1024,
    // instead of a pass over both score rows.
    auto blocks = p.max_len / kScoreKeys, used = (n + kScoreKeys - 1) / kScoreKeys;
    auto block_max = [&](int head, const plgpu::value& b) {
        return t.load(p.block_max, (g * kG + head) * blocks + b, b < used, kScoreFloor);
    };
    auto rm =
        t.for_range(0, used, kScoreKeys, std::tuple{t.full<kScoreKeys>(kScoreFloor), t.full<kScoreKeys>(kScoreFloor)},
                    [&](auto off, auto m0, auto m1) {
                        auto b = off + t.arange<kScoreKeys>();
                        return std::tuple{plgpu::max(m0, block_max(0, b)), plgpu::max(m1, block_max(1, b))};
                    });
    const plgpu::value m[kG] = {plgpu::max(std::get<0>(rm)), plgpu::max(std::get<1>(rm))};

    // Carries: [0, kG) each head's sum of e; kG + head * kDims + d: head's weighted sum for dimension d0 + d.
    constexpr int kCarries = kG + kG * kDims;
    auto init = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return std::tuple{((void)I, t.zeros<float, kT>())...};
    }(std::make_index_sequence<kCarries>{});
    auto sum_step = [&](const plgpu::value& off, bool masked, const auto& c) {
        auto j = off + t.arange<kT>();
        auto in_range = j < n;
        const plgpu::value* ok = masked ? &in_range : nullptr;
        auto e = [&](int head) {
            auto x = plgpu::exp(score(head, j, ok, 0.0f) - m[head]);
            return masked ? plgpu::where(in_range, x, 0.0f) : x;
        };
        const plgpu::value es[kG] = {e(0), e(1)};
        // Each V tile is loaded once and used by both heads.
        const auto vs = [&]<std::size_t... D>(std::index_sequence<D...>) {
            auto index = [&](int d) { return (g * HeadDim + d0 + d) * p.max_len + j; };
            return std::array<plgpu::value, kDims>{
                from_precision<P>(masked ? t.load(p.v, index(int(D)), in_range, 0.0f) : t.load(p.v, index(int(D))))...};
        }(std::make_index_sequence<kDims>{});
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            auto next = [&]<std::size_t C>(std::integral_constant<std::size_t, C>) {
                if constexpr (C < kG) {
                    return std::get<C>(c) + es[C];
                } else {
                    return std::get<C>(c) + es[(C - kG) / kDims] * vs[(C - kG) % kDims];
                }
            };
            return std::tuple{next(std::integral_constant<std::size_t, I>{})...};
        }(std::make_index_sequence<kCarries>{});
    };
    auto sums =
        t.for_range(0, whole, kT, init, [&](auto off, auto... c) { return sum_step(off, false, std::tuple{c...}); });
    sums = t.for_range(whole, n, kT, sums, [&](auto off, auto... c) { return sum_step(off, true, std::tuple{c...}); });

    const plgpu::value inv[kG] = {1.0f / plgpu::sum(std::get<0>(sums)), 1.0f / plgpu::sum(std::get<1>(sums))};
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (t.store(p.out, (g * kG + int(I) / kDims) * HeadDim + d0 + int(I) % kDims,
                 plgpu::sum(std::get<kG + I>(sums)) * inv[I / kDims]),
         ...);
    }(std::make_index_sequence<kG * kDims>{});
}

}  // namespace plgpu_kernels
