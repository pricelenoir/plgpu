// The pieces of unfused causal attention:
//   scores_h = Q_h · K_hᵀ       bgemm<..., true>   (one batch per query head; GQA picks K/V head h / group)
//   probs    = causal_softmax(scale * scores), each row s keeping columns 0..s
//   out_h    = probs_h · V_h     bgemm<..., false>
#pragma once

#include <plgpu/plgpu.hpp>

#include "gemm.hpp"

#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <string>
#include <type_traits>

namespace plgpu_kernels {

// A batched, strided GEMM: for batch b = program_id(2),
//   C_b = A_b · op(B_{b / group}),  op(B) = B or Bᵀ
// where each operand is a block of a row-major matrix whose origin moves by per-batch row/column strides:
//   A_b at (b * a_row, b * a_col) with leading dimension lda;
//   B_g at (g * b_row, b_col0 + g * b_col) with ldb  (TransB: B_g's rows are op(B)'s columns);
//   C_b at (b * c_row, b * c_col) with ldc.
// m x n x k is one batch's problem size; multiples of BM, BN, BK (checked at dispatch).
struct BgemmArgs {
    plgpu::out<float> c;
    plgpu::in<float> a;
    plgpu::in<float> b;
    plgpu::uniform<int> m;
    plgpu::uniform<int> n;
    plgpu::uniform<int> k;
    plgpu::uniform<int> lda;
    plgpu::uniform<int> ldb;
    plgpu::uniform<int> ldc;
    plgpu::uniform<int> a_row;
    plgpu::uniform<int> a_col;
    plgpu::uniform<int> b_col0;
    plgpu::uniform<int> b_row;
    plgpu::uniform<int> b_col;
    plgpu::uniform<int> c_row;
    plgpu::uniform<int> c_col;
    plgpu::uniform<int> group;
};

template <int BM, int BN, int BK, int Threads, bool TransB>
constexpr void bgemm(plgpu::program<Threads>& t, const BgemmArgs& p) {
    require_whole_blocks<BM, BN, BK>(t, p);
    auto batch = t.program_id(2);
    auto g = batch / p.group;
    auto row0 = t.program_id(1) * BM;
    auto col0 = t.program_id(0) * BN;
    auto a_r = row0 + batch * p.a_row;
    auto a_c = batch * p.a_col;
    auto b_r = g * p.b_row;
    auto b_c = p.b_col0 + g * p.b_col;
    auto acc = t.for_range(0, p.k, BK, t.template zeros<float, BM, BN>(), [&](auto k0, auto acc) {
        auto a = t.template load_block<BM, BK>(p.a, a_r, a_c + k0, p.lda);
        if constexpr (TransB) {
            // op(B)[kk, j] = B[b_r + col0 + j, b_c + k0 + kk]
            auto b = t.template load_block_transposed<BK, BN>(p.b, b_r + col0, b_c + k0, p.ldb);
            return plgpu::dot(a, b, acc);
        } else {
            auto b = t.template load_block<BK, BN>(p.b, b_r + k0, b_c + col0, p.ldb);
            return plgpu::dot(a, b, acc);
        }
    });
    t.store_block(p.c, row0 + batch * p.c_row, col0 + batch * p.c_col, p.ldc, acc);
}

// Q·Kᵀ and P·V for the transformer block's shape: 32x32 blocks, 128 threads.
constexpr void attention_scores(plgpu::program<128>& t, const BgemmArgs& p) { bgemm<32, 32, 32, 128, true>(t, p); }
constexpr void attention_values(plgpu::program<128>& t, const BgemmArgs& p) { bgemm<32, 32, 32, 128, false>(t, p); }

struct CausalSoftmaxArgs {
    plgpu::out<float> y;  // [rows, n]
    plgpu::in<float> x;   // [rows, n]
    plgpu::uniform<int> n;
    plgpu::uniform<float> scale;
};

// Row r (query position s = r mod n): y[r, j] = softmax_j(scale * x[r, j]) over j <= s, and 0 for j > s.
// One program per row; the row is one tile. Precondition n <= MaxRow, checked at dispatch (require).
template <int Threads, int MaxRow>
constexpr void causal_softmax_row(plgpu::program<Threads>& t, const CausalSoftmaxArgs& p) {
    t.require(p.n <= MaxRow, "n <= the kernel's MaxRow (the row is one tile)");
    auto row = t.program_id();
    auto s = row % p.n;
    auto base = row * p.n;
    auto j = t.template arange<MaxRow>();
    auto x = t.load(p.x, base + j, j <= s, -std::numeric_limits<float>::infinity());
    auto e = plgpu::exp((x - plgpu::max(x)) * p.scale);  // scale > 0, so max(scale * x) = scale * max(x)
    t.store(p.y, base + j, e / plgpu::sum(e), j < p.n);
}

constexpr void causal_softmax_256(plgpu::program<256>& t, const CausalSoftmaxArgs& p) {
    causal_softmax_row<256, 256>(t, p);
}
constexpr void causal_softmax_1024(plgpu::program<256>& t, const CausalSoftmaxArgs& p) {
    causal_softmax_row<256, 1024>(t, p);
}
constexpr void causal_softmax_2048(plgpu::program<256>& t, const CausalSoftmaxArgs& p) {
    causal_softmax_row<256, 2048>(t, p);
}

// One causal attention's shape: n tokens, `heads` query heads of head_dim floats, and kv_heads key/value heads, each
// shared by heads / kv_heads query heads. q is [n, heads * head_dim], k is [n, kv_heads * head_dim], and v is at
// columns v_col0.. of [n, ldv].
struct AttentionShape {
    int n, heads, kv_heads, head_dim;
    int ldv, v_col0;

    int ldq() const { return heads * head_dim; }
    int ldk() const { return kv_heads * head_dim; }
    int group() const { return heads / kv_heads; }
    float scale() const { return 1.0f / std::sqrt(float(head_dim)); }
};

// Encode the three dispatches of unfused attention, q, k, v -> out [n, heads * head_dim], into `batch`. Softmax is one
// of the causal_softmax kernels; scores and probs are scratch, [heads, n, n]. Returns the first encoding error, if any.
template <class Batch, class Scores, class Softmax, class Values, class Buffer>
std::expected<void, std::string> encode_unfused_attention(Batch& batch, const Scores& scores_kernel,
                                                          const Softmax& softmax_kernel, const Values& values_kernel,
                                                          const AttentionShape& s, const Buffer& out, const Buffer& q,
                                                          const Buffer& k, const Buffer& v, const Buffer& scores,
                                                          const Buffer& probs) {
    using Groups = typename std::remove_cvref_t<Batch>::Groups;
    const std::size_t heads = std::size_t(s.heads), blocks = std::size_t(s.n / 32);
    // scores_h = q_h · k_{h / group}ᵀ, one batch per query head.
    if (auto e = batch.dispatch(scores_kernel,
                                {.c = scores,
                                 .a = q,
                                 .b = k,
                                 .m = s.n,
                                 .n = s.n,
                                 .k = s.head_dim,
                                 .lda = s.ldq(),
                                 .ldb = s.ldk(),
                                 .ldc = s.n,
                                 .a_row = 0,
                                 .a_col = s.head_dim,
                                 .b_col0 = 0,
                                 .b_row = 0,
                                 .b_col = s.head_dim,
                                 .c_row = s.n,
                                 .c_col = 0,
                                 .group = s.group()},
                                Groups{blocks, blocks, heads});
        !e) {
        return e;
    }
    if (auto e = batch.dispatch(softmax_kernel, {.y = probs, .x = scores, .n = s.n, .scale = s.scale()}, heads * s.n);
        !e) {
        return e;
    }
    // out_h = probs_h · v_{h / group}
    return batch.dispatch(values_kernel,
                          {.c = out,
                           .a = probs,
                           .b = v,
                           .m = s.n,
                           .n = s.head_dim,
                           .k = s.n,
                           .lda = s.n,
                           .ldb = s.ldv,
                           .ldc = s.ldq(),
                           .a_row = s.n,
                           .a_col = 0,
                           .b_col0 = s.v_col0,
                           .b_row = 0,
                           .b_col = s.head_dim,
                           .c_row = 0,
                           .c_col = s.head_dim,
                           .group = s.group()},
                          Groups{std::size_t(s.head_dim / 32), blocks, heads});
}

}  // namespace plgpu_kernels
