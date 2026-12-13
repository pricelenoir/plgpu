// A pre-norm decoder block (Llama/Qwen style) as 14 plgpu dispatches in one submission:
//
//   xn = rms_norm(x)                   qkv = xn · Wqkv              q, k = rope(qkv)
//   scores_h = q_h · k_hᵀ              probs = causal_softmax(scores / sqrt(64))      attn_h = probs_h · v_h
//   h = x + attn · Wo                  hn = rms_norm(h)             gu = hn · Wgate_up
//   act = silu(gate) * up              y = h + act · Wdown
//
// Written once, as a template over the runtime: the same encode_block() runs on Metal (metal_runtime) and on
// WebGPU (webgpu_runtime), whose Device, Batch, Kernel and TypedBuffer have the same shape.
// Attention is unfused.
#pragma once

#include "add.hpp"
#include "attention.hpp"
#include "flash_attention.hpp"
#include "gemm.hpp"
#include "load.hpp"
#include "rms_norm.hpp"
#include "rope.hpp"
#include "silu_mul.hpp"

#include <cmath>
#include <expected>
#include <string>

namespace plgpu_kernels {

// Qwen3-0.6B-like widths (no q/k norm, no bias, float32), and a 256-token prefill.
struct BlockShape {
    static constexpr int kTokens = 256;  // S
    static constexpr int kModel = 1024;  // d
    static constexpr int kHeads = 16;    // query heads
    static constexpr int kKvHeads = 8;   // key/value heads (GQA: 2 query heads share one)
    static constexpr int kHeadDim = 64;
    static constexpr int kInter = 3072;                              // MLP width
    static constexpr int kQkv = (kHeads + 2 * kKvHeads) * kHeadDim;  // 2048: [q | k | v]
    static constexpr float kEps = 1e-6f;
    static constexpr bool kQkNorm = false;  // Qwen3's per-head q/k RMSNorm (decode path only)
    // v is the last columns of qkv.
    static constexpr AttentionShape kAttention{kTokens,  kHeads,       kKvHeads,
                                               kHeadDim, /*ldv=*/kQkv, /*v_col0=*/(kHeads + kKvHeads) * kHeadDim};
};

// One configuration for all four block GEMMs. Gate/up alone is faster with 64x64x32x128, but inside the block it
// measures no faster, so the block keeps one kernel.
inline constexpr auto kBlockGemm = gemm<64, 64, 16, 256>;

// The kernels the block uses, as compiled by one runtime (KernelT = metal_runtime::Kernel or webgpu_runtime::Kernel).
template <template <auto> class KernelT>
struct BlockKernels {
    KernelT<rms_norm> norm;
    KernelT<kBlockGemm> gemm;
    KernelT<rope> rotary;
    KernelT<attention_scores> scores;
    KernelT<causal_softmax_256> softmax;
    KernelT<attention_values> values;
    KernelT<add> residual;
    KernelT<silu_mul> silu;
};

template <template <auto> class KernelT, class Device>
std::expected<BlockKernels<KernelT>, std::string> load_block_kernels(const Device& dev) {
    return gather<BlockKernels<KernelT>>(dev.template load<rms_norm>(), dev.template load<kBlockGemm>(),
                                         dev.template load<rope>(), dev.template load<attention_scores>(),
                                         dev.template load<causal_softmax_256>(), dev.template load<attention_values>(),
                                         dev.template load<add>(), dev.template load<silu_mul>());
}

// Every buffer the block reads or writes. Buffer = the runtime's TypedBuffer<float>.
template <class Buffer>
struct BlockBuffers {
    Buffer x, xn, qkv, q, k, scores, probs, attn, o, h, hn, gu, act, mlp, y;  // activations
    Buffer norm1, w_qkv, w_o, norm2, w_gu, w_down, cos_table, sin_table;      // weights and tables
};

template <class Device>
auto make_block_buffers(const Device& dev) {
    using S = BlockShape;
    constexpr std::size_t kT = S::kTokens;
    auto f = [&](std::size_t n) { return dev.template buffer<float>(n); };
    using Buffer = decltype(f(1));
    return BlockBuffers<Buffer>{f(kT * S::kModel),
                                f(kT * S::kModel),
                                f(kT * S::kQkv),
                                f(kT * S::kHeads * S::kHeadDim),
                                f(kT * S::kKvHeads * S::kHeadDim),
                                f(std::size_t(S::kHeads) * kT * kT),
                                f(std::size_t(S::kHeads) * kT * kT),
                                f(kT * S::kHeads * S::kHeadDim),
                                f(kT * S::kModel),
                                f(kT * S::kModel),
                                f(kT * S::kModel),
                                f(kT * 2 * S::kInter),
                                f(kT * S::kInter),
                                f(kT * S::kModel),
                                f(kT * S::kModel),
                                f(S::kModel),
                                f(std::size_t(S::kModel) * S::kQkv),
                                f(std::size_t(S::kHeads) * S::kHeadDim * S::kModel),
                                f(S::kModel),
                                f(std::size_t(S::kModel) * 2 * S::kInter),
                                f(std::size_t(S::kInter) * S::kModel),
                                f(kT * S::kHeadDim / 2),
                                f(kT * S::kHeadDim / 2)};
}

// Encode the whole block into `batch` (one submission), with `attention(step)` encoding q, k, v -> b.attn.
// Returns the first encoding error, if any.
template <class Batch, class Kernels, class Buffers, class Attention>
std::expected<void, std::string> encode_block_with(Batch& batch, const Kernels& k, const Buffers& b,
                                                   Attention&& attention) {
    using S = BlockShape;
    using Groups = typename std::remove_cvref_t<decltype(batch)>::Groups;
    constexpr int kT = S::kTokens, kD = S::kModel, kH = S::kHeads, kKv = S::kKvHeads, kHd = S::kHeadDim;
    constexpr int kQ = kH * kHd;
    auto gemm_grid = [](int m, int n) { return Groups{std::size_t(n / 64), std::size_t(m / 64), 1}; };
    std::expected<void, std::string> r;
    auto step = [&](std::expected<void, std::string> e) {
        if (r && !e) r = std::move(e);
    };

    step(batch.dispatch(k.norm, {.y = b.xn, .x = b.x, .weight = b.norm1, .n = kD, .eps = S::kEps}, kT));
    step(batch.dispatch(k.gemm, {.c = b.qkv, .a = b.xn, .b = b.w_qkv, .m = kT, .n = S::kQkv, .k = kD},
                        gemm_grid(kT, S::kQkv)));
    // Rotate `heads` heads from column col0 of qkv into y, row-major.
    auto rotary = [&](const auto& y, int heads, int col0) {
        step(batch.dispatch(k.rotary,
                            {.y = y,
                             .x = b.qkv,
                             .cos_table = b.cos_table,
                             .sin_table = b.sin_table,
                             .heads = heads,
                             .half_dim = kHd / 2,
                             .ld_in = S::kQkv,
                             .col0 = col0,
                             .pos0 = 0,
                             .out_row0 = 0,
                             .ld_row = heads * kHd,
                             .ld_col = 1},
                            std::size_t(kT) * heads * kHd / 2));
    };
    rotary(b.q, kH, 0);
    rotary(b.k, kKv, kQ);
    attention(step);
    step(batch.dispatch(k.gemm, {.c = b.o, .a = b.attn, .b = b.w_o, .m = kT, .n = kD, .k = kQ}, gemm_grid(kT, kD)));
    step(batch.dispatch(k.residual, {.y = b.h, .a = b.x, .b = b.o}, std::size_t(kT) * kD));
    step(batch.dispatch(k.norm, {.y = b.hn, .x = b.h, .weight = b.norm2, .n = kD, .eps = S::kEps}, kT));
    step(batch.dispatch(k.gemm, {.c = b.gu, .a = b.hn, .b = b.w_gu, .m = kT, .n = 2 * S::kInter, .k = kD},
                        gemm_grid(kT, 2 * S::kInter)));
    step(batch.dispatch(k.silu, {.act = b.act, .gate_up = b.gu, .n = kT, .inter = S::kInter},
                        std::size_t(kT) * S::kInter));
    step(batch.dispatch(k.gemm, {.c = b.mlp, .a = b.act, .b = b.w_down, .m = kT, .n = kD, .k = S::kInter},
                        gemm_grid(kT, kD)));
    step(batch.dispatch(k.residual, {.y = b.y, .a = b.h, .b = b.mlp}, std::size_t(kT) * kD));
    return r;
}

// The block with unfused attention: scores, causal softmax, values. Runs on Metal and WebGPU.
template <class Batch, class Kernels, class Buffers>
std::expected<void, std::string> encode_block(Batch& batch, const Kernels& k, const Buffers& b) {
    using S = BlockShape;
    return encode_block_with(batch, k, b, [&](auto& step) {
        step(encode_unfused_attention(batch, k.scores, k.softmax, k.values, S::kAttention, b.attn, b.q, b.k, b.qkv,
                                      b.scores, b.probs));
    });
}

// The block with flash attention: one dispatch instead of three. Runs on Metal and on WebGPU (WGSL's rows layout).
template <class Batch, class Kernels, class Buffers, class FlashKernel>
std::expected<void, std::string> encode_block_flash(Batch& batch, const Kernels& k, const Buffers& b,
                                                    const FlashKernel& flash) {
    using S = BlockShape;
    using Groups = typename std::remove_cvref_t<decltype(batch)>::Groups;
    return encode_block_with(batch, k, b, [&](auto& step) {
        step(batch.dispatch(flash, flash_args(S::kAttention, b.attn, b.q, b.k, b.qkv),
                            Groups{std::size_t(S::kTokens / kFlashQueries), std::size_t(S::kHeads), 1}));
    });
}

}  // namespace plgpu_kernels
