// Prefill: a whole prompt through a QK-norm decoder (Qwen3) as GEMMs and flash attention, in one submission, filling
// the decode path's KV caches and token buffer so generation continues with encode_token.
//
// A prompt of P tokens runs as T = round_up(P, 64) rows; rows P..T-1 repeat the last token. Per layer:
//   dequant_weights x4: the layer's quantized matrices into f32 or half scratch (half on Metal; a GEMM
//                      that dequantizes while staging measured slower than half scratch)
//   xn = rms_norm(x)                       (weight of ones: the norm weight is folded into Wqkv)
//   qkv = xn · Wqkvᵀ                       qkv_normed = qk_norm(qkv)
//   q = rope(q); k = rope(k), row-major and into the transposed K cache; v into the transposed V cache
//   attn = flash_attention(q, k, v)        h = x + attn · Woᵀ   (half q, k, v on Metal)
//   hn = rms_norm(h)                       act = swiglu(hn · Wguᵀ)  (gate/up rows interleaved)
//   y = h + act · Wdownᵀ
// Then the last prompt row goes through the decode path's lm_head and argmax into tokens[P].
#pragma once

#include "add.hpp"
#include "attention.hpp"
#include "decode_block.hpp"
#include "flash_attention.hpp"
#include "gemm.hpp"
#include "rms_norm.hpp"
#include "rope.hpp"
#include "silu_mul.hpp"

#include <cmath>
#include <expected>
#include <string>
#include <type_traits>
#include <vector>

namespace plgpu_kernels {

inline constexpr int kPrefillRows = 64;  // the prompt is padded to whole GEMM row blocks
constexpr int prefill_rows(int tokens) { return (tokens + kPrefillRows - 1) / kPrefillRows * kPrefillRows; }
inline constexpr int kDequantWeightsBlock = 2048;  // weights per program: one chunk of 8 per thread

// W in format F -> precision P, elementwise over the flat [n, k] index (q4_gemm.hpp's dequant_q4, for every format).
template <Format F, Precision P>
struct DequantArgs {
    plgpu::out<precision_t<P>> wf;  // [count]
    plgpu::in<storage_t<F>> w;
    plgpu::in<float> scales;  // q8/q4 only
    plgpu::uniform<int> count;
};

template <Format F, Precision P>
constexpr void dequant_weights(plgpu::program<256, 8>& t, const DequantArgs<F, P>& p) {
    auto i = t.program_id() * kDequantWeightsBlock + t.arange<kDequantWeightsBlock>();
    auto ok = i < p.count;
    t.store(p.wf, i, plgpu::cast<precision_t<P>>(dequant<F>(t, p, i, &ok)), ok);
}

// y[c * ld_out + s] = x[s * ld_in + col0 + c] for s < rows, c < cols: rows of x into a transposed (dimension-major)
// cache. One thread per element.
template <Precision P = Precision::f32>
struct CacheStoreArgsT {
    plgpu::out<precision_t<P>> y;  // a KV cache, precision P
    plgpu::in<float> x;
    plgpu::uniform<int> ld_in;
    plgpu::uniform<int> col0;
    plgpu::uniform<int> cols;
    plgpu::uniform<int> ld_out;
};

template <Precision P>
constexpr void cache_store(plgpu::ctx& t, const CacheStoreArgsT<P>& p) {
    auto i = t.global_id();
    auto s = i / p.cols, c = i % p.cols;
    t.store(p.y, c * p.ld_out + s, to_precision<P>(t.load(p.x, s * p.ld_in + p.col0 + c)));
}

// act[i] = silu(gu[2i]) * gu[2i + 1]: SwiGLU over gate/up rows interleaved at load time (interleave_gate_up). Row r of
// act (inter wide) reads row r of gu (2 * inter wide), so the flat indices line up.
template <Precision P>
struct SwigluArgs {
    plgpu::out<precision_t<P>> act;  // the down GEMM's input, precision P
    plgpu::in<float> gu;
};

template <Precision P>
constexpr void swiglu_interleaved(plgpu::ctx& t, const SwigluArgs<P>& p) {
    auto i = t.global_id();
    auto g = t.load(p.gu, 2 * i);
    t.store(p.act, i, to_precision<P>(silu(g) * t.load(p.gu, 2 * i + 1)));
}

// y[s * cols + c] = x[s * ld_in + col0 + c] in half: columns of a row-major matrix, as a half matrix (the prefill's V
// for half flash attention). One thread per element.
struct HalfColumnsArgs {
    plgpu::out<plgpu::half> y;
    plgpu::in<float> x;
    plgpu::uniform<int> ld_in;
    plgpu::uniform<int> col0;
    plgpu::uniform<int> cols;
};

constexpr void half_columns(plgpu::ctx& t, const HalfColumnsArgs& p) {
    auto i = t.global_id();
    t.store(p.y, i, plgpu::cast<plgpu::half>(t.load(p.x, i / p.cols * p.ld_in + p.col0 + i % p.cols)));
}

// y[i] = x[offset + i]: one row out of a matrix.
struct CopyRowArgs {
    plgpu::out<float> y;
    plgpu::in<float> x;
    plgpu::uniform<int> offset;
};

constexpr void copy_row(plgpu::ctx& t, const CopyRowArgs& p) {
    auto i = t.global_id();
    t.store(p.y, i, t.load(p.x, p.offset + i));
}

// C = A · Wᵀ for the four projections (W is [out, in], as the decode GEMVs store it), in 64x64 blocks. BK and threads
// come from PrefillConfig.
template <int BK, int T, Precision P>
constexpr void prefill_gemm(plgpu::program<T>& t, const GemmWtArgs<P>& p) {
    gemm_wt<64, 64, BK, T, P>(t, p);
}

// A prefill's per-backend choices, all measured:
// - precision: of the weight scratch, the GEMMs' activation inputs and flash attention's q, k, v and output. Half on
//   Metal (-6 to -13% GEMM time, ~2e-4 relative error from rounding q4/q8 weights, bf16 converts exactly; half q, k, v:
//   flash attention 35% faster, the prompt 2.4-2.8%; half GEMM inputs: the prompt 4-6%); f32 on WebGPU, whose emitter
//   has no half.
// - flash attention's queries x keys per step and threads: Metal's 32x16x128 keeps the register path (BQ = 8 x
//   simdgroups); every smaller configuration was 9-300% slower there. WebGPU's 16x16x256 gives each thread 8 of a row's
//   128 output columns instead of 32: 22-25% faster than 32x16x128 there.
// - the GEMMs' k step and threads (64x64 blocks either way): Metal's 16 / 128 (with half A and W, 1-10% faster than 16
//   / 256 at every shape; 128-wide blocks were 12-19% slower on the n = 1024 shapes). On WebGPU, 32 / 128 (a 4x8
//   register tile per thread, half the staging rounds) is 6-21% faster at every shape; 8x8 per thread was 16-149%
//   slower.
// - kv_cache: the KV caches' precision, for the decode step too: half on Metal (decode attention 12-29% faster at
//   position 400), f32 on WebGPU.
struct PrefillConfig {
    Precision precision;
    int flash_queries, flash_keys, flash_threads;
    int gemm_k_step, gemm_threads;
    Precision kv_cache;
};
inline constexpr PrefillConfig kMetalPrefill{Precision::f16, 32, 16, 128, 16, 128, Precision::f16};
inline constexpr PrefillConfig kWebGpuPrefill{Precision::f32, 16, 16, 256, 32, 128, Precision::f32};
// OpenCL: WebGPU's shapes (the same lowering), with half weight scratch, GEMM inputs, flash q/k/v and KV caches, which
// OpenCL C stores with vstore_half.
inline constexpr PrefillConfig kOpenClPrefill{Precision::f16, 16, 16, 256, 32, 128, Precision::f16};

// The prefill's RMSNorm writes the GEMMs' inputs, in precision P.
template <Precision P>
consteval auto prefill_norm() {
    if constexpr (P == Precision::f16) {
        return rms_norm_half;
    } else {
        return rms_norm;
    }
}

template <Precision P>
consteval auto attention_rope() {
    if constexpr (P == Precision::f16) {
        return rope_half;
    } else {
        return rope;
    }
}

template <template <auto> class KernelT, Format F, class S, PrefillConfig C>
struct PrefillKernels {
    static constexpr Precision P = C.precision;
    static_assert(S::kQkNorm && S::kHeadDim == 128, "the prefill is written for Qwen3's shape (QK-norm, head dim 128)");
    using shape = S;
    static constexpr PrefillConfig config = C;
    KernelT<dequant_weights<F, P>> dequant;
    KernelT<embed_rows<F>> embed;
    KernelT<prefill_norm<P>()> norm;
    KernelT<prefill_gemm<C.gemm_k_step, C.gemm_threads, P>> gemm;
    KernelT<qk_norm<S::kHeadDim>> qk;
    KernelT<attention_rope<C.kv_cache>()> rotary;  // into the K cache, precision C.kv_cache
    KernelT<attention_rope<P>()> rotary_attn;      // q and k for flash attention, in precision P
    KernelT<cache_store<C.kv_cache>> cache;
    // V for flash attention: copied to half when P is half; read in place from qkv_normed when f32.
    std::conditional_t<P == Precision::f16, KernelT<half_columns>, NoKernel> half_v;
    KernelT<flash_attention_hd128<C.flash_queries, C.flash_keys, C.flash_threads, P>> flash;
    KernelT<add> residual;
    KernelT<swiglu_interleaved<P>> swiglu;
    KernelT<copy_row> copy;
};

template <template <auto> class KernelT, Format F, class S, PrefillConfig C, class Device>
std::expected<PrefillKernels<KernelT, F, S, C>, std::string> load_prefill_kernels(const Device& dev) {
    constexpr Precision P = C.precision;
    return gather<PrefillKernels<KernelT, F, S, C>>(
        dev.template load<dequant_weights<F, P>>(), dev.template load<embed_rows<F>>(),
        dev.template load<prefill_norm<P>()>(), dev.template load<prefill_gemm<C.gemm_k_step, C.gemm_threads, P>>(),
        dev.template load<qk_norm<S::kHeadDim>>(), dev.template load<attention_rope<C.kv_cache>()>(),
        dev.template load<attention_rope<P>()>(), dev.template load<cache_store<C.kv_cache>>(),
        load_if<P == Precision::f16, half_columns>(dev),
        dev.template load<flash_attention_hd128<C.flash_queries, C.flash_keys, C.flash_threads, P>>(),
        dev.template load<add>(), dev.template load<swiglu_interleaved<P>>(), dev.template load<copy_row>());
}

// Activations for up to `rows` padded rows and a vector of ones (f32); flash attention's q, k, v and the weight
// scratch (one layer's four matrices) in precision P. v is used only when P is half (f32 reads qkv_normed in place).
template <class FBuffer, class PBuffer>
struct PrefillBuffers {
    FBuffer x, y, qkv, qkv_normed, o, h, gu, mlp, ones;
    PBuffer xn, attn, hn, act;  // the GEMMs' inputs
    PBuffer q, k, v, w_qkv, w_o, w_gu, w_down;
    int rows;
};

template <class S, PrefillConfig C, class Device>
auto make_prefill_buffers(const Device& dev, int max_prompt) {
    constexpr Precision P = C.precision;
    const int rows = std::min(kDecodeMaxLen, prefill_rows(max_prompt));
    const std::size_t r = std::size_t(rows), d = S::kModel, q = S::kHeads * S::kHeadDim, kv = S::kKvHeads * S::kHeadDim;
    auto f = [&](std::size_t n) { return dev.template buffer<float>(n); };
    auto w = [&](std::size_t n) { return dev.template buffer<precision_t<P>>(n); };
    PrefillBuffers<decltype(f(1)), decltype(w(1))> b{.x = f(r * d),
                                                     .y = f(r * d),
                                                     .qkv = f(r * S::kQkv),
                                                     .qkv_normed = f(r * S::kQkv),
                                                     .o = f(r * d),
                                                     .h = f(r * d),
                                                     .gu = f(r * 2 * S::kInter),
                                                     .mlp = f(r * d),
                                                     .ones = f(d),
                                                     .xn = w(r * d),
                                                     .attn = w(r * q),
                                                     .hn = w(r * d),
                                                     .act = w(r * S::kInter),
                                                     .q = w(r * q),
                                                     .k = w(r * kv),
                                                     .v = w(P == Precision::f16 ? r * kv : 1),
                                                     .w_qkv = w(S::kQkv * d),
                                                     .w_o = w(d * q),
                                                     .w_gu = w(2 * S::kInter * d),
                                                     .w_down = w(d * S::kInter),
                                                     .rows = rows};
    dev.upload(b.ones, std::vector<float>(d, 1.0f));
    return b;
}

// Encode one layer of the prefill over rows [0, rows) of `in` into `out`, filling the layer's KV caches (decode
// buffers L) at positions 0 .. rows - 1.
template <Format F, class Batch, class Kernels, class Layer, class Buffers, class FBuffer>
std::expected<void, std::string> encode_prefill_layer(Batch& batch, const Kernels& k, const Layer& L, const Buffers& b,
                                                      int rows, const FBuffer& in, const FBuffer& out) {
    using S = typename Kernels::shape;
    using Groups = typename std::remove_cvref_t<decltype(batch)>::Groups;
    constexpr int kD = S::kModel, kH = S::kHeads, kKv = S::kKvHeads, kHd = S::kHeadDim;
    constexpr int kQ = kH * kHd, kK = kKv * kHd;
    const std::size_t n = std::size_t(rows);
    std::expected<void, std::string> r;
    auto step = [&](std::expected<void, std::string> e) {
        if (r && !e) r = std::move(e);
    };
    constexpr Precision P = Kernels::config.precision;
    auto dequant = [&](const auto& src, const auto& dst, std::size_t count) {
        DequantArgs<F, P> a{.wf = dst, .w = src.w, .scales = {}, .count = int(count)};
        bind_scales<F>(a, src.scales);
        step(batch.dispatch(k.dequant, a, (count + kDequantWeightsBlock - 1) / kDequantWeightsBlock));
    };
    // C[rows, n_out] = A[rows, k_in] · W[n_out, k_in]ᵀ
    auto gemm = [&](const FBuffer& c, const auto& a, const auto& w, int n_out, int k_in) {
        step(batch.dispatch(k.gemm, {.c = c, .a = a, .w = w, .m = rows, .n = n_out, .k = k_in},
                            Groups{std::size_t(n_out / 64), n / 64, 1}));
    };
    auto rotary = [&](const auto& kernel, const auto& y, int heads, int col0, int ld_row, int ld_col) {
        step(batch.dispatch(kernel,
                            {.y = y,
                             .x = b.qkv_normed,
                             .cos_table = L.cos_table,
                             .sin_table = L.sin_table,
                             .heads = heads,
                             .half_dim = kHd / 2,
                             .ld_in = S::kQkv,
                             .col0 = col0,
                             .pos0 = 0,
                             .out_row0 = 0,
                             .ld_row = ld_row,
                             .ld_col = ld_col},
                            n * heads * kHd / 2));
    };

    dequant(L.w_qkv, b.w_qkv, std::size_t(S::kQkv) * kD);
    dequant(L.w_o, b.w_o, std::size_t(kD) * kQ);
    dequant(L.w_gu, b.w_gu, std::size_t(2) * S::kInter * kD);
    dequant(L.w_down, b.w_down, std::size_t(kD) * S::kInter);

    step(batch.dispatch(k.norm, {.y = b.xn, .x = in, .weight = b.ones, .n = kD, .eps = S::kEps}, n));
    gemm(b.qkv, b.xn, b.w_qkv, S::kQkv, kD);
    step(batch.dispatch(k.qk,
                        {.y = b.qkv_normed,
                         .qkv = b.qkv,
                         .q_weight = L.q_norm,
                         .k_weight = L.k_norm,
                         .heads = kH,
                         .kv_heads = kKv,
                         .eps = S::kEps},
                        n * (kH + 2 * kKv)));
    rotary(k.rotary_attn, b.q, kH, 0, kQ, 1);
    rotary(k.rotary_attn, b.k, kKv, kQ, kK, 1);
    // The K cache is dimension-major: (row, col) at col * max_len + row.
    rotary(k.rotary, L.k_cache, kKv, kQ, 1, kDecodeMaxLen);
    step(batch.dispatch(
        k.cache,
        {.y = L.v_cache, .x = b.qkv_normed, .ld_in = S::kQkv, .col0 = kQ + kK, .cols = kK, .ld_out = kDecodeMaxLen},
        n * kK));
    FlashArgsT<P> fa;
    if constexpr (P == Precision::f16) {
        step(batch.dispatch(k.half_v, {.y = b.v, .x = b.qkv_normed, .ld_in = S::kQkv, .col0 = kQ + kK, .cols = kK},
                            n * kK));
        fa = flash_args<P>({int(n), kH, kKv, kHd, /*ldv=*/kK, /*v_col0=*/0}, b.attn, b.q, b.k, b.v);
    } else {
        fa = flash_args<P>({int(n), kH, kKv, kHd, S::kQkv, kQ + kK}, b.attn, b.q, b.k, b.qkv_normed);
    }
    step(batch.dispatch(k.flash, fa, Groups{n / Kernels::config.flash_queries, std::size_t(kH), 1}));
    gemm(b.o, b.attn, b.w_o, kD, kQ);
    step(batch.dispatch(k.residual, {.y = b.h, .a = in, .b = b.o}, n * kD));
    step(batch.dispatch(k.norm, {.y = b.hn, .x = b.h, .weight = b.ones, .n = kD, .eps = S::kEps}, n));
    gemm(b.gu, b.hn, b.w_gu, 2 * S::kInter, kD);
    step(batch.dispatch(k.swiglu, {.act = b.act, .gu = b.gu}, n * S::kInter));
    gemm(b.mlp, b.act, b.w_down, kD, S::kInter);
    step(batch.dispatch(k.residual, {.y = out, .a = b.h, .b = b.mlp}, n * kD));
    return r;
}

// Encode the whole prefill of tokens[0 .. count) (count <= b.rows): every layer, then the lm_head and argmax of the
// last prompt row into tokens[count]. Generation continues with encode_token at t = pos = count.
template <Format F, class Batch, class Kernels, class TokenKernels, class Model, class Buffers>
std::expected<void, std::string> encode_prefill(Batch& batch, const Kernels& k, const TokenKernels& tk, const Model& m,
                                                const Buffers& b, int count) {
    using S = typename Kernels::shape;
    if (count < 1 || count > b.rows) return std::unexpected("encode_prefill: the prompt doesn't fit the buffers");
    const int rows = prefill_rows(count);
    EmbedRowsArgs<F> e{.x = b.x, .w = m.embedding.w, .scales = {}, .tokens = m.tokens, .count = count, .d = S::kModel};
    bind_scales<F>(e, m.embedding.scales);
    if (auto r = batch.dispatch(k.embed, e, std::size_t(rows)); !r) return r;
    for (std::size_t l = 0; l < m.layers.size(); ++l) {
        const bool even = l % 2 == 0;
        if (auto r = encode_prefill_layer<F>(batch, k, m.layers[l], b, rows, even ? b.x : b.y, even ? b.y : b.x); !r)
            return r;
    }
    const auto& last = m.layers.size() % 2 == 0 ? b.x : b.y;
    if (auto r =
            batch.dispatch(k.copy, {.y = m.x, .x = last, .offset = (count - 1) * S::kModel}, std::size_t(S::kModel));
        !r) {
        return r;
    }
    if (auto r = encode_lm_head<F>(batch, tk, m, m.x); !r) return r;
    return encode_argmax(batch, tk, m, m.logits, m.vocab, count - 1);
}

}  // namespace plgpu_kernels
