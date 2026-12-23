// Prefill: a whole prompt through a decoder as GEMMs and flash attention, filling the decode path's KV caches and token
// buffer so generation continues with encode_token. A long prompt runs in chunks of kPrefillChunk tokens.
//
// A prompt of P tokens runs as T = round_up(P, 64) rows; rows P..T-1 repeat the last token. Per chunk and layer:
//   dequant_weights x4: the layer's quantized matrices into f32 or half scratch (half except on WebGPU). Not on CUDA,
//                      whose GEMMs dequantize while they stage W
//   xn = rms_norm(x)                       (the layer's input norm)
//   qkv = xn · Wqkvᵀ                       qkv_normed = qk_norm(qkv)  (shapes with kQkNorm only)
//   q = rope(q); k = rope(k), row-major and into the transposed K cache; v likewise. The rows of
//                      earlier chunks come back from the caches
//   attn = flash_attention(q, k, v)        h = x + attn · Woᵀ   (half q, k, v except on WebGPU)
//   hn = rms_norm(h)                       act = swiglu(hn · Wguᵀ)  (gate/up rows interleaved)
//   y = h + act · Wdownᵀ
// Then the last prompt row goes through the decode path's lm_head, which picks tokens[P].
#pragma once

#include "add.hpp"
#include "attention.hpp"
#include "decode_block.hpp"
#include "flash_attention.hpp"
#include "gemm.hpp"
#include "rms_norm.hpp"
#include "rope.hpp"
#include "silu_mul.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <string>
#include <type_traits>
#include <vector>

namespace plgpu_kernels {

inline constexpr int kPrefillRows = 64;  // the prompt is padded to whole GEMM row blocks
constexpr int prefill_rows(int tokens) { return (tokens + kPrefillRows - 1) / kPrefillRows * kPrefillRows; }
inline constexpr int kDequantWeightsBlock = 2048;  // weights per program: one chunk of 8 per thread

// What the GEMMs read W from: dequantized scratch, laid out as the source, [n, k], or as gemm_panels' panels; or the
// stored weights themselves.
enum class WeightLayout { rows, panels, stored };

// W in format F -> precision P (q4_gemm.hpp's dequant_q4, for every format).
template <Format F, Precision P>
struct DequantArgs {
    plgpu::out<precision_t<P>> wf;  // [count]
    plgpu::in<storage_t<F>> w;
    plgpu::in<scale_t> scales;  // q8/q4 only
    plgpu::uniform<int> count;
};

// [n, k] -> [n, k], elementwise over the flat index. Whole programs only: a mask for the last one would slow
// every store down on WebGPU.
template <Format F, Precision P>
constexpr void dequant_weights(plgpu::program<256, 8>& t, const DequantArgs<F, P>& p) {
    t.require(p.count % kDequantWeightsBlock == 0, "count % 2048 == 0 (whole programs)");
    auto i = t.program_id() * kDequantWeightsBlock + t.arange<kDequantWeightsBlock>();
    t.store(p.wf, i, plgpu::cast<precision_t<P>>(dequant<F>(t, p, i, nullptr)));
}

template <Format F, Precision P>
struct DequantPanelsArgs {
    plgpu::out<precision_t<P>> wf;  // [count], panels of Columns
    plgpu::in<storage_t<F>> w;
    plgpu::in<scale_t> scales;  // q8/q4 only
    plgpu::uniform<int> count;
    plgpu::uniform<int> k;
};

// [n, k] -> gemm_panels' panels, Columns rows of W each. Panel element o is contiguous in the output and one row of W
// apart in the input: writes must be the contiguous side, since scattered writes cost far more than scattered reads.
template <Format F, Precision P, int Columns>
constexpr void dequant_panels(plgpu::program<256, 8>& t, const DequantPanelsArgs<F, P>& p) {
    t.require(p.count % kDequantWeightsBlock == 0, "count % 2048 == 0 (whole programs)");
    auto o = t.program_id() * kDequantWeightsBlock + t.arange<kDequantWeightsBlock>();
    auto line = o / Columns;  // k values of the panels before, then kk
    auto i = (line / p.k * Columns + o % Columns) * p.k + line % p.k;
    t.store(p.wf, o, plgpu::cast<precision_t<P>>(dequant<F>(t, p, i, nullptr)));
}

// y[c * ld_out + pos0 + s] = x[s * ld_in + col0 + c] for s < rows, c < cols: rows of x into a transposed
// (dimension-major) cache. One thread per element.
template <Precision P = Precision::f32>
struct CacheStoreArgsT {
    plgpu::out<precision_t<P>> y;  // a KV cache, precision P
    plgpu::in<float> x;
    plgpu::uniform<int> ld_in;
    plgpu::uniform<int> col0;
    plgpu::uniform<int> cols;
    plgpu::uniform<int> pos0;
    plgpu::uniform<int> ld_out;
};

template <Precision P>
constexpr void cache_store(plgpu::ctx& t, const CacheStoreArgsT<P>& p) {
    auto i = t.global_id();
    auto s = i / p.cols, c = i % p.cols;
    t.store(p.y, c * p.ld_out + p.pos0 + s, to_precision<P>(t.load(p.x, s * p.ld_in + p.col0 + c)));
}

// y[s * cols + c] = x[c * ld_in + s] for s < rows, c < cols: the first rows of a cache, row-major again, as flash
// attention reads them. One thread per element, consecutive threads writing consecutive elements.
template <Precision P>
struct CacheRowsArgs {
    plgpu::out<precision_t<P>> y;
    plgpu::in<precision_t<P>> x;  // a KV cache
    plgpu::uniform<int> cols;
    plgpu::uniform<int> ld_in;
};

template <Precision P>
constexpr void cache_rows(plgpu::ctx& t, const CacheRowsArgs<P>& p) {
    auto i = t.global_id();
    t.store(p.y, i, t.load(p.x, i % p.cols * p.ld_in + i / p.cols));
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

// y[(row0 + s) * cols + c] = x[s * ld_in + col0 + c] in precision P: columns of a row-major matrix, as a matrix (the
// prefill's V for flash attention). One thread per element.
template <Precision P>
struct ColumnsArgs {
    plgpu::out<precision_t<P>> y;
    plgpu::in<float> x;
    plgpu::uniform<int> ld_in;
    plgpu::uniform<int> col0;
    plgpu::uniform<int> cols;
    plgpu::uniform<int> row0;
};

template <Precision P>
constexpr void copy_columns(plgpu::ctx& t, const ColumnsArgs<P>& p) {
    auto i = t.global_id();
    t.store(p.y, p.row0 * p.cols + i, to_precision<P>(t.load(p.x, i / p.cols * p.ld_in + p.col0 + i % p.cols)));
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

template <Format F, Precision P>
struct GemmStoredArgs {
    plgpu::out<float> c;          // [m, n]
    plgpu::in<precision_t<P>> a;  // [m, k]
    plgpu::in<storage_t<F>> w;    // W [n, k] in format F
    plgpu::in<scale_t> scales;    // q8/q4 only
    plgpu::uniform<int> m, n, k;
};

// gemm_wt (gemm.hpp) with W in format F, dequantized as its blocks are staged. Same grid.
template <Format F, int BM, int BN, int BK, int T, Precision P>
constexpr void gemm_stored(plgpu::program<T>& t, const GemmStoredArgs<F, P>& p) {
    require_whole_blocks<BM, BN, BK>(t, p);
    auto row0 = t.program_id(0) * BM;
    auto col0 = t.program_id(1) * BN;
    auto acc = t.for_range(0, p.k, BK, t.template zeros<float, BM, BN>(), [&](auto k0, auto acc) {
        auto a = t.template load_block<BM, BK>(p.a, row0, k0, p.k);
        auto w = t.template stage_transposed<BK, BN, 8>([&](auto j, auto kk) {
            auto v = dequant8<F>(t, p, (col0 + j) * p.k + k0 + kk);
            for (auto& x : v) x = to_precision<P>(x);
            return v;
        });
        return plgpu::dot(a, w, acc);
    });
    t.store_block(p.c, row0, col0, p.n, acc);
}

// C = A · Wᵀ for the four projections (W is [out, in], as the decode GEMVs store it), in 64xBN blocks, from
// dequantized W. The parameters come from PrefillConfig.
template <int BN, int BK, int T, Precision P, WeightLayout L>
constexpr void prefill_gemm(plgpu::program<T>& t, const GemmWtArgs<P>& p) {
    if constexpr (L == WeightLayout::panels) {
        gemm_panels<64, BN, BK, T, P>(t, p);
    } else {
        gemm_wt<64, BN, BK, T, P>(t, p);
    }
}

// A prefill's per-backend choices, for speed:
// - precision: of the weight scratch, the GEMMs' activation inputs and flash attention's q, k, v and output. Half
//   (~2e-4 relative error from rounding the weights) except on WebGPU, whose emitter has no half.
// - flash attention's queries x keys per step and threads: Metal's 32x16x128 keeps the register path (BQ = 8 x
//   simdgroups). WebGPU's 16x16x256 gives each thread 8 of a row's 128 output columns instead of 32.
// - the GEMMs' columns per block, k step, threads and weight layout (64 rows per block always). Metal: 32 / 32 / 64,
//   panels: two simdgroups share each W block, and the dequantize pass, which writes W anyway, lays it out so that the
//   block is contiguous. WebGPU: 64 / 32 / 128, a 4x8 register tile per thread. CUDA: the stored weights, which moves
//   the fewest bytes.
// - kv_cache: the KV caches' precision, for the decode step too.
// - flash_probabilities: half lets CUDA's tensor cores multiply them by V.
struct PrefillConfig {
    Precision precision;
    int flash_queries, flash_keys, flash_threads;
    int gemm_columns, gemm_k_step, gemm_threads;
    WeightLayout gemm_weights;
    Precision kv_cache;
    Precision flash_probabilities = Precision::f32;
};
inline constexpr PrefillConfig kMetalPrefill{Precision::f16, 32, 16, 128, 32, 32, 64, WeightLayout::panels,
                                             Precision::f16};
inline constexpr PrefillConfig kWebGpuPrefill{Precision::f32, 16, 16, 256, 64, 32, 128, WeightLayout::rows,
                                              Precision::f32};
// OpenCL: WebGPU's shapes (the same lowering), with half weight scratch, GEMM inputs, flash q/k/v and KV caches, which
// OpenCL C stores with vstore_half.
inline constexpr PrefillConfig kOpenClPrefill{Precision::f16, 16, 16, 256, 64, 32, 128, WeightLayout::rows,
                                              Precision::f16};
// CUDA: half like OpenCL, so that both the GEMMs and flash attention run on the tensor cores. Large GEMM blocks: fewer
// loads and barriers per multiply.
inline constexpr PrefillConfig kCudaPrefill{
    Precision::f16, 16, 32, 256, 128, 32, 256, WeightLayout::stored, Precision::f16, Precision::f16};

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

template <Format F, PrefillConfig C>
consteval auto prefill_dequant() {
    if constexpr (C.gemm_weights == WeightLayout::panels) {
        return dequant_panels<F, C.precision, C.gemm_columns>;
    } else {
        return dequant_weights<F, C.precision>;
    }
}

template <PrefillConfig C>
inline constexpr bool kStoredWeights = C.gemm_weights == WeightLayout::stored;

template <Format F, PrefillConfig C>
consteval auto prefill_gemm_kernel() {
    if constexpr (kStoredWeights<C>) {
        return gemm_stored<F, 64, C.gemm_columns, C.gemm_k_step, C.gemm_threads, C.precision>;
    } else {
        return prefill_gemm<C.gemm_columns, C.gemm_k_step, C.gemm_threads, C.precision, C.gemm_weights>;
    }
}

template <class S, PrefillConfig C>
inline constexpr auto kPrefillFlash = flash_attention_block<C.flash_queries, C.flash_keys, S::kHeadDim, C.flash_threads,
                                                            C.flash_probabilities, C.precision>;

template <template <auto> class KernelT, Format F, class S, PrefillConfig C>
struct PrefillKernels {
    static_assert(C.kv_cache == C.precision, "flash attention's k and v are copied from the KV caches");
    static constexpr Precision P = C.precision;
    using shape = S;
    static constexpr PrefillConfig config = C;
    [[no_unique_address]] std::conditional_t<kStoredWeights<C>, NoKernel, KernelT<prefill_dequant<F, C>()>> dequant;
    KernelT<embed_rows<F>> embed;
    KernelT<prefill_norm<P>()> norm;
    KernelT<prefill_gemm_kernel<F, C>()> gemm;
    [[no_unique_address]] std::conditional_t<S::kQkNorm, KernelT<qk_norm<S::kHeadDim>>, NoKernel> qk;
    KernelT<attention_rope<C.kv_cache>()> rotary;  // into the K cache, precision C.kv_cache
    KernelT<attention_rope<P>()> rotary_attn;      // q and k for flash attention, in precision P
    KernelT<cache_store<C.kv_cache>> cache;
    KernelT<copy_columns<P>> columns;
    KernelT<cache_rows<P>> earlier;
    KernelT<kPrefillFlash<S, C>> flash;
    KernelT<add> residual;
    KernelT<swiglu_interleaved<P>> swiglu;
    KernelT<copy_row> copy;
};

template <template <auto> class KernelT, Format F, class S, PrefillConfig C, class Device>
std::expected<PrefillKernels<KernelT, F, S, C>, std::string> load_prefill_kernels(const Device& dev) {
    constexpr Precision P = C.precision;
    return gather<PrefillKernels<KernelT, F, S, C>>(
        load_if<!kStoredWeights<C>, prefill_dequant<F, C>()>(dev), dev.template load<embed_rows<F>>(),
        dev.template load<prefill_norm<P>()>(), dev.template load<prefill_gemm_kernel<F, C>()>(),
        load_if<S::kQkNorm, qk_norm<S::kHeadDim>>(dev), dev.template load<attention_rope<C.kv_cache>()>(),
        dev.template load<attention_rope<P>()>(), dev.template load<cache_store<C.kv_cache>>(),
        dev.template load<copy_columns<P>>(), dev.template load<cache_rows<P>>(),
        dev.template load<kPrefillFlash<S, C>>(), dev.template load<add>(), dev.template load<swiglu_interleaved<P>>(),
        dev.template load<copy_row>());
}

// The most rows a prefill holds at once: longer prompts run in chunks, so that the buffers' size (hundreds of KB per
// row for a large model) hardly grows with the prompt.
inline constexpr int kPrefillChunk = 2048;
static_assert(kPrefillChunk % kPrefillRows == 0);

// Activations for up to `rows` padded rows (f32); flash attention's q, k, v and the weight scratch (one
// layer's four matrices; unused with stored weights) in precision P. k and v hold the whole prompt, the rows before the
// chunk too. qkv_normed is used only with QK-norm.
template <class FBuffer, class PBuffer>
struct PrefillBuffers {
    FBuffer x, y, qkv, qkv_normed, o, h, gu, mlp;
    PBuffer xn, attn, hn, act;  // the GEMMs' inputs
    PBuffer q, k, v, w_qkv, w_o, w_gu, w_down;
    int rows;
};

// Buffers for prompts of up to max_prompt tokens, run `chunk` rows, a multiple of 64, at a time.
template <class S, PrefillConfig C, class Device>
auto make_prefill_buffers(const Device& dev, int max_prompt, int chunk = kPrefillChunk) {
    constexpr Precision P = C.precision;
    const int rows = std::min(prefill_rows(max_prompt), chunk);
    const std::size_t r = std::size_t(rows), d = S::kModel, q = S::kHeads * S::kHeadDim,
                      kv = std::size_t(prefill_rows(max_prompt)) * S::kKvHeads * S::kHeadDim;
    auto f = [&](std::size_t n) { return dev.template buffer<float>(n); };
    auto w = [&](std::size_t n) { return dev.template buffer<precision_t<P>>(n); };
    auto scratch = [&](std::size_t n) { return w(kStoredWeights<C> ? 1 : n); };
    PrefillBuffers<decltype(f(1)), decltype(w(1))> b{.x = f(r * d),
                                                     .y = f(r * d),
                                                     .qkv = f(r * S::kQkv),
                                                     .qkv_normed = f(S::kQkNorm ? r * S::kQkv : 1),
                                                     .o = f(r * d),
                                                     .h = f(r * d),
                                                     .gu = f(r * 2 * S::kInter),
                                                     .mlp = f(r * d),
                                                     .xn = w(r * d),
                                                     .attn = w(r * q),
                                                     .hn = w(r * d),
                                                     .act = w(r * S::kInter),
                                                     .q = w(r * q),
                                                     .k = w(kv),
                                                     .v = w(kv),
                                                     .w_qkv = scratch(S::kQkv * d),
                                                     .w_o = scratch(d * q),
                                                     .w_gu = scratch(2 * S::kInter * d),
                                                     .w_down = scratch(d * S::kInter),
                                                     .rows = rows};
    return b;
}

// Encode one layer of the prefill over rows [0, rows) of `in` into `out`: the tokens at positions pos0 .., which must
// be a multiple of 64. Fills the layer's KV caches (decode buffers L) there; they must hold every position before.
template <Format F, class Batch, class Kernels, class Layer, class Buffers, class FBuffer>
std::expected<void, std::string> encode_prefill_layer(Batch& batch, const Kernels& k, const Layer& L, const Buffers& b,
                                                      int rows, const FBuffer& in, const FBuffer& out, int pos0 = 0) {
    using S = typename Kernels::shape;
    using Groups = typename std::remove_cvref_t<decltype(batch)>::Groups;
    constexpr int kD = S::kModel, kH = S::kHeads, kKv = S::kKvHeads, kHd = S::kHeadDim;
    constexpr int kQ = kH * kHd, kK = kKv * kHd;
    const std::size_t n = std::size_t(rows);
    if (pos0 + rows > L.max_len) return std::unexpected("encode_prefill_layer: the prompt doesn't fit the KV caches");
    std::expected<void, std::string> r;
    auto step = [&](std::expected<void, std::string> e) {
        if (r && !e) r = std::move(e);
    };
    constexpr Precision P = Kernels::config.precision;
    constexpr bool kPanels = Kernels::config.gemm_weights == WeightLayout::panels;
    constexpr bool kStored = kStoredWeights<Kernels::config>;
    constexpr int kColumns = Kernels::config.gemm_columns;  // (GCC 16 crashes on config.member inside these lambdas)
    // C[rows, n_out] = A[rows, k_in] · W[n_out, k_in]ᵀ, W dequantized into `scratch` first unless the GEMM does it.
    auto gemm = [&](const FBuffer& c, const auto& a, const auto& w, const auto& scratch, int n_out, int k_in) {
        const Groups grid{n / 64, std::size_t(n_out / kColumns), 1};
        if constexpr (kStored) {
            GemmStoredArgs<F, P> args{.c = c, .a = a, .w = w.w, .scales = {}, .m = rows, .n = n_out, .k = k_in};
            bind_scales<F>(args, w.scales);
            step(batch.dispatch(k.gemm, args, grid));
        } else {
            step(batch.dispatch(k.gemm, {.c = c, .a = a, .w = scratch, .m = rows, .n = n_out, .k = k_in}, grid));
        }
    };
    const auto& qkv = S::kQkNorm ? b.qkv_normed : b.qkv;  // what attention reads
    auto rotary = [&](const auto& kernel, const auto& y, int heads, int col0, int out_row0, int ld_row, int ld_col) {
        step(batch.dispatch(kernel,
                            {.y = y,
                             .x = qkv,
                             .cos_table = L.cos_table,
                             .sin_table = L.sin_table,
                             .heads = heads,
                             .half_dim = kHd / 2,
                             .ld_in = S::kQkv,
                             .col0 = col0,
                             .pos0 = pos0,
                             .out_row0 = out_row0,
                             .ld_row = ld_row,
                             .ld_col = ld_col},
                            n * heads * kHd / 2));
    };

    if constexpr (!kStored) {
        auto dequant = [&](const auto& src, const auto& dst, std::size_t n_out, std::size_t k_in) {
            const std::size_t count = n_out * k_in;
            std::conditional_t<kPanels, DequantPanelsArgs<F, P>, DequantArgs<F, P>> a{
                .wf = dst, .w = src.w, .scales = {}, .count = int(count)};
            if constexpr (kPanels) a.k = int(k_in);
            bind_scales<F>(a, src.scales);
            step(batch.dispatch(k.dequant, a, count / kDequantWeightsBlock));
        };
        dequant(L.w_qkv, b.w_qkv, S::kQkv, kD);
        dequant(L.w_o, b.w_o, kD, kQ);
        dequant(L.w_gu, b.w_gu, 2 * S::kInter, kD);
        dequant(L.w_down, b.w_down, kD, S::kInter);
    }

    step(batch.dispatch(k.norm, {.y = b.xn, .x = in, .weight = L.input_norm, .n = kD, .eps = S::kEps}, n));
    gemm(b.qkv, b.xn, L.w_qkv, b.w_qkv, S::kQkv, kD);
    if constexpr (S::kQkNorm) {
        step(batch.dispatch(k.qk,
                            {.y = b.qkv_normed,
                             .qkv = b.qkv,
                             .q_weight = L.q_norm,
                             .k_weight = L.k_norm,
                             .heads = kH,
                             .kv_heads = kKv,
                             .eps = S::kEps},
                            n * (kH + 2 * kKv)));
    }
    rotary(k.rotary_attn, b.q, kH, 0, 0, kQ, 1);
    if (pos0 > 0) {  // the buffers hold the layer before's
        const std::size_t earlier = std::size_t(pos0) * kK;
        step(batch.dispatch(k.earlier, {.y = b.k, .x = L.k_cache, .cols = kK, .ld_in = L.max_len}, earlier));
        step(batch.dispatch(k.earlier, {.y = b.v, .x = L.v_cache, .cols = kK, .ld_in = L.max_len}, earlier));
    }
    rotary(k.rotary_attn, b.k, kKv, kQ, pos0, kK, 1);
    step(batch.dispatch(k.columns, {.y = b.v, .x = qkv, .ld_in = S::kQkv, .col0 = kQ + kK, .cols = kK, .row0 = pos0},
                        n * kK));
    // The K cache is dimension-major: (row, col) at col * max_len + row.
    rotary(k.rotary, L.k_cache, kKv, kQ, pos0, 1, L.max_len);
    step(batch.dispatch(
        k.cache,
        {.y = L.v_cache, .x = qkv, .ld_in = S::kQkv, .col0 = kQ + kK, .cols = kK, .pos0 = pos0, .ld_out = L.max_len},
        n * kK));
    const AttentionShape shape{int(n), kH, kKv, kHd, /*ldv=*/kK, /*v_col0=*/0};
    step(batch.dispatch(k.flash, flash_args<P>(shape, b.attn, b.q, b.k, b.v, pos0),
                        Groups{n / Kernels::config.flash_queries, std::size_t(kH), 1}));
    gemm(b.o, b.attn, L.w_o, b.w_o, kD, kQ);
    step(batch.dispatch(k.residual, {.y = b.h, .a = in, .b = b.o}, n * kD));
    step(batch.dispatch(k.norm, {.y = b.hn, .x = b.h, .weight = L.post_norm, .n = kD, .eps = S::kEps}, n));
    gemm(b.gu, b.hn, L.w_gu, b.w_gu, 2 * S::kInter, kD);
    step(batch.dispatch(k.swiglu, {.act = b.act, .gu = b.gu}, n * S::kInter));
    gemm(b.mlp, b.act, L.w_down, b.w_down, kD, S::kInter);
    step(batch.dispatch(k.residual, {.y = out, .a = b.h, .b = b.mlp}, n * kD));
    return r;
}

// Encode the prefill of tokens[start .. count), as many as the buffers hold: every layer, then, if that reaches the end
// of the prompt, the lm_head of its last row, which picks tokens[count]. Generation continues with encode_token at
// t = pos = count. The caches must hold tokens [0, start), a multiple of 64. `first` and `last` select layers
// [first, last): the first one brings the embedding with it, the last one the lm_head.
template <Format F, class Batch, class Kernels, class TokenKernels, class Model, class Buffers>
std::expected<void, std::string> encode_prefill(Batch& batch, const Kernels& k, const TokenKernels& tk, const Model& m,
                                                const Buffers& b, int count, int start = 0, std::size_t first = 0,
                                                std::size_t last = std::size_t(-1)) {
    using S = typename Kernels::shape;
    last = std::min(last, m.layers.size());
    if (start < 0 || start % kPrefillRows != 0 || count <= start) {
        return std::unexpected("encode_prefill: no tokens, or a start that isn't a multiple of 64");
    }
    const int rows = std::min(prefill_rows(count - start), b.rows);
    if (first == 0) {
        EmbedRowsArgs<F> e{.x = b.x,
                           .w = m.embedding.w,
                           .scales = {},
                           .tokens = m.tokens,
                           .first = start,
                           .count = count,
                           .d = S::kModel};
        bind_scales<F>(e, m.embedding.scales);
        if (auto r = batch.dispatch(k.embed, e, std::size_t(rows)); !r) return r;
    }
    for (std::size_t l = first; l < last; ++l) {
        const bool even = l % 2 == 0;
        if (auto r = encode_prefill_layer<F>(batch, k, m.layers[l], b, rows, even ? b.x : b.y, even ? b.y : b.x, start);
            !r)
            return r;
    }
    if (last < m.layers.size() || start + rows < count) return {};
    const auto& out = m.layers.size() % 2 == 0 ? b.x : b.y;
    if (auto r = batch.dispatch(k.copy, {.y = m.x, .x = out, .offset = (count - 1 - start) * S::kModel},
                                std::size_t(S::kModel));
        !r) {
        return r;
    }
    if (auto r = encode_lm_head<F>(batch, tk, m, m.x); !r) return r;
    return encode_pick(batch, tk, m, count - 1);
}

// Run the prefill of tokens[start .. count), the caches holding those before `start`, a multiple of 64: in chunks of
// the buffers' rows, and each in several submissions if it's long. A long prompt through a large model takes seconds,
// and the GPU can't draw the screen in the middle of a submission.
template <Format F, class Device, class Kernels, class TokenKernels, class Model, class Buffers>
std::expected<void, std::string> run_prefill(const Device& dev, const Kernels& k, const TokenKernels& tk,
                                             const Model& m, const Buffers& b, int count, int start = 0) {
    using S = typename Kernels::shape;
    // A layer's multiply-adds are about 16 rows * kModel^2. Few enough per submission for 10 to 20 ms on a laptop,
    // where the gaps between submissions still cost nothing.
    constexpr long long kWork = 1LL << 31;
    Submissions in_flight(dev, 2);
    for (; start < count; start += b.rows) {
        const long long layer = (long long)std::min(prefill_rows(count - start), b.rows) * S::kModel * S::kModel;
        const auto group = std::size_t(std::clamp(kWork / layer, 1LL, (long long)m.layers.size()));
        for (std::size_t l = 0; l < m.layers.size(); l += group) {
            auto r = in_flight.submit(
                [&](auto& batch) { return encode_prefill<F>(batch, k, tk, m, b, count, start, l, l + group); });
            if (!r) return r;
        }
    }
    return in_flight.wait_all();
}

}  // namespace plgpu_kernels
