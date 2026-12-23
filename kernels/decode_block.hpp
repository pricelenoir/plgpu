// One decode step of the transformer block, in 9 dispatches: the new token's x -> y, appending its k and v to the KV
// cache. The four projections read [out, in] weights in format F. The KV caches are transposed (dimension-major;
// decode.hpp). Written once, as a template over the runtime (like transformer_block.hpp) and over the model's shape
// (BlockShape, or a real model's).
//
//   0  xn   = rmsnorm(x)                      rms_norm
//   1  qkv  = Wqkv xn                         gemv_decode
//   1b qkv  = qk_norm(qkv)                    qk_norm           (shapes with kQkNorm only: per-head RMSNorm of q, k)
//   2  k_cache[pos], v_cache[pos] = rope(k), v decode_append
//   3  s    = rope(q) K^T / sqrt(d)           decode_scores     (q's RoPE fused in)
//   4  attn = softmax(s) V                    decode_values     (softmax fused in)
//   5  h    = x + Wo attn                     gemv_residual     (residual add fused in)
//   6  xn   = rmsnorm(h)                      rms_norm
//   7  act  = silu_mul(Wgu xn)                gemv_swiglu       (SwiGLU fused in)
//   8  y    = h + Wdown act                   gemv_residual
//
// The norms are dispatches of their own: inside a GEMV, each of its hundreds of programs would normalize x again. Nor
// are their weights folded into the columns of Wqkv and Wgu, where they'd be free: a few of a real model's norm weights
// are far larger than the rest, and in a quantized matrix each would set the scale of its whole block of 32. Step 7
// needs Wgu's gate and up rows interleaved, once at load time (interleave_gate_up).
#pragma once

#include "decode.hpp"
#include "gemv.hpp"
#include "load.hpp"
#include "sampling.hpp"
#include "transformer_block.hpp"

#include <cmath>
#include <cstddef>
#include <deque>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace plgpu_kernels {

// KV: the KV caches' precision: half except on WebGPU for the real models.
template <template <auto> class KernelT, Format F, class S = BlockShape, Precision KV = Precision::f32>
struct DecodeKernels {
    using shape = S;
    static constexpr Precision kv_cache = KV;
    KernelT<rms_norm> norm;
    KernelT<gemv_decode<F>> gemv;
    KernelT<decode_append<S::kHeadDim, KV>> append;
    KernelT<decode_scores<S::kHeadDim, KV>> scores;
    KernelT<decode_values<S::kHeadDim, KV>> values;
    KernelT<gemv_residual<F>> residual_gemv;
    KernelT<gemv_swiglu<F>> swiglu_gemv;
    [[no_unique_address]] std::conditional_t<S::kQkNorm, KernelT<qk_norm<S::kHeadDim>>, NoKernel> qk;
};

template <template <auto> class KernelT, Format F, class S = BlockShape, Precision KV = Precision::f32, class Device>
std::expected<DecodeKernels<KernelT, F, S, KV>, std::string> load_decode_kernels(const Device& dev) {
    return gather<DecodeKernels<KernelT, F, S, KV>>(
        dev.template load<rms_norm>(), dev.template load<gemv_decode<F>>(),
        dev.template load<decode_append<S::kHeadDim, KV>>(), dev.template load<decode_scores<S::kHeadDim, KV>>(),
        dev.template load<decode_values<S::kHeadDim, KV>>(), dev.template load<gemv_residual<F>>(),
        dev.template load<gemv_swiglu<F>>(), load_if<S::kQkNorm, qk_norm<S::kHeadDim>>(dev));
}

// ---- Load-time weight preparation (host side) -------------------------------------------------------------------
// Matrices are [out, in], row-major (row o holds output o's weights). Applied once, before quantization.

// [gate rows 0..I-1; up rows 0..I-1] -> gate 0, up 0, gate 1, up 1, ...: gemv_swiglu's row pairing.
inline std::vector<float> interleave_gate_up(const std::vector<float>& w, std::size_t inter, std::size_t in) {
    std::vector<float> out(w.size());
    for (std::size_t r = 0; r < inter; ++r) {
        for (std::size_t c = 0; c < in; ++c) {
            out[(2 * r) * in + c] = w[r * in + c];
            out[(2 * r + 1) * in + c] = w[(inter + r) * in + c];
        }
    }
    return out;
}

// One projection's weights, [out, in] in format F (values + per-32 scales).
template <class WBuffer, class SBuffer>
struct DecodeWeights {
    WBuffer w;
    SBuffer scales;  // q8/q4 only
};
template <Format F, class Device>
auto make_decode_weights(const Device& dev, std::size_t out, std::size_t in) {
    auto w = dev.template buffer<storage_t<F>>(stored_weights<F>(out * in));
    auto scales = dev.template buffer<scale_t>(stored_scales<F>(out * in));
    return DecodeWeights<decltype(w), decltype(scales)>{std::move(w), std::move(scales)};
}

template <class FBuffer, class WBuffer, class SBuffer, class CBuffer = FBuffer>
struct DecodeBuffers {
    FBuffer x, xn, qkv;                          // xn: x or h after its RMSNorm
    CBuffer k_cache, v_cache;                    // precision KV (DecodeKernels)
    FBuffer scores, block_max, attn, h, act, y;  // block_max: decode_scores' key-block maxima
    FBuffer cos_table, sin_table;
    FBuffer qkv_normed, q_norm, k_norm;                        // QK-norm shapes only (1 element otherwise)
    DecodeWeights<WBuffer, SBuffer> w_qkv, w_o, w_gu, w_down;  // w_gu's rows are interleaved
    FBuffer input_norm, post_norm;                             // the RMSNorm weights before w_qkv and w_gu
    int max_len;                                               // positions the KV caches hold
};

template <Format F, class S = BlockShape, Precision KV = Precision::f32, class Device>
auto make_decode_buffers(const Device& dev, int max_len = kDecodeMaxLen) {
    max_len = (max_len + kScoreKeys<KV> - 1) / kScoreKeys<KV> * kScoreKeys<KV>;  // whole key blocks
    auto f = [&](std::size_t n) { return dev.template buffer<float>(n); };
    auto cache = [&](std::size_t n) { return dev.template buffer<precision_t<KV>>(n); };
    auto w = [&](std::size_t out, std::size_t in) { return make_decode_weights<F>(dev, out, in); };
    constexpr std::size_t kKv = S::kKvHeads * S::kHeadDim;
    const std::size_t positions = std::size_t(max_len);
    return DecodeBuffers<decltype(f(1)), decltype(dev.template buffer<storage_t<F>>(1)),
                         decltype(dev.template buffer<scale_t>(1)), decltype(cache(1))>{
        f(S::kModel),
        f(S::kModel),
        f(S::kQkv),
        cache(positions * kKv),
        cache(positions * kKv),
        f(S::kHeads * positions),
        f(S::kHeads * (positions / kScoreKeys<KV>)),
        f(S::kHeads * S::kHeadDim),
        f(S::kModel),
        f(S::kInter),
        f(S::kModel),
        f(positions * S::kHeadDim / 2),
        f(positions * S::kHeadDim / 2),
        f(S::kQkNorm ? S::kQkv : 1),
        f(S::kQkNorm ? S::kHeadDim : 1),
        f(S::kQkNorm ? S::kHeadDim : 1),
        w(S::kQkv, S::kModel),
        w(S::kModel, S::kHeads * S::kHeadDim),
        w(2 * S::kInter, S::kModel),
        w(S::kModel, S::kInter),
        f(S::kModel),
        f(S::kModel),
        max_len};
}

// Encode one decode step at position `pos` (0-based: the cache holds positions 0 .. pos-1 before this step), reading
// the token's input from `x` and writing its output to `y` (ping-pong buffers for a chained loop).
template <Format F, class Batch, class Kernels, class Buffers, class FBuffer>
std::expected<void, std::string> encode_decode_step(Batch& batch, const Kernels& k, const Buffers& b, int pos,
                                                    const FBuffer& x, const FBuffer& y) {
    using S = typename Kernels::shape;
    using Groups = typename std::remove_cvref_t<decltype(batch)>::Groups;
    constexpr int kD = S::kModel, kH = S::kHeads, kKv = S::kKvHeads, kHd = S::kHeadDim;
    constexpr int kQ = kH * kHd, kK = kKv * kHd;
    constexpr int kPairs = kH / kDecodeHeads;
    static_assert(kH % kDecodeHeads == 0 && kPairs % kKv == 0, "query heads must come in whole pairs per KV head");
    std::expected<void, std::string> r;
    auto step = [&](std::expected<void, std::string> e) {
        if (r && !e) r = std::move(e);
    };
    auto norm = [&](const auto& in, const auto& weight) {
        step(batch.dispatch(k.norm, {.y = b.xn, .x = in, .weight = weight, .n = kD, .eps = S::kEps}, std::size_t(1)));
    };
    auto gemv_args = [&](const auto& w, const auto& out, int n_out) {
        GemvArgs<F> args{.y = out, .x = b.xn, .w = w.w, .scales = {}, .n = n_out, .k = kD};
        bind_scales<F>(args, w.scales);
        return args;
    };
    auto residual = [&](const auto& w, const auto& in, const auto& res, const auto& out, int n_out, int n_in) {
        GemvResidualArgs<F> args{.y = out, .x = in, .residual = res, .w = w.w, .scales = {}, .n = n_out, .k = n_in};
        bind_scales<F>(args, w.scales);
        step(batch.dispatch(k.residual_gemv, args, decode_programs<F>(n_out)));
    };

    norm(x, b.input_norm);
    step(batch.dispatch(k.gemv, gemv_args(b.w_qkv, b.qkv, S::kQkv), decode_programs<F>(S::kQkv)));
    if constexpr (S::kQkNorm) {
        step(batch.dispatch(k.qk,
                            {.y = b.qkv_normed,
                             .qkv = b.qkv,
                             .q_weight = b.q_norm,
                             .k_weight = b.k_norm,
                             .heads = kH,
                             .kv_heads = kKv,
                             .eps = S::kEps},
                            std::size_t(kH + 2 * kKv)));
    }
    const auto& qkv = S::kQkNorm ? b.qkv_normed : b.qkv;  // what attention reads
    step(batch.dispatch(k.append,
                        {.k_cache = b.k_cache,
                         .v_cache = b.v_cache,
                         .qkv = qkv,
                         .cos_table = b.cos_table,
                         .sin_table = b.sin_table,
                         .pos = pos,
                         .k_col = kQ,
                         .kv_dim = kK,
                         .max_len = b.max_len},
                        std::size_t(kK)));
    const std::size_t key_blocks =
        std::size_t(pos / kScoreKeys<Kernels::kv_cache> + 1);  // blocks covering positions 0..pos
    step(batch.dispatch(k.scores,
                        {.scores = b.scores,
                         .block_max = b.block_max,
                         .qkv = qkv,
                         .k = b.k_cache,
                         .cos_table = b.cos_table,
                         .sin_table = b.sin_table,
                         .pos = pos,
                         .max_len = b.max_len,
                         .pairs_per_kv = kPairs / kKv,
                         .scale = 1.0f / std::sqrt(float(kHd))},
                        Groups{key_blocks, std::size_t(kPairs), 1}));
    step(batch.dispatch(k.values,
                        {.out = b.attn,
                         .scores = b.scores,
                         .block_max = b.block_max,
                         .v = b.v_cache,
                         .pos = pos,
                         .max_len = b.max_len,
                         .pairs_per_kv = kPairs / kKv},
                        Groups{std::size_t(kHd / kValueDims), std::size_t(kPairs), 1}));
    residual(b.w_o, b.attn, x, b.h, kD, kQ);
    norm(b.h, b.post_norm);
    step(batch.dispatch(k.swiglu_gemv, gemv_args(b.w_gu, b.act, 2 * S::kInter), decode_programs<F>(2 * S::kInter)));
    residual(b.w_down, b.act, b.h, y, kD, S::kInter);
    return r;
}

// The same, from buffers.x to buffers.y.
template <Format F, class Batch, class Kernels, class Buffers>
std::expected<void, std::string> encode_decode_step(Batch& batch, const Kernels& k, const Buffers& b, int pos) {
    return encode_decode_step<F>(batch, k, b, pos, b.x, b.y);
}

// Batches submitted ahead of the CPU, at most `depth` at a time: submit() waits for the oldest one when it has to.
template <class Device>
class Submissions {
public:
    Submissions(const Device& dev, int depth) : dev_(dev), depth_(depth) {}

    // encode(batch) records one batch's dispatches and returns an expected<void, std::string>.
    template <class Encode>
    std::expected<void, std::string> submit(Encode&& encode) {
        if (int(pending_.size()) >= depth_) {
            if (auto r = wait_oldest(); !r) return r;
        }
        auto batch = dev_.batch();
        if (auto r = encode(batch); !r) return r;
        pending_.push_back(batch.commit());
        return {};
    }
    std::expected<void, std::string> wait_all() {
        while (!pending_.empty()) {
            if (auto r = wait_oldest(); !r) return r;
        }
        return {};
    }

private:
    const Device& dev_;
    int depth_;
    std::deque<decltype(std::declval<const Device&>().batch().commit())> pending_;

    std::expected<void, std::string> wait_oldest() {
        if (pending_.empty()) return {};
        auto r = pending_.front().wait();
        pending_.pop_front();
        if (!r) return std::unexpected(r.error());
        return {};
    }
};

// Decode `steps` tokens from position pos0 with each step's output as the next step's input, keeping up to `depth`
// steps submitted ahead of the CPU. Step t reads x (t even) or y (t odd) and writes the other, so the last output is in
// y if `steps` is odd, else in x. That's the loop a model with on-GPU sampling runs: nothing comes back to the CPU per
// token. (y -> x stands in for sampling + embedding here; decode_tokens below is the real loop.)
template <Format F, class Device, class Kernels, class Buffers>
std::expected<void, std::string> decode_loop(const Device& dev, const Kernels& k, const Buffers& b, int pos0, int steps,
                                             int depth) {
    Submissions in_flight(dev, depth);
    for (int t = 0; t < steps; ++t) {
        const bool even = t % 2 == 0;
        auto r = in_flight.submit([&](auto& batch) {
            return encode_decode_step<F>(batch, k, b, pos0 + t, even ? b.x : b.y, even ? b.y : b.x);
        });
        if (!r) return r;
    }
    return in_flight.wait_all();
}

// ---- The token loop: on-GPU sampling, several layers --------------------------------------------------

template <template <auto> class KernelT, Format F, class S = BlockShape, Precision KV = Precision::f32>
struct TokenKernels {
    using shape = S;
    DecodeKernels<KernelT, F, S, KV> layer;  // its norm and gemv also run the lm_head
    KernelT<embed<F>> embed_row;
    KernelT<argmax_blocks> pick_blocks;
    KernelT<argmax> pick;
    SampleKernels<KernelT> sample;
};

template <template <auto> class KernelT, Format F, class S = BlockShape, Precision KV = Precision::f32, class Device>
std::expected<TokenKernels<KernelT, F, S, KV>, std::string> load_token_kernels(const Device& dev) {
    return gather<TokenKernels<KernelT, F, S, KV>>(load_decode_kernels<KernelT, F, S, KV>(dev),
                                                   dev.template load<embed<F>>(), dev.template load<argmax_blocks>(),
                                                   dev.template load<argmax>(), load_sample_kernels<KernelT>(dev));
}

// A whole decoder on the GPU: per-layer weights and KV caches, the embedding table ([vocab, d] in format F),
// which is also the lm_head unless the model has its own, the logits, and the token ids (tokens[0] is the prompt's last
// token, tokens[t + 1] the t-th generated one).
template <class FBuffer, class WBuffer, class SBuffer, class IBuffer, class CBuffer = FBuffer>
struct DecodeModel {
    std::vector<DecodeBuffers<FBuffer, WBuffer, SBuffer, CBuffer>> layers;
    FBuffer x, y, xn, logits;
    FBuffer block_best, block_index;  // argmax_blocks -> argmax
    DecodeWeights<WBuffer, SBuffer> embedding;
    std::optional<DecodeWeights<WBuffer, SBuffer>> lm_head;  // [vocab, d]; empty: the embedding table
    FBuffer final_norm;                                      // the RMSNorm weight before the lm_head
    IBuffer tokens;
    int vocab;
    SampleBuffers<FBuffer, IBuffer> candidates;
    Sampling sampling = {};  // how encode_pick picks; greedy unless set
};

template <Format F, class S = BlockShape, Precision KV = Precision::f32, class Device>
auto make_decode_model(const Device& dev, int layers, int vocab, int max_tokens, int max_len = kDecodeMaxLen) {
    auto f = [&](std::size_t n) { return dev.template buffer<float>(n); };
    using Layer = decltype(make_decode_buffers<F, S, KV>(dev));
    std::vector<Layer> ls;
    for (int l = 0; l < layers; ++l) ls.push_back(make_decode_buffers<F, S, KV>(dev, max_len));
    return DecodeModel<decltype(f(1)), decltype(dev.template buffer<storage_t<F>>(1)),
                       decltype(dev.template buffer<scale_t>(1)), decltype(dev.template buffer<int>(1)),
                       decltype(dev.template buffer<precision_t<KV>>(1))>{
        std::move(ls),
        f(S::kModel),
        f(S::kModel),
        f(S::kModel),
        f(std::size_t(vocab)),
        f(kArgmaxMaxBlocks),
        f(kArgmaxMaxBlocks),
        make_decode_weights<F>(dev, std::size_t(vocab), S::kModel),
        std::nullopt,
        f(S::kModel),
        dev.template buffer<int>(std::size_t(max_tokens) + 1),
        vocab,
        make_sample_buffers(dev, vocab)};
}

// m.x = the embedding of tokens[t].
template <Format F, class Batch, class Kernels, class Model>
std::expected<void, std::string> encode_embed(Batch& batch, const Kernels& k, const Model& m, int t) {
    EmbedArgs<F> e{.x = m.x, .w = m.embedding.w, .scales = {}, .tokens = m.tokens, .t = t, .d = Kernels::shape::kModel};
    bind_scales<F>(e, m.embedding.scales);
    return batch.dispatch(k.embed_row, e, std::size_t(1));
}

// m.logits = the lm_head of x (the last layer's output), the final RMSNorm included.
template <Format F, class Batch, class Kernels, class Model, class FBuffer>
std::expected<void, std::string> encode_lm_head(Batch& batch, const Kernels& k, const Model& m, const FBuffer& x) {
    using S = typename Kernels::shape;
    if (auto r = batch.dispatch(
            k.layer.norm, {.y = m.xn, .x = x, .weight = m.final_norm, .n = S::kModel, .eps = S::kEps}, std::size_t(1));
        !r) {
        return r;
    }
    const auto& weights = m.lm_head ? *m.lm_head : m.embedding;
    GemvArgs<F> head{.y = m.logits, .x = m.xn, .w = weights.w, .scales = {}, .n = m.vocab, .k = S::kModel};
    bind_scales<F>(head, weights.scales);
    return batch.dispatch(k.layer.gemv, head, decode_programs<F>(m.vocab));
}

// tokens[t + 1] = argmax(logits[0 .. vocab)): argmax_blocks, then argmax over the per-block results.
template <class Batch, class Kernels, class Model, class FBuffer>
std::expected<void, std::string> encode_argmax(Batch& batch, const Kernels& k, const Model& m, const FBuffer& logits,
                                               int vocab, int t) {
    const int blocks = (vocab + kArgmaxBlock - 1) / kArgmaxBlock;
    if (auto r = batch.dispatch(k.pick_blocks,
                                {.best = m.block_best, .index = m.block_index, .logits = logits, .vocab = vocab},
                                std::size_t(blocks));
        !r) {
        return r;
    }
    return batch.dispatch(k.pick,
                          {.tokens = m.tokens, .best = m.block_best, .index = m.block_index, .blocks = blocks, .t = t},
                          std::size_t(1));
}

// tokens[t + 1] from m.logits, as m.sampling says.
template <class Batch, class Kernels, class Model>
std::expected<void, std::string> encode_pick(Batch& batch, const Kernels& k, const Model& m, int t) {
    if (m.sampling.temperature == 0.0f) return encode_argmax(batch, k, m, m.logits, m.vocab, t);
    return encode_sample(batch, k.sample, m.candidates, m.logits, m.vocab, m.tokens, t, m.sampling);
}

// Encode token t at cache position `pos`: embed tokens[t], run every layer (x/y ping-pong), the lm_head, and pick
// tokens[t + 1]. 5 + 9 * layers dispatches when greedy (10 with QK-norm), nothing read back. With sample = false (a
// prompt token, whose successor is already in `tokens`), only the layers run: they fill the KV caches.
template <Format F, class Batch, class Kernels, class Model>
std::expected<void, std::string> encode_token(Batch& batch, const Kernels& k, const Model& m, int t, int pos,
                                              bool sample = true) {
    if (auto r = encode_embed<F>(batch, k, m, t); !r) return r;
    for (std::size_t l = 0; l < m.layers.size(); ++l) {
        const bool even = l % 2 == 0;
        if (auto r = encode_decode_step<F>(batch, k.layer, m.layers[l], pos, even ? m.x : m.y, even ? m.y : m.x); !r) {
            return r;
        }
    }
    if (!sample) return {};
    if (auto r = encode_lm_head<F>(batch, k, m, m.layers.size() % 2 == 0 ? m.x : m.y); !r) return r;
    return encode_pick(batch, k, m, t);
}

// Decode `steps` tokens: token t at position pos0 + t, one submission per token, up to `depth` in flight. The
// host writes tokens[0] before calling and reads tokens[1 .. steps] after.
template <Format F, class Device, class Kernels, class Model>
std::expected<void, std::string> decode_tokens(const Device& dev, const Kernels& k, const Model& m, int pos0, int steps,
                                               int depth) {
    Submissions in_flight(dev, depth);
    for (int t = 0; t < steps; ++t) {
        auto r = in_flight.submit([&](auto& batch) { return encode_token<F>(batch, k, m, t, pos0 + t); });
        if (!r) return r;
    }
    return in_flight.wait_all();
}

}  // namespace plgpu_kernels
