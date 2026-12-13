// Qwen3-0.6B on plgpu's decode path: its shape, loading the Hugging Face checkpoint into the decode model's buffers,
// and greedy generation. Works over any runtime's Device (Metal, WebGPU or OpenCL).
#pragma once

#include "../../kernels/decode_block.hpp"
#include "../../kernels/quantize.hpp"
#include "safetensors.hpp"

#include <expected>
#include <string>
#include <vector>

namespace qwen3 {

namespace k = plgpu_kernels;

// From Qwen/Qwen3-0.6B's config.json. The loader checks the checkpoint's tensor shapes against these.
struct Shape {
    static constexpr int kModel = 1024;  // hidden_size
    static constexpr int kHeads = 16;    // num_attention_heads
    static constexpr int kKvHeads = 8;   // num_key_value_heads
    static constexpr int kHeadDim = 128;
    static constexpr int kInter = 3072;                              // intermediate_size
    static constexpr int kQkv = (kHeads + 2 * kKvHeads) * kHeadDim;  // 4096: [q | k | v]
    static constexpr float kEps = 1e-6f;                             // rms_norm_eps
    static constexpr bool kQkNorm = true;
    static constexpr int kLayers = 28;
    static constexpr int kVocab = 151936;
    static constexpr double kRopeTheta = 1e6;
};

// One layer's weights as stored in the checkpoint (row-major [out, in] matrices, as float).
struct LayerWeights {
    std::vector<float> input_norm, wq, wk, wv, q_norm, k_norm, wo, post_norm, w_gate, w_up, w_down;
};

inline std::vector<float> concat(std::initializer_list<const std::vector<float>*> parts) {
    std::vector<float> out;
    for (const auto* p : parts) out.insert(out.end(), p->begin(), p->end());
    return out;
}

// Quantize a matrix into format F and upload it into a DecodeWeights pair.
template <k::Format F, class Device, class Weights>
void upload_matrix(const Device& dev, const Weights& dst, const std::vector<float>& src) {
    auto q = k::quantize_values<F>(src);
    dev.upload(dst.w, q.w);
    if constexpr (k::kQuantized<F>) dev.upload(dst.scales, q.scales);
}

// Prepare one layer for the decode step (decode_block.hpp) and upload it: Wq, Wk, Wv stacked into Wqkv with the input
// RMSNorm folded into its columns; gate and up stacked, the post-attention norm folded in, rows interleaved.
template <k::Format F, class Device, class Buffers>
void upload_layer(const Device& dev, const Buffers& b, const LayerWeights& l, const k::RopeTables& rope) {
    using S = Shape;
    upload_matrix<F>(dev, b.w_qkv, k::fold_norm(concat({&l.wq, &l.wk, &l.wv}), l.input_norm));
    upload_matrix<F>(dev, b.w_o, l.wo);
    upload_matrix<F>(
        dev, b.w_gu,
        k::interleave_gate_up(k::fold_norm(concat({&l.w_gate, &l.w_up}), l.post_norm), S::kInter, S::kModel));
    upload_matrix<F>(dev, b.w_down, l.w_down);
    dev.upload(b.q_norm, l.q_norm);
    dev.upload(b.k_norm, l.k_norm);
    dev.upload(b.cos_table, rope.cos);
    dev.upload(b.sin_table, rope.sin);
}

template <k::Format F, k::Precision KV, class Device>
using Model = decltype(k::make_decode_model<F, Shape, KV>(std::declval<const Device&>(), 1, 1, 1));

// Load the checkpoint (model.safetensors in `dir`) into a decode model in format F with room for max_tokens tokens,
// with KV caches in precision KV.
template <k::Format F, k::Precision KV = k::Precision::f32, class Device>
std::expected<Model<F, KV, Device>, std::string> load(const Device& dev, const std::string& dir, int max_tokens) {
    using S = Shape;
    auto st = SafeTensors::open(dir + "/model.safetensors");
    if (!st) return std::unexpected(st.error());
    using Dims = std::vector<std::size_t>;
    const std::size_t d = S::kModel, q = S::kHeads * S::kHeadDim, kv = S::kKvHeads * S::kHeadDim, hd = S::kHeadDim;
    std::string err;
    auto read = [&](const std::string& name, const Dims& shape) {
        auto t = st->read(name, shape);
        if (!t) {
            if (err.empty()) err = t.error();
            return std::vector<float>(1);
        }
        return std::move(*t);
    };

    auto m = k::make_decode_model<F, S, KV>(dev, S::kLayers, S::kVocab, max_tokens);
    const k::RopeTables rope = k::rope_tables(S::kRopeTheta, S::kHeadDim, k::kDecodeMaxLen);
    for (int i = 0; i < S::kLayers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        LayerWeights l{
            read(p + "input_layernorm.weight", {d}),          read(p + "self_attn.q_proj.weight", {q, d}),
            read(p + "self_attn.k_proj.weight", {kv, d}),     read(p + "self_attn.v_proj.weight", {kv, d}),
            read(p + "self_attn.q_norm.weight", {hd}),        read(p + "self_attn.k_norm.weight", {hd}),
            read(p + "self_attn.o_proj.weight", {d, q}),      read(p + "post_attention_layernorm.weight", {d}),
            read(p + "mlp.gate_proj.weight", {S::kInter, d}), read(p + "mlp.up_proj.weight", {S::kInter, d}),
            read(p + "mlp.down_proj.weight", {d, S::kInter})};
        if (!err.empty()) return std::unexpected(err);
        upload_layer<F>(dev, m.layers[std::size_t(i)], l, rope);
    }
    const Dims table{std::size_t(S::kVocab), d};
    upload_matrix<F>(dev, m.embedding, read("model.embed_tokens.weight", table));
    // The lm_head (tied to the embedding in Qwen3-0.6B, but stored) with the final RMSNorm folded into its columns.
    const auto final_norm = read("model.norm.weight", {d});
    const auto lm_head =
        st->find("lm_head.weight") ? read("lm_head.weight", table) : read("model.embed_tokens.weight", table);
    if (!err.empty()) return std::unexpected(err);
    upload_matrix<F>(dev, m.lm_head, k::fold_norm(lm_head, final_norm));
    return m;
}

}  // namespace qwen3
