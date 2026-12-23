// The models this example runs, and loading a Hugging Face checkpoint into the decode model's buffers. Works over any
// runtime's Device.
#pragma once

#include "../../kernels/decode_block.hpp"
#include "../../kernels/quantize.hpp"
#include "safetensors.hpp"
#include "weight_cache.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <expected>
#include <numbers>
#include <print>
#include <string>
#include <vector>

namespace llm {

namespace k = plgpu_kernels;

// A model is one struct: its shape (from config.json), its RoPE frequencies, its chat format and the tokens that end
// its answer. Any decoder with these layers can be added the same way: RMSNorm, attention with 2 or more query heads
// per key/value head, SwiGLU, no biases.

// Qwen/Qwen3-0.6B
struct Qwen3 {
    static constexpr const char* kName = "Qwen3-0.6B";
    static constexpr int kModel = 1024;  // hidden_size
    static constexpr int kHeads = 16;    // num_attention_heads
    static constexpr int kKvHeads = 8;   // num_key_value_heads
    static constexpr int kHeadDim = 128;
    static constexpr int kInter = 3072;                              // intermediate_size
    static constexpr int kQkv = (kHeads + 2 * kKvHeads) * kHeadDim;  // [q | k | v]
    static constexpr float kEps = 1e-6f;                             // rms_norm_eps
    static constexpr bool kQkNorm = true;
    static constexpr int kLayers = 28;
    static constexpr int kVocab = 151936;
    static constexpr int kMaxContext = 40960;  // max_position_embeddings
    static std::vector<double> rope_frequencies() { return k::rope_frequencies(1e6, kHeadDim); }

    static constexpr const char* kTextStart = "";  // before any prompt
    static constexpr const char* kChatBefore = "<|im_start|>user\n";
    static constexpr const char* kChatAfter =
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";  // no thinking
    static constexpr const char* kTurnEnd = "<|im_end|>\n";            // after an answer, before the next message
    static constexpr std::array kEnd{151645, 151643};                  // <|im_end|>, <|endoftext|>
};

// Qwen/Qwen3-4B: the same model, larger.
struct Qwen3_4B : Qwen3 {
    static constexpr const char* kName = "Qwen3-4B";
    static constexpr int kModel = 2560;
    static constexpr int kHeads = 32;
    static constexpr int kInter = 9728;
    static constexpr int kQkv = (kHeads + 2 * kKvHeads) * kHeadDim;
    static constexpr int kLayers = 36;
};

// Qwen/Qwen3-8B: the same model, larger, with an lm_head of its own.
struct Qwen3_8B : Qwen3 {
    static constexpr const char* kName = "Qwen3-8B";
    static constexpr int kModel = 4096;
    static constexpr int kHeads = 32;
    static constexpr int kInter = 12288;
    static constexpr int kQkv = (kHeads + 2 * kKvHeads) * kHeadDim;
    static constexpr int kLayers = 36;
};

// meta-llama/Llama-3.2-1B-Instruct
struct Llama32 {
    static constexpr const char* kName = "Llama 3.2 1B";
    static constexpr int kModel = 2048;
    static constexpr int kHeads = 32;
    static constexpr int kKvHeads = 8;
    static constexpr int kHeadDim = 64;
    static constexpr int kInter = 8192;
    static constexpr int kQkv = (kHeads + 2 * kKvHeads) * kHeadDim;
    static constexpr float kEps = 1e-5f;
    static constexpr bool kQkNorm = false;
    static constexpr int kLayers = 16;
    static constexpr int kVocab = 128256;
    static constexpr int kMaxContext = 131072;

    // rope_scaling "llama3": pairs that take more than 8192 positions per turn rotate 32 times slower, those under 2048
    // are unchanged, and the ones between are blended. That's how a model first trained on 8192 positions takes more.
    static std::vector<double> rope_frequencies() {
        constexpr double kFactor = 32, kLongest = 8192, kShortest = 8192 / 4.0;
        auto f = k::rope_frequencies(5e5, kHeadDim);
        for (double& x : f) {
            const double turn = 2 * std::numbers::pi / x;  // positions per turn
            const double keep = std::clamp((kLongest / turn - 1) / (kLongest / kShortest - 1), 0.0, 1.0);
            x *= (1 - keep) / kFactor + keep;
        }
        return f;
    }

    static constexpr const char* kTextStart = "<|begin_of_text|>";
    static constexpr const char* kChatBefore = "<|start_header_id|>user<|end_header_id|>\n\n";
    static constexpr const char* kChatAfter = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
    static constexpr const char* kTurnEnd = "<|eot_id|>";
    static constexpr std::array kEnd{128009, 128001, 128008};  // <|eot_id|>, <|end_of_text|>, <|eom_id|>
};

// Call run<Model>() for the model whose embedding table the checkpoint in `dir` holds.
template <class Run>
std::expected<int, std::string> with_model(const std::string& dir, Run&& run) {
    auto st = SafeTensors::open(dir);
    if (!st) return std::unexpected(st.error());
    const auto* table = st->find("model.embed_tokens.weight");
    auto is = [&]<class S> {
        return table && table->shape == std::vector<std::size_t>{std::size_t(S::kVocab), std::size_t(S::kModel)};
    };
    if (is.template operator()<Qwen3>()) return run.template operator()<Qwen3>();
    if (is.template operator()<Qwen3_4B>()) return run.template operator()<Qwen3_4B>();
    if (is.template operator()<Qwen3_8B>()) return run.template operator()<Qwen3_8B>();
    if (is.template operator()<Llama32>()) return run.template operator()<Llama32>();
    return std::unexpected(dir + ": not a model this example knows (Qwen3-0.6B, 4B or 8B, or Llama 3.2 1B)");
}

// One layer's weights as stored in the checkpoint (row-major [out, in] matrices, as float).
struct LayerWeights {  // q_norm, k_norm: empty without QK-norm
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

// Prepare one layer for the decode step (decode_block.hpp) and upload it: Wq, Wk, Wv stacked into Wqkv; gate and up
// stacked, rows interleaved.
template <class S, k::Format F, class Device, class Buffers>
void upload_layer(const Device& dev, const Buffers& b, const LayerWeights& l, const k::RopeTables& rope) {
    upload_matrix<F>(dev, b.w_qkv, concat({&l.wq, &l.wk, &l.wv}));
    upload_matrix<F>(dev, b.w_o, l.wo);
    upload_matrix<F>(dev, b.w_gu, k::interleave_gate_up(concat({&l.w_gate, &l.w_up}), S::kInter, S::kModel));
    upload_matrix<F>(dev, b.w_down, l.w_down);
    dev.upload(b.input_norm, l.input_norm);
    dev.upload(b.post_norm, l.post_norm);
    if constexpr (S::kQkNorm) {
        dev.upload(b.q_norm, l.q_norm);
        dev.upload(b.k_norm, l.k_norm);
    }
    dev.upload(b.cos_table, rope.cos);
    dev.upload(b.sin_table, rope.sin);
}

template <class S, k::Format F, k::Precision KV, class Device>
using Model = decltype(k::make_decode_model<F, S, KV>(std::declval<const Device&>(), 1, 1, 1));

// Load the checkpoint in `dir` into a decode model in format F with room for max_tokens tokens and KV caches of max_len
// positions, in precision KV. With `cache`, the converted weights are read from a file next to the
// checkpoint, which the first load writes: `cache` names the format in the file's name.
template <class S, k::Format F, k::Precision KV = k::Precision::f32, class Device>
std::expected<Model<S, F, KV, Device>, std::string> load(const Device& dev, const std::string& dir, int max_tokens,
                                                         int max_len = k::kDecodeMaxLen,
                                                         const std::string& cache = "") {
    auto st = SafeTensors::open(dir);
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

    auto qk_norm = [&](const std::string& name) { return S::kQkNorm ? read(name, {hd}) : std::vector<float>(); };

    auto m = k::make_decode_model<F, S, KV>(dev, S::kLayers, S::kVocab, max_tokens, max_len);
    if (st->find("lm_head.weight")) m.lm_head = k::make_decode_weights<F>(dev, std::size_t(S::kVocab), d);
    const k::RopeTables rope = k::rope_tables(S::rope_frequencies(), max_len);
    std::string cache_path, header;
    if (!cache.empty()) {
        auto h = cache_header(dir, std::string(S::kName) + " " + cache);
        if (!h) return std::unexpected(h.error());
        header = std::move(*h);
        cache_path = dir + "/plgpu-" + cache + ".cache";
        if (read_cache(dev, m, cache_path, header)) {
            for (const auto& layer : m.layers) {
                dev.upload(layer.cos_table, rope.cos);
                dev.upload(layer.sin_table, rope.sin);
            }
            return m;
        }
    }
    for (int i = 0; i < S::kLayers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        LayerWeights l{
            read(p + "input_layernorm.weight", {d}),          read(p + "self_attn.q_proj.weight", {q, d}),
            read(p + "self_attn.k_proj.weight", {kv, d}),     read(p + "self_attn.v_proj.weight", {kv, d}),
            qk_norm(p + "self_attn.q_norm.weight"),           qk_norm(p + "self_attn.k_norm.weight"),
            read(p + "self_attn.o_proj.weight", {d, q}),      read(p + "post_attention_layernorm.weight", {d}),
            read(p + "mlp.gate_proj.weight", {S::kInter, d}), read(p + "mlp.up_proj.weight", {S::kInter, d}),
            read(p + "mlp.down_proj.weight", {d, S::kInter})};
        if (!err.empty()) return std::unexpected(err);
        upload_layer<S, F>(dev, m.layers[std::size_t(i)], l, rope);
    }
    const Dims table{std::size_t(S::kVocab), d};
    upload_matrix<F>(dev, m.embedding, read("model.embed_tokens.weight", table));
    if (m.lm_head) upload_matrix<F>(dev, *m.lm_head, read("lm_head.weight", table));
    dev.upload(m.final_norm, read("model.norm.weight", {d}));
    if (!err.empty()) return std::unexpected(err);
    if (!cache.empty()) {
        // The model is loaded: without the file, the next load is slow again, and that's all.
        if (auto r = write_cache(dev, m, cache_path, header); !r) std::println(stderr, "{}", r.error());
    }
    return m;
}

}  // namespace llm
