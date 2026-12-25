// Language models as math: what plgpu/model.hpp turns into kernels. M: a model's sizes.
#pragma once

#include <plgpu/model.hpp>

#include <algorithm>
#include <numbers>
#include <string>
#include <vector>

namespace llm {
using namespace plgpu::model;

// Qwen3 and Llama: RMSNorm, grouped-query attention, RoPE, SwiGLU. Qwen3 normalizes queries and keys too.
template <class M>
constexpr tensor qwen3(Source& from, tensor tokens) {
    const int T = tokens.size(0), D = M::kWidth, H = M::kHeads, G = M::kKvHeads, HD = M::kHeadDim;
    tensor here = position(tokens), table = from.weight({M::kVocab, D}, "model.embed_tokens.weight");
    tensor cos = reshape(from.table(HD / 2, "cos", here), {T, 1, HD / 2});
    tensor sin = reshape(from.table(HD / 2, "sin", here), {T, 1, HD / 2});
    auto norm = [&](tensor x, std::string_view name) { return rms_norm(x, from.weight({x.last()}, name), M::kEps); };
    auto linear = [&](tensor x, int n, std::string_view name) { return matmul(x, from.weight({n, x.last()}, name)); };
    tensor x = gather(table, tokens);
    for (from.layer = 0; from.layer < from.layers; ++from.layer) {
        tensor h = norm(x, "model.layers.#.input_layernorm.weight");
        tensor q = reshape(linear(h, H * HD, "model.layers.#.self_attn.q_proj.weight"), {T, H, HD});
        tensor k = reshape(linear(h, G * HD, "model.layers.#.self_attn.k_proj.weight"), {T, G, HD});
        tensor v = reshape(linear(h, G * HD, "model.layers.#.self_attn.v_proj.weight"), {T, G, HD});
        if (M::kQkNorm) {
            q = norm(q, "model.layers.#.self_attn.q_norm.weight");
            k = norm(k, "model.layers.#.self_attn.k_norm.weight");
        }
        q = rope(q, cos, sin);
        k = from.cache("k", rope(k, cos, sin));
        v = from.cache("v", v);
        // t: tokens, g: key heads, r: the query heads that share one, l: positions in the caches, d: a head's
        // dimensions
        tensor score = einsum("tgrd,lgd->tgrl", reshape(q, {T, G, H / G, HD}), k) * (1.0f / M::kRootHeadDim);
        tensor seen = position(k) <= reshape(here, {T, 1, 1, 1});
        tensor a = einsum("tgrl,lgd->tgrd", softmax(where(seen, score, -1e30f)), v);
        x = x + linear(reshape(a, {T, H * HD}), D, "model.layers.#.self_attn.o_proj.weight");
        h = norm(x, "model.layers.#.post_attention_layernorm.weight");
        tensor gate = linear(h, M::kInner, "model.layers.#.mlp.gate_proj.weight");
        tensor up = linear(h, M::kInner, "model.layers.#.mlp.up_proj.weight");
        x = x + linear(silu(gate) * up, D, "model.layers.#.mlp.down_proj.weight");
    }
    tensor out = M::kTied ? table : from.weight({M::kVocab, D}, "lm_head.weight");
    return matmul(norm(last(x), "model.norm.weight"), out);
}

struct Qwen3_06B {
    static constexpr int kLayers = 28, kWidth = 1024, kHeads = 16, kKvHeads = 8, kHeadDim = 128, kInner = 3072,
                         kVocab = 151936;
    static constexpr float kRootHeadDim = 11.3137085f, kEps = 1e-6f;
    static constexpr bool kQkNorm = true, kTied = true;  // kTied: the table also makes the logits
    static constexpr int kMaxText = 40960;
    static constexpr tensor logits(Source& from, tensor tokens) { return qwen3<Qwen3_06B>(from, tokens); }
    static std::vector<float> table(const std::string& name, int positions) {
        return rope_table(name == "sin", 1e6, kHeadDim, positions);
    }
};
struct Qwen3_4B : Qwen3_06B {
    static constexpr int kLayers = 36, kWidth = 2560, kHeads = 32, kInner = 9728;
    static constexpr tensor logits(Source& from, tensor tokens) { return qwen3<Qwen3_4B>(from, tokens); }
};
struct Qwen3_8B : Qwen3_06B {
    static constexpr int kLayers = 36, kWidth = 4096, kHeads = 32, kInner = 12288;
    static constexpr bool kTied = false;
    static constexpr tensor logits(Source& from, tensor tokens) { return qwen3<Qwen3_8B>(from, tokens); }
};

struct Llama32_1B {
    static constexpr int kLayers = 16, kWidth = 2048, kHeads = 32, kKvHeads = 8, kHeadDim = 64, kInner = 8192,
                         kVocab = 128256;
    static constexpr float kRootHeadDim = 8, kEps = 1e-5f;
    static constexpr bool kQkNorm = false, kTied = true;
    static constexpr int kMaxText = 131072;
    static constexpr tensor logits(Source& from, tensor tokens) { return qwen3<Llama32_1B>(from, tokens); }
    // Pairs that take more than 8192 positions per turn rotate 32 times slower, those under 2048 are unchanged, and the
    // ones between are blended.
    static std::vector<float> table(const std::string& name, int positions) {
        std::vector<double> f = rope_frequencies(5e5, kHeadDim);
        for (double& x : f) {
            const double turn = 2 * std::numbers::pi / x;
            const double keep = std::clamp((8192 / turn - 1) / (8192 / 2048.0 - 1), 0.0, 1.0);
            x *= (1 - keep) / 32 + keep;
        }
        return rope_table(name == "sin", f, positions);
    }
};

// GPT-2: LayerNorm, learned positions, GELU, biases, one matrix for q, k and v.
template <class M>
constexpr tensor gpt2(Source& from, tensor tokens) {
    const int T = tokens.size(0), D = M::kWidth, H = M::kHeads, HD = D / H;
    auto norm = [&](tensor x, std::string_view gain, std::string_view bias) {
        tensor c = x - mean(x);
        return c * rsqrt(mean(c * c) + 1e-5f) * from.weight({D}, gain) + from.weight({D}, bias);
    };
    auto linear = [&](tensor x, int n, std::string_view w, std::string_view bias) {
        return matmul(x, from.transposed({n, x.last()}, w)) + from.weight({n}, bias);
    };
    tensor here = position(tokens), table = from.weight({M::kVocab, D}, "wte.weight");
    tensor x = gather(table, tokens) + gather(from.weight({M::kMaxText, D}, "wpe.weight"), here);
    for (from.layer = 0; from.layer < from.layers; ++from.layer) {
        tensor qkv = linear(norm(x, "h.#.ln_1.weight", "h.#.ln_1.bias"), 3 * D, "h.#.attn.c_attn.weight",
                            "h.#.attn.c_attn.bias");
        auto heads = [&](int i) { return reshape(slice(qkv, i * D, D), {T, H, HD}); };
        tensor q = heads(0), k = from.cache("k", heads(1)), v = from.cache("v", heads(2));
        tensor score = einsum("thd,lhd->thl", q, k) * (1.0f / M::kRootHeadDim);
        tensor seen = position(k) <= reshape(here, {T, 1, 1});
        tensor a = einsum("thl,lhd->thd", softmax(where(seen, score, -1e30f)), v);
        x = x + linear(reshape(a, {T, D}), D, "h.#.attn.c_proj.weight", "h.#.attn.c_proj.bias");
        tensor h = gelu(
            linear(norm(x, "h.#.ln_2.weight", "h.#.ln_2.bias"), 4 * D, "h.#.mlp.c_fc.weight", "h.#.mlp.c_fc.bias"));
        x = x + linear(h, D, "h.#.mlp.c_proj.weight", "h.#.mlp.c_proj.bias");
    }
    return matmul(norm(last(x), "ln_f.weight", "ln_f.bias"), table);
}

struct Gpt2_124M {
    static constexpr int kLayers = 12, kWidth = 768, kHeads = 12, kVocab = 50257, kMaxText = 1024;
    static constexpr float kRootHeadDim = 8;
    static constexpr tensor logits(Source& from, tensor tokens) { return gpt2<Gpt2_124M>(from, tokens); }
};

// Gemma 3: norms before and after each part, two RoPE tables, a window in most layers, one key head, a GELU gate.
template <class M>
constexpr tensor gemma3(Source& from, tensor tokens) {
    const int T = tokens.size(0), D = M::kWidth, H = M::kHeads, HD = M::kHeadDim;
    auto norm = [&](tensor x, std::string_view name) {
        return rms_norm(x, 1.0f + from.weight({x.last()}, name), 1e-6f);
    };
    auto linear = [&](tensor x, int n, std::string_view name) { return matmul(x, from.weight({n, x.last()}, name)); };
    tensor here = position(tokens), table = from.weight({M::kVocab, D}, "model.embed_tokens.weight");
    auto angles = [&](std::string_view name) { return reshape(from.table(HD / 2, name, here), {T, 1, HD / 2}); };
    tensor near_cos = angles("near_cos"), near_sin = angles("near_sin"), far_cos = angles("far_cos"),
           far_sin = angles("far_sin");
    tensor x = gather(table, tokens) * M::kRootWidth;
    for (from.layer = 0; from.layer < from.layers; ++from.layer) {
        const bool far = from.layer % 6 == 5;
        tensor cos = far ? far_cos : near_cos, sin = far ? far_sin : near_sin;
        tensor h = norm(x, "model.layers.#.input_layernorm.weight");
        tensor q = reshape(linear(h, H * HD, "model.layers.#.self_attn.q_proj.weight"), {T, H, HD});
        tensor k = reshape(linear(h, HD, "model.layers.#.self_attn.k_proj.weight"), {T, 1, HD});
        tensor v = from.cache("v", reshape(linear(h, HD, "model.layers.#.self_attn.v_proj.weight"), {T, 1, HD}));
        q = rope(norm(q, "model.layers.#.self_attn.q_norm.weight"), cos, sin);
        k = from.cache("k", rope(norm(k, "model.layers.#.self_attn.k_norm.weight"), cos, sin));
        tensor score = einsum("tgrd,lgd->tgrl", reshape(q, {T, 1, H, HD}), k) * (1.0f / M::kRootHeadDim);
        tensor query = reshape(here, {T, 1, 1, 1}), seen = position(k) <= query;
        if (!far) seen = seen & (query <= position(k) + float(M::kWindow - 1));
        tensor a = einsum("tgrl,lgd->tgrd", softmax(where(seen, score, -1e30f)), v);
        a = linear(reshape(a, {T, H * HD}), D, "model.layers.#.self_attn.o_proj.weight");
        x = x + norm(a, "model.layers.#.post_attention_layernorm.weight");
        h = norm(x, "model.layers.#.pre_feedforward_layernorm.weight");
        tensor gate = linear(h, M::kInner, "model.layers.#.mlp.gate_proj.weight");
        tensor up = linear(h, M::kInner, "model.layers.#.mlp.up_proj.weight");
        h = linear(gelu(gate) * up, D, "model.layers.#.mlp.down_proj.weight");
        x = x + norm(h, "model.layers.#.post_feedforward_layernorm.weight");
    }
    return matmul(norm(last(x), "model.norm.weight"), table);
}

struct Gemma3_270M {
    static constexpr int kLayers = 18, kWidth = 640, kHeads = 4, kHeadDim = 256, kInner = 2048, kVocab = 262144;
    static constexpr int kWindow = 512, kMaxText = 32768;
    static constexpr float kRootWidth = 25.298221f, kRootHeadDim = 16;
    static constexpr tensor logits(Source& from, tensor tokens) { return gemma3<Gemma3_270M>(from, tokens); }
    static std::vector<float> table(const std::string& name, int positions) {
        return rope_table(name.ends_with("sin"), name.starts_with("near") ? 1e4 : 1e6, kHeadDim, positions);
    }
};
}  // namespace llm
