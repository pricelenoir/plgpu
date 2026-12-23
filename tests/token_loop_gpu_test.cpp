// The on-GPU token loop (embed -> N decode layers -> lm_head -> argmax -> tokens[t + 1]) on every runtime, q4, 2
// layers, vocab 512, 12 tokens.
//
// The reference is the same loop with the host doing the sampling: download the logits, argmax on the CPU, look up
// the embedding row on the CPU, upload x. Both use the same GPU decode layers (verified against prefill rows by
// decode_gpu_test), so this isolates the new kernels (embed, argmax) and the chaining through `tokens`. The two token
// sequences must be identical, at 1 and 4 tokens in flight. A prompt run by run_prefill, whole or in chunks, must
// give the logits and the token that running it through the loop gives. Separately: embed is bit-exact, and argmax
// breaks ties toward the lowest index, also across its 4096-wide sweep tiles.
#include "backends.hpp"
#include "gemv_harness.hpp"
#include "gpu_test.hpp"
#include "row_kernels_harness.hpp"

#include "../kernels/decode_block.hpp"
#include "../kernels/prefill_block.hpp"

#include <print>
#include <string>
#include <vector>

namespace {

using namespace plgpu_test;
namespace k = plgpu_kernels;
using S = k::BlockShape;
constexpr auto F = Format::q4;
constexpr int kLayers = 2, kVocab = 512, kSteps = 12, kFirst = 7, kPrompt = 150;

HostWeights<F> random_q4(std::size_t n, float scale, unsigned seed) {
    return quantize_values<F>(random_floats(n, -scale, scale, seed));
}

std::size_t host_argmax(const std::vector<float>& v) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

template <template <auto> class KernelT, class Device>
bool run(const char* name, const Device& dev) {
    auto kernels = k::load_token_kernels<KernelT, F>(dev);
    if (!kernels) return report(false, std::string(name) + " load: " + kernels.error());
    auto m = k::make_decode_model<F>(dev, kLayers, kVocab, kPrompt);

    // Weights: random q4, small enough that activations stay moderate through the residual adds.
    auto set = [&](const auto& dst, const HostWeights<F>& src) {
        dev.upload(dst.w, src.w);
        dev.upload(dst.scales, src.scales);
    };
    const k::RopeTables rope = k::rope_tables(10000.0, S::kHeadDim, k::kDecodeMaxLen);
    unsigned seed = 1;
    for (auto& l : m.layers) {
        set(l.w_qkv, random_q4(std::size_t(S::kQkv) * S::kModel, 0.05f, seed++));
        set(l.w_o, random_q4(std::size_t(S::kModel) * S::kHeads * S::kHeadDim, 0.05f, seed++));
        set(l.w_gu, random_q4(std::size_t(2) * S::kInter * S::kModel, 0.05f, seed++));
        set(l.w_down, random_q4(std::size_t(S::kModel) * S::kInter, 0.05f, seed++));
        dev.upload(l.input_norm, random_floats(S::kModel, 0.5f, 1.5f, seed++));
        dev.upload(l.post_norm, random_floats(S::kModel, 0.5f, 1.5f, seed++));
        dev.upload(l.cos_table, rope.cos);
        dev.upload(l.sin_table, rope.sin);
    }
    const HostWeights<F> emb = random_q4(std::size_t(kVocab) * S::kModel, 1.0f, 100);
    const std::vector<float> emb_values = dequantize(emb, std::size_t(kVocab) * S::kModel);
    set(m.embedding, emb);
    dev.upload(m.final_norm, random_floats(S::kModel, 0.5f, 1.5f, 101));

    bool ok = true;
    // embed: bit-exact against the CPU dequantization of row 7.
    dev.upload(m.tokens, std::vector<int>(kSteps + 1, kFirst));
    {
        auto batch = dev.batch();
        if (!k::encode_embed<F>(batch, *kernels, m, 0) || !batch.run()) {
            return report(false, std::string(name) + " embed dispatch");
        }
        const auto x = dev.download(m.x);
        bool exact = true;
        for (int i = 0; i < S::kModel; ++i) exact &= x[i] == emb_values[std::size_t(kFirst) * S::kModel + i];
        ok &= report(exact, std::string(name) + " embed row 7: bit-exact");
    }

    // Reference: host-sampled loop.
    std::vector<int> want{kFirst};
    for (int t = 0; t < kSteps; ++t) {
        const auto row = emb_values.begin() + std::ptrdiff_t(want.back()) * S::kModel;
        dev.upload(m.x, std::vector<float>(row, row + S::kModel));
        auto batch = dev.batch();
        for (std::size_t l = 0; l < m.layers.size(); ++l) {
            const bool even = l % 2 == 0;
            if (!k::encode_decode_step<F>(batch, kernels->layer, m.layers[l], t, even ? m.x : m.y, even ? m.y : m.x)) {
                return report(false, std::string(name) + " reference encode");
            }
        }
        if (!k::encode_lm_head<F>(batch, *kernels, m, m.layers.size() % 2 == 0 ? m.x : m.y) || !batch.run()) {
            return report(false, std::string(name) + " reference run");
        }
        want.push_back(int(host_argmax(dev.download(m.logits))));
    }

    // The GPU loop, at 1 and 4 tokens in flight.
    for (int depth : {1, 4}) {
        std::vector<int> init(kSteps + 1, -1);
        init[0] = kFirst;
        dev.upload(m.tokens, init);
        if (auto e = k::decode_tokens<F>(dev, *kernels, m, 0, kSteps, depth); !e) {
            return report(false, std::string(name) + " decode_tokens: " + e.error());
        }
        auto got = dev.download(m.tokens);
        got.resize(want.size());
        std::string seq;
        for (int v : got) seq += std::to_string(v) + " ";
        ok &= report(got == want, std::format("{} GPU-sampled loop, depth {}: {}", name, depth, seq));
    }

    // A prompt of 150 tokens: 3 blocks of 64 rows, the last one padded, as one chunk, as two and as three.
    // In f32, like the loop's KV caches.
    constexpr k::PrefillConfig kConfig =
        kIsMetal<Device>
            ? k::PrefillConfig{k::Precision::f32, 32, 16, 128, 64, 16, 256, k::WeightLayout::rows, k::Precision::f32}
            : k::kWebGpuPrefill;
    auto prefill = k::load_prefill_kernels<KernelT, F, S, kConfig>(dev);
    if (!prefill) return report(false, std::string(name) + " prefill load: " + prefill.error());
    std::vector<int> prompt;
    for (int t = 0; t < kPrompt; ++t) prompt.push_back((t * 37 + 11) % kVocab);
    prompt.push_back(-1);
    dev.upload(m.tokens, prompt);
    for (int t = 0; t < kPrompt; ++t) {
        auto batch = dev.batch();
        if (!k::encode_token<F>(batch, *kernels, m, t, t, t == kPrompt - 1) || !batch.run()) {
            return report(false, std::string(name) + " prompt through the loop");
        }
    }
    const std::vector<float> logits = dev.download(m.logits);
    const int next = dev.download(m.tokens)[kPrompt];
    for (int chunk : {192, 128, 64}) {
        dev.upload(m.tokens, prompt);
        auto buffers = k::make_prefill_buffers<S, kConfig>(dev, kPrompt, chunk);
        if (auto e = k::run_prefill<F>(dev, *prefill, *kernels, m, buffers, kPrompt); !e) {
            return report(false, std::string(name) + " run_prefill: " + e.error());
        }
        const double err = max_scaled_error(dev.download(m.logits), std::vector<double>(logits.begin(), logits.end()));
        const int got = dev.download(m.tokens)[kPrompt];
        ok &= report(got == next && err <= 1e-4,
                     std::format("{} prompt of {} in chunks of {}: token {} (want {}), logits' error {:.1e}", name,
                                 kPrompt, chunk, got, next, err));
    }

    // The same prompt in two calls, as a conversation's next message runs: the second starts over the first one's
    // caches.
    dev.upload(m.tokens, prompt);
    auto buffers = k::make_prefill_buffers<S, kConfig>(dev, kPrompt, 64);
    if (!k::run_prefill<F>(dev, *prefill, *kernels, m, buffers, 100)) return report(false, "run_prefill of 100");
    dev.upload(m.tokens, prompt);  // it picked tokens[100]
    if (!k::run_prefill<F>(dev, *prefill, *kernels, m, buffers, kPrompt, 64))
        return report(false, "run_prefill from 64");
    const double err = max_scaled_error(dev.download(m.logits), std::vector<double>(logits.begin(), logits.end()));
    ok &= report(dev.download(m.tokens)[kPrompt] == next && err <= 1e-4,
                 std::format("{} prompt of {} continued from 64: logits' error {:.1e}", name, kPrompt, err));

    // argmax ties: lowest index wins, within one tile and across tiles of a larger vocabulary.
    for (auto [vocab, a, b] : {std::tuple{512, 300, 37}, std::tuple{10000, 9999, 5000}}) {
        std::vector<float> logits(std::size_t(vocab), 0.0f);
        logits[std::size_t(a)] = logits[std::size_t(b)] = 3.0f;
        auto lb = dev.template buffer<float>(std::size_t(vocab));
        dev.upload(lb, logits);
        dev.upload(m.tokens, std::vector<int>(kSteps + 1, -1));
        auto batch = dev.batch();
        if (!k::encode_argmax(batch, *kernels, m, lb, vocab, 0) || !batch.run()) {
            return report(false, std::string(name) + " argmax dispatch");
        }
        const int got = dev.download(m.tokens)[1];
        ok &= report(got == std::min(a, b),
                     std::format("{} argmax tie at {} and {} (vocab {}): {}", name, a, b, vocab, got));
    }
    return ok;
}

}  // namespace

int main() {
    return finish(on_every_backend(
        []<template <auto> class KernelT>(const char* name, const auto& dev) { return run<KernelT>(name, dev); }));
}
