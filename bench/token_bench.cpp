// The on-GPU token loop at a Qwen3-0.6B-like size (d = 1024, vocab 151,936), q4, 4 and 8
// layers, cache positions 960..1023 (L ~ 1024). Metal only (GPU timestamps).
//   GPU time per token: 50 tokens in one submission (they chain through the `tokens` buffer on the GPU).
//   Its parts: 50 lm_head dispatches alone, 50 argmax alone, 50 embed alone (each in one submission).
//   Wall time per token: decode_tokens at 1, 2 and 8 tokens in flight (one submission per token).
// Weights are filled with a constant non-zero byte pattern (never-written pages may map to a shared zero page), so the
// generated tokens are meaningless; the timing isn't.
#include "bench_util.hpp"

#include <plgpu/metal_runtime.hpp>

#include "../kernels/decode_block.hpp"

#include <vector>

namespace {

namespace mr = plgpu::metal_runtime;
namespace k = plgpu_kernels;
using namespace plgpu_bench;
constexpr auto F = k::Format::q4;
constexpr int kVocab = 151936, kPos0 = 960, kTokens = 50;

}  // namespace

int main() {
    const auto dev = or_die(mr::Device::create());
    auto kernels = or_die(k::load_token_kernels<mr::Kernel, F>(dev));
    const double head_bytes = double(kVocab) * 1024 * k::kBytesPerWeight<F>;
    std::println("token loop: q4, d=1024, vocab {}, positions {}..{}; lm_head {:.1f} MB (SoL {})", kVocab, kPos0,
                 kPos0 + kTokens - 1, head_bytes / 1e6, us(head_bytes / kSpecBandwidth));
    for (int layers : {4, 8}) {
        auto m = k::make_decode_model<F>(dev, layers, kVocab, kTokens);
        for (auto& l : m.layers) {
            for (const auto* w : {&l.w_qkv, &l.w_o, &l.w_gu, &l.w_down}) {
                fill_pattern(w->w);
                fill_pattern(w->scales);
            }
        }
        for (const auto* w : {&m.embedding, &m.lm_head}) {
            fill_pattern(w->w);
            fill_pattern(w->scales);
        }
        auto gpu = [&](auto&& encode) {
            std::vector<double> t;
            for (int r = 0; r < 8; ++r) {
                auto b = dev.batch();
                for (int i = 0; i < kTokens; ++i) {
                    or_die(encode(b, i));
                }
                auto run = or_die(b.run());
                if (r >= 2) t.push_back(run.gpu_seconds / kTokens);
            }
            return median(t);
        };
        const double token = gpu([&](auto& b, int i) { return k::encode_token<F>(b, kernels, m, i, kPos0 + i); });
        const double head = gpu([&](auto& b, int) { return k::encode_lm_head<F>(b, kernels, m, m.x); });
        const double pick = gpu([&](auto& b, int i) { return k::encode_argmax(b, kernels, m, m.logits, kVocab, i); });
        const double emb = gpu([&](auto& b, int i) { return k::encode_embed<F>(b, kernels, m, i); });
        std::print("{} layers: GPU per token {}  (lm_head {}, argmax {}, embed {}, layers by difference {})", layers,
                   us(token), us(head), us(pick), us(emb), us(token - head - pick - emb));
        for (int depth : {1, 2, 8}) {
            std::vector<double> w;
            for (int r = 0; r < 5; ++r) {
                w.push_back(wall_seconds([&] { or_die(k::decode_tokens<F>(dev, kernels, m, kPos0, kTokens, depth)); }) /
                            kTokens);
            }
            std::print("  wall depth {} {}", depth, us(median(w)));
        }
        std::println();
    }
    return 0;
}
