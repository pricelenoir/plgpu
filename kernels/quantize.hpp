// Host-side weight quantization into gemv.hpp's formats: what a model loader or test uploads.
#pragma once

#include "gemv.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace plgpu_kernels {

// One weight matrix in format F on the host: the arrays a kernel reads.
template <Format F>
struct HostWeights {
    std::vector<storage_t<F>> w;
    std::vector<float> scales;  // empty for f32/bf16
};

// Quantize values (a flat [n, k] matrix) into format F: per 32 consecutive weights of the flat index, one scale and
// q = round(w / scale). With `peak` the weight of largest magnitude, q8's scale is |peak| / 127. q4's is peak / -8,
// which may be negative: the peak lands on -8 exactly and all 16 levels are in reach, where |peak| / 7 would never use
// one of them (on WikiText-2, Qwen3-0.6B's perplexity is 32.4 this way and 36.6 that way; bf16 gives 23.4).
template <Format F>
HostWeights<F> quantize_values(const std::vector<float>& src) {
    const std::size_t count = src.size();
    constexpr std::size_t kBlock = kQuantBlock;
    HostWeights<F> out;
    out.w.resize(stored_weights<F>(count));
    out.scales.resize(stored_scales<F>(count));
    if constexpr (F == Format::f32) {
        out.w = src;
    } else if constexpr (F == Format::bf16) {
        for (std::size_t i = 0; i < count; ++i) out.w[i] = plgpu::bf16::from_float(src[i]);
    } else {
        constexpr long kMin = F == Format::q8 ? -128 : -8, kMax = F == Format::q8 ? 127 : 7;
        for (std::size_t b = 0; b < out.scales.size(); ++b) {
            float peak = 0;
            for (std::size_t i = b * kBlock; i < std::min(count, (b + 1) * kBlock); ++i)
                if (std::abs(src[i]) > std::abs(peak)) peak = src[i];
            const float scale = peak == 0 ? 1.0f : F == Format::q8 ? std::abs(peak) / 127 : peak / -8;
            out.scales[b] = scale;
            for (std::size_t i = b * kBlock; i < std::min(count, (b + 1) * kBlock); ++i) {
                const int q = static_cast<int>(std::clamp(std::lround(src[i] / scale), kMin, kMax));
                if constexpr (F == Format::q8) {
                    out.w[i] = static_cast<std::int8_t>(q);
                } else {
                    const auto nibble = static_cast<std::uint8_t>(q + 8);
                    auto& byte = out.w[i / 2];
                    byte = static_cast<std::uint8_t>(i % 2 ? (byte & 0x0f) | (nibble << 4) : (byte & 0xf0) | nibble);
                }
            }
        }
    }
    return out;
}

}  // namespace plgpu_kernels
