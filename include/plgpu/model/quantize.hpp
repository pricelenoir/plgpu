// Host-side weight quantization into formats.hpp's formats: what a model loader or test uploads.
#pragma once

#include <plgpu/model/formats.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <thread>
#include <vector>

namespace plgpu::model {

// One weight matrix in format F on the host: the arrays a kernel reads.
template <Format F>
struct HostWeights {
    std::vector<storage_t<F>> w;
    std::vector<scale_t> scales;  // empty for f32/bf16
};

// q4 for one block of 32 weights: levels in [-8, 7] and the scale to multiply them by. Tries scales from 0.6 to 1.175
// times peak / -8, `peak` being the weight of largest magnitude: 1 puts the peak on -8 exactly, less clips it so that
// the other weights get finer steps. For each, the levels are the nearest ones and the scale is then the least-squares
// one for those levels, sum(q w) / sum(q q), whose squared error is sum(w w) - sum(q w)^2 / sum(q q): keep the
// smallest.
inline float quantize_q4_block(const float (&w)[kQuantBlock], int (&levels)[kQuantBlock]) {
    float peak = 0;
    for (float x : w)
        if (std::abs(x) > std::abs(peak)) peak = x;
    std::ranges::fill(levels, 0);
    if (peak == 0) return 1.0f;
    float scale = 1.0f, best = -1.0f;
    for (int step = 24; step < 48; ++step) {
        const float inverse = -8.0f / peak * (40.0f / float(step));
        // Loops the compiler turns into vector code, so each does one thing; + 8.5 and truncate is round to nearest.
        int q[kQuantBlock], squares = 0;
        for (int i = 0; i < kQuantBlock; ++i) q[i] = std::clamp(int(w[i] * inverse + 8.5f), 0, 15) - 8;
        for (int x : q) squares += x * x;
        // Eight partial sums: floating-point addition isn't associative, so the compiler won't split one sum itself.
        constexpr int kLanes = 8;
        float sums[kLanes] = {}, dot = 0;
        for (int i = 0; i < kQuantBlock; i += kLanes) {
            for (int l = 0; l < kLanes; ++l) sums[l] += float(q[i + l]) * w[i + l];
        }
        for (float x : sums) dot += x;
        const float explained = dot * dot / float(squares);  // squares > 0: the peak's level isn't 0
        if (explained > best) {
            best = explained;
            scale = dot / float(squares);
            std::ranges::copy(q, levels);
        }
    }
    return scale;
}

// Quantize values (a flat [n, k] matrix) into format F: one scale per 32 consecutive weights of the flat index. q8 is
// round(w / scale) with the largest magnitude at 127; q4 is quantize_q4_block's.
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
    } else if constexpr (F == Format::q8) {
        for (std::size_t b = 0; b < out.scales.size(); ++b) {
            const auto block = std::span(src).subspan(b * kBlock, std::min(kBlock, count - b * kBlock));
            float peak = 0;
            for (float x : block) peak = std::max(peak, std::abs(x));
            out.scales[b] = scale_t::from_float(peak == 0 ? 1.0f : peak / 127);
            const float scale = out.scales[b].to_float();
            for (std::size_t i = 0; i < block.size(); ++i)
                out.w[b * kBlock + i] =
                    static_cast<std::int8_t>(std::clamp(std::lround(block[i] / scale), -128L, 127L));
        }
    } else {
        auto quantize = [&](std::size_t first, std::size_t last) {
            for (std::size_t b = first; b < last; ++b) {
                float block[kBlock] = {};  // a short last block is padded with zeros
                int levels[kBlock];
                std::copy_n(src.begin() + std::ptrdiff_t(b * kBlock), std::min(kBlock, count - b * kBlock), block);
                out.scales[b] = scale_t::from_float(quantize_q4_block(block, levels));
                for (std::size_t i = b * kBlock; i < std::min(count, (b + 1) * kBlock); ++i) {
                    // Two weights per byte, the even one in the low half.
                    out.w[i / 2] |= static_cast<std::uint8_t>((levels[i % kBlock] + 8) << (i % 2 * 4));
                }
            }
        };
        // A block has 16 bytes and a scale of its own, so threads can share the blocks out. In small pieces, taken as
        // each thread gets to them: equal shares would leave the fast cores waiting for the slow ones.
        constexpr std::size_t kPiece = 4096;
        const std::size_t blocks = out.scales.size();
        std::atomic<std::size_t> next = 0;
        auto work = [&] {
            for (std::size_t b; (b = next.fetch_add(kPiece)) < blocks;) quantize(b, std::min(b + kPiece, blocks));
        };
        const std::size_t threads = std::min<std::size_t>(blocks / kPiece, std::thread::hardware_concurrency());
        std::vector<std::jthread> workers;
        for (std::size_t t = 1; t < threads; ++t) workers.emplace_back(work);
        work();
    }
    return out;
}

}  // namespace plgpu::model
