// Greedy sampling and embedding lookup on the GPU: what turns a decode step's output back into the next step's input
// without a CPU round trip. The token ids live in a GPU buffer, `tokens`: argmax writes tokens[t + 1], and the next
// step's embed reads it.
#pragma once

#include "gemv.hpp"

#include <plgpu/plgpu.hpp>

#include <limits>

namespace plgpu_kernels {

template <Format F>
struct EmbedArgs {
    plgpu::out<float> x;        // [d]
    plgpu::in<storage_t<F>> w;  // the embedding table [vocab, d] in format F
    plgpu::in<float> scales;    // q8/q4 only
    plgpu::in<int> tokens;      // token ids
    plgpu::uniform<int> t;      // which token: x = table row tokens[t]
    plgpu::uniform<int> d;
};

inline constexpr int kEmbedBlock = 1024;  // 128 threads x 8

// x = dequantize(table row tokens[t]). One program. The token id is a scalar load, so it's uniform across the program:
// every thread computes the same row offset.
template <Format F>
constexpr void embed(plgpu::program<128, 8>& t, const EmbedArgs<F>& p) {
    auto row = t.load(p.tokens, p.t) * p.d;
    t.for_range(0, p.d, kEmbedBlock, [&](auto off) {
        auto col = off + t.arange<kEmbedBlock>();
        auto ok = col < p.d;
        t.store(p.x, col, dequant<F>(t, p, row + col, &ok), ok);
    });
}

// The prefill's embedding: x[r] = table row tokens[min(r, count - 1)], one program per row r. Rows past the prompt
// (padding up to a GEMM block) repeat its last token, so every row of the prefill stays finite.
template <Format F>
struct EmbedRowsArgs {
    plgpu::out<float> x;  // [rows, d]
    plgpu::in<storage_t<F>> w;
    plgpu::in<float> scales;  // q8/q4 only
    plgpu::in<int> tokens;
    plgpu::uniform<int> count;  // prompt tokens
    plgpu::uniform<int> d;
};

template <Format F>
constexpr void embed_rows(plgpu::program<128, 8>& t, const EmbedRowsArgs<F>& p) {
    auto r = t.program_id();
    auto row = t.load(p.tokens, plgpu::min(r, p.count - 1)) * p.d;
    t.for_range(0, p.d, kEmbedBlock, [&](auto off) {
        auto col = off + t.arange<kEmbedBlock>();
        auto ok = col < p.d;
        t.store(p.x, r * p.d + col, dequant<F>(t, p, row + col, &ok), ok);
    });
}

// Greedy argmax in two dispatches: a one-program sweep over 152K logits was a serial chain of 76 tile steps (44-54 us).
// Ties go to the lowest index, as in a CPU argmax that keeps the first maximum. Index positions are carried as floats
// (exact below 2^24); reductions are float max, so "lowest index" is a max of -index.
inline constexpr int kArgmaxBlock = 4096;          // logits per program: 256 threads x 16
inline constexpr int kArgmaxMaxBlocks = 256;       // vocabularies up to 1M; the final pass is one tile of these
inline constexpr float kArgmaxNoIndex = -3.0e38f;  // below -index for every index

struct ArgmaxBlocksArgs {
    plgpu::out<float> best;   // [blocks]: each block's largest logit
    plgpu::out<float> index;  // [blocks]: the lowest index holding it
    plgpu::in<float> logits;  // [vocab]
    plgpu::uniform<int> vocab;
};

// One program per 4096 logits.
constexpr void argmax_blocks(plgpu::program<256>& t, const ArgmaxBlocksArgs& p) {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    auto i = t.program_id() * kArgmaxBlock + t.arange<kArgmaxBlock>();
    auto x = t.load(p.logits, i, i < p.vocab, kNegInf);
    auto best = plgpu::max(x);
    auto first = -plgpu::max(plgpu::where(x == best, -plgpu::cast<float>(i), kArgmaxNoIndex));
    t.store(p.best, t.program_id(), best);
    t.store(p.index, t.program_id(), first);
}

struct ArgmaxArgs {
    plgpu::out<int> tokens;  // tokens[t + 1] = argmax
    plgpu::in<float> best;   // argmax_blocks' outputs
    plgpu::in<float> index;
    plgpu::uniform<int> blocks;
    plgpu::uniform<int> t;
};

// The largest block maximum, and among the blocks holding it the lowest index. One program, one tile.
constexpr void argmax(plgpu::program<256>& t, const ArgmaxArgs& p) {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    t.require(p.blocks <= kArgmaxMaxBlocks, "blocks <= 256 (vocabularies up to 1M)");
    auto b = t.arange<kArgmaxMaxBlocks>();
    auto ok = b < p.blocks;
    auto best = t.load(p.best, b, ok, kNegInf);
    auto m = plgpu::named("best", plgpu::max(best));
    auto hit = best == m;
    auto first = -plgpu::max(plgpu::where(hit, -t.load(p.index, b, ok, 0.0f), kArgmaxNoIndex));
    t.store(p.tokens, p.t + 1, plgpu::cast<int>(first));
}

}  // namespace plgpu_kernels
