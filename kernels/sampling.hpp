// Sampling (greedy, or temperature / top-k / top-p) and embedding lookup on the GPU: what turns a decode step's output
// back into the next step's input without a CPU round trip. The token ids live in a GPU buffer, `tokens`: sampling
// writes tokens[t + 1], and the next step's embed reads it.
#pragma once

#include "gemv.hpp"
#include "load.hpp"

#include <plgpu/plgpu.hpp>

#include <cstddef>
#include <expected>
#include <limits>
#include <string>

namespace plgpu_kernels {

template <Format F>
struct EmbedArgs {
    plgpu::out<float> x;        // [d]
    plgpu::in<storage_t<F>> w;  // the embedding table [vocab, d] in format F
    plgpu::in<scale_t> scales;  // q8/q4 only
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

// The prefill's embedding: x[r] = table row tokens[min(first + r, count - 1)], one program per row r. Rows past the
// prompt (padding up to a GEMM block) repeat its last token, so every row of the prefill stays finite.
template <Format F>
struct EmbedRowsArgs {
    plgpu::out<float> x;  // [rows, d]
    plgpu::in<storage_t<F>> w;
    plgpu::in<scale_t> scales;  // q8/q4 only
    plgpu::in<int> tokens;
    plgpu::uniform<int> first;  // the token of row 0
    plgpu::uniform<int> count;  // prompt tokens
    plgpu::uniform<int> d;
};

template <Format F>
constexpr void embed_rows(plgpu::program<128, 8>& t, const EmbedRowsArgs<F>& p) {
    auto r = t.program_id();
    auto row = t.load(p.tokens, plgpu::min(p.first + r, p.count - 1)) * p.d;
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

// ---- Temperature, top-k and top-p ---------------------------------------------------------------------------------
//
// Top-p needs the likeliest tokens in order, but a token outside the best 64 can't be in the top k <= 64. So the
// vocabulary isn't sorted as a whole: each program sorts 2048 logits and keeps its best 64 (top_logits), the same is
// done to the survivors until at most 2048 are left (top_candidates), and one program sorts those and draws
// (sample_top). Ties go to the lower token id: the sort is stable and survivors stay in block order.

// How to pick the next token. Temperature 0: the likeliest one (top_k, top_p and seed unused).
struct Sampling {
    float temperature = 0.0f;
    int top_k = 40;       // draw from the k likeliest tokens, 1 .. kTopCandidates
    float top_p = 0.95f;  // of those, the fewest whose probabilities add up to at least top_p
    unsigned seed = 0;    // the same seed gives the same tokens
};

inline constexpr int kSampleBlock = 2048;  // logits or candidates per program: the largest tile sort_by_key takes
inline constexpr int kTopCandidates = 64;  // what each program keeps

// The best 64 of a program's 2048 values and their token ids, best first.
template <class Out, class OutId>
constexpr void keep_top(plgpu::program<256, 4>& t, const Out& value, const OutId& id, const plgpu::value& x,
                        const plgpu::value& ids) {
    auto [best, at] = plgpu::sort_by_key(x, ids, plgpu::descending);
    auto rank = t.arange<kSampleBlock>();
    auto kept = rank < kTopCandidates;
    t.store(value, t.program_id() * kTopCandidates + rank, best, kept);
    t.store(id, t.program_id() * kTopCandidates + rank, at, kept);
}

struct TopLogitsArgs {
    plgpu::out<float> value;  // [blocks, 64]
    plgpu::out<int> id;
    plgpu::in<float> logits;  // [vocab]
    plgpu::uniform<int> vocab;
};
constexpr void top_logits(plgpu::program<256, 4>& t, const TopLogitsArgs& p) {
    auto i = t.program_id() * kSampleBlock + t.arange<kSampleBlock>();
    auto x = t.load(p.logits, i, i < p.vocab, -std::numeric_limits<float>::infinity());
    keep_top(t, p.value, p.id, x, plgpu::cast<int>(i));
}

struct TopCandidatesArgs {
    plgpu::out<float> value;  // [ceil(count / 2048), 64]
    plgpu::out<int> id;
    plgpu::in<float> from_value;  // [count], from an earlier pass
    plgpu::in<int> from_id;
    plgpu::uniform<int> count;
};
constexpr void top_candidates(plgpu::program<256, 4>& t, const TopCandidatesArgs& p) {
    auto i = t.program_id() * kSampleBlock + t.arange<kSampleBlock>();
    auto ok = i < p.count;
    auto x = t.load(p.from_value, i, ok, -std::numeric_limits<float>::infinity());
    keep_top(t, p.value, p.id, x, t.load(p.from_id, i, ok, 0));
}

// A well-mixed 32-bit hash (MurmurHash3's finalizer). U: unsigned, or a traced unsigned value.
template <class U>
constexpr U mix_bits(U h) {
    h = (h ^ (h >> 16u)) * 0x85ebca6bu;
    h = (h ^ (h >> 13u)) * 0xc2b2ae35u;
    return h ^ (h >> 16u);
}
// Token t's random bits. A hash of (seed, t) needs no state, so tokens in flight don't wait for each other.
template <class U>
constexpr U random_bits(const U& seed, const U& t) {
    return mix_bits<U>(mix_bits<U>(seed + 0x9e3779b9u) + t);
}

struct SampleTopArgs {
    plgpu::out<int> tokens;  // tokens[t + 1] = the drawn token
    plgpu::in<float> value;  // [count] candidates
    plgpu::in<int> id;
    plgpu::uniform<int> count, top_k;
    plgpu::uniform<float> temperature, top_p;
    plgpu::uniform<unsigned> seed;
    plgpu::uniform<int> t;
};

// One program: softmax over the top k at this temperature, the nucleus, then the inverse CDF of one uniform number.
constexpr void sample_top(plgpu::program<256, 4>& t, const SampleTopArgs& p) {
    t.require(p.count <= kSampleBlock, "count <= 2048 (one tile)");
    t.require(p.top_k >= 1, "top_k >= 1");
    t.require(p.top_k <= kTopCandidates, "top_k <= 64");
    t.require(p.temperature > 0.0f, "temperature > 0 (greedy: argmax)");
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    auto rank = t.arange<kSampleBlock>();
    auto ok = rank < p.count, in_top_k = rank < p.top_k;
    auto unsorted = t.load(p.value, rank, ok, kNegInf);
    auto best = plgpu::max(unsorted);
    auto [x, id] = plgpu::sort_by_key(unsorted, t.load(p.id, rank, ok, 0), plgpu::descending);
    auto weight = plgpu::where(in_top_k, plgpu::exp((x - best) / p.temperature), 0.0f);
    auto cdf = plgpu::cumsum(weight);
    // In the nucleus: tokens whose predecessors don't reach top_p yet. Always at least the first. A token of weight 0
    // is never in it, however the sums round.
    auto total = plgpu::max(plgpu::where(in_top_k, cdf, kNegInf));
    auto in_nucleus = (weight > 0.0f) & (cdf - weight < p.top_p * total);
    auto size = plgpu::sum(plgpu::where(in_nucleus, 1, 0));
    auto mass = plgpu::max(plgpu::where(in_nucleus, cdf, kNegInf));
    auto bits = random_bits<plgpu::value>(p.seed + 0u, plgpu::cast<unsigned>(p.t));
    auto target = plgpu::cast<float>(bits >> 8u) * 0x1p-24f * mass;  // uniform in [0, mass)
    auto drawn = plgpu::min(plgpu::sum(plgpu::where(cdf <= target, 1, 0)), size - 1);
    t.store(p.tokens, p.t + 1, plgpu::sum(plgpu::where(rank == drawn, id, 0)));
}

template <template <auto> class KernelT>
struct SampleKernels {
    KernelT<top_logits> logits;
    KernelT<top_candidates> candidates;
    KernelT<sample_top> draw;
};
template <template <auto> class KernelT, class Device>
std::expected<SampleKernels<KernelT>, std::string> load_sample_kernels(const Device& dev) {
    return gather<SampleKernels<KernelT>>(dev.template load<top_logits>(), dev.template load<top_candidates>(),
                                          dev.template load<sample_top>());
}

// The candidates of two passes; each pass reads one pair and writes the other.
template <class FBuffer, class IBuffer>
struct SampleBuffers {
    FBuffer value[2];
    IBuffer id[2];
};
constexpr int sample_blocks(int count) { return (count + kSampleBlock - 1) / kSampleBlock; }
template <class Device>
auto make_sample_buffers(const Device& dev, int vocab) {
    const std::size_t n = std::size_t(sample_blocks(vocab)) * kTopCandidates;
    auto f = [&] { return dev.template buffer<float>(n); };
    auto i = [&] { return dev.template buffer<int>(n); };
    return SampleBuffers<decltype(f()), decltype(i())>{{f(), f()}, {i(), i()}};
}

// tokens[t + 1] = a token drawn from logits[0 .. vocab).
template <class Batch, class Kernels, class Buffers, class FBuffer, class IBuffer>
std::expected<void, std::string> encode_sample(Batch& batch, const Kernels& k, const Buffers& b, const FBuffer& logits,
                                               int vocab, const IBuffer& tokens, int t, const Sampling& s) {
    int blocks = sample_blocks(vocab), from = 0;
    auto r = batch.dispatch(k.logits, {.value = b.value[0], .id = b.id[0], .logits = logits, .vocab = vocab},
                            std::size_t(blocks));
    for (; r && blocks * kTopCandidates > kSampleBlock; from = 1 - from) {
        const int count = blocks * kTopCandidates;
        blocks = sample_blocks(count);
        r = batch.dispatch(k.candidates,
                           {.value = b.value[1 - from],
                            .id = b.id[1 - from],
                            .from_value = b.value[from],
                            .from_id = b.id[from],
                            .count = count},
                           std::size_t(blocks));
    }
    if (!r) return r;
    return batch.dispatch(k.draw,
                          {.tokens = tokens,
                           .value = b.value[from],
                           .id = b.id[from],
                           .count = blocks * kTopCandidates,
                           .top_k = s.top_k,
                           .temperature = s.temperature,
                           .top_p = s.top_p,
                           .seed = s.seed,
                           .t = t},
                          std::size_t(1));
}

}  // namespace plgpu_kernels
