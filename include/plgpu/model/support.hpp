// What planned steps share with hand-written kernels: the choices for speed that depend on the backend, and the kernels
// that aren't math: weights to floats, rows of a KV cache, the likeliest token.
#pragma once

#include <plgpu/model/formats.hpp>
#include <plgpu/plgpu.hpp>

#include <deque>
#include <expected>
#include <limits>
#include <string>
#include <utility>

namespace plgpu::model {

// ---- One token at a time. A matrix's rows are summed by one-simdgroup programs, kDecodeRows of them each.
inline constexpr int kGemvDecodeBlock = 256;  // one 8-wide chunk per thread per row per step (32 threads x 8)
// q4 takes R = 4: its rows are the shortest in bytes, so more of a program's time is x loads and arithmetic. The wider
// formats take 2, which gives a 1024-row GEMV enough programs to fill the GPU.
template <Format F>
inline constexpr int kDecodeRows = F == Format::q4 ? 4 : 2;

// Attention's scores: keys per program. The cache's rows are far apart, so what a program reads of each one is a short
// read of its own, and DRAM is only fast if that isn't too short. Half needs 128 keys (256 bytes), four per thread. In
// f32, 32 keys are 128 bytes, and more of them made the kernel slower on WebGPU, the backend that keeps its caches in
// f32.
template <Precision P>
inline constexpr int kScoreKeys = P == Precision::f16 ? 128 : 32;
inline constexpr int kValueTile = 128;  // its weighted sum: 4 positions per thread per step
inline constexpr int kValueDims = 4;    // ... and dimensions per program

// The blocks of keys to score for a token at pos: whole tiles of attention's second kernel.
template <Precision P>
constexpr int score_blocks(int pos) {
    return (pos / kValueTile + 1) * (kValueTile / kScoreKeys<P>);
}

// ---- Many tokens at once.
inline constexpr int kPrefillRows = 64;  // a prompt is padded to whole blocks of rows
constexpr int prefill_rows(int tokens) { return (tokens + kPrefillRows - 1) / kPrefillRows * kPrefillRows; }
// What the GEMMs read W from: dequantized scratch, laid out as the source, [n, k], or as gemm_panels' panels; or the
// stored weights themselves.
enum class WeightLayout { rows, panels, stored };

// The choices for speed that depend on the backend, for steps of many tokens (a prompt):
// - precision: of the weight scratch, the GEMMs' activation inputs and flash attention's q, k, v and output. Half
//   (~2e-4 relative error from rounding the weights) except on WebGPU, whose emitter has no half.
// - flash attention's queries x keys per step and threads: Metal's 32x16x128 keeps the register path (BQ = 8 x
//   simdgroups). WebGPU's 16x16x256 gives each thread 8 of a row's 128 output columns instead of 32.
// - the GEMMs' columns per block, k step, threads and weight layout (64 rows per block always). Metal: 32 / 32 / 64,
//   panels: two simdgroups share each W block, and the dequantize pass, which writes W anyway, lays it out so that the
//   block is contiguous. WebGPU: 64 / 32 / 128, a 4x8 register tile per thread. CUDA: the stored weights, which moves
//   the fewest bytes.
// - kv_cache: the KV caches' precision, for the decode step too.
// - flash_probabilities: half lets CUDA's tensor cores multiply them by V.
struct Tuning {
    Precision precision;
    int flash_queries, flash_keys, flash_threads;
    int gemm_columns, gemm_k_step, gemm_threads;
    WeightLayout gemm_weights;
    Precision kv_cache;
    Precision flash_probabilities = Precision::f32;
};
template <class Backend>
inline constexpr Tuning kTuning{};
template <>
inline constexpr Tuning kTuning<plgpu::metal>{Precision::f16, 32, 16, 128, 32, 32, 64, WeightLayout::panels,
                                              Precision::f16};
template <>
inline constexpr Tuning kTuning<plgpu::wgsl>{Precision::f32, 16, 16, 256, 64, 32, 128, WeightLayout::rows,
                                             Precision::f32};
// OpenCL: WebGPU's shapes (the same lowering), with half weight scratch, GEMM inputs, flash q/k/v and KV caches, which
// OpenCL C stores with vstore_half.
template <>
inline constexpr Tuning kTuning<plgpu::opencl>{Precision::f16, 16, 16, 256, 64, 32, 128, WeightLayout::rows,
                                               Precision::f16};
// CUDA: half like OpenCL, so that both the GEMMs and flash attention run on the tensor cores. Large GEMM blocks: fewer
// loads and barriers per multiply.
template <>
inline constexpr Tuning kTuning<plgpu::cuda>{
    Precision::f16, 16, 32, 256, 128, 32, 256, WeightLayout::stored, Precision::f16, Precision::f16};

// ---- Kernels.
inline constexpr int kDequantWeightsBlock = 2048;  // weights per program: one chunk of 8 per thread

// W in format F -> precision P.
template <Format F, Precision P>
struct DequantArgs {
    plgpu::out<precision_t<P>> wf;  // [count]
    plgpu::in<storage_t<F>> w;
    plgpu::in<scale_t> scales;  // q8/q4 only
    plgpu::uniform<int> count;
};

// [n, k] -> [n, k], elementwise over the flat index. Whole programs only: a mask for the last one would slow
// every store down on WebGPU.
template <Format F, Precision P>
constexpr void dequant_weights(plgpu::program<256, 8>& t, const DequantArgs<F, P>& p) {
    t.require(p.count % kDequantWeightsBlock == 0, "count % 2048 == 0 (whole programs)");
    auto i = t.program_id() * kDequantWeightsBlock + t.arange<kDequantWeightsBlock>();
    t.store(p.wf, i, plgpu::cast<precision_t<P>>(dequant<F>(t, p, i, nullptr)));
}

template <Format F, Precision P>
struct DequantPanelsArgs {
    plgpu::out<precision_t<P>> wf;  // [count], panels of Columns
    plgpu::in<storage_t<F>> w;
    plgpu::in<scale_t> scales;  // q8/q4 only
    plgpu::uniform<int> count;
    plgpu::uniform<int> k;
};

// [n, k] -> gemm_panels' panels, Columns rows of W each. Panel element o is contiguous in the output and one row of W
// apart in the input: writes must be the contiguous side, since scattered writes cost far more than scattered reads.
template <Format F, Precision P, int Columns>
constexpr void dequant_panels(plgpu::program<256, 8>& t, const DequantPanelsArgs<F, P>& p) {
    t.require(p.count % kDequantWeightsBlock == 0, "count % 2048 == 0 (whole programs)");
    auto o = t.program_id() * kDequantWeightsBlock + t.arange<kDequantWeightsBlock>();
    auto line = o / Columns;  // k values of the panels before, then kk
    auto i = (line / p.k * Columns + o % Columns) * p.k + line % p.k;
    t.store(p.wf, o, plgpu::cast<precision_t<P>>(dequant<F>(t, p, i, nullptr)));
}

template <Format F, Tuning C>
consteval auto dequant_for() {
    if constexpr (C.gemm_weights == WeightLayout::panels) {
        return dequant_panels<F, C.precision, C.gemm_columns>;
    } else {
        return dequant_weights<F, C.precision>;
    }
}

// y[s * cols + c] = x[c * ld_in + s] for s < rows, c < cols: the first rows of a cache, row-major again, as flash
// attention reads them. One thread per element, consecutive threads writing consecutive elements.
template <Precision P>
struct CacheRowsArgs {
    plgpu::out<precision_t<P>> y;
    plgpu::in<precision_t<P>> x;  // a KV cache
    plgpu::uniform<int> cols;
    plgpu::uniform<int> ld_in;
};

template <Precision P>
constexpr void cache_rows(plgpu::ctx& t, const CacheRowsArgs<P>& p) {
    auto i = t.global_id();
    t.store(p.y, i, t.load(p.x, i % p.cols * p.ld_in + i / p.cols));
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

// ---- The host's side.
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

}  // namespace plgpu::model
