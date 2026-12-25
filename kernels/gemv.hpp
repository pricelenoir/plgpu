// gemv<Format>: y[r] = sum_c W[r, c] * x[c], the decode-time matrix-vector product, over four weight formats.
//
// One kernel template; the format is a template parameter and the dequantization is ordinary DSL code chosen with
// `if constexpr`. Adding a format means adding a branch here, not writing a new kernel per backend.
//
// Hand-written baseline: tests/kernels/gemv_handwritten.metal. MSL entry names: gemv_f32, gemv_bf16, ...
#pragma once

#include "silu_mul.hpp"

#include <plgpu/model/formats.hpp>
#include <plgpu/model/support.hpp>
#include <plgpu/plgpu.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>

namespace plgpu_kernels {

// The formats and their loads.
using plgpu::model::bind_scales;
using plgpu::model::dequant;
using plgpu::model::dequant8;
using plgpu::model::Format;
using plgpu::model::kBytesPerWeight;
using plgpu::model::kQuantBlock;
using plgpu::model::kQuantized;
using plgpu::model::load_scale;
using plgpu::model::load_where;
using plgpu::model::scale_t;
using plgpu::model::storage_t;
using plgpu::model::stored_scales;
using plgpu::model::stored_weights;

template <Format F>
struct GemvArgs {
    plgpu::out<float> y;        // [n]
    plgpu::in<float> x;         // [k]
    plgpu::in<storage_t<F>> w;  // [n, k] values (q4: [n * k / 2] bytes)
    plgpu::in<scale_t> scales;  // [n * k / 32]; q8 and q4 only (f32 and bf16 don't read it, so leave it unbound)
    plgpu::uniform<int> n;
    plgpu::uniform<int> k;
};

inline constexpr int kGemvBlock = 2048;  // gemv: one chunk of 8 contiguous weights per thread per step (256 threads)

// The body: one program per output row. Each thread accumulates its share of the row in a tile carry; one reduction
// gives the dot product. Two loops: whole tiles first, with no masks (a masked load costs a select per element), then
// at most one masked tile for the row's tail. The second loop continues the first one's carry. program<T, 8>: each
// thread holds 8 contiguous positions, so w, x and the q4 bytes load as packed vectors and each scale once per chunk.
template <Format F, int Threads, int Block>
constexpr void gemv_rows(plgpu::program<Threads, 8>& t, const GemvArgs<F>& p) {
    auto row = t.program_id();
    auto base = row * p.k;
    auto whole = p.k / Block * Block;  // the part of the row covered by whole tiles
    auto acc = t.for_range(0, whole, Block, t.template zeros<float, Block>(), [&](auto off, auto acc) {
        auto col = off + t.template arange<Block>();
        return acc + dequant<F>(t, p, base + col, nullptr) * t.load(p.x, col);
    });
    acc = t.for_range(whole, p.k, Block, acc, [&](auto off, auto acc) {
        auto col = off + t.template arange<Block>();
        auto in_row = col < p.k;
        return acc + dequant<F>(t, p, base + col, &in_row) * t.load(p.x, col, in_row, 0.0f);
    });
    t.store(p.y, row, plgpu::sum(acc));
}

// Rows of 4096+ (e.g. Llama-3-8B's FFN): 256 threads, 2048-weight tiles.
template <Format F>
constexpr void gemv(plgpu::program<256, 8>& t, const GemvArgs<F>& p) {
    gemv_rows<F, 256, kGemvBlock>(t, p);
}

// ---- Decode GEMVs -------------------------------------------------------------------------------------
//
// One simdgroup (32 threads) per program, R output rows per program. Why:
// * A reduction inside one simdgroup is a single simd_sum, in registers: no threadgroup memory, no barrier. With
//   128-thread programs, each row would pay a two-barrier threadgroup reduction, which costs more than reading the
//   row's weights.
// * R rows per program: each 256-wide x tile is loaded once and reused for R rows, R rows' weight loads are in flight
//   together, and the fixed per-program cost (launch, x loads, the reduction) is shared.
// * The loop carries R floats, not R tiles: each step adds the sum of a row's products. The emitters keep a partial sum
//   per thread and combine the threads once, after the loop, where that's faster.
// Rows per program (4 for q4, else 2) and weights of a row per step.
using plgpu::model::kDecodeRows;
using plgpu::model::kGemvDecodeBlock;

// The core: R rows' dot products of W with x, returned as a tuple. Rows past n are clamped to n - 1 for loading, so a
// partial last program stays in bounds; the caller masks its stores (store_rows). k must be whole steps: a second,
// masked loop for a ragged end (gemv_rows has one) would slow every program down, even one that never runs it.
template <Format F, int R, class Args>
constexpr auto gemv_multi_rows(plgpu::program<32, 8>& t, const Args& p) {
    constexpr int kB = kGemvDecodeBlock;
    t.require(p.k % kB == 0, "k % 256 == 0 (gemv takes any k)");
    auto row0 = t.program_id() * R;
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        // Carry I is row I's sum so far. The comma expression just repeats the zero once per index.
        return t.for_range(0, p.k, kB, std::tuple{((void)I, 0.0f)...}, [&](auto off, auto... sums) {
            auto col = off + t.template arange<kB>();
            auto x = t.load(p.x, col);
            return std::tuple{
                sums + plgpu::sum(dequant<F>(t, p, plgpu::min(row0 + int(I), p.n - 1) * p.k + col, nullptr) * x)...};
        });
    }(std::make_index_sequence<R>{});
}

// y[row0 + r] = value(r, row r's dot product), for r < R and row0 + r < n. value(r, dot) is the epilogue.
template <Format F, int R, class Args, class Accs, class Epilogue>
constexpr void store_rows(plgpu::program<32, 8>& t, const Args& p, const Accs& accs, Epilogue&& epilogue) {
    auto row0 = t.program_id() * R;
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (t.store(p.y, row0 + int(I), epilogue(int(I), std::get<I>(accs)), row0 + int(I) < p.n), ...);
    }(std::make_index_sequence<R>{});
}

// Programs to dispatch for n output rows.
template <Format F>
constexpr std::size_t decode_programs(int n) {
    return std::size_t((n + kDecodeRows<F> - 1) / kDecodeRows<F>);
}

// y = W x. Dispatch decode_programs<F>(n) programs.
template <Format F>
constexpr void gemv_decode(plgpu::program<32, 8>& t, const GemvArgs<F>& p) {
    constexpr int R = kDecodeRows<F>;
    store_rows<F, R>(t, p, gemv_multi_rows<F, R>(t, p), [](int, const plgpu::value& dot) { return dot; });
}

// act[i] = silu(gate_i) * up_i with [gate_i; up_i] = W x: the MLP's first half in one dispatch. W's rows are
// interleaved at load time (interleave_gate_up in decode_block.hpp), gate row i at row 2i and up row i at 2i + 1, so
// a program computes whole (gate, up) pairs and applies SwiGLU in its store. Nothing is recomputed per
// program, unlike computing silu_mul in the *next* GEMV's input (every down-projection program would redo all 3072
// silus). n = rows of W = 2 * outputs.
template <Format F>
constexpr void gemv_swiglu(plgpu::program<32, 8>& t, const GemvArgs<F>& p) {
    constexpr int kPairs = kDecodeRows<F> / 2;
    auto accs = gemv_multi_rows<F, 2 * kPairs>(t, p);
    auto pair0 = t.program_id() * kPairs;
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (t.store(p.y, pair0 + int(I), silu(std::get<2 * I>(accs)) * std::get<2 * I + 1>(accs),
                 pair0 + int(I) < p.n / 2),
         ...);
    }(std::make_index_sequence<kPairs>{});
}

// y = residual + W x: the residual connection fused into the GEMV's store (a scalar load per output row).
template <Format F>
struct GemvResidualArgs {
    plgpu::out<float> y;        // [n]
    plgpu::in<float> x;         // [k]
    plgpu::in<float> residual;  // [n]
    plgpu::in<storage_t<F>> w;
    plgpu::in<scale_t> scales;
    plgpu::uniform<int> n;
    plgpu::uniform<int> k;
};

template <Format F>
constexpr void gemv_residual(plgpu::program<32, 8>& t, const GemvResidualArgs<F>& p) {
    constexpr int R = kDecodeRows<F>;
    auto row0 = t.program_id() * R;
    store_rows<F, R>(t, p, gemv_multi_rows<F, R>(t, p), [&](int r, const plgpu::value& dot) {
        return t.load(p.residual, plgpu::min(row0 + r, p.n - 1)) + dot;
    });
}

}  // namespace plgpu_kernels
