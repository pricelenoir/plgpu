// gemv<Format>: y[r] = sum_c W[r, c] * x[c], the decode-time matrix-vector product, over four weight formats.
//
// One kernel template; the format is a template parameter and the dequantization is ordinary DSL code chosen with
// `if constexpr`. Adding a format means adding a branch here, not writing a new kernel per backend.
//
// Quantized formats store weights as two arrays: `w` holds the quantized values, `scales` one float per 32 consecutive
// weights (counted over the flat n*k element index). Weight i is:
//   q8: float(w[i]) * scales[i / 32]                              (w is int8)
//   q4: (float(nibble i) - 8) * scales[i / 32]  (nibble i: the low half of byte i/2 for even i, else the high half)
// Hand-written baseline: tests/kernels/gemv_handwritten.metal. MSL entry names: gemv_f32, gemv_bf16, ...
#pragma once

#include "silu_mul.hpp"

#include <plgpu/plgpu.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>

namespace plgpu_kernels {

enum class Format { f32, bf16, q8, q4 };

template <Format F>
struct weight_storage {
    using type = float;
};
template <>
struct weight_storage<Format::bf16> {
    using type = plgpu::bf16;
};
template <>
struct weight_storage<Format::q8> {
    using type = std::int8_t;
};
template <>
struct weight_storage<Format::q4> {
    using type = std::uint8_t;  // two 4-bit weights per byte
};
template <Format F>
using storage_t = typename weight_storage<F>::type;

inline constexpr int kQuantBlock = 32;  // weights per scale

// Whether F has scales. f32 and bf16 kernels never read theirs, so the argument stays unbound.
template <Format F>
inline constexpr bool kQuantized = F == Format::q8 || F == Format::q4;

// The elements `count` weights take in `w` and in `scales`.
template <Format F>
constexpr std::size_t stored_weights(std::size_t count) {
    return F == Format::q4 ? (count + 1) / 2 : count;
}
template <Format F>
constexpr std::size_t stored_scales(std::size_t count) {
    return kQuantized<F> ? (count + kQuantBlock - 1) / kQuantBlock : 0;
}

// Bytes per weight, its share of a scale included.
template <Format F>
inline constexpr double kBytesPerWeight =
    (F == Format::q4 ? 0.5 : double(sizeof(storage_t<F>))) + (kQuantized<F> ? 4.0 / kQuantBlock : 0.0);

// Bind a quantized format's scales.
template <Format F, class Args, class Buffer>
void bind_scales(Args& args, const Buffer& scales) {
    if constexpr (kQuantized<F>) args.scales = scales;
}

template <Format F>
struct GemvArgs {
    plgpu::out<float> y;        // [n]
    plgpu::in<float> x;         // [k]
    plgpu::in<storage_t<F>> w;  // [n, k] values (q4: [n * k / 2] bytes)
    plgpu::in<float> scales;    // [n * k / 32]; q8 and q4 only (f32 and bf16 don't read it, so leave it unbound)
    plgpu::uniform<int> n;
    plgpu::uniform<int> k;
};

// buffer[index]; with ok (a mask), only where it's true, else fill.
template <class Program, class T, class Fill>
constexpr plgpu::value load_where(Program& t, const plgpu::in<T>& buffer, const plgpu::value& index,
                                  const plgpu::value* ok, Fill fill) {
    return ok ? t.load(buffer, index, *ok, fill) : t.load(buffer, index);
}

// Weight i (a tile of flat indices) as float, for format F. With `ok` (a mask), positions past the row's end read
// nothing and give 0; without it, every position must be in bounds.
// Args: any argument struct with GemvArgs' `w` and `scales` members (the fused decode GEMVs below have their own).
template <Format F, class Program, class Args>
constexpr plgpu::value dequant(Program& t, const Args& p, const plgpu::value& i, const plgpu::value* ok) {
    if constexpr (F == Format::f32) {
        return load_where(t, p.w, i, ok, 0.0f);
    } else if constexpr (F == Format::bf16) {
        return plgpu::cast<float>(load_where(t, p.w, i, ok, 0.0f));
    } else if constexpr (F == Format::q8) {
        return plgpu::cast<float>(load_where(t, p.w, i, ok, 0)) * load_where(t, p.scales, i / kQuantBlock, ok, 0.0f);
    } else {
        auto byte = load_where(t, p.w, i / 2, ok, 0);
        auto nibble = (byte >> ((i & 1) * 4)) & 15;
        return (plgpu::cast<float>(nibble) - 8.0f) * load_where(t, p.scales, i / kQuantBlock, ok, 0.0f);
    }
}

// Weights i .. i + 7 as floats, for a scalar i that is a multiple of 8: one scale, and 4 (q4) or 8 (q8) bytes. For the
// staging steps of t.stage<R, C, 8>().
template <Format F, class Program, class Args>
constexpr std::array<plgpu::value, 8> dequant8(Program& t, const Args& p, const plgpu::value& i) {
    return [&]<std::size_t... E>(std::index_sequence<E...>) {
        if constexpr (F == Format::f32 || F == Format::bf16) {
            return std::array<plgpu::value, 8>{plgpu::cast<float>(t.load(p.w, i + int(E)))...};
        } else if constexpr (F == Format::q8) {
            auto scale = t.load(p.scales, i / kQuantBlock);
            return std::array<plgpu::value, 8>{plgpu::cast<float>(t.load(p.w, i + int(E))) * scale...};
        } else {
            auto scale = t.load(p.scales, i / kQuantBlock), at = i / 2;
            const plgpu::value bytes[4] = {t.load(p.w, at), t.load(p.w, at + 1), t.load(p.w, at + 2),
                                           t.load(p.w, at + 3)};
            auto nibble = [&](int e) { return e % 2 == 0 ? bytes[e / 2] & 15 : bytes[e / 2] >> 4; };  // low one first
            return std::array<plgpu::value, 8>{(plgpu::cast<float>(nibble(int(E))) - 8.0f) * scale...};
        }
    }(std::make_index_sequence<8>{});
}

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
// The R accumulators are a tuple carry, unrolled during tracing: R independent tiles of 256, 8 per thread.
inline constexpr int kGemvDecodeBlock = 256;  // one 8-wide chunk per thread per row per step (32 threads x 8)
// R = 2 for every format: with R = 4, a 1024-row GEMV gets only 256 programs, too few to fill the GPU. One R for every
// format and backend keeps one kernel source.
template <Format F>
inline constexpr int kDecodeRows = 2;

// q4 sweeps 512 columns per step (16 weights per thread, two 8-wide loads per row) and reduces each row's products to a
// scalar every step, so the loop carries R + 1 floats instead of R + 1 tiles: wide per-thread arrays are slow to
// carry across a loop.
template <Format F>
inline constexpr bool kScalarCarries = F == Format::q4;
template <Format F>
inline constexpr int kDecodeTile = kScalarCarries<F> ? 512 : kGemvDecodeBlock;

// A row's dot product from its carry: the carry itself when it's a scalar, else its sum.
template <Format F>
constexpr plgpu::value row_sum(const plgpu::value& acc) {
    if constexpr (kScalarCarries<F>) {
        return acc;
    } else {
        return plgpu::sum(acc);
    }
}

// The core: R rows' dot products of W with an input tile x(col), plus (SumSquares) a sum of squares over the row,
// returned as a tuple of carries (reduce each with row_sum<F>). `input(t, col, ok)` returns the x tile at columns col
// (SumSquares: a std::pair of the x tile and the tile to square); with ok (a mask), columns past k must read nothing
// and give 0. Rows past n are clamped to n - 1 for loading, so a partial last program stays in bounds; the caller masks
// its stores (store_rows).
// The loop structure is gemv_rows': whole tiles first, unmasked, then at most one masked tile for a ragged k.
template <Format F, int R, bool SumSquares, class Args, class Input>
constexpr auto gemv_multi_rows(plgpu::program<32, 8>& t, const Args& p, Input&& input) {
    constexpr int kB = kDecodeTile<F>;
    constexpr int kCarries = R + (SumSquares ? 1 : 0);
    auto row0 = t.program_id() * R;
    // Every carry starts at zero; the comma expression just repeats the call once per index.
    auto init = [&]<std::size_t... I>(std::index_sequence<I...>) {
        if constexpr (kScalarCarries<F>) {
            return std::tuple{((void)I, 0.0f)...};
        } else {
            return std::tuple{((void)I, t.template zeros<float, kB>())...};
        }
    }(std::make_index_sequence<kCarries>{});
    // A step's contribution to a carry: the tile itself, or (scalar carries) its sum.
    auto add = [](const plgpu::value& acc, const plgpu::value& tile) {
        if constexpr (kScalarCarries<F>) {
            return acc + plgpu::sum(tile);
        } else {
            return acc + tile;
        }
    };
    // One tile step: carry I < R is row I's accumulator, carry R (if SumSquares) is the running sum of squares.
    auto step = [&](const plgpu::value& off, bool masked, const auto& accs) {
        auto col = off + t.template arange<kB>();
        auto in_row = col < p.k;
        const plgpu::value* ok = masked ? &in_row : nullptr;
        // SumSquares: input gives {the dot products' input, the tile whose squares are summed}; else just the former.
        auto in = input(t, col, ok);
        auto x = [&] {
            if constexpr (SumSquares)
                return in.first;
            else
                return in;
        }();
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            auto next = [&]<std::size_t J>(std::integral_constant<std::size_t, J>) {
                if constexpr (J < R) {
                    auto base = plgpu::min(row0 + int(J), p.n - 1) * p.k;
                    return add(std::get<J>(accs), dequant<F>(t, p, base + col, ok) * x);
                } else {
                    return add(std::get<J>(accs), in.second * in.second);
                }
            };
            return std::tuple{next(std::integral_constant<std::size_t, I>{})...};
        }(std::make_index_sequence<kCarries>{});
    };
    auto whole = p.k / kB * kB;
    auto accs =
        t.for_range(0, whole, kB, init, [&](auto off, auto... acc) { return step(off, false, std::tuple{acc...}); });
    return t.for_range(whole, p.k, kB, accs,
                       [&](auto off, auto... acc) { return step(off, true, std::tuple{acc...}); });
}

// y[row0 + r] = value(r, row r's dot product), for r < R and row0 + r < n. value(r, dot) is the epilogue.
template <Format F, int R, class Args, class Accs, class Epilogue>
constexpr void store_rows(plgpu::program<32, 8>& t, const Args& p, const Accs& accs, Epilogue&& epilogue) {
    auto row0 = t.program_id() * R;
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (t.store(p.y, row0 + int(I), epilogue(int(I), row_sum<F>(std::get<I>(accs))), row0 + int(I) < p.n), ...);
    }(std::make_index_sequence<R>{});
}

// gemv_multi_rows' input: the x tile. With SumSquares, the tile to square is the same one.
template <bool SumSquares, class Args>
constexpr auto x_input(const Args& p) {
    return [&p](auto& t, const plgpu::value& col, const plgpu::value* ok) {
        auto x = load_where(t, p.x, col, ok, 0.0f);
        if constexpr (SumSquares) {
            return std::pair{x, x};
        } else {
            return x;
        }
    };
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
    store_rows<F, R>(t, p, gemv_multi_rows<F, R, false>(t, p, x_input<false>(p)),
                     [](int, const plgpu::value& dot) { return dot; });
}

// y = W' rmsnorm(x), with the RMSNorm weight g folded into W's columns at load time: W' = W diag(g) (fold_norm in
// decode_block.hpp). rstd = rsqrt(mean x^2 + eps) is one number per vector, so W (x * rstd * g) = rstd * (W' x): each
// program sums x^2 in the same sweep that loads x for its dot products (one FMA per element on a tile it already
// holds) and scales its results at the end. No normalization dispatch, no normalized buffer.
// Why fold g rather than multiply by it in the kernel: every program would recompute x * g, in a latency-bound GEMV's
// dependency chain, which costs more than a separate rms_norm dispatch.
template <Format F>
struct GemvNormArgs {
    plgpu::out<float> y;        // [n]
    plgpu::in<float> x;         // [k], not yet normalized
    plgpu::in<storage_t<F>> w;  // [n, k] values of W' = W diag(g), as GemvArgs
    plgpu::in<float> scales;    // q8/q4 only
    plgpu::uniform<int> n;
    plgpu::uniform<int> k;
    plgpu::uniform<float> eps;
};

template <Format F>
constexpr void gemv_norm(plgpu::program<32, 8>& t, const GemvNormArgs<F>& p) {
    constexpr int R = kDecodeRows<F>;
    auto accs = gemv_multi_rows<F, R, true>(t, p, x_input<true>(p));
    auto rstd = plgpu::rsqrt(row_sum<F>(std::get<R>(accs)) / p.k + p.eps);
    store_rows<F, R>(t, p, accs, [&](int, const plgpu::value& dot) { return rstd * dot; });
}

// act[i] = silu(gate_i) * up_i with [gate_i; up_i] = W' rmsnorm(x): the MLP's first half in one dispatch. W's rows are
// interleaved at load time (interleave_gate_up in decode_block.hpp), gate row i at row 2i and up row i at 2i + 1, so
// one 2-row program computes exactly one (gate, up) pair and applies SwiGLU in its store. Nothing is recomputed per
// program, unlike computing silu_mul in the *next* GEMV's input (every down-projection program would redo all 3072
// silus). n = rows of W = 2 * outputs.
template <Format F>
constexpr void gemv_norm_swiglu(plgpu::program<32, 8>& t, const GemvNormArgs<F>& p) {
    static_assert(kDecodeRows<F> == 2, "gemv_norm_swiglu pairs a gate row with its up row: 2 rows per program");
    auto accs = gemv_multi_rows<F, 2, true>(t, p, x_input<true>(p));
    auto rstd = plgpu::rsqrt(row_sum<F>(std::get<2>(accs)) / p.k + p.eps);
    auto gate = rstd * row_sum<F>(std::get<0>(accs));
    auto up = rstd * row_sum<F>(std::get<1>(accs));
    t.store(p.y, t.program_id(), silu(gate) * up);
}

// y = residual + W x: the residual connection fused into the GEMV's store (a scalar load per output row).
template <Format F>
struct GemvResidualArgs {
    plgpu::out<float> y;        // [n]
    plgpu::in<float> x;         // [k]
    plgpu::in<float> residual;  // [n]
    plgpu::in<storage_t<F>> w;
    plgpu::in<float> scales;
    plgpu::uniform<int> n;
    plgpu::uniform<int> k;
};

template <Format F>
constexpr void gemv_residual(plgpu::program<32, 8>& t, const GemvResidualArgs<F>& p) {
    constexpr int R = kDecodeRows<F>;
    auto row0 = t.program_id() * R;
    store_rows<F, R>(t, p, gemv_multi_rows<F, R, false>(t, p, x_input<false>(p)), [&](int r, const plgpu::value& dot) {
        return t.load(p.residual, plgpu::min(row0 + r, p.n - 1)) + dot;
    });
}

}  // namespace plgpu_kernels
