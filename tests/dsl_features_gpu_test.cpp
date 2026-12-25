// The DSL's features beyond elementwise math and reductions, on every runtime, against CPU references. Each feature
// runs in every tile layout it can meet: cyclic (program<256>), blocked (program<256, 4>) and one simdgroup
// (program<32>).
//   - mask logic: & | ^ ! in a kernel and in a require();
//   - sum / max / min over float, int and unsigned tiles, with masked tails;
//   - argmax, with ties;
//   - cumsum, alone and as a running scan across a loop (with tile[k] carrying the last element);
//   - tile[k] at the first, a middle and the last position;
//   - atomic_add: a masked histogram (unsigned, tile index), one count per program (int, scalar index), and float
//     sums into few cells;
//   - masked load_block / load_block_transposed with negative offsets, through a dot with the identity.
//   - stage_transposed dequantizing q4 bytes and stage gathering permuted rows, as dot operands (several elements per
//     step);
//   - 2-D gathers in an epilogue: a masked per-column bias and a per-row scale;
//   - shared arrays: a per-program histogram (unsigned and int), read inside the loop and after it;
//   - masked fills that stay harmless through math (-inf * 2, an int 1 / 2);
//   - negative int literals converted to unsigned, and a loop that sums its index, in an _aligned variant too;
//   - range masks folded into one unsigned compare, with empty, reversed and extreme bounds.
//   - sort: float ascending (NaNs of both signs, +-0, +-inf, duplicates), int descending and unsigned ascending
//     (extremes), each with a masked tail whose fill sorts last;
//   - sort_by_key as a stable argsort, ascending (values = arange) and descending (computed float values), over keys
//     with many ties;
//   - permute: random indices, out of range and negative ones (clamped to the last position).
//   - half (Metal, OpenCL, CUDA; WGSL has none): loads, stores and casts (ties to even, overflow, subnormals, NaN,
//     signed zeros) in every 1-D layout, and half staged blocks (masked, transposed, and a stage body rounding to half)
//     through dot into a half store_block.
//   - the runtimes: a Groups grid for a kernel that uses only program_id(0), and zero-filled new buffers.
// Without an NVIDIA GPU, the CUDA output runs on a CPU emulator (tests/cuda_emu), and each kernel is also compiled to
// PTX.
#include "backends.hpp"
#include "gpu_test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <functional>
#include <numeric>
#include <bit>
#include <limits>
#include <print>
#include <random>
#include <ranges>
#include <span>
#include <stdfloat>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using plgpu::in;
using plgpu::out;
using plgpu::uniform;

// ---- kernels -------------------------------------------------------------------------------------------------

struct MaskArgs {
    out<float> y;
    in<float> x;
    uniform<int> n;
};

// y = x where (x in (-0.5, 0.5]) xor (first or last element), else 0.
constexpr void mask_logic(plgpu::ctx& t, const MaskArgs& p) {
    t.require((p.n > 0) & !(p.n > 1000000), "0 < n <= 1000000");
    auto i = plgpu::cast<int>(t.global_id());
    auto x = t.load(p.x, i);
    auto band = (x > -0.5f) & !(x > 0.5f);
    auto edge = (i == 0) | (i == p.n - 1);
    t.store(p.y, i, plgpu::where(band ^ edge, x, 0.0f));
}

constexpr int kRow = 2048;  // tile length in the per-row kernels

struct ReduceArgs {
    out<float> rf;     // [rows, 3]: sum, max, min
    out<int> ri;       // [rows, 3]
    out<unsigned> ru;  // [rows, 3]
    in<float> xf;
    in<int> xi;
    in<unsigned> xu;
    uniform<int> n;  // <= 2048 per row
};

template <int T, int V>
constexpr void reductions(plgpu::program<T, V>& t, const ReduceArgs& p) {
    constexpr float kInf = std::numeric_limits<float>::infinity();
    auto r = t.program_id();
    auto col = t.template arange<kRow>();
    auto ok = col < p.n;
    auto at = r * p.n + col;
    auto xf = t.load(p.xf, at, ok, 0.0f);
    t.store(p.rf, r * 3, plgpu::sum(xf));
    t.store(p.rf, r * 3 + 1, plgpu::max(t.load(p.xf, at, ok, -kInf)));
    t.store(p.rf, r * 3 + 2, plgpu::min(t.load(p.xf, at, ok, kInf)));
    t.store(p.ri, r * 3, plgpu::sum(t.load(p.xi, at, ok, 0)));
    t.store(p.ri, r * 3 + 1, plgpu::max(t.load(p.xi, at, ok, std::numeric_limits<int>::min())));
    t.store(p.ri, r * 3 + 2, plgpu::min(t.load(p.xi, at, ok, std::numeric_limits<int>::max())));
    t.store(p.ru, r * 3, plgpu::sum(t.load(p.xu, at, ok, 0u)));
    t.store(p.ru, r * 3 + 1, plgpu::max(t.load(p.xu, at, ok, 0u)));
    t.store(p.ru, r * 3 + 2, plgpu::min(t.load(p.xu, at, ok, 0xffffffffu)));
}

struct MaskedMathArgs {
    out<float> y;  // [1]
    out<int> yi;   // [1]
    in<float> x;
    in<int> xi;
    uniform<int> n;  // <= 2048
};

// Math that keeps a masked load's fill harmless: -inf * 2 - 1 is still -inf, and the int 1 / 2 is 0.
constexpr void masked_math(plgpu::program<256>& t, const MaskedMathArgs& p) {
    auto col = t.arange<kRow>();
    auto ok = col < p.n;
    t.store(p.y, 0, plgpu::max(t.load(p.x, col, ok, -std::numeric_limits<float>::infinity()) * 2.0f - 1.0f));
    t.store(p.yi, 0, plgpu::sum(t.load(p.xi, col, ok, 1) / 2));
}

struct ArgmaxArgs {
    out<float> fv;
    out<unsigned> fi;
    out<int> iv;
    out<unsigned> ii;
    in<float> xf;
    in<int> xi;
    uniform<int> n;
};

template <int T, int V>
constexpr void argmaxes(plgpu::program<T, V>& t, const ArgmaxArgs& p) {
    constexpr float kInf = std::numeric_limits<float>::infinity();
    auto r = t.program_id();
    auto col = t.template arange<kRow>();
    auto ok = col < p.n;
    auto [best, index] = plgpu::argmax(t.load(p.xf, r * p.n + col, ok, -kInf));
    t.store(p.fv, r, best);
    t.store(p.fi, r, index);
    auto [ibest, iindex] = plgpu::argmax(t.load(p.xi, r * p.n + col, ok, std::numeric_limits<int>::min()));
    t.store(p.iv, r, ibest);
    t.store(p.ii, r, iindex);
}

struct ScanArgs {
    out<float> yf;  // [rows, n]: the running inclusive prefix sum of each row
    out<int> yi;
    out<float> picks;  // [rows, 3]: tile[0], tile[kRow / 2 + 3], tile[kRow - 1] of each row's first tile (cumsum)
    in<float> xf;
    in<int> xi;
    uniform<int> n;  // any length: the row is swept in tiles of 2048
};

template <int T, int V>
constexpr void scans(plgpu::program<T, V>& t, const ScanArgs& p) {
    auto r = t.program_id();
    auto col = t.template arange<kRow>();
    auto first = plgpu::cumsum(t.load(p.xf, r * p.n + col, col < p.n, 0.0f));
    t.store(p.picks, r * 3, first[0]);
    t.store(p.picks, r * 3 + 1, first[kRow / 2 + 3]);
    t.store(p.picks, r * 3 + 2, first[kRow - 1]);
    t.for_range(0, p.n, kRow, std::tuple{0.0f, 0}, [&](auto off, auto run_f, auto run_i) {
        auto c = off + col;
        auto ok = c < p.n;
        auto sf = plgpu::cumsum(t.load(p.xf, r * p.n + c, ok, 0.0f)) + run_f;
        auto si = plgpu::cumsum(t.load(p.xi, r * p.n + c, ok, 0)) + run_i;
        t.store(p.yf, r * p.n + c, sf, ok);
        t.store(p.yi, r * p.n + c, si, ok);
        return std::tuple{sf[kRow - 1], si[kRow - 1]};  // past the end, masked lanes added 0: the row total
    });
}

struct AtomicArgs {
    out<unsigned> hist;  // [256]
    out<int> programs;   // [1]: +1 per program
    out<float> sums;     // [4]: sums[v % 4] += x
    in<unsigned> v;
    in<float> x;
    uniform<int> n;
};

template <int T, int V>
constexpr void atomics(plgpu::program<T, V>& t, const AtomicArgs& p) {
    auto i = t.program_id() * kRow + t.template arange<kRow>();
    auto ok = i < p.n;
    auto v = t.load(p.v, i, ok, 0u);
    t.atomic_add(p.hist, v, 1u, ok);
    t.atomic_add(p.programs, 0, 1);
    t.atomic_add(p.sums, v % 4u, t.load(p.x, i, ok, 0.0f), ok);
}

// Elementwise kernels add per thread.
constexpr void atomic_counts(plgpu::ctx& t, const AtomicArgs& p) {
    auto i = t.global_id();
    t.atomic_add(p.hist, t.load(p.v, i), 1u);
    t.atomic_add(p.programs, 0, 1);
    t.atomic_add(p.sums, t.load(p.v, i) % 4u, t.load(p.x, i));
}

constexpr int kB = 32;  // block size of the masked block test

struct BlockArgs {
    out<float> y;   // [(m / 32 + 2) * 32, (k / 32 + 2) * 32]: each block = the masked block at a shifted origin
    in<float> a;    // [m, k], row-major
    in<float> eye;  // [32, 32] identity
    uniform<int> m;
    uniform<int> k;
    uniform<int> dr;  // shift of each block's origin (may be negative)
    uniform<int> dc;
    uniform<int> ldy;
};

// Block (bi, bj) reads A's block at (32 bi + dr, 32 bj + dc) with bounds [0, m) x [0, k) and fill 0.5, and stores it
// through a dot with the identity (a dot is how a staged block is used). Transposed: element (r, c) is
// A[32 bj + dr + c][32 bi + dc + r], the bounds on A's own rows and columns.
// RowsOnly: bounds on A's rows only; the harness keeps every column inside A.
template <int Transposed, int RowsOnly = 0>
constexpr void masked_blocks(plgpu::program<128>& t, const BlockArgs& p) {
    auto bi = plgpu::cast<int>(t.program_id(1)), bj = plgpu::cast<int>(t.program_id(0));
    auto eye = t.load_block<kB, kB>(p.eye, 0, 0, kB);
    auto block = [&] {
        if constexpr (RowsOnly && Transposed) {
            return t.load_block_transposed<kB, kB>(p.a, bj * kB + p.dr, bi * kB + p.dc, p.k, plgpu::bounds{0, p.m},
                                                   0.5f);
        } else if constexpr (RowsOnly) {
            return t.load_block<kB, kB>(p.a, bi * kB + p.dr, bj * kB + p.dc, p.k, plgpu::bounds{0, p.m}, 0.5f);
        } else if constexpr (Transposed) {
            return t.load_block_transposed<kB, kB>(p.a, bj * kB + p.dr, bi * kB + p.dc, p.k, plgpu::bounds{0, p.m},
                                                   plgpu::bounds{0, p.k}, 0.5f);
        } else {
            return t.load_block<kB, kB>(p.a, bi * kB + p.dr, bj * kB + p.dc, p.k, plgpu::bounds{0, p.m},
                                        plgpu::bounds{0, p.k}, 0.5f);
        }
    }();
    t.store_block(p.y, bi * kB, bj * kB, p.ldy, plgpu::dot(block, eye, t.zeros<float, kB, kB>()));
}

// ---- staged expressions, 2-D gathers, shared arrays, range masks, sorts ------------------------------------------

constexpr int kS = 32;  // block size of the staged-expression tests

struct StageArgs {
    out<float> y;        // [m, n]
    in<float> a;         // [m, k]
    in<std::uint8_t> w;  // [n, k] q4 nibbles
    in<float> scales;    // [n * k / 32]
    in<float> src;       // [k, n] float
    in<int> perm;        // [k]: B's row r is src's row perm[r]
    in<float> bias;      // [n]
    in<float> rowscale;  // [m]
    uniform<int> n;
    uniform<int> k;
    uniform<int> nb;  // bias entries < nb are real, the rest read 0 (a masked 2-D gather)
};

// Y = ((A · dequant(W)ᵀ + A · P·src) + bias[col]) * rowscale[row]: the q4 operand through stage_transposed, the
// gathered one through stage, then two 2-D gathers in the epilogue.
constexpr void staged_q4(plgpu::program<128>& t, const StageArgs& p) {
    auto m0 = t.program_id(1) * kS, n0 = t.program_id(0) * kS;
    auto acc = t.for_range(0, p.k, kS, t.zeros<float, kS, kS>(), [&](auto k0, auto acc) {
        auto a = t.load_block<kS, kS>(p.a, m0, k0, p.k);
        // 4 weights per step (two bytes, one scale), and 2 gathered elements per step
        auto wq = t.stage_transposed<kS, kS, 4>([&](auto i, auto j) {
            auto idx = (n0 + i) * p.k + k0 + j;
            auto scale = t.load(p.scales, idx / 32);
            auto b0 = t.load(p.w, idx / 2), b1 = t.load(p.w, idx / 2 + 1);
            auto q = [&](auto nibble) { return (plgpu::cast<float>(nibble) - 8.0f) * scale; };
            return std::array{q(b0 & 15), q(b0 >> 4), q(b1 & 15), q(b1 >> 4)};
        });
        auto gathered = t.stage<kS, kS, 2>([&](auto r, auto c) {
            auto row = t.load(p.perm, k0 + r) * p.n + n0 + c;
            return std::array{t.load(p.src, row), t.load(p.src, row + 1)};
        });
        return plgpu::dot(a, gathered, plgpu::dot(a, wq, acc));
    });
    auto col = n0 + t.col_index<kS, kS>();
    auto bias = t.load(p.bias, col, col < p.nb, 0.0f);
    auto scale = t.load(p.rowscale, m0 + t.row_index<kS, 1>());
    t.store_block(p.y, m0, n0, p.n, (acc + bias) * scale);
}

struct SharedArgs {
    out<unsigned> counts;   // [256], zeroed: the histogram of x
    out<int> signed_sums;   // [256], zeroed: per bin, +1 for even x indices, -1 for odd ones
    out<unsigned> running;  // [programs * steps]: bin 7's count in this program after each step
    in<unsigned> x;         // [n], values in [0, 256)
    uniform<int> n;
};

constexpr int kSharedSteps = 4;

template <int T, int V>
constexpr void shared_hist(plgpu::program<T, V>& t, const SharedArgs& p) {
    constexpr int kTile = T * V;
    auto h = t.template shared<unsigned, 256>();
    auto s = t.template shared<int, 256>();
    auto base = plgpu::cast<int>(t.program_id()) * (kTile * kSharedSteps);
    t.for_range(0, kSharedSteps, 1, [&](auto step) {
        auto i = base + step * kTile + plgpu::cast<int>(t.template arange<kTile>());
        auto ok = i < p.n;
        auto b = t.load(p.x, i, ok, 0u);
        t.atomic_add(h, b, 1u, ok);
        t.atomic_add(s, b, 1 - 2 * (i & 1), ok);
        t.store(p.running, plgpu::cast<int>(t.program_id()) * kSharedSteps + step, t.load(h, 7));
    });
    constexpr int kBins = 256 > kTile ? 256 : kTile;
    auto bin = t.template arange<kBins>();
    auto real = bin < 256u;
    t.atomic_add(p.counts, bin, t.load(h, bin, real, 0u), real);
    t.atomic_add(p.signed_sums, bin, t.load(s, bin, real, 0), real);
}

struct RangeArgs {
    out<int> y;  // bit 0: lo <= x < hi; bit 1: (hi > x) & (lo <= x) & (x != 5); bit 2: unsigned x in [ulo, uhi)
    in<int> x;
    uniform<int> lo;
    uniform<int> hi;
    uniform<unsigned> ulo;
    uniform<unsigned> uhi;
};

constexpr int kRangeTile = 1024;

// Three range masks, one bit each; the compares fold.
constexpr auto range_bits(const RangeArgs& p, const auto& x) {
    auto u = plgpu::cast<unsigned>(x);
    auto b0 = (x >= p.lo) & (x < p.hi);
    auto b1 = (p.hi > x) & (x != 5) & (p.lo <= x);
    auto b2 = (u >= p.ulo) & (u < p.uhi);
    return plgpu::where(b0, 1, 0) + plgpu::where(b1, 2, 0) + plgpu::where(b2, 4, 0);
}
// Program kernel: tiles.
constexpr void range_masks(plgpu::program<256>& t, const RangeArgs& p) {
    auto i = t.program_id() * kRangeTile + t.arange<kRangeTile>();
    t.store(p.y, i, range_bits(p, t.load(p.x, i)));
}
// Elementwise kernel: per-thread scalars, as in the 3x3 filter.
constexpr void range_masks_ctx(plgpu::ctx& t, const RangeArgs& p) {
    auto i = t.global_id();
    t.store(p.y, i, range_bits(p, t.load(p.x, i)));
}

// An int x tested against an int bound and an unsigned one: the two compares convert x differently, so they can't fold.
constexpr void mixed_range(plgpu::ctx& t, const RangeArgs& p) {
    auto i = t.global_id();
    auto x = t.load(p.x, i);
    t.store(p.y, i, plgpu::where((x >= p.lo) & (x < p.uhi), 1, 0));
}

struct IndexSumArgs {
    out<unsigned> y;    // [128]
    in<std::int8_t> x;  // [128]
    plgpu::uniform<int> n;
};
// Negative int literals next to unsigned values, and a loop that sums its own index. The 8-bit load in a vector program
// gives the kernel an _aligned variant, which runs when n is a multiple of 4.
constexpr void index_sum(plgpu::program<32, 4>& t, const IndexSumArgs& p) {
    t.program_id();  // unused: the shader then has no program count, and the runtime mustn't bind one
    auto i = t.arange<128>();
    auto u = plgpu::cast<unsigned>(t.load(p.x, i));
    auto s = t.for_range(0, p.n, 1, u, [&](auto j, auto c) { return c + plgpu::cast<unsigned>(j); });
    t.store(p.y, i, s + (u & -8) + plgpu::where(u > -100, u, -7));
}

// Loops that add a tile's sum to a scalar: one sum computed in the loop, one before it.
struct LoopSumArgs {
    out<unsigned> y;  // [128] inside, [128] before
    in<unsigned> x;
    plgpu::uniform<int> n;
};
constexpr void loop_sums(plgpu::program<128>& t, const LoopSumArgs& p) {
    auto i = t.arange<128>();
    auto before = plgpu::sum(t.load(p.x, i));
    auto a = t.for_range(0, p.n, 1, 0u, [&](auto j, auto c) {
        return c + plgpu::sum(t.load(p.x, plgpu::cast<unsigned>(j) * 128u + i));
    });
    auto b = t.for_range(0, p.n, 1, 0u, [&](auto, auto c) { return c + before; });
    t.store(p.y, i, a + i);
    t.store(p.y, 128u + i, b + i);
}

struct CountArgs {
    out<unsigned> y;
};
constexpr void count_up(plgpu::program<32>& t, const CountArgs& p) {  // y[i] = i + 1
    auto i = t.program_id() * 32 + t.arange<32>();
    t.store(p.y, i, i + 1u);
}

constexpr float kLastKey = std::bit_cast<float>(0x7fffffffu);   // the largest float in total order (a +NaN)
constexpr float kFirstKey = std::bit_cast<float>(0xffffffffu);  // the smallest (a -NaN)

struct SortArgs {
    out<float> yf;     // [rows, n]: each row ascending
    out<int> yi;       // descending
    out<unsigned> yu;  // ascending
    in<float> xf;
    in<int> xi;
    in<unsigned> xu;
    uniform<int> n;  // <= 2048 per row
};

template <int T, int V, int N = kRow>  // N: the tile (varied to reach each form of the sort network)
constexpr void sorts(plgpu::program<T, V>& t, const SortArgs& p) {
    auto r = t.program_id();
    auto col = t.template arange<N>();
    auto ok = col < p.n;
    auto at = r * p.n + col;
    t.store(p.yf, at, plgpu::sort(t.load(p.xf, at, ok, kLastKey)), ok);
    t.store(p.yi, at, plgpu::sort(t.load(p.xi, at, ok, std::numeric_limits<int>::min()), plgpu::descending), ok);
    t.store(p.yu, at, plgpu::sort(t.load(p.xu, at, ok, 0xffffffffu)), ok);
}

struct ArgsortArgs {
    out<float> keys;      // [rows, n]: sorted keys
    out<unsigned> order;  // [rows, n]: their original positions
    in<float> x;
    uniform<int> n;
};

template <int T, int V, int Descending, int N = kRow>
constexpr void argsorts(plgpu::program<T, V>& t, const ArgsortArgs& p) {
    auto r = t.program_id();
    auto col = t.template arange<N>();
    auto ok = col < p.n;
    auto at = r * p.n + col;
    if constexpr (Descending) {
        // computed float values (not arange), so they're gathered through the sorted positions
        auto [k, v] = plgpu::sort_by_key(t.load(p.x, at, ok, kFirstKey), plgpu::cast<float>(col) * 0.5f - 3.0f,
                                         plgpu::descending);
        t.store(p.keys, at, k, ok);
        t.store(p.order, at, plgpu::cast<unsigned>((v + 3.0f) * 2.0f), ok);
    } else {
        auto [k, v] = plgpu::sort_by_key(t.load(p.x, at, ok, kLastKey), col);
        t.store(p.keys, at, k, ok);
        t.store(p.order, at, v, ok);
    }
}

struct PermuteArgs {
    out<float> y;  // [rows, n]: y[i] = x[min(index[i], 2047)] within the row's tile
    in<float> x;
    in<int> index;
    uniform<int> n;
};

template <int T, int V>
constexpr void permutes(plgpu::program<T, V>& t, const PermuteArgs& p) {
    auto r = t.program_id();
    auto col = t.template arange<kRow>();
    auto ok = col < p.n;
    auto at = r * p.n + col;
    t.store(p.y, at, plgpu::permute(t.load(p.x, at, ok, -1.0f), t.load(p.index, at, ok, 0)), ok);
}

// ---- plgpu::half buffers (Metal, OpenCL, CUDA) ---------------------------------------------------------------

constexpr int kHalfTile = 1024;

struct HalfArgs {
    out<plgpu::half> y;  // cast<half>(x): rounded at the store
    out<float> z;        // cast<float>(cast<half>(x)) - x: rounded at the cast, then computed with
    out<float> w;        // cast<float>(h), h masked with a fill of 0.25
    in<float> x;
    in<plgpu::half> h;
    uniform<int> n;
};

template <int T, int V>
constexpr void halves(plgpu::program<T, V>& t, const HalfArgs& p) {
    auto i = t.program_id() * kHalfTile + t.template arange<kHalfTile>();
    auto ok = i < p.n;
    auto x = t.load(p.x, i, ok, 0.0f);
    t.store(p.y, i, plgpu::cast<plgpu::half>(x), ok);
    t.store(p.z, i, plgpu::cast<float>(plgpu::cast<plgpu::half>(x)) - x, ok);
    t.store(p.w, i, plgpu::cast<float>(t.load(p.h, i, ok, 0.25f)), ok);
}

struct HalfBlockArgs {
    out<plgpu::half> y;   // [m, k]: cast<half>(A + cast<half>(B)), through two dots with the identity
    in<plgpu::half> a;    // [m, k], read with bounds [0, m) x [0, k) at a shifted origin, fill 0.5
    in<float> b;          // [m, k], rounded to half by a stage body
    in<plgpu::half> eye;  // [32, 32]
    uniform<int> m;
    uniform<int> k;
};

template <int Transposed>
constexpr void half_blocks(plgpu::program<128>& t, const HalfBlockArgs& p) {
    auto r0 = plgpu::cast<int>(t.program_id(1)) * kB, c0 = plgpu::cast<int>(t.program_id(0)) * kB;
    auto eye = t.load_block<kB, kB>(p.eye, 0, 0, kB);
    auto block = [&] {
        if constexpr (Transposed) {  // element (r, c) = A[c0 + c - 1][r0 + r + 2]
            return t.load_block_transposed<kB, kB>(p.a, c0 - 1, r0 + 2, p.k, plgpu::bounds{0, p.m},
                                                   plgpu::bounds{0, p.k}, 0.5f);
        } else {  // element (r, c) = A[r0 + r - 1][c0 + c + 2]
            return t.load_block<kB, kB>(p.a, r0 - 1, c0 + 2, p.k, plgpu::bounds{0, p.m}, plgpu::bounds{0, p.k}, 0.5f);
        }
    }();
    auto rounded =
        t.stage<kB, kB>([&](auto r, auto c) { return plgpu::cast<plgpu::half>(t.load(p.b, (r0 + r) * p.k + c0 + c)); });
    auto sum = plgpu::dot(rounded, eye, plgpu::dot(block, eye, t.zeros<float, kB, kB>()));
    t.store_block(p.y, r0, c0, p.k, plgpu::cast<plgpu::half>(sum));
}

// ---- harness ---------------------------------------------------------------------------------------------------

template <class T>
std::vector<T> random_values(std::size_t n, unsigned seed, T lo, T hi) {
    std::mt19937 rng(seed);
    std::vector<T> v(n);
    if constexpr (std::is_floating_point_v<T>) {
        std::uniform_real_distribution<T> d(lo, hi);
        for (T& x : v) x = d(rng);
    } else {
        std::uniform_int_distribution<long long> d(lo, hi);
        for (T& x : v) x = static_cast<T>(d(rng));
    }
    return v;
}

template <template <auto> class KernelT, class Device>
struct Features : plgpu_test::Backend<KernelT, Device> {
    using Base = plgpu_test::Backend<KernelT, Device>;
    using Base::dev, Base::ok, Base::upload, Base::ran, Base::report;
    template <auto K>
    auto load() {  // not a using-declaration: load<k>() wouldn't parse as a template from a dependent base
        return Base::template load<K>();
    }

    void masks() {
        auto k = load<mask_logic>();
        if (!k) return;
        const int n = 5001;
        const auto xv = random_values<float>(n, 1, -1.0f, 1.0f);
        auto x = upload(xv), y = upload(std::vector<float>(n));
        if (!ran(dev.dispatch(*k, {.y = y, .x = x, .n = n}, std::size_t(n)), "mask_logic")) return;
        const auto got = dev.download(y);
        int wrong = 0;
        for (int i = 0; i < n; ++i) {
            const bool band = xv[i] > -0.5f && !(xv[i] > 0.5f), edge = i == 0 || i == n - 1;
            wrong += got[i] != ((band != edge) ? xv[i] : 0.0f);
        }
        report("mask logic", wrong == 0, std::format("{} of {} wrong", wrong, n));
        // The same masks in a require(): n = 0 must be refused before dispatch.
        const auto refused = dev.dispatch(*k, {.y = y, .x = x, .n = 0}, 1);
        report("mask logic in require()", !refused && refused.error().find("0 < n <= 1000000") != std::string::npos,
               refused ? "dispatched" : refused.error());
    }

    template <int T, int V>
    void reduce(int n) {
        auto k = load<reductions<T, V>>();
        if (!k) return;
        const int rows = 5;
        const auto xf = random_values<float>(std::size_t(rows) * n, 2, -10.0f, 10.0f);
        const auto xi = random_values<int>(std::size_t(rows) * n, 3, -100000, 100000);
        const auto xu = random_values<unsigned>(std::size_t(rows) * n, 4, 1u, 3000000u);
        auto f = upload(std::vector<float>(rows * 3)), fi = upload(xf);
        auto i = upload(std::vector<int>(rows * 3)), ii = upload(xi);
        auto u = upload(std::vector<unsigned>(rows * 3)), uu = upload(xu);
        if (!ran(dev.dispatch(*k, {.rf = f, .ri = i, .ru = u, .xf = fi, .xi = ii, .xu = uu, .n = n}, rows),
                 "reductions")) {
            return;
        }
        const auto gf = dev.download(f);
        const auto gi = dev.download(i);
        const auto gu = dev.download(u);
        int wrong = 0;
        double worst_sum = 0;
        for (int r = 0; r < rows; ++r) {
            auto row = [&](const auto& v) { return std::span(v).subspan(std::size_t(r) * n, n); };
            double s = 0;
            for (float v : row(xf)) s += v;
            worst_sum = plgpu_test::worse(worst_sum, std::abs(gf[r * 3] - s) / (10.0 * n));
            wrong += gf[r * 3 + 1] != std::ranges::max(row(xf)) || gf[r * 3 + 2] != std::ranges::min(row(xf));
            long long si = 0;
            unsigned su = 0;
            for (int v : row(xi)) si += v;
            for (unsigned v : row(xu)) su += v;
            wrong += gi[r * 3] != si || gi[r * 3 + 1] != std::ranges::max(row(xi)) ||
                     gi[r * 3 + 2] != std::ranges::min(row(xi));
            wrong += gu[r * 3] != su || gu[r * 3 + 1] != std::ranges::max(row(xu)) ||
                     gu[r * 3 + 2] != std::ranges::min(row(xu));
        }
        report(std::format("sum/max/min <{}, {}> n={}", T, V, n), wrong == 0 && worst_sum < 1e-6,
               std::format("{} wrong, float sum err {:.1e} (of max)", wrong, worst_sum));
    }

    template <int T, int V>
    void argmax(int n) {
        auto k = load<argmaxes<T, V>>();
        if (!k) return;
        const int rows = 6;
        auto xf = random_values<float>(std::size_t(rows) * n, 5, -1.0f, 1.0f);
        auto xi = random_values<int>(std::size_t(rows) * n, 6, -50, 50);  // many ties
        xf[std::size_t(n - 1)] = xf[7] = 3.0f;                            // row 0: a tie, lowest wins
        xf[std::size_t(n) + n - 1] = 5.0f;                                // row 1: the last element
        auto fv = upload(std::vector<float>(rows)), iv = upload(std::vector<int>(rows));
        auto fi = upload(std::vector<unsigned>(rows)), ii = upload(std::vector<unsigned>(rows));
        auto bf = upload(xf), bi = upload(xi);
        if (!ran(dev.dispatch(*k, {.fv = fv, .fi = fi, .iv = iv, .ii = ii, .xf = bf, .xi = bi, .n = n}, rows),
                 "argmax")) {
            return;
        }
        const auto gfv = dev.download(fv);
        const auto gfi = dev.download(fi);
        const auto giv = dev.download(iv);
        const auto gii = dev.download(ii);
        int wrong = 0;
        for (int r = 0; r < rows; ++r) {
            auto best_of = [&](const auto& v) {
                std::size_t b = 0;
                for (std::size_t j = 1; j < std::size_t(n); ++j) {
                    if (v[std::size_t(r) * n + j] > v[std::size_t(r) * n + b]) b = j;
                }
                return b;
            };
            const std::size_t bf_ = best_of(xf), bi_ = best_of(xi);
            wrong += gfi[r] != bf_ || gfv[r] != xf[std::size_t(r) * n + bf_];
            wrong += gii[r] != bi_ || giv[r] != xi[std::size_t(r) * n + bi_];
        }
        report(std::format("argmax <{}, {}> n={}", T, V, n), wrong == 0,
               std::format("{} of {} wrong", wrong, rows * 2));
    }

    template <int T, int V>
    void scan(int n) {
        auto k = load<scans<T, V>>();
        if (!k) return;
        const int rows = 3;
        const auto xf = random_values<float>(std::size_t(rows) * n, 7, 0.0f, 1.0f);
        const auto xi = random_values<int>(std::size_t(rows) * n, 8, -1000, 1000);
        auto yf = upload(std::vector<float>(xf.size())), picks = upload(std::vector<float>(rows * 3));
        auto yi = upload(std::vector<int>(xi.size()));
        auto bf = upload(xf), bi = upload(xi);
        if (!ran(dev.dispatch(*k, {.yf = yf, .yi = yi, .picks = picks, .xf = bf, .xi = bi, .n = n}, rows), "scan")) {
            return;
        }
        const auto gf = dev.download(yf);
        const auto gi = dev.download(yi);
        const auto gp = dev.download(picks);
        double worst = 0;
        int wrong = 0;
        for (int r = 0; r < rows; ++r) {
            double sf = 0;
            long long si = 0;
            std::vector<double> first(kRow);
            for (int j = 0; j < n; ++j) {
                const std::size_t o = std::size_t(r) * n + j;
                sf += xf[o];
                si += xi[o];
                if (j < kRow) first[std::size_t(j)] = sf;
                worst = plgpu_test::worse(worst, std::abs(gf[o] - sf) / std::max(1.0, sf));
                wrong += gi[o] != si;
            }
            for (int j = n; j < kRow; ++j) first[std::size_t(j)] = j > 0 ? first[std::size_t(j - 1)] : 0;
            const int at[] = {0, kRow / 2 + 3, kRow - 1};
            for (int q = 0; q < 3; ++q)
                worst = plgpu_test::worse(worst, std::abs(gp[r * 3 + q] - first[std::size_t(at[q])]) /
                                                     std::max(1.0, first[std::size_t(at[q])]));
        }
        report(std::format("cumsum + tile[k] <{}, {}> n={}", T, V, n), wrong == 0 && worst < 1e-5,
               std::format("{} int wrong, float rel err {:.1e}", wrong, worst));
    }

    template <auto K>
    void atomic(int n, bool program_kernel) {
        auto k = load<K>();
        if (!k) return;
        const auto vv = random_values<unsigned>(std::size_t(n), 9, 0u, 255u);
        const auto xv = random_values<float>(std::size_t(n), 10, 0.0f, 1.0f);
        auto hist = upload(std::vector<unsigned>(256)), programs = upload(std::vector<int>(1));
        auto sums = upload(std::vector<float>(4)), v = upload(vv), x = upload(xv);
        const std::size_t count = program_kernel ? std::size_t((n + kRow - 1) / kRow) : std::size_t(n);
        if (!ran(dev.dispatch(*k, {.hist = hist, .programs = programs, .sums = sums, .v = v, .x = x, .n = n}, count),
                 "atomics")) {
            return;
        }
        std::vector<unsigned> rh(256);
        double rs[4] = {};
        for (int i = 0; i < n; ++i) {
            ++rh[vv[i]];
            rs[vv[i] % 4] += xv[i];
        }
        const auto gh = dev.download(hist);
        const auto gp = dev.download(programs);
        const auto gs = dev.download(sums);
        const int bins_wrong =
            int(std::ranges::count_if(std::views::iota(0, 256), [&](int b) { return gh[b] != rh[b]; }));
        double worst = 0;
        for (int q = 0; q < 4; ++q) worst = plgpu_test::worse(worst, std::abs(gs[q] - rs[q]) / rs[q]);
        const bool pass = bins_wrong == 0 && gp[0] == int(count) && worst < 1e-4;
        report(std::format("atomic_add {} n={}", plgpu::kernel_name<K>(), n), pass,
               std::format("{} bins wrong, count {} of {}, float rel err {:.1e}", bins_wrong, gp[0], count, worst));
    }

    template <int Tr, int Rows = 0>
    void blocks(int m, int kk, int dr, int dc) {
        auto k = load<masked_blocks<Tr, Rows>>();
        if (!k) return;
        const auto av = random_values<float>(std::size_t(m) * kk, 11, -1.0f, 1.0f);
        std::vector<float> eye(kB * kB);
        for (int i = 0; i < kB; ++i) eye[std::size_t(i * kB + i)] = 1.0f;
        // Plain blocks tile A's rows x columns, transposed ones its columns x rows; one extra block each way. Rows
        // only: just the blocks whose columns lie inside A (kk a multiple of 32, dc = 0).
        const int col_blocks = Rows ? kk / kB : (kk + kB - 1) / kB + 1, row_blocks = (m + kB - 1) / kB + 1;
        const int br = Tr ? col_blocks : row_blocks, bc = Tr ? row_blocks : col_blocks;
        const int ldy = bc * kB;
        auto a = upload(av), e = upload(eye), y = upload(std::vector<float>(std::size_t(br) * kB * ldy));
        const typename Device::Groups grid{.x = std::size_t(bc), .y = std::size_t(br)};
        if (!ran(dev.dispatch(*k, {.y = y, .a = a, .eye = e, .m = m, .k = kk, .dr = dr, .dc = dc, .ldy = ldy}, grid),
                 "masked_blocks")) {
            return;
        }
        const auto got = dev.download(y);
        int wrong = 0;
        auto at = [&](int r, int c) {
            return r >= 0 && r < m && c >= 0 && c < kk ? av[std::size_t(r) * kk + c] : 0.5f;
        };
        for (int bi = 0; bi < br; ++bi) {
            for (int bj = 0; bj < bc; ++bj) {
                for (int r = 0; r < kB; ++r) {
                    for (int c = 0; c < kB; ++c) {
                        const float want =
                            Tr ? at(bj * kB + dr + c, bi * kB + dc + r) : at(bi * kB + dr + r, bj * kB + dc + c);
                        wrong += got[std::size_t(bi * kB + r) * ldy + bj * kB + c] != want;
                    }
                }
            }
        }
        report(std::format("masked load_block{}{} {}x{} shift ({}, {})", Tr ? "_transposed" : "",
                           Rows ? " (rows only)" : "", m, kk, dr, dc),
               wrong == 0, std::format("{} of {} wrong", wrong, br * bc * kB * kB));
    }

    void staged() {
        auto k = load<staged_q4>();
        if (!k) return;
        const int m = 64, n = 96, kk = 128, nb = 80;
        const auto av = random_values<float>(std::size_t(m) * kk, 21, -1.0f, 1.0f);
        const auto wv = random_values<int>(std::size_t(n) * kk / 2, 22, 0, 255);
        const auto sv = random_values<float>(std::size_t(n) * kk / 32, 23, 0.01f, 0.1f);
        const auto srcv = random_values<float>(std::size_t(kk) * n, 24, -1.0f, 1.0f);
        const auto biasv = random_values<float>(std::size_t(n), 25, -1.0f, 1.0f);
        const auto scalev = random_values<float>(std::size_t(m), 26, 0.5f, 2.0f);
        std::vector<int> perm(static_cast<std::size_t>(kk));
        for (int r = 0; r < kk; ++r) perm[std::size_t(r)] = (r * 37 + 11) % kk;
        std::vector<std::uint8_t> bytes(wv.begin(), wv.end());
        auto y = upload(std::vector<float>(std::size_t(m) * n));
        auto a = upload(av), w = upload(bytes), sc = upload(sv), src = upload(srcv), pr = upload(perm),
             bias = upload(biasv), rs = upload(scalev);
        const typename Device::Groups grid{.x = std::size_t(n / kS), .y = std::size_t(m / kS)};
        if (!ran(dev.dispatch(*k,
                              {.y = y,
                               .a = a,
                               .w = w,
                               .scales = sc,
                               .src = src,
                               .perm = pr,
                               .bias = bias,
                               .rowscale = rs,
                               .n = n,
                               .k = kk,
                               .nb = nb},
                              grid),
                 "staged_q4")) {
            return;
        }
        const auto got = dev.download(y);
        double worst = 0, peak = 0;
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < n; ++c) {
                double acc = 0;
                for (int j = 0; j < kk; ++j) {
                    const std::size_t idx = std::size_t(c) * kk + j;
                    const int q = (bytes[idx / 2] >> (idx % 2 * 4)) & 15;
                    const double wd = (q - 8) * double(sv[idx / 32]);
                    acc += double(av[std::size_t(r) * kk + j]) *
                           (wd + double(srcv[std::size_t(perm[std::size_t(j)]) * n + c]));
                }
                const double want = (acc + (c < nb ? biasv[std::size_t(c)] : 0.0)) * scalev[std::size_t(r)];
                worst = plgpu_test::worse(worst, std::abs(got[std::size_t(r) * n + c] - want));
                peak = std::max(peak, std::abs(want));
            }
        }
        report("stage q4 + gather, 2-D gathers", worst / peak < 1e-5,
               std::format("max scaled error {:.1e}", worst / peak));
    }

    template <int T, int V>
    void shared(int n) {
        auto k = load<shared_hist<T, V>>();
        if (!k) return;
        constexpr int per_program = T * V * kSharedSteps;
        const int programs = (n + per_program - 1) / per_program;
        const auto xv = random_values<unsigned>(std::size_t(n), 31, 0u, 255u);
        auto counts = upload(std::vector<unsigned>(256)), x = upload(xv);
        auto sums = upload(std::vector<int>(256));
        auto running = upload(std::vector<unsigned>(std::size_t(programs) * kSharedSteps));
        if (!ran(dev.dispatch(*k, {.counts = counts, .signed_sums = sums, .running = running, .x = x, .n = n},
                              std::size_t(programs)),
                 "shared_hist")) {
            return;
        }
        std::vector<unsigned> want(256);
        std::vector<int> want_sums(256);
        std::vector<unsigned> want_running(std::size_t(programs) * kSharedSteps);
        for (int i = 0; i < n; ++i) {
            ++want[xv[std::size_t(i)]];
            want_sums[xv[std::size_t(i)]] += i % 2 ? -1 : 1;
        }
        for (int pgm = 0; pgm < programs; ++pgm) {
            unsigned c = 0;
            for (int st = 0; st < kSharedSteps; ++st) {
                for (int e = 0; e < T * V; ++e) {
                    const int i = pgm * per_program + st * T * V + e;
                    c += i < n && xv[std::size_t(i)] == 7;
                }
                want_running[std::size_t(pgm * kSharedSteps + st)] = c;
            }
        }
        const bool pass =
            dev.download(counts) == want && dev.download(sums) == want_sums && dev.download(running) == want_running;
        report(std::format("shared histogram {} n={}", plgpu::kernel_name<shared_hist<T, V>>(), n), pass,
               pass ? "exact" : "mismatch");
    }

    template <auto K>
    void ranges(bool program) {
        auto k = load<K>();
        if (!k) return;
        constexpr int kMin = std::numeric_limits<int>::min(), kMax = std::numeric_limits<int>::max();
        const int n = 4 * kRangeTile;
        auto xv = random_values<int>(std::size_t(n), 41, -300, 300);
        const int specials[] = {kMin, kMin + 1, -11, -10, -9, -1, 0, 1, 4, 5, 6, 9, 10, 11, 99, 100, kMax - 1, kMax};
        for (std::size_t s = 0; s < std::size(specials); ++s) xv[s] = specials[s];
        auto x = upload(xv), y = upload(std::vector<int>(std::size_t(n)));
        struct Case {
            int lo, hi;
            unsigned ulo, uhi;
        };
        const Case cases[] = {
            {-10, 10, 0u, 100u},           {5, 5, 100u, 50u}, {10, -10, 0xfffffff0u, 0xffffffffu},
            {kMin, kMax, 0u, 0xffffffffu}, {0, 100, 5u, 6u},  {kMin, kMin + 1, 0x80000000u, 0x80000001u}};
        int wrong = 0;
        for (const Case& c : cases) {
            const auto r = program
                               ? dev.dispatch(*k, {.y = y, .x = x, .lo = c.lo, .hi = c.hi, .ulo = c.ulo, .uhi = c.uhi},
                                              std::size_t(n / kRangeTile))
                               : dev.dispatch(*k, {.y = y, .x = x, .lo = c.lo, .hi = c.hi, .ulo = c.ulo, .uhi = c.uhi},
                                              std::size_t(n));
            if (!ran(r, "range_masks")) return;
            const auto got = dev.download(y);
            for (int i = 0; i < n; ++i) {
                const int v = xv[std::size_t(i)];
                const unsigned u = static_cast<unsigned>(v);
                const int want = (c.lo <= v && v < c.hi ? 1 : 0) + (c.lo <= v && v < c.hi && v != 5 ? 2 : 0) +
                                 (c.ulo <= u && u < c.uhi ? 4 : 0);
                wrong += got[std::size_t(i)] != want;
            }
        }
        // The fold must have happened: no >= left in the emitted kernel.
        const std::string_view msl = plgpu::compile<plgpu::metal, K>();
        const bool folded = msl.find(" >= ") == std::string_view::npos;
        report(std::format("range masks {}", plgpu::kernel_name<K>()), wrong == 0 && folded,
               std::format("{} wrong of {}; {}", wrong, n * int(std::size(cases)), folded ? "folded" : "NOT folded"));
    }

    void masked_fills() {
        auto k = load<masked_math>();
        if (!k) return;
        const int n = 1500;
        auto y = dev.template buffer<float>(1);
        auto yi = dev.template buffer<int>(1);
        // All negative, so a leaked fill of 0 would win the max; 3 / 2 = 1 per element.
        auto x = upload(std::vector<float>(n, -5.0f));
        auto xi = upload(std::vector<int>(n, 3));
        if (!ran(dev.dispatch(*k, {.y = y, .yi = yi, .x = x, .xi = xi, .n = n}, 1), "masked fills")) return;
        const float best = dev.download(y)[0];
        const int total = dev.download(yi)[0];
        report("math on masked fills", best == -11.0f && total == n, std::format("max {}, sum {}", best, total));
    }

    void mixed_ranges() {
        auto k = load<mixed_range>();
        if (!k) return;
        const std::vector<int> xv{-5, -1, 0, 3, 4, 5, 9, std::numeric_limits<int>::min()};
        int wrong = 0;
        for (const int lo : {-1, 0, 4}) {
            for (const unsigned uhi : {5u, 0xffffffffu}) {
                auto x = upload(xv), y = upload(std::vector<int>(xv.size()));
                if (!ran(dev.dispatch(*k, {.y = y, .x = x, .lo = lo, .uhi = uhi}, xv.size()), "mixed_range")) return;
                const auto got = dev.download(y);
                for (std::size_t i = 0; i < xv.size(); ++i) {
                    wrong += got[i] != (xv[i] >= lo && static_cast<unsigned>(xv[i]) < uhi ? 1 : 0);
                }
            }
        }
        report("range mask, int and unsigned", wrong == 0, std::format("{} wrong", wrong));
    }

    void index_sums() {
        auto k = load<index_sum>();
        if (!k) return;
        const auto xv = random_values<std::int8_t>(128, 61, -128, 127);
        int wrong = 0;
        for (const int n : {0, 5, 8}) {
            auto x = upload(xv);
            auto y = upload(std::vector<unsigned>(128));
            if (!ran(dev.dispatch(*k, {.y = y, .x = x, .n = n}, 1), "index_sum")) return;
            const auto got = dev.download(y);
            for (std::size_t i = 0; i < xv.size(); ++i) {
                const auto u = static_cast<unsigned>(int{xv[i]});
                const unsigned sum = u + static_cast<unsigned>(n * (n - 1) / 2);
                wrong += got[i] != sum + (u & -8) + (u > static_cast<unsigned>(-100) ? u : static_cast<unsigned>(-7));
            }
        }
        report("negative literals, index sum", wrong == 0, std::format("{} wrong", wrong));
    }

    void loop_sum() {
        auto k = load<loop_sums>();
        if (!k) return;
        std::vector<unsigned> xv(3 * 128);
        std::iota(xv.begin(), xv.end(), 5u);
        auto x = upload(xv);
        int wrong = 0;
        for (const int n : {0, 1, 3}) {
            auto y = upload(std::vector<unsigned>(256));
            if (!ran(dev.dispatch(*k, {.y = y, .x = x, .n = n}, 1), "loop_sums")) return;
            const auto got = dev.download(y);
            const unsigned inside = std::accumulate(xv.begin(), xv.begin() + n * 128, 0u);
            const unsigned before = std::accumulate(xv.begin(), xv.begin() + 128, 0u) * static_cast<unsigned>(n);
            for (unsigned i = 0; i < 128; ++i) wrong += (got[i] != inside + i) + (got[128 + i] != before + i);
        }
        report("sums added in a loop", wrong == 0, std::format("{} wrong", wrong));
    }

    // Groups{3} must run the same three programs as a count of 3, from the device and in a batch.
    void groups() {
        auto k = load<count_up>();
        if (!k) return;
        const typename Device::Groups grid{.x = 3};
        std::vector<unsigned> want(128);
        std::iota(want.begin(), want.begin() + 96, 1u);
        auto direct = upload(std::vector<unsigned>(128)), batched = upload(std::vector<unsigned>(128));
        if (!ran(dev.dispatch(*k, {.y = direct}, grid), "count_up")) return;
        auto batch = dev.batch();
        if (!ran(batch.dispatch(*k, {.y = batched}, grid), "count_up in a batch")) return;
        if (!ran(batch.run(), "count_up batch")) return;
        const bool pass = dev.download(direct) == want && dev.download(batched) == want;
        report("Groups on a 1-D kernel", pass, pass ? "exact" : "mismatch");
    }

    void fresh_buffers() {
        int dirty = 0;
        for (std::size_t n = 1; n <= 200; ++n) {
            dirty +=
                std::ranges::any_of(dev.download(dev.template buffer<unsigned>(n)), [](unsigned v) { return v != 0; });
        }
        report("new buffers are zero", dirty == 0, std::format("{} of 200 dirty", dirty));
    }

    // The reference order is IEEE total order, as the kernels' keys are.
    static unsigned total_order(float f) {
        const unsigned u = std::bit_cast<unsigned>(f);
        return u ^ ((u >> 31) != 0 ? 0xffffffffu : 0x80000000u);
    }
    static std::vector<float> awkward_floats(std::size_t count, unsigned seed) {
        auto v = random_values<float>(count, seed, -4.0f, 4.0f);
        for (std::size_t i = 0; i < count; ++i) {
            if (i % 5 == 0) v[i] = std::round(v[i]);  // duplicates
            if (i % 97 == 3) v[i] = std::numeric_limits<float>::quiet_NaN();
            if (i % 97 == 11) v[i] = -std::numeric_limits<float>::quiet_NaN();
            if (i % 89 == 5) v[i] = -0.0f;
            if (i % 89 == 6) v[i] = 0.0f;
            if (i % 83 == 7) v[i] = std::numeric_limits<float>::infinity();
            if (i % 83 == 8) v[i] = -std::numeric_limits<float>::infinity();
        }
        return v;
    }

    template <int T, int V, int N = kRow>
    void sort(int n) {
        auto k = load<sorts<T, V, N>>();
        if (!k) return;
        const int rows = 4;
        const std::size_t count = std::size_t(rows) * n;
        const auto xf = awkward_floats(count, 21);
        auto xi = random_values<int>(count, 22, -1000, 1000);
        auto xu = random_values<unsigned>(count, 23, 0u, 5000u);
        xi[0] = std::numeric_limits<int>::min();
        xi[1] = std::numeric_limits<int>::max();
        xu[2] = 0xffffffffu;
        xu[3] = 0;
        auto f = upload(std::vector<float>(count)), fi = upload(xf);
        auto i = upload(std::vector<int>(count)), ii = upload(xi);
        auto u = upload(std::vector<unsigned>(count)), uu = upload(xu);
        if (!ran(dev.dispatch(*k, {.yf = f, .yi = i, .yu = u, .xf = fi, .xi = ii, .xu = uu, .n = n}, rows), "sorts")) {
            return;
        }
        const auto gf = dev.download(f);
        const auto gi = dev.download(i);
        const auto gu = dev.download(u);
        int wrong = 0;
        for (int r = 0; r < rows; ++r) {
            const std::size_t lo = std::size_t(r) * n, hi = lo + n;
            std::vector<float> rf(xf.begin() + lo, xf.begin() + hi);
            std::ranges::sort(rf, {}, total_order);
            std::vector<int> ri(xi.begin() + lo, xi.begin() + hi);
            std::ranges::sort(ri, std::greater<>{});
            std::vector<unsigned> ru(xu.begin() + lo, xu.begin() + hi);
            std::ranges::sort(ru);
            for (int c = 0; c < n; ++c) {
                wrong += std::bit_cast<unsigned>(gf[lo + c]) != std::bit_cast<unsigned>(rf[c]);
                wrong += gi[lo + c] != ri[c];
                wrong += gu[lo + c] != ru[c];
            }
        }
        report(std::format("sort <{}, {}> tile {} n={}", T, V, N, n), wrong == 0,
               std::format("{} of {} wrong", wrong, 3 * count));
    }

    template <int T, int V, int Descending, int N = kRow>
    void argsort(int n) {
        auto k = load<argsorts<T, V, Descending, N>>();
        if (!k) return;
        const int rows = 3;
        const std::size_t count = std::size_t(rows) * n;
        auto xv = awkward_floats(count, 24);
        for (std::size_t c = 0; c < count; c += 2) xv[c] = std::round(xv[c] * 0.5f);  // many ties
        auto x = upload(xv), keys = upload(std::vector<float>(count));
        auto order = upload(std::vector<unsigned>(count));
        if (!ran(dev.dispatch(*k, {.keys = keys, .order = order, .x = x, .n = n}, rows), "argsorts")) return;
        const auto gk = dev.download(keys);
        const auto go = dev.download(order);
        int wrong = 0;
        for (int r = 0; r < rows; ++r) {
            const std::size_t lo = std::size_t(r) * n;
            std::vector<unsigned> ref(n);
            std::iota(ref.begin(), ref.end(), 0u);
            std::ranges::stable_sort(ref, [&](unsigned a, unsigned b) {
                const unsigned ka = total_order(xv[lo + a]), kb = total_order(xv[lo + b]);
                return Descending ? ka > kb : ka < kb;
            });
            for (int c = 0; c < n; ++c) {
                wrong += go[lo + c] != ref[c];
                wrong += std::bit_cast<unsigned>(gk[lo + c]) != std::bit_cast<unsigned>(xv[lo + ref[c]]);
            }
        }
        report(std::format("argsort <{}, {}> {} tile {} n={}", T, V, Descending ? "desc" : "asc", N, n), wrong == 0,
               std::format("{} of {} wrong", wrong, 2 * count));
    }

    template <int T, int V>
    void permute(int n) {
        auto k = load<permutes<T, V>>();
        if (!k) return;
        const int rows = 3;
        const std::size_t count = std::size_t(rows) * n;
        const auto xv = random_values<float>(count, 25, -1.0f, 1.0f);
        auto iv = random_values<int>(count, 26, 0, n - 1);
        for (std::size_t c = 0; c < count; c += 37) iv[c] = c % 2 ? kRow + 5 : -3;  // clamped to position 2047
        auto x = upload(xv), y = upload(std::vector<float>(count)), index = upload(iv);
        if (!ran(dev.dispatch(*k, {.y = y, .x = x, .index = index, .n = n}, rows), "permutes")) return;
        const auto got = dev.download(y);
        int wrong = 0;
        for (int r = 0; r < rows; ++r) {
            const std::size_t lo = std::size_t(r) * n;
            for (int c = 0; c < n; ++c) {
                const unsigned want = std::min(static_cast<unsigned>(iv[lo + c]), unsigned(kRow - 1));
                wrong += got[lo + c] != (want < unsigned(n) ? xv[lo + want] : -1.0f);
            }
        }
        report(std::format("permute <{}, {}> n={}", T, V, n), wrong == 0, std::format("{} of {} wrong", wrong, count));
    }

    // Floats that stress rounding to half: ties to even, overflow, subnormals, signed zeros, inf and NaN; then
    // random values over many magnitudes.
    static std::vector<float> half_edge_floats(std::size_t n) {
        const float eps = std::ldexp(1.0f, -11);  // half an ulp of half at 1
        std::vector<float> v = {1.0f + eps,
                                1.0f + 3 * eps,
                                -(1.0f + eps),
                                65504.0f,
                                65519.0f,
                                65520.0f,
                                -65520.0f,
                                1e6f,
                                std::ldexp(1.0f, -24),
                                std::ldexp(1.0f, -25),
                                3 * std::ldexp(1.0f, -25),
                                std::ldexp(1.0f, -26),
                                -std::ldexp(1.0f, -26),
                                6.1e-5f,
                                -0.0f,
                                0.0f,
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN()};
        std::mt19937 rng(51);
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        std::uniform_int_distribution<int> e(-26, 17);
        while (v.size() < n) v.push_back(std::ldexp(d(rng), e(rng)));
        v.resize(n);
        return v;
    }
    static float to_half(float f) { return static_cast<float>(static_cast<std::float16_t>(f)); }
    static bool same(float a, float b) {
        return (std::isnan(a) && std::isnan(b)) || std::bit_cast<unsigned>(a) == std::bit_cast<unsigned>(b);
    }

    template <int T, int V>
    void half_io(int n) {
        auto k = load<halves<T, V>>();
        if (!k) return;
        const auto xv = half_edge_floats(std::size_t(n));
        std::vector<plgpu::half> hv(static_cast<std::size_t>(n));
        std::mt19937 rng(52);
        for (auto& h : hv) h.bits = static_cast<std::uint16_t>(rng());
        hv[0].bits = 0x0001;  // smallest subnormal
        hv[1].bits = 0x7c00;  // +inf
        hv[2].bits = 0x8000;  // -0
        auto x = upload(xv), h = upload(hv), z = upload(std::vector<float>(std::size_t(n))),
             w = upload(std::vector<float>(std::size_t(n)));
        auto y = upload(std::vector<plgpu::half>(std::size_t(n)));
        const std::size_t programs = std::size_t((n + kHalfTile - 1) / kHalfTile);
        if (!ran(dev.dispatch(*k, {.y = y, .z = z, .w = w, .x = x, .h = h, .n = n}, programs), "halves")) return;
        const auto gy = dev.download(y);
        const auto gz = dev.download(z);
        const auto gw = dev.download(w);
        int wrong = 0;
        for (int i = 0; i < n; ++i) {
            wrong += !same(gy[i].to_float(), to_half(xv[i]));
            wrong += !same(gz[i], to_half(xv[i]) - xv[i]);
            wrong += !same(gw[i], hv[i].to_float());
        }
        report(std::format("half <{}, {}> n={}", T, V, n), wrong == 0, std::format("{} of {} wrong", wrong, 3 * n));
    }

    template <int Tr>
    void half_block(int m, int kk) {
        auto k = load<half_blocks<Tr>>();
        if (!k) return;
        std::vector<plgpu::half> av(std::size_t(m) * kk), eye(kB * kB);
        std::mt19937 rng(53);
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        for (auto& a : av) a = plgpu::half::from_float(d(rng));
        for (int i = 0; i < kB; ++i) eye[std::size_t(i * kB + i)] = plgpu::half::from_float(1.0f);
        const auto bv = random_values<float>(std::size_t(m) * kk, 54, -1.0f, 1.0f);
        auto a = upload(av), e = upload(eye), b = upload(bv);
        auto y = upload(std::vector<plgpu::half>(std::size_t(m) * kk));
        const typename Device::Groups grid{.x = std::size_t(kk / kB), .y = std::size_t(m / kB)};
        if (!ran(dev.dispatch(*k, {.y = y, .a = a, .b = b, .eye = e, .m = m, .k = kk}, grid), "half_blocks")) return;
        const auto got = dev.download(y);
        auto at = [&](int r, int c) {
            return r >= 0 && r < m && c >= 0 && c < kk ? av[std::size_t(r) * kk + c].to_float() : 0.5f;
        };
        int wrong = 0;
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < kk; ++c) {
                const int r0 = r / kB * kB, c0 = c / kB * kB, rr = r % kB, cc = c % kB;
                const float a_rc = Tr ? at(c0 + cc - 1, r0 + rr + 2) : at(r0 + rr - 1, c0 + cc + 2);
                const float want = to_half(a_rc + to_half(bv[std::size_t(r) * kk + c]));
                wrong += !same(got[std::size_t(r) * kk + c].to_float(), want);
            }
        }
        report(std::format("half load_block{} {}x{}", Tr ? "_transposed" : "", m, kk), wrong == 0,
               std::format("{} of {} wrong", wrong, m * kk));
    }

    bool run() {
        if constexpr (!plgpu_test::kIsWebGpu<Device>) {  // WGSL has no half
            half_io<256, 1>(5000);
            half_io<256, 4>(4096);
            half_io<32, 1>(1000);
            half_io<32, 4>(3001);
            half_block<0>(64, 96);
            half_block<1>(96, 64);
        }
        sort<256, 1>(2048);
        sort<256, 4>(1500);
        sort<32, 1>(1000);
        sort<32, 4>(2047);
        argsort<256, 1, 0>(2048);
        argsort<256, 4, 1>(1999);
        argsort<32, 1, 1>(777);
        argsort<32, 4, 0>(2048);
        // The sort network's forms (P: padded tile, R = P / T keys per thread): R = 1, R = 16, one simdgroup all in
        // registers; <32, 1> at 2048 above is R = 64, the threadgroup network.
        sort<256, 1, 256>(200);
        sort<128, 4, 2048>(2048);
        sort<32, 1, 512>(300);
        argsort<256, 1, 1, 256>(256);
        argsort<128, 4, 0, 2048>(1777);
        argsort<32, 1, 0, 512>(500);
        argsort<32, 4, 1, 128>(100);
        permute<256, 1>(2048);
        permute<256, 4>(1500);
        permute<32, 1>(1000);
        permute<32, 4>(2047);
        masks();
        reduce<256, 1>(2048);
        reduce<256, 4>(1500);
        reduce<32, 1>(1000);
        reduce<32, 4>(2047);
        argmax<256, 1>(2048);
        argmax<256, 4>(1999);
        argmax<32, 1>(777);
        argmax<32, 4>(2048);
        scan<256, 1>(2048);
        scan<256, 4>(5000);
        scan<32, 1>(4100);
        scan<32, 4>(3000);
        atomic<atomics<256, 4>>(100000, true);
        atomic<atomics<256, 1>>(4097, true);
        atomic<atomics<32, 1>>(3000, true);
        atomic<atomic_counts>(5000, false);
        blocks<0>(100, 72, -3, -5);
        blocks<0>(64, 64, 7, 0);
        blocks<1>(100, 72, -3, -5);
        blocks<1>(64, 64, 7, 0);
        blocks<0, 1>(100, 96, -3, 0);
        blocks<1, 1>(100, 64, 5, 0);
        staged();
        shared<256, 1>(10000);
        shared<128, 4>(5000);
        ranges<range_masks>(true);
        ranges<range_masks_ctx>(false);
        mixed_ranges();
        index_sums();
        loop_sum();
        masked_fills();
        groups();
        fresh_buffers();
        return ok;
    }
};

}  // namespace

int main() {
    const bool ok = plgpu_test::on_every_backend([]<template <auto> class KernelT>(const char* name, const auto& dev) {
        return Features<KernelT, std::remove_cvref_t<decltype(dev)>>{dev, name}.run();
    });
    return plgpu_test::finish(ok);
}
