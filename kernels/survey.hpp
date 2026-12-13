// Kernels from outside LLM inference, one for each language feature they need: cumsum, atomics, shared arrays, mask
// logic, masked blocks, argmax and sort. tests/survey_gpu_test.cpp checks them and bench/survey_bench.cpp times them.
// They are probes of the language more than library kernels: some need whole blocks or a fixed k.
#pragma once

#include <plgpu/plgpu.hpp>

#include <bit>
#include <limits>
#include <tuple>

namespace plgpu_kernels::survey {

using plgpu::in;
using plgpu::out;
using plgpu::uniform;

// ---- Inclusive prefix sum -----------------------------------------------------------------------------------------
// Three dispatches, since a program can't wait for another program's result: scan_sums writes each chunk's sum,
// scan_cumsum over those sums (one program, chunk = the sums' count rounded up to 4096) gives each chunk its offset,
// and scan_cumsum over x adds it.
inline constexpr int kScanChunk = 4096;  // elements per program in scan_sums (and per program of the big scan)

struct ScanSumsArgs {
    out<float> sums;  // [chunks]
    in<float> x;      // [n]
    uniform<int> n;
};

constexpr void scan_sums(plgpu::program<256, 4>& t, const ScanSumsArgs& p) {
    auto i = t.program_id() * kScanChunk + t.arange<kScanChunk>();
    t.store(p.sums, t.program_id(), plgpu::sum(t.load(p.x, i, i < p.n, 0.0f)));
}

struct ScanCumsumArgs {
    out<float> y;
    in<float> x;
    in<float> offsets;  // inclusive scan of the chunk sums: program p adds offsets[p - 1]
    uniform<int> n;
    uniform<int> chunk;  // elements per program, a multiple of 4096
};

constexpr void scan_cumsum(plgpu::program<256, 4>& t, const ScanCumsumArgs& p) {
    t.require(p.chunk % kScanChunk == 0, "chunk % 4096 == 0");
    auto pid = t.program_id();
    auto base = pid * p.chunk;
    auto col = t.arange<kScanChunk>();
    auto start = t.load(p.offsets, pid - 1, pid > 0u, 0.0f);
    t.for_range(0, p.chunk, kScanChunk, start, [&](auto off, auto total) {
        auto i = base + off + col;
        auto ok = i < p.n;
        auto y = plgpu::cumsum(t.load(p.x, i, ok, 0.0f)) + total;
        t.store(p.y, i, y, ok);
        return y[kScanChunk - 1];  // masked lanes added 0, so the last element is the running total
    });
}

// ---- Histogram ----------------------------------------------------------------------------------------------------
// One dispatch, counts[v] += 1 in device memory. counts must start at zero.
inline constexpr int kBins = 256;
inline constexpr int kHistChunk = 4096;

struct HistogramAtomicArgs {
    out<unsigned> counts;  // [256]
    in<unsigned> x;
    uniform<int> n;
};

constexpr void histogram_atomic(plgpu::program<256, 4>& t, const HistogramAtomicArgs& p) {
    auto i = t.program_id() * kHistChunk + t.arange<kHistChunk>();
    auto ok = i < p.n;
    t.atomic_add(p.counts, t.load(p.x, i, ok, 0u), 1u, ok);
}

// The histogram in threadgroup memory. Each program counts kHistSharedSteps tiles into its own 256 bins (threadgroup
// atomics: contention stays inside the program), then adds its bins to counts once. Far faster than histogram_atomic,
// where every thread on the GPU contends for the same 256 counters.
inline constexpr int kHistSharedSteps = 16;  // 4096-value tiles per program

constexpr void histogram_shared(plgpu::program<256, 4>& t, const HistogramAtomicArgs& p) {
    auto bins = t.shared<unsigned, kBins>();
    auto base = t.program_id() * (kHistChunk * kHistSharedSteps);
    t.for_range(0, kHistSharedSteps, 1, [&](auto step) {
        auto i = base + step * kHistChunk + t.arange<kHistChunk>();
        auto ok = i < p.n;
        t.atomic_add(bins, t.load(p.x, i, ok, 0u), 1u, ok);
    });
    auto bin = t.arange<1024>();  // a tile is a multiple of 256 x 4 positions; the first 256 are the bins
    auto real = bin < unsigned(kBins);
    t.atomic_add(p.counts, bin, t.load(bins, bin, real, 0u), real);
}

// ---- 3x3 filter on a one-channel image ----------------------------------------------------------------------------
// One thread per pixel. Neighbours outside the image are masked off and read as 0.
struct Filter3x3Args {
    out<float> y;    // [h, width]
    in<float> x;     // [h, width]
    in<float> taps;  // [9], row-major
    uniform<int> h;
    uniform<int> width;
};

constexpr void filter3x3_masks(plgpu::ctx& t, const Filter3x3Args& p) {
    auto i = plgpu::cast<int>(t.global_id());
    auto r = i / p.width, c = i % p.width;
    auto acc = t.load(p.taps, 4) * t.load(p.x, i);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dy == 0 && dx == 0) continue;
            auto rr = r + dy, cc = c + dx;
            auto inside = (rr >= 0) & (rr < p.h) & (cc >= 0) & (cc < p.width);
            acc = acc + t.load(p.taps, (dy + 1) * 3 + dx + 1) * t.load(p.x, rr * p.width + cc, inside, 0.0f);
        }
    }
    t.store(p.y, i, acc);
}

// ---- 3x3 convolution layer, NHWC ----------------------------------------------------------------------------------
// An implicit GEMM: output pixels are rows, output channels are columns, and k runs over (tap, input channel). Each
// step's A block is BM consecutive pixels of image row iy, bounded to that row (and to nothing when iy is outside the
// image), so the border reads the fill.
struct Conv3x3MaskedArgs {
    out<float> y;  // [h, width, cout]
    in<float> x;   // [h, width, cin]
    in<float> wt;  // [3, 3, cin, cout]
    uniform<int> h;
    uniform<int> width;
    uniform<int> cin;
    uniform<int> cout;
};

template <int BM, int BN, int BK, int Threads>
constexpr void conv3x3_masked(plgpu::program<Threads>& t, const Conv3x3MaskedArgs& p) {
    t.require(p.width % BM == 0, "width % BM == 0 (a pixel block stays in one image row)");
    t.require(p.cout % BN == 0, "cout % BN == 0");
    t.require(p.cin % BK == 0, "cin % BK == 0 (a K step stays within one tap)");
    auto blocks = p.width / BM;
    auto pid = plgpu::cast<int>(t.program_id(0));
    auto oy = pid / blocks, ox0 = pid % blocks * BM;
    auto co0 = t.program_id(1) * BN;
    auto acc = t.for_range(0, 9 * p.cin, BK, t.template zeros<float, BM, BN>(), [&](auto k0, auto acc) {
        auto tap = k0 / p.cin, ci = k0 % p.cin;
        auto iy = oy + tap / 3 - 1;
        auto lo = plgpu::max(iy * p.width, 0), hi = plgpu::min(iy * p.width + p.width, p.h * p.width);
        auto a = t.template load_block<BM, BK>(p.x, iy * p.width + ox0 + tap % 3 - 1, ci, p.cin, plgpu::bounds{lo, hi},
                                               0.0f);  // columns stay in one tap
        auto b = t.template load_block<BK, BN>(p.wt, k0, co0, p.cout);
        return plgpu::dot(a, b, acc);
    });
    t.store_block(p.y, oy * p.width + ox0, co0, p.cout, acc);
}

// ---- LayerNorm backward -------------------------------------------------------------------------------------------
// Each program takes 32 rows: it writes their dx, sums their dy * xhat and dy in registers, then adds the sums into
// dgamma and dbeta with float atomics. dgamma and dbeta must start at zero.
inline constexpr int kLnRowsPerProgram = 32;
inline constexpr int kLnMaxN = 4096;

struct LayerNormBackwardAtomicArgs {
    out<float> dx;      // [rows, n]
    out<float> dgamma;  // [n]
    out<float> dbeta;   // [n]
    in<float> dy;
    in<float> x;
    in<float> mean;
    in<float> rstd;
    in<float> gamma;
    uniform<int> rows;
    uniform<int> n;
};

constexpr void layer_norm_backward_atomic(plgpu::program<256, 4>& t, const LayerNormBackwardAtomicArgs& p) {
    t.require(p.n <= kLnMaxN, "n <= 4096 (a row is one tile)");
    t.require(p.rows % kLnRowsPerProgram == 0, "rows % 32 == 0");
    auto col = t.arange<kLnMaxN>();
    auto ok = col < p.n;
    auto gamma = t.load(p.gamma, col, ok, 0.0f);
    auto r0 = t.program_id() * kLnRowsPerProgram;
    auto [dgamma, dbeta] =
        t.for_range(r0, r0 + kLnRowsPerProgram, 1, std::tuple{t.zeros<float, kLnMaxN>(), t.zeros<float, kLnMaxN>()},
                    [&](auto r, auto dgamma, auto dbeta) {
                        auto dy = t.load(p.dy, r * p.n + col, ok, 0.0f);
                        auto rstd = t.load(p.rstd, r);
                        auto xhat = (t.load(p.x, r * p.n + col, ok, 0.0f) - t.load(p.mean, r)) * rstd;
                        auto wdy = gamma * dy;
                        auto c1 = plgpu::sum(xhat * wdy) / p.n;
                        auto c2 = plgpu::sum(wdy) / p.n;
                        t.store(p.dx, r * p.n + col, (wdy - (xhat * c1 + c2)) * rstd, ok);
                        return std::tuple{dgamma + dy * xhat, dbeta + dy};
                    });
    t.atomic_add(p.dgamma, col, dgamma, ok);
    t.atomic_add(p.dbeta, col, dbeta, ok);
}

// ---- Top-k of each row --------------------------------------------------------------------------------------------
// k rounds of argmax over the row held in registers, masking out each winner. Ties go to the lowest index.
inline constexpr int kTopK = 8;
inline constexpr int kTopKMaxN = 4096;

struct TopKArgs {
    out<float> values;  // [rows, 8], largest first
    out<int> indices;   // [rows, 8]
    in<float> x;        // [rows, n]
    uniform<int> n;
};

template <int N = kTopKMaxN>  // the tile; 2048 to compare with top_k_sort
constexpr void top_k_argmax(plgpu::program<256, 4>& t, const TopKArgs& p) {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    t.require(p.n <= N, "n <= the tile (a row is one tile)");
    auto r = t.program_id();
    auto col = t.template arange<N>();
    auto x = t.load(p.x, r * p.n + col, col < p.n, kNegInf);
    for (int j = 0; j < kTopK; ++j) {  // unrolled while tracing
        auto [best, index] = plgpu::argmax(x);
        t.store(p.values, r * kTopK + j, best);
        t.store(p.indices, r * kTopK + j, plgpu::cast<int>(index));
        x = plgpu::where(col == index, kNegInf, x);
    }
}

// ---- Sorting a tile -----------------------------------------------------------------------------------------------
// The top 8 of each row from one stable descending sort_by_key (positions carried as values): exact, ties to the
// lower index, and any k <= n costs the same. sort_by_key keeps 12 bytes per element in threadgroup memory, so a row
// is at most 2048 (32 KB).
inline constexpr int kSortMaxN = 2048;
constexpr void top_k_sort(plgpu::program<256, 4>& t, const TopKArgs& p) {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    t.require(p.n <= kSortMaxN, "n <= 2048 (a row is one tile)");
    auto r = t.program_id();
    auto col = t.arange<kSortMaxN>();
    auto [best, at] = plgpu::sort_by_key(t.load(p.x, r * p.n + col, col < p.n, kNegInf), col, plgpu::descending);
    t.store(p.values, r * kTopK + col, best, col < kTopK);
    t.store(p.indices, r * kTopK + col, plgpu::cast<int>(at), col < kTopK);
}

// Each row of a [rows, n] matrix sorted ascending (floats by IEEE total order), n <= 2048.
struct SortRowsArgs {
    out<float> y;
    in<float> x;
    uniform<int> n;
};
constexpr void sort_rows(plgpu::program<256, 4>& t, const SortRowsArgs& p) {
    t.require(p.n <= kSortMaxN, "n <= 2048 (a row is one tile)");
    auto r = t.program_id();
    auto col = t.arange<kSortMaxN>();
    auto ok = col < p.n;
    t.store(p.y, r * p.n + col, plgpu::sort(t.load(p.x, r * p.n + col, ok, std::bit_cast<float>(0x7fffffffu))), ok);
}

}  // namespace plgpu_kernels::survey
