// The survey kernels (kernels/survey.hpp) on Metal, as % of speed of light. Working sets are >= 128 MB (bandwidth
// kernels) and all pipelines are measured interleaved after warm-up (bench_util.hpp). Values don't affect timing except
// the histogram's (uniform bins here) and top-k's (random rows).
#include "bench_util.hpp"

#include <plgpu/metal_runtime.hpp>

#include "../kernels/survey.hpp"

#include <random>

using namespace plgpu_bench;
namespace mr = plgpu::metal_runtime;
namespace s = plgpu_kernels::survey;

namespace {

template <class T>
mr::TypedBuffer<T> filled(const mr::Device& dev, std::size_t n, float lo, float hi, unsigned seed) {
    auto b = dev.buffer<T>(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (T& v : b.span()) v = static_cast<T>(d(rng));
    return b;
}

}  // namespace

int main() {
    const auto dev = or_die(mr::Device::create());
    struct Row {
        const char* name;
        double sol;  // seconds
        DispatchFn fn;
    };
    std::vector<Row> rows;

    // 1. Prefix sum, n = 32M: ideal is one read and one write.
    constexpr int kScanN = 8192 * s::kScanChunk, kChunks = 8192;
    auto sx = filled<float>(dev, kScanN, 0, 1, 1), sy = dev.buffer<float>(kScanN);
    auto sums = dev.buffer<float>(kChunks), offs = dev.buffer<float>(kChunks), zero = filled<float>(dev, 1, 0, 0, 0);
    auto scan_sums = or_die(dev.load<s::scan_sums>());
    const double scan_sol = 2.0 * kScanN * 4 / kSpecBandwidth;
    auto scan_cumsum = or_die(dev.load<s::scan_cumsum>());
    rows.push_back({"prefix sum, 3 passes", scan_sol, batched(dev, [&](mr::Device::Batch& b) {
                        or_die(b.dispatch(scan_sums, {.sums = sums, .x = sx, .n = kScanN}, kChunks));
                        or_die(b.dispatch(scan_cumsum,
                                          {.y = offs, .x = sums, .offsets = zero, .n = kChunks, .chunk = kChunks}, 1));
                        return b.dispatch(scan_cumsum,
                                          {.y = sy, .x = sx, .offsets = offs, .n = kScanN, .chunk = s::kScanChunk},
                                          kChunks);
                    })});
    rows.push_back({"  pass 3 alone", scan_sol, batched(dev, [&](mr::Device::Batch& b) {
                        return b.dispatch(scan_cumsum,
                                          {.y = sy, .x = sx, .offsets = offs, .n = kScanN, .chunk = s::kScanChunk},
                                          kChunks);
                    })});

    // 2. Histogram of 32M values: ideal is one read.
    constexpr int kHistN = 32 << 20, kHistChunks = kHistN / s::kHistChunk;
    auto hx = dev.buffer<unsigned>(kHistN);
    std::mt19937 rng(2);
    for (unsigned& v : hx.span()) v = rng() % s::kBins;
    auto counts = dev.buffer<unsigned>(s::kBins);
    const double hist_sol = double(kHistN) * 4 / kSpecBandwidth;
    auto hist_atomic = or_die(dev.load<s::histogram_atomic>());
    rows.push_back({"histogram, device atomics", hist_sol, batched(dev, [&](mr::Device::Batch& b) {
                        return b.dispatch(hist_atomic, {.counts = counts, .x = hx, .n = kHistN}, kHistChunks);
                    })});

    auto hist_shared = or_die(dev.load<s::histogram_shared>());
    constexpr int kSharedPrograms = kHistN / (s::kHistChunk * s::kHistSharedSteps);
    rows.push_back({"histogram, shared arrays", hist_sol, batched(dev, [&](mr::Device::Batch& b) {
                        return b.dispatch(hist_shared, {.counts = counts, .x = hx, .n = kHistN}, kSharedPrograms);
                    })});

    // 3a. 3x3 filter on an 8192 x 4096 image: one read, one write.
    constexpr int kH = 8192, kW = 4096;
    auto fx = filled<float>(dev, std::size_t(kH) * kW, -1, 1, 3), fy = dev.buffer<float>(std::size_t(kH) * kW);
    auto taps = filled<float>(dev, 9, -1, 1, 4);
    auto filter_masks = or_die(dev.load<s::filter3x3_masks>());
    rows.push_back({"3x3 filter", 2.0 * kH * kW * 4 / kSpecBandwidth, batched(dev, [&](mr::Device::Batch& b) {
                        return b.dispatch(filter_masks, {.y = fy, .x = fx, .taps = taps, .h = kH, .width = kW},
                                          std::size_t(kH) * kW);
                    })});

    // 3b. 3x3 conv, 256 x 256 x 64 -> 64: compute-bound (5.3 TFLOPS f32).
    constexpr int kCh = 256, kCw = 256, kCin = 64, kCout = 64;
    auto cx = filled<float>(dev, std::size_t(kCh) * kCw * kCin, -1, 1, 5);
    auto cw = filled<float>(dev, std::size_t(9) * kCin * kCout, -0.1f, 0.1f, 6);
    auto cy = dev.buffer<float>(std::size_t(kCh) * kCw * kCout);
    const double conv_flops = 2.0 * kCh * kCw * 9 * kCin * kCout;
    auto conv_masked = or_die(dev.load<s::conv3x3_masked<64, 64, 16, 256>>());
    rows.push_back({"3x3 conv (implicit GEMM)", conv_flops / 5.3e12, batched(dev, [&](mr::Device::Batch& b) {
                        return b.dispatch(
                            conv_masked,
                            {.y = cy, .x = cx, .wt = cw, .h = kCh, .width = kCw, .cin = kCin, .cout = kCout},
                            mr::Device::Groups{.x = kCh * kCw / 64, .y = kCout / 64});
                    })});

    // 4. LayerNorm backward, 8192 x 4096: read x and dy, write dx.
    constexpr int kRows = 8192, kN = 4096, kParts = kRows / s::kLnRowsPerProgram;
    auto lx = filled<float>(dev, std::size_t(kRows) * kN, -2, 3, 7),
         ldy = filled<float>(dev, std::size_t(kRows) * kN, -1, 1, 8);
    auto ldx = dev.buffer<float>(std::size_t(kRows) * kN);
    auto mean = filled<float>(dev, kRows, 0.4f, 0.6f, 9), rstd = filled<float>(dev, kRows, 0.6f, 0.8f, 10);
    auto gamma = filled<float>(dev, kN, 0.5f, 1.5f, 11);
    auto dgamma = dev.buffer<float>(kN), dbeta = dev.buffer<float>(kN);
    auto ln_bwd_atomic = or_die(dev.load<s::layer_norm_backward_atomic>());
    rows.push_back(
        {"layer norm backward", 3.0 * kRows * kN * 4 / kSpecBandwidth, batched(dev, [&](mr::Device::Batch& b) {
             return b.dispatch(ln_bwd_atomic,
                               {.dx = ldx,
                                .dgamma = dgamma,
                                .dbeta = dbeta,
                                .dy = ldy,
                                .x = lx,
                                .mean = mean,
                                .rstd = rstd,
                                .gamma = gamma,
                                .rows = kRows,
                                .n = kN},
                               kParts);
         })});

    // 5. Top-8 of each row, 8192 x 4096: one read.
    auto tx = filled<float>(dev, std::size_t(kRows) * kN, -5, 5, 12);
    auto values = dev.buffer<float>(std::size_t(kRows) * s::kTopK);
    auto indices = dev.buffer<int>(std::size_t(kRows) * s::kTopK);
    auto top_k_argmax = or_die(dev.load<s::top_k_argmax<>>());
    rows.push_back({"top-8, argmax", double(kRows) * kN * 4 / kSpecBandwidth, batched(dev, [&](mr::Device::Batch& b) {
                        return b.dispatch(top_k_argmax, {.values = values, .indices = indices, .x = tx, .n = kN},
                                          kRows);
                    })});

    // Sorting a tile, 8192 rows x 2048. sort_rows: one read and one write; top-8: one read.
    constexpr int kSortN = s::kSortMaxN;
    auto sorted = dev.buffer<float>(std::size_t(kRows) * kSortN);
    auto sort_rows = or_die(dev.load<s::sort_rows>());
    rows.push_back(
        {"sort rows (2048)", 2.0 * kRows * kSortN * 4 / kSpecBandwidth, batched(dev, [&](mr::Device::Batch& b) {
             return b.dispatch(sort_rows, {.y = sorted, .x = tx, .n = kSortN}, kRows);
         })});
    auto top_k_argmax_2048 = or_die(dev.load<s::top_k_argmax<kSortN>>());
    rows.push_back(
        {"top-8 (2048), argmax", double(kRows) * kSortN * 4 / kSpecBandwidth, batched(dev, [&](mr::Device::Batch& b) {
             return b.dispatch(top_k_argmax_2048, {.values = values, .indices = indices, .x = tx, .n = kSortN}, kRows);
         })});
    auto top_k_sort = or_die(dev.load<s::top_k_sort>());
    rows.push_back({"top-8 (2048), sort_by_key", double(kRows) * kSortN * 4 / kSpecBandwidth,
                    batched(dev, [&](mr::Device::Batch& b) {
                        return b.dispatch(top_k_sort, {.values = values, .indices = indices, .x = tx, .n = kSortN},
                                          kRows);
                    })});

    std::vector<DispatchFn> fns;
    for (const Row& r : rows) fns.push_back(r.fn);
    const auto st = measure(fns, 15, 10, 3);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        std::println("{:<34} {}  single {}  SoL {}  {:5.1f}% of SoL", rows[i].name, us(st[i].gpu_amortized),
                     us(st[i].gpu_single), us(rows[i].sol), 100 * rows[i].sol / st[i].gpu_amortized);
    }
}
