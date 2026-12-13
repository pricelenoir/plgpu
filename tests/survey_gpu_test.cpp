// The survey kernels (kernels/survey.hpp) on every runtime, against double-precision CPU references. Shapes are
// small and odd where the kernel allows it (masked tails, borders); the survey's timing is in bench/survey_bench.cpp.
#include "backends.hpp"
#include "gpu_test.hpp"
#include "row_kernels_harness.hpp"

#include "../kernels/survey.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <random>
#include <ranges>
#include <string>
#include <type_traits>
#include <vector>

namespace {

namespace s = plgpu_kernels::survey;
using plgpu_test::max_scaled_error;
using plgpu_test::random_floats;

constexpr double kTolerance = 1e-5;

template <template <auto> class KernelT, class Device>
struct Survey : plgpu_test::Backend<KernelT, Device> {
    using Base = plgpu_test::Backend<KernelT, Device>;
    using Base::dev, Base::ok, Base::upload, Base::ran, Base::report;
    template <auto K>
    auto load() {  // not a using-declaration: load<k>() wouldn't parse as a template from a dependent base
        return Base::template load<K>();
    }

    void scan(int chunks, int tail) {
        auto sums_k = load<s::scan_sums>();
        auto cum_k = load<s::scan_cumsum>();
        if (!sums_k || !cum_k) return;
        const int n = chunks * s::kScanChunk + tail, programs = chunks + (tail > 0);
        const int sums_chunk = (programs + s::kScanChunk - 1) / s::kScanChunk * s::kScanChunk;
        const auto xv = random_floats(std::size_t(n), 0.0f, 1.0f, 11);
        auto x = upload(xv), y = upload(std::vector<float>(std::size_t(n)));
        auto sums = upload(std::vector<float>(std::size_t(programs))),
             offs = upload(std::vector<float>(std::size_t(programs)));
        auto zero = upload(std::vector<float>(1));
        auto b = dev.batch();
        bool good =
            ran(b.dispatch(*sums_k, {.sums = sums, .x = x, .n = n}, std::size_t(programs)), "scan_sums") &&
            ran(b.dispatch(*cum_k, {.y = offs, .x = sums, .offsets = zero, .n = programs, .chunk = sums_chunk}, 1),
                "scan_cumsum (sums)") &&
            ran(b.dispatch(*cum_k, {.y = y, .x = x, .offsets = offs, .n = n, .chunk = s::kScanChunk},
                           std::size_t(programs)),
                "scan_cumsum") &&
            ran(b.run(), "scan");
        if (!good) return;
        std::vector<double> ref(static_cast<std::size_t>(n));
        double run = 0;
        for (int i = 0; i < n; ++i) ref[std::size_t(i)] = run += xv[std::size_t(i)];
        const double err = max_scaled_error(dev.download(y), ref);
        report(std::format("prefix sum n={}", n), err <= kTolerance, std::format("scaled err {:.2e}", err));
    }

    // K: histogram_atomic (per_program = kHistChunk values) or histogram_shared.
    template <auto K>
    void histogram(int n, int per_program) {
        std::vector<unsigned> xv(static_cast<std::size_t>(n));
        std::mt19937 rng(5);
        for (unsigned& v : xv) v = rng() % 3 == 0 ? 7u : rng() % s::kBins;  // bin 7 heavy, the rest uniform
        auto x = upload(xv);
        auto counts = upload(std::vector<unsigned>(s::kBins));
        auto k = load<K>();
        const int programs = (n + per_program - 1) / per_program;
        if (!k || !ran(dev.dispatch(*k, {.counts = counts, .x = x, .n = n}, std::size_t(programs)),
                       plgpu::kernel_name<K>())) {
            return;
        }
        std::vector<unsigned> ref(s::kBins);
        for (unsigned v : xv) ++ref[v];
        const auto got = dev.download(counts);
        const auto wrong = std::ranges::count_if(std::views::iota(0, s::kBins),
                                                 [&](int i) { return got[std::size_t(i)] != ref[std::size_t(i)]; });
        report(std::format("{} n={}", plgpu::kernel_name<K>(), n), wrong == 0,
               std::format("{} of 256 bins wrong", wrong));
    }

    void filter(int h, int w) {
        auto k = load<s::filter3x3_masks>();
        if (!k) return;
        const auto xv = random_floats(std::size_t(h) * w, -1.0f, 1.0f, 3), tv = random_floats(9, -1.0f, 1.0f, 4);
        auto x = upload(xv), taps = upload(tv), y = upload(std::vector<float>(std::size_t(h) * w));
        if (!ran(dev.dispatch(*k, {.y = y, .x = x, .taps = taps, .h = h, .width = w}, std::size_t(h) * w),
                 "filter3x3")) {
            return;
        }
        std::vector<double> ref(std::size_t(h) * w);
        for (int r = 0; r < h; ++r) {
            for (int c = 0; c < w; ++c) {
                double acc = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int rr = r + dy, cc = c + dx;
                        if (rr < 0 || rr >= h || cc < 0 || cc >= w) continue;
                        acc += double(tv[std::size_t((dy + 1) * 3 + dx + 1)]) * xv[std::size_t(rr * w + cc)];
                    }
                }
                ref[std::size_t(r * w + c)] = acc;
            }
        }
        const double err = max_scaled_error(dev.download(y), ref);
        report(std::format("3x3 filter {}x{}", h, w), err <= kTolerance, std::format("scaled err {:.2e}", err));
    }

    void conv(int h, int w, int cin, int cout) {
        const auto xv = random_floats(std::size_t(h) * w * cin, -1.0f, 1.0f, 6);
        const auto wv = random_floats(std::size_t(9) * cin * cout, -0.1f, 0.1f, 7);
        auto wt = upload(wv), y = upload(std::vector<float>(std::size_t(h) * w * cout));
        const typename Device::Groups groups{.x = std::size_t(h * w / 64), .y = std::size_t(cout / 64)};
        auto k = load<s::conv3x3_masked<64, 64, 16, 256>>();
        auto x = upload(xv);
        if (!k ||
            !ran(dev.dispatch(*k, {.y = y, .x = x, .wt = wt, .h = h, .width = w, .cin = cin, .cout = cout}, groups),
                 "conv3x3_masked")) {
            return;
        }
        std::vector<double> ref(std::size_t(h) * w * cout);
        for (int r = 0; r < h; ++r) {
            for (int c = 0; c < w; ++c) {
                for (int ky = 0; ky < 3; ++ky) {
                    for (int kx = 0; kx < 3; ++kx) {
                        const int rr = r + ky - 1, cc = c + kx - 1;
                        if (rr < 0 || rr >= h || cc < 0 || cc >= w) continue;
                        for (int ci = 0; ci < cin; ++ci) {
                            const double xin = xv[(std::size_t(rr) * w + cc) * cin + ci];
                            const float* wrow = &wv[((std::size_t(ky) * 3 + kx) * cin + ci) * cout];
                            double* out = &ref[(std::size_t(r) * w + c) * cout];
                            for (int co = 0; co < cout; ++co) out[co] += xin * wrow[co];
                        }
                    }
                }
            }
        }
        const double err = max_scaled_error(dev.download(y), ref);
        report(std::format("3x3 conv (NHWC) {}x{}x{}->{}", h, w, cin, cout), err <= kTolerance,
               std::format("scaled err {:.2e}", err));
    }

    void layer_norm_backward(int rows, int n) {
        const auto xv = random_floats(std::size_t(rows) * n, -2.0f, 3.0f, 8);
        const auto dyv = random_floats(std::size_t(rows) * n, -1.0f, 1.0f, 9);
        const auto gv = random_floats(std::size_t(n), 0.5f, 1.5f, 10);
        std::vector<float> mean(static_cast<std::size_t>(rows)), rstd(static_cast<std::size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            const float* row = &xv[std::size_t(r) * n];
            double m = 0, v = 0;
            for (int i = 0; i < n; ++i) m += row[i];
            m /= n;
            for (int i = 0; i < n; ++i) v += (row[i] - m) * (row[i] - m);
            mean[std::size_t(r)] = float(m);
            rstd[std::size_t(r)] = float(1.0 / std::sqrt(v / n + 1e-5));
        }
        const int parts = rows / s::kLnRowsPerProgram;
        auto x = upload(xv), dy = upload(dyv), gamma = upload(gv), mb = upload(mean), rb = upload(rstd);
        auto dx = upload(std::vector<float>(xv.size()));
        auto dgamma = upload(std::vector<float>(std::size_t(n))), dbeta = upload(std::vector<float>(std::size_t(n)));
        auto bwd = load<s::layer_norm_backward_atomic>();
        if (!bwd || !ran(dev.dispatch(*bwd,
                                      {.dx = dx,
                                       .dgamma = dgamma,
                                       .dbeta = dbeta,
                                       .dy = dy,
                                       .x = x,
                                       .mean = mb,
                                       .rstd = rb,
                                       .gamma = gamma,
                                       .rows = rows,
                                       .n = n},
                                      std::size_t(parts)),
                         "layer_norm_backward_atomic")) {
            return;
        }
        std::vector<double> rdx(xv.size()), rdg(static_cast<std::size_t>(n)), rdb(static_cast<std::size_t>(n));
        for (int r = 0; r < rows; ++r) {
            double c1 = 0, c2 = 0;
            std::vector<double> xhat(static_cast<std::size_t>(n)), wdy(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                const std::size_t j = std::size_t(r) * n + i;
                xhat[std::size_t(i)] = (double(xv[j]) - mean[std::size_t(r)]) * rstd[std::size_t(r)];
                wdy[std::size_t(i)] = double(gv[std::size_t(i)]) * dyv[j];
                c1 += xhat[std::size_t(i)] * wdy[std::size_t(i)];
                c2 += wdy[std::size_t(i)];
                rdg[std::size_t(i)] += dyv[j] * xhat[std::size_t(i)];
                rdb[std::size_t(i)] += dyv[j];
            }
            for (int i = 0; i < n; ++i) {
                rdx[std::size_t(r) * n + i] =
                    (wdy[std::size_t(i)] - (xhat[std::size_t(i)] * c1 / n + c2 / n)) * rstd[std::size_t(r)];
            }
        }
        const double e_dx = max_scaled_error(dev.download(dx), rdx);
        const double e_dg = max_scaled_error(dev.download(dgamma), rdg);
        const double e_db = max_scaled_error(dev.download(dbeta), rdb);
        const double worst = std::max({e_dx, e_dg, e_db});
        report(std::format("layer norm backward {}x{}", rows, n), worst <= kTolerance,
               std::format("scaled err dx {:.2e} dgamma {:.2e} dbeta {:.2e}", e_dx, e_dg, e_db));
    }

    template <auto K>  // top_k_argmax<> or top_k_sort
    void top_k(int rows, int n) {
        auto k = load<K>();
        if (!k) return;
        auto xv = random_floats(std::size_t(rows) * n, -5.0f, 5.0f, 12);
        xv[3] = xv[n - 1] = 9.0f;  // row 0: a tie for first place, which goes to the lower index
        auto x = upload(xv);
        auto values = upload(std::vector<float>(std::size_t(rows) * s::kTopK));
        auto indices = upload(std::vector<int>(std::size_t(rows) * s::kTopK));
        if (!ran(dev.dispatch(*k, {.values = values, .indices = indices, .x = x, .n = n}, std::size_t(rows)),
                 plgpu::kernel_name<K>())) {
            return;
        }
        const auto gv = dev.download(values);
        const auto gi = dev.download(indices);
        int wrong = 0;
        for (int r = 0; r < rows; ++r) {
            std::vector<int> order(static_cast<std::size_t>(n));
            std::iota(order.begin(), order.end(), 0);
            const float* row = &xv[std::size_t(r) * n];
            std::ranges::stable_sort(order, [&](int a, int b) { return row[a] > row[b]; });
            for (int j = 0; j < s::kTopK; ++j) {
                const std::size_t o = std::size_t(r) * s::kTopK + j;
                wrong += gi[o] != order[std::size_t(j)] || gv[o] != row[order[std::size_t(j)]];
            }
        }
        report(std::format("{} {}x{}", plgpu::kernel_name<K>(), rows, n), wrong == 0,
               std::format("{} of {} wrong", wrong, rows * 8));
    }

    void sort_rows(int rows, int n) {
        auto k = load<s::sort_rows>();
        if (!k) return;
        auto xv = random_floats(std::size_t(rows) * n, -5.0f, 5.0f, 13);
        for (std::size_t i = 0; i < xv.size(); i += 3) xv[i] = std::round(xv[i]);  // duplicates
        auto x = upload(xv), y = upload(std::vector<float>(xv.size()));
        if (!ran(dev.dispatch(*k, {.y = y, .x = x, .n = n}, std::size_t(rows)), "sort_rows")) return;
        const auto got = dev.download(y);
        auto want = xv;
        for (int r = 0; r < rows; ++r)
            std::sort(want.begin() + std::ptrdiff_t(r) * n, want.begin() + std::ptrdiff_t(r + 1) * n);
        int wrong = 0;
        for (std::size_t i = 0; i < want.size(); ++i) wrong += got[i] != want[i];
        report(std::format("sort rows {}x{}", rows, n), wrong == 0, std::format("{} of {} wrong", wrong, want.size()));
    }

    bool run() {
        scan(37, 0);
        scan(37, 1234);
        constexpr int kSharedChunk = s::kHistChunk * s::kHistSharedSteps;
        histogram<s::histogram_atomic>(50 * s::kHistChunk + 123, s::kHistChunk);
        histogram<s::histogram_shared>(50 * s::kHistChunk + 123, kSharedChunk);
        histogram<s::histogram_shared>(3 * kSharedChunk, kSharedChunk);
        filter(67, 129);
        conv(6, 128, 32, 64);
        layer_norm_backward(64, 1000);
        layer_norm_backward(64, 4096);
        top_k<s::top_k_argmax<>>(16, 4096);
        top_k<s::top_k_argmax<>>(16, 1000);
        top_k<s::top_k_sort>(16, 2048);
        top_k<s::top_k_sort>(16, 1000);
        sort_rows(37, 2048);
        sort_rows(37, 999);
        return ok;
    }
};

}  // namespace

int main() {
    const bool ok = plgpu_test::on_every_backend([]<template <auto> class KernelT>(const char* name, const auto& dev) {
        return Survey<KernelT, std::remove_cvref_t<decltype(dev)>>{dev, name}.run();
    });
    return plgpu_test::finish(ok);
}
