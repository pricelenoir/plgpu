// plan<>: kernels from plain math, on every backend. Each function is a
// template, run once on plgpu's tensors and once on `Row`, plain arrays of
// doubles, which gives the expected result.
#include "backends.hpp"
#include "gpu_test.hpp"

#include <plgpu/tensor.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace plgpu_test;
using plgpu::scalar;
using plgpu::tensor;

// ---- The same operations on the host. One element: the same for the whole
// row. ----
struct Row {
    std::vector<double> v;
    Row(std::vector<double> x) : v(std::move(x)) {}  // NOLINT: implicit on purpose
    Row(double x) : v{x} {}                          // NOLINT
    double at(std::size_t i) const { return v.size() == 1 ? v[0] : v[i]; }
};
template <class F>
Row zip(const Row& a, const Row& b, F f) {
    std::vector<double> out(std::max(a.v.size(), b.v.size()));
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = f(a.at(i), b.at(i));
    return out;
}
Row operator+(const Row& a, const Row& b) { return zip(a, b, std::plus()); }
Row operator-(const Row& a, const Row& b) { return zip(a, b, std::minus()); }
Row operator*(const Row& a, const Row& b) { return zip(a, b, std::multiplies()); }
Row operator/(const Row& a, const Row& b) { return zip(a, b, std::divides()); }
Row operator>(const Row& a, const Row& b) { return zip(a, b, std::greater()); }
Row operator<=(const Row& a, const Row& b) { return zip(a, b, std::less_equal()); }
Row operator&(const Row& a, const Row& b) { return zip(a, b, std::logical_and()); }
Row operator-(const Row& a) { return 0.0 - a; }
Row operator!(const Row& a) { return 1.0 - a; }
Row exp(const Row& a) {
    return zip(a, 0.0, [](double x, double) { return std::exp(x); });
}
Row sqrt(const Row& a) {
    return zip(a, 0.0, [](double x, double) { return std::sqrt(x); });
}
Row log(const Row& a) {
    return zip(a, 0.0, [](double x, double) { return std::log(x); });
}
Row tanh(const Row& a) {
    return zip(a, 0.0, [](double x, double) { return std::tanh(x); });
}
Row abs(const Row& a) {
    return zip(a, 0.0, [](double x, double) { return std::abs(x); });
}
Row rsqrt(const Row& a) { return 1.0 / sqrt(a); }
Row min(const Row& a, const Row& b) {
    return zip(a, b, [](double x, double y) { return std::min(x, y); });
}
Row where(const Row& m, const Row& a, const Row& b) { return m * a + (1.0 - m) * b; }
Row sum(const Row& a) { return std::accumulate(a.v.begin(), a.v.end(), 0.0); }
Row mean(const Row& a) { return sum(a) / double(a.v.size()); }
Row max(const Row& a) { return std::ranges::max(a.v); }
Row min(const Row& a) { return std::ranges::min(a.v); }

// x: one row [k] of the left matrix; w: all of the right one, [n, k].
Row matmul(const Row& x, const Row& w) {
    const std::size_t k = x.v.size();
    std::vector<double> out(w.v.size() / k);
    for (std::size_t j = 0; j < out.size(); ++j) {
        for (std::size_t i = 0; i < k; ++i) out[j] += x.v[i] * w.v[j * k + i];
    }
    return out;
}

// ---- The functions. X: [rows, n], G: [n], S: a number. ----
template <class X, class G, class S>
constexpr auto rms_norm(X x, G g, S amount) {
    return x * rsqrt(mean(x * x) + amount) * g;
}
template <class X, class G, class S>
constexpr auto softmax(X x, G g, S amount) {
    auto e = exp((x - max(x)) * amount);
    return e / sum(e) + 0 * g;
}
template <class X, class G, class S>
constexpr auto layer_norm(X x, G g, S amount) {
    auto centered = x - mean(x);
    return centered * rsqrt(mean(centered * centered) + amount) * g + amount;
}
// Two reductions in one sweep, a mask of a mask, and a reduction only the mask
// needs.
template <class X, class G, class S>
constexpr auto clip_outliers(X x, G g, S amount) {
    auto low = min(x), high = max(x);
    auto t = (x - low) / (high - low + amount);
    auto inside = (t > 0.25f) & !(t > 0.75f);
    return where(inside & (x <= mean(x) + amount), t * g, min(t, 0.5f));
}
template <class X, class G, class S>
constexpr auto silu_gate(X x, G g, S amount) {  // no reductions
    return x / (1 + exp(-x)) * g + amount;
}
template <class X, class G, class S>
constexpr auto functions(X x, G g, S amount) {  // tanh of values up to 300, where a careless one overflows
    return tanh(x * 100) + tanh(x) + log(abs(x) + amount) * g;
}
template <class X, class G, class S>
constexpr auto functions_of_a_row(X x, G g, S amount) {
    auto size = max(abs(x));
    return tanh(x / size) * log(sum(abs(x * g)) + amount);
}
template <class X, class G, class S>
constexpr auto count_above(X x, G g, S amount) {  // one number per row, through three sweeps
    auto deviation = sqrt(mean((x - mean(x)) * (x - mean(x))));
    return sum(where(x > deviation * amount, g, 0)) * 2;
}

// A matmul and the math around it. W: [n, k], Y: like the result, [m, n].
template <class X, class G, class S>
constexpr auto project(X x, X w, X y, G g, S amount) {
    auto v = matmul(x, w) * amount + g;
    return y + v / (1 + exp(-v));
}

template <auto F, auto Host, template <auto> class KernelT, class Device>
bool check(const char* backend, const Device& dev, const char* what, std::vector<std::size_t> lengths) {
    auto kernel = dev.template load<plgpu::plan<F>>();
    if (!kernel) return report(false, std::format("{} {}: {}", backend, what, kernel.error()));
    bool ok = true;
    for (const std::size_t n : lengths) {
        const std::size_t rows = 3;
        const auto x = random_floats(rows * n, -3.0f, 3.0f, unsigned(n)), g = random_floats(n, 0.5f, 2.0f, 7);
        const float amount = 0.5f;
        std::vector<double> want;
        for (std::size_t r = 0; r < rows; ++r) {
            const Row row(std::vector<double>(x.begin() + long(r * n), x.begin() + long((r + 1) * n)));
            const Row out = Host(row, Row(std::vector<double>(g.begin(), g.end())), Row(double(amount)));
            want.insert(want.end(), out.v.begin(), out.v.end());
        }
        // One element more than the result, to see that nothing is written past it.
        auto out = uploaded(dev, std::vector<float>(want.size() + 1, 99.0f));
        auto run = dev.dispatch(
            *kernel, {.out = out, .x = uploaded(dev, x), .g = uploaded(dev, g), .amount = amount, .n = int(n)},
            plgpu::plan_count<F>(rows, n));
        if (!run) return report(false, std::format("{} {}: {}", backend, what, run.error()));
        std::vector<float> got = dev.download(out);
        const bool in_bounds = got.back() == 99.0f;
        got.pop_back();
        const double err = max_scaled_error(got, want);
        ok &= report(in_bounds && err <= 1e-5, std::format("{} {} n = {}: error {:.1e}", backend, what, n, err));
    }
    return ok;
}

template <auto Kernel, auto Host, auto F, int BM, int BN, class Device>
bool check_matmul(const char* backend, const Device& dev, std::size_t m, std::size_t n, std::size_t k) {
    const std::string what = std::format("{} {} {} x {} x {}", backend, plgpu::kernel_name<Kernel>(), m, n, k);
    auto kernel = dev.template load<Kernel>();
    if (!kernel) return report(false, what + ": " + kernel.error());
    const auto x = random_floats(m * k, -1.0f, 1.0f, 1), w = random_floats(n * k, -1.0f, 1.0f, 2);
    const auto y = random_floats(m * n, -1.0f, 1.0f, 3), g = random_floats(n, -1.0f, 1.0f, 4);
    std::vector<double> want;
    for (std::size_t r = 0; r < m; ++r) {
        auto row = [&](const std::vector<float>& v, std::size_t length) {
            return Row(std::vector<double>(v.begin() + long(r * length), v.begin() + long((r + 1) * length)));
        };
        const Row out = Host(row(x, k), Row(std::vector<double>(w.begin(), w.end())), row(y, n),
                             Row(std::vector<double>(g.begin(), g.end())), Row(0.25));
        want.insert(want.end(), out.v.begin(), out.v.end());
    }
    auto out = uploaded(dev, std::vector<float>(m * n + 1, 99.0f));  // one more, to see that it isn't written
    auto run = dev.dispatch(*kernel,
                            {.out = out,
                             .x = uploaded(dev, x),
                             .w = uploaded(dev, w),
                             .y = uploaded(dev, y),
                             .g = uploaded(dev, g),
                             .amount = 0.25f,
                             .m = int(m),
                             .n = int(n),
                             .k = int(k)},
                            plgpu::plan_groups<F, BM, BN>(dev, m, n));
    if (!run) return report(false, what + ": " + run.error());
    std::vector<float> got = dev.download(out);
    const bool in_bounds = got.back() == 99.0f;
    got.pop_back();
    const double err = max_scaled_error(got, want);
    return report(in_bounds && err <= 1e-5, std::format("{}: error {:.1e}", what, err));
}

}  // namespace

int main() {
    const bool ok = on_every_backend([]<template <auto> class KernelT>(const char* name, const auto& dev) {
        using G = tensor<1>;
        const std::vector<std::size_t> any{1, 1000, 1024, 5000}, short_rows{1, 700, 1000};
        bool ok = true;
#define CHECK(f, X, lengths) ok &= check<&f<X, G, scalar>, &f<Row, Row, Row>, KernelT>(name, dev, #f " " #X, lengths)
        CHECK(rms_norm, tensor<2>, any);
        CHECK(softmax, tensor<2>, any);
        CHECK(layer_norm, tensor<2>, any);
        CHECK(clip_outliers, tensor<2>, any);
        CHECK(silu_gate, tensor<2>, any);
        CHECK(count_above, tensor<2>, any);
        CHECK(functions, tensor<2>, any);
        CHECK(functions_of_a_row, tensor<2>, any);
        using Short = tensor<2, 1000>;
        CHECK(softmax, Short, short_rows);
        CHECK(layer_norm, Short, short_rows);
        CHECK(clip_outliers, Short, short_rows);
        CHECK(count_above, Short, short_rows);
#undef CHECK
        constexpr auto kProject = &project<tensor<2>, G, scalar>;
        constexpr auto kHost = &project<Row, Row, Row>;
        struct Shape {
            std::size_t m, n, k;
        };
        for (const auto [m, n, k] : {Shape{128, 192, 80}, Shape{1, 1, 1}, Shape{65, 100, 33}, Shape{63, 64, 16}}) {
            ok &= check_matmul<plgpu::plan<kProject>, kHost, kProject, 64, 64>(name, dev, m, n, k);
        }
        ok &=
            check_matmul<plgpu::matmul_plan<kProject, 32, 32, 32, 128>, kHost, kProject, 32, 32>(name, dev, 32, 96, 64);
        auto blocks = dev.template load<plgpu::matmul_plan<kProject, 32, 32, 32, 128>>();
        auto b1 = uploaded(dev, std::vector<float>(33 * 32));
        ok &= report(
            blocks &&
                !dev.dispatch(
                    *blocks, {.out = b1, .x = b1, .w = b1, .y = b1, .g = b1, .amount = 1.0f, .m = 33, .n = 32, .k = 32},
                    plgpu::plan_groups<kProject, 32, 32>(dev, 33, 32)),
            std::format("{} matmul_plan refuses part of a block", name));
        // A row longer than promised is an error at the dispatch.
        auto kernel = dev.template load<plgpu::plan<&softmax<Short, G, scalar>>>();
        auto b = uploaded(dev, std::vector<float>(2000));
        ok &= report(kernel && !dev.dispatch(*kernel, {.out = b, .x = b, .g = b, .amount = 1.0f, .n = 1001}, 1),
                     std::format("{} refuses a row over its limit", name));
        return ok;
    });
    return finish(ok);
}
