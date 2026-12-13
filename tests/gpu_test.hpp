// Shared by the tests and the benchmarks that check results: unwrap, which ends the test when something it needs fails,
// report and finish, which print results, random inputs, and the error measures.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <expected>
#include <limits>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace plgpu_test {

// r's value. On an error, prints "FAIL <what>: <error>" and exits with status 1.
template <class T>
T unwrap(std::expected<T, std::string> r, std::string_view what) {
    if (!r) {
        std::println("FAIL {}: {}", what, r.error());
        std::exit(1);
    }
    if constexpr (!std::is_void_v<T>) return std::move(*r);
}

// Print one check's result. Returns ok.
inline bool report(bool ok, std::string_view what) {
    std::println("{} {}", ok ? "ok  " : "FAIL", what);
    return ok;
}

// The last line of a test; returns its exit status.
inline int finish(bool ok) {
    std::println("{}", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// Uniform random values in [lo, hi).
inline void fill_uniform(std::span<float> v, float lo, float hi, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& x : v) x = dist(rng);
}

inline std::vector<float> random_floats(std::size_t n, float lo, float hi, unsigned seed) {
    std::vector<float> v(n);
    fill_uniform(v, lo, hi, seed);
    return v;
}

// A new buffer on `dev` (any runtime's Device) holding v.
template <class Device, class T>
auto uploaded(const Device& dev, const std::vector<T>& v) {
    auto b = dev.template buffer<T>(v.size());
    dev.upload(b, v);
    return b;
}

// The larger error, with NaN counted as infinite. std::max(worst, NaN) is worst, so a plain max loop would pass a
// kernel that writes NaN everywhere.
constexpr double worse(double worst, double err) {
    return std::isnan(err) ? std::numeric_limits<double>::infinity() : std::max(worst, err);
}
static_assert(worse(0, std::numeric_limits<double>::quiet_NaN()) == std::numeric_limits<double>::infinity());

// max |gpu - ref| / max |ref|: for outputs that cross zero (LayerNorm's are centered), where elementwise relative
// error is meaningless.
inline double max_scaled_error(std::span<const float> gpu, std::span<const double> ref) {
    double worst = 0, scale = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        worst = worse(worst, std::abs(gpu[i] - ref[i]));
        scale = std::max(scale, std::abs(ref[i]));
    }
    return worst / std::max(scale, 1e-30);
}

// C [m, n] = A [m, k] · B [k, n], or A · Bᵀ with B stored as [n, k] if b_transposed: the largest
// |gpu - ref| / sum_p |a_ip * b_pj|, with ref computed in double. Dividing by the size of the terms measures what float
// accumulation gets wrong; plain relative error blows up where a dot product cancels to near zero.
inline double gemm_error(std::span<const float> c, std::span<const float> a, std::span<const float> b, int m, int n,
                         int k, bool b_transposed = false) {
    double worst = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double ref = 0, scale = 0;
            for (int p = 0; p < k; ++p) {
                const std::size_t at = b_transposed ? std::size_t(j) * k + p : std::size_t(p) * n + j;
                const double term = double(a[std::size_t(i) * k + p]) * b[at];
                ref += term;
                scale += std::abs(term);
            }
            worst = worse(worst, std::abs(c[std::size_t(i) * n + j] - ref) / std::max(scale, 1e-30));
        }
    }
    return worst;
}

}  // namespace plgpu_test
