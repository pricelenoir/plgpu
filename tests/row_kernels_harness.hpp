// Shared by the row-kernel GPU test and benchmark: inputs, CPU references, and error metrics for RMSNorm and softmax.
#pragma once

#include "gpu_test.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace plgpu_test {

// unsigned char: #embed yields byte values 0..255.
inline constexpr unsigned char kRmsNormHandwrittenBytes[] = {
#embed "kernels/rms_norm_handwritten.metal" suffix(, )
    '\0'};
inline constexpr unsigned char kSoftmaxHandwrittenBytes[] = {
#embed "kernels/softmax_handwritten.metal" suffix(, )
    '\0'};
inline constexpr unsigned char kLayerNormHandwrittenBytes[] = {
#embed "kernels/layer_norm_handwritten.metal" suffix(, )
    '\0'};
inline const char* const kRmsNormHandwritten = reinterpret_cast<const char*>(kRmsNormHandwrittenBytes);
inline const char* const kLayerNormHandwritten = reinterpret_cast<const char*>(kLayerNormHandwrittenBytes);
inline const char* const kSoftmaxHandwritten = reinterpret_cast<const char*>(kSoftmaxHandwrittenBytes);

// y[r, i] = x[r, i] * rsqrt(mean_i x[r, i]^2 + eps) * w[i], in double.
inline std::vector<double> rms_norm_reference(std::span<const float> x, std::span<const float> w, int rows, int n,
                                              float eps) {
    std::vector<double> y(static_cast<std::size_t>(rows) * n);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x.data() + static_cast<std::size_t>(r) * n;
        double sumsq = 0;
        for (int i = 0; i < n; ++i) sumsq += double(xr[i]) * xr[i];
        const double rstd = 1.0 / std::sqrt(sumsq / n + double(eps));
        for (int i = 0; i < n; ++i) y[static_cast<std::size_t>(r) * n + i] = xr[i] * rstd * w[i];
    }
    return y;
}

// y[r, i] = exp(x[r, i] - max) / sum exp(x[r, :] - max), in double.
inline std::vector<double> softmax_reference(std::span<const float> x, int rows, int n) {
    std::vector<double> y(static_cast<std::size_t>(rows) * n);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x.data() + static_cast<std::size_t>(r) * n;
        double m = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < n; ++i) m = std::max(m, double(xr[i]));
        double s = 0;
        for (int i = 0; i < n; ++i) s += std::exp(double(xr[i]) - m);
        for (int i = 0; i < n; ++i) y[static_cast<std::size_t>(r) * n + i] = std::exp(double(xr[i]) - m) / s;
    }
    return y;
}

// y[r, i] = (x[r, i] - mean) / sqrt(var + eps) * w[i] + b[i] with the centered variance, in double.
inline std::vector<double> layer_norm_reference(std::span<const float> x, std::span<const float> w,
                                                std::span<const float> b, int rows, int n, float eps) {
    std::vector<double> y(static_cast<std::size_t>(rows) * n);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x.data() + static_cast<std::size_t>(r) * n;
        double mean = 0;
        for (int i = 0; i < n; ++i) mean += xr[i];
        mean /= n;
        double var = 0;
        for (int i = 0; i < n; ++i) var += (xr[i] - mean) * (xr[i] - mean);
        const double rstd = 1.0 / std::sqrt(var / n + double(eps));
        for (int i = 0; i < n; ++i) y[static_cast<std::size_t>(r) * n + i] = (xr[i] - mean) * rstd * w[i] + b[i];
    }
    return y;
}

// Max relative error.
inline double max_rel_error(std::span<const float> gpu, std::span<const double> ref) {
    double worst = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        worst = worse(worst, std::abs(gpu[i] - ref[i]) / std::max(std::abs(ref[i]), 1e-30));
    }
    return worst;
}

}  // namespace plgpu_test
