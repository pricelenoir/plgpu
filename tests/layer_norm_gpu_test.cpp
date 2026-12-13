// GPU vs. CPU for the LayerNorm variants and the hand-written baseline, under Metal's fast and safe math, against a
// double-precision CPU reference.
//
// Shapes cover every path through the tile code: n = 1024 (one full tile), 4096 (a 4-iteration loop), 1000 (one
// masked tile), 3000 (a loop plus a tail). 1001 and 3003 aren't multiples of 4, so with V = 4 one chunk straddles
// the row end: the per-element branch of the masked vector loads and stores. There are two input families:
//   centered x in [-3, 3];
//   offset x in [97, 103], where a one-pass E[x²] - mean² would cancel catastrophically.
// Error metric: max |gpu - ref| / max |ref| (LayerNorm output crosses zero). Tolerance 1e-5.
#include "gpu_test.hpp"
#include "row_kernels_harness.hpp"

#include <plgpu/metal_runtime.hpp>

#include "../kernels/layer_norm.hpp"

#include <print>
#include <string>

namespace {

namespace mr = plgpu::metal_runtime;
namespace k = plgpu_kernels;
using namespace plgpu_test;

constexpr double kTolerance = 1e-5;
constexpr int kRows = 8;
constexpr float kEps = 1e-5f;

struct Data {
    float lo, hi;
    const char* name;
};

// Every shape and input family. dispatch(y, x, w, b, n) runs the kernel `name` and returns its timing or an error.
template <class Dispatch>
bool check_shapes(const mr::Device& dev, const char* name, const char* mode, Dispatch dispatch) {
    bool ok = true;
    for (const Data d : {Data{-3.0f, 3.0f, "centered"}, Data{97.0f, 103.0f, "offset"}}) {
        for (int n : {1024, 4096, 1000, 3000, 1001, 3003}) {
            auto x = dev.buffer<float>(std::size_t{kRows} * n), y = dev.buffer<float>(std::size_t{kRows} * n);
            auto w = dev.buffer<float>(n), b = dev.buffer<float>(n);
            fill_uniform(x.span(), d.lo, d.hi, n);
            fill_uniform(w.span(), 0.5f, 1.5f, n + 1);
            fill_uniform(b.span(), -0.5f, 0.5f, n + 2);
            if (auto t = dispatch(y, x, w, b, n); !t) {
                std::println("FAIL {} dispatch: {}", name, t.error());
                return false;
            }
            const double err =
                max_scaled_error(y.span(), layer_norm_reference(x.span(), w.span(), b.span(), kRows, n, kEps));
            const bool pass = err <= kTolerance;
            ok &= pass;
            std::println("{} {:<22} n={:<5} {:<8} {}  scaled err {:.3e}", pass ? "ok  " : "FAIL", name, n, d.name, mode,
                         err);
        }
    }
    return ok;
}

template <auto Kernel>
bool check(const mr::Device& dev, mr::MathMode math, const char* mode) {
    const auto kernel = unwrap(dev.load<Kernel>({.math = math}), plgpu::kernel_name<Kernel>());
    return check_shapes(dev, plgpu::kernel_name<Kernel>(), mode,
                        [&](const auto& y, const auto& x, const auto& w, const auto& b, int n) {
                            return dev.dispatch(kernel, {.y = y, .x = x, .weight = w, .bias = b, .n = n, .eps = kEps},
                                                kRows);
                        });
}

bool check_handwritten(const mr::Device& dev, mr::MathMode math, const char* mode) {
    constexpr const char* kName = "layer_norm_handwritten";
    const auto pipe = unwrap(dev.pipeline(kLayerNormHandwritten, kName, {.math = math}), kName);
    return check_shapes(dev, kName, mode, [&](const auto& y, const auto& x, const auto& w, const auto& b, int n) {
        const mr::Binding bind[] = {mr::Binding::of(y), mr::Binding::of(x),    mr::Binding::of(w),
                                    mr::Binding::of(b), mr::Binding::value(n), mr::Binding::value(kEps)};
        return dev.dispatch_groups(pipe, bind, {kRows}, 256);
    });
}

}  // namespace

int main() {
    const auto dev = unwrap(mr::Device::create(), "Metal device");
    bool ok = true;
    for (auto [math, mode] : {std::pair{mr::MathMode::fast, "fast"}, std::pair{mr::MathMode::safe, "safe"}}) {
        ok &= check<k::layer_norm>(dev, math, mode);
        ok &= check<k::layer_norm_v4>(dev, math, mode);
        ok &= check<k::layer_norm_row>(dev, math, mode);
        ok &= check_handwritten(dev, math, mode);
    }
    return finish(ok);
}
