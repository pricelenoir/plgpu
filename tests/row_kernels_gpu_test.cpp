// GPU vs. CPU: RMSNorm and softmax, plgpu-generated and hand-written, under Metal's fast and safe math, against
// double-precision CPU references.
//
// Shapes cover every path through the tile code:
//   RMSNorm n = 1024 (one full tile), 4096 (a 4-iteration loop), 1000 (one masked tile), 3000 (a loop plus a tail);
//   softmax n = 4096 (a full tile), 1000 (3/4 masked, the -infinity fill), 1 (a single element).
// Tolerance 1e-5 relative: the sums have ~sqrt(n) * 2^-24 error (~2e-6 at n = 4096).
#include "gpu_test.hpp"
#include "row_kernels_harness.hpp"

#include <plgpu/metal_runtime.hpp>

#include "../kernels/rms_norm.hpp"
#include "../kernels/softmax.hpp"

#include <print>
#include <string>

namespace {

namespace mr = plgpu::metal_runtime;
using namespace plgpu_test;
using plgpu_kernels::rms_norm;
using plgpu_kernels::softmax;
using plgpu_kernels::softmax_short;

constexpr double kTolerance = 1e-5;
constexpr int kRows = 8;
constexpr float kEps = 1e-6f;

bool report(const std::string& label, double err) {
    const bool ok = err <= kTolerance;
    std::println("{} {:<44} max rel err {:.3e}", ok ? "ok  " : "FAIL", label, err);
    return ok;
}

bool check_rms_norm(const mr::Device& dev, mr::MathMode math, const char* mode) {
    auto generated = dev.load<rms_norm>({.math = math});
    auto handwritten = dev.pipeline(kRmsNormHandwritten, "rms_norm_handwritten", {.math = math});
    if (!generated || !handwritten) {
        std::println("FAIL rms_norm compile: {}", generated ? handwritten.error() : generated.error());
        return false;
    }
    bool ok = true;
    for (int n : {1024, 4096, 1000, 3000}) {
        auto x = dev.buffer<float>(std::size_t{kRows} * n);
        auto w = dev.buffer<float>(n);
        auto y_gen = dev.buffer<float>(std::size_t{kRows} * n);
        auto y_hand = dev.buffer<float>(std::size_t{kRows} * n);
        fill_uniform(x.span(), -3.0f, 3.0f, n);
        fill_uniform(w.span(), 0.5f, 1.5f, n + 1);
        const auto ref = rms_norm_reference(x.span(), w.span(), kRows, n, kEps);

        auto t = dev.dispatch(*generated, {.y = y_gen, .x = x, .weight = w, .n = n, .eps = kEps}, kRows);
        if (!t) {
            std::println("FAIL rms_norm dispatch: {}", t.error());
            return false;
        }
        const mr::Binding b[] = {mr::Binding::of(y_hand), mr::Binding::of(x), mr::Binding::of(w), mr::Binding::value(n),
                                 mr::Binding::value(kEps)};
        auto th = dev.dispatch_groups(*handwritten, b, {kRows}, 256);
        if (!th) {
            std::println("FAIL rms_norm hand-written dispatch: {}", th.error());
            return false;
        }
        ok &= report(std::format("rms_norm n={:<5} plgpu, {}", n, mode), max_rel_error(y_gen.span(), ref));
        ok &= report(std::format("rms_norm n={:<5} hand-written, {}", n, mode), max_rel_error(y_hand.span(), ref));
    }
    return ok;
}

bool check_softmax(const mr::Device& dev, mr::MathMode math, const char* mode) {
    auto generated = dev.load<softmax>({.math = math});
    auto handwritten = dev.pipeline(kSoftmaxHandwritten, "softmax_handwritten", {.math = math});
    if (!generated || !handwritten) {
        std::println("FAIL softmax compile: {}", generated ? handwritten.error() : generated.error());
        return false;
    }
    bool ok = true;
    for (int n : {4096, 1000, 1}) {
        auto x = dev.buffer<float>(std::size_t{kRows} * n);
        auto y_gen = dev.buffer<float>(std::size_t{kRows} * n);
        auto y_hand = dev.buffer<float>(std::size_t{kRows} * n);
        fill_uniform(x.span(), -10.0f, 10.0f, n);
        const auto ref = softmax_reference(x.span(), kRows, n);

        auto t = dev.dispatch(*generated, {.y = y_gen, .x = x, .n = n}, kRows);
        if (!t) {
            std::println("FAIL softmax dispatch: {}", t.error());
            return false;
        }
        const mr::Binding b[] = {mr::Binding::of(y_hand), mr::Binding::of(x), mr::Binding::value(n)};
        auto th = dev.dispatch_groups(*handwritten, b, {kRows}, 1024);
        if (!th) {
            std::println("FAIL softmax hand-written dispatch: {}", th.error());
            return false;
        }
        ok &= report(std::format("softmax  n={:<5} plgpu, {}", n, mode), max_rel_error(y_gen.span(), ref));
        ok &= report(std::format("softmax  n={:<5} hand-written, {}", n, mode), max_rel_error(y_hand.span(), ref));
    }
    // softmax_short: the same body as a program<256> with a 1024-long tile, for rows up to 1024.
    auto short_kernel = dev.load<softmax_short>({.math = math});
    if (!short_kernel) {
        std::println("FAIL softmax_short compile: {}", short_kernel.error());
        return false;
    }
    for (int n : {1024, 1000, 1}) {
        auto x = dev.buffer<float>(std::size_t{kRows} * n);
        auto y = dev.buffer<float>(std::size_t{kRows} * n);
        fill_uniform(x.span(), -10.0f, 10.0f, n + 7);
        auto t = dev.dispatch(*short_kernel, {.y = y, .x = x, .n = n}, kRows);
        if (!t) {
            std::println("FAIL softmax_short dispatch: {}", t.error());
            return false;
        }
        ok &= report(std::format("softmax_short n={:<5} plgpu, {}", n, mode),
                     max_rel_error(y.span(), softmax_reference(x.span(), kRows, n)));
    }
    return ok;
}

}  // namespace

int main() {
    const auto dev = unwrap(mr::Device::create(), "Metal device");
    bool ok = true;
    for (auto [math, mode] : {std::pair{mr::MathMode::fast, "fast math"}, std::pair{mr::MathMode::safe, "safe math"}}) {
        ok &= check_rms_norm(dev, math, mode);
        ok &= check_softmax(dev, math, mode);
    }
    return finish(ok);
}
