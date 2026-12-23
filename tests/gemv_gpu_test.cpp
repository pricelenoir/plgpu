// GEMV on the GPU: every weight format, iterated by reflecting over plgpu_kernels::Format, plgpu-generated and
// hand-written, against a double-precision reference over the same dequantized weights.
//
// Shapes: 64×4096 (whole tiles only), 33×1000 (a masked tail only, odd row count), 1×32 (one block), and 5×2052 (a
// whole tile plus a tail, with row starts that aren't multiples of 8, which takes the vector loads' misaligned fallback
// path). The hand-written kernel needs k % 8 == 0, so it skips 5×2052.
// Tolerance: normalized error 1e-5; float accumulation over k terms is ~sqrt(k) * 2^-24 typical.
//
// The decode GEMVs (one simdgroup, 2 rows per program) at the same shapes: an odd n leaves the last program a row past
// the end (clamped loads, masked store), k = 1000 and 2052 take the masked tail. The fused variants
// (gemv_residual, gemv_swiglu) are checked against double-precision references, with error scaled by the largest
// reference magnitude.
#include "gemv_harness.hpp"
#include "gpu_test.hpp"

#include <plgpu/metal_runtime.hpp>

#include <cmath>
#include <format>
#include <meta>
#include <print>

namespace {

using namespace plgpu_test;
using plgpu_kernels::gemv;

constexpr double kTolerance = 1e-5;

template <Format F>
bool check_format(const mr::Device& dev) {
    constexpr const char* kName = plgpu::kernel_name<gemv<F>>();
    auto generated = dev.load<gemv<F>>();
    auto handwritten = dev.pipeline(kGemvHandwritten, std::format("gemv_handwritten_{}", kName + 5));
    if (!generated || !handwritten) {
        std::println("FAIL {} compile: {}", kName, generated ? handwritten.error() : generated.error());
        return false;
    }
    bool ok = true;
    for (auto [n, k] : {std::pair{64, 4096}, std::pair{33, 1000}, std::pair{1, 32}, std::pair{5, 2052}}) {
        Weights<F> wts = make_weights<F>(dev, n, k, unsigned(n * 7 + k));
        auto x = dev.buffer<float>(k);
        fill_uniform(x.span(), -1.0f, 1.0f, k);
        auto y_gen = dev.buffer<float>(n), y_hand = dev.buffer<float>(n);

        plgpu_kernels::GemvArgs<F> args{.y = y_gen, .x = x, .w = wts.w, .scales = {}, .n = n, .k = k};
        plgpu_kernels::bind_scales<F>(args, wts.scales);
        auto t = dev.dispatch(*generated, args, std::size_t(n));
        if (!t) {
            std::println("FAIL {} dispatch: {}", kName, t.error());
            return false;
        }
        const mr::Binding b[] = {mr::Binding::of(y_hand),     mr::Binding::of(x),    mr::Binding::of(wts.w),
                                 mr::Binding::of(wts.scales), mr::Binding::value(n), mr::Binding::value(k)};
        const bool run_handwritten = k % 8 == 0;
        if (run_handwritten) {
            auto th = dev.dispatch_groups(*handwritten, b, {std::size_t(n)}, 256);
            if (!th) {
                std::println("FAIL {} hand-written dispatch: {}", kName, th.error());
                return false;
            }
        }
        for (auto [who, y] : {std::pair{"plgpu", &y_gen}, std::pair{"hand-written", &y_hand}}) {
            if (y == &y_hand && !run_handwritten) continue;
            const double err = gemv_error(y->span(), wts.dequantized, x.span(), n, k);
            const bool pass = err <= kTolerance;
            ok &= pass;
            std::println("{} {:<10} {:>4}x{:<5} {:<13} normalized err {:.3e}", pass ? "ok  " : "FAIL", kName, n, k, who,
                         err);
        }
    }
    return ok;
}

// Double-precision row dot products of the dequantized weights with x.
std::vector<double> ref_dots(std::span<const float> w, std::span<const float> x, int n, int k) {
    std::vector<double> out(n);
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < k; ++c) out[r] += double(w[std::size_t(r) * k + c]) * x[c];
    }
    return out;
}

template <Format F>
bool check_decode(const mr::Device& dev) {
    namespace k = plgpu_kernels;
    constexpr const char* kName = plgpu::kernel_name<k::gemv_decode<F>>();
    auto plain = dev.load<k::gemv_decode<F>>();
    auto residual = dev.load<k::gemv_residual<F>>();
    auto swiglu = dev.load<k::gemv_swiglu<F>>();
    if (!plain || !residual || !swiglu) {
        std::println("FAIL {} decode kernels: load failed", kName);
        return false;
    }
    bool ok = true;
    auto report = [&](const char* what, int n, int kk, double err) {
        const bool pass = err <= kTolerance;
        ok &= pass;
        std::println("{} {:<20} {:>4}x{:<5} scaled err {:.3e}", pass ? "ok  " : "FAIL", what, n, kk, err);
    };
    for (auto [n, kk] : {std::pair{64, 4096}, std::pair{33, 768}, std::pair{1, 256}, std::pair{6, 2304}}) {
        Weights<F> wts = make_weights<F>(dev, n, kk, unsigned(n * 13 + kk));
        auto x = dev.buffer<float>(kk);
        auto res = dev.buffer<float>(n);
        fill_uniform(x.span(), -1.0f, 1.0f, kk + 1);
        fill_uniform(res.span(), -1.0f, 1.0f, kk + 2);
        auto y = dev.buffer<float>(n);
        const auto dots = ref_dots(wts.dequantized, x.span(), n, kk);
        auto bind_scales = [&](auto& args) { plgpu_kernels::bind_scales<F>(args, wts.scales); };
        auto run = [&](const auto& kernel, const auto& args, std::size_t programs) {
            if (auto t = dev.dispatch(kernel, args, programs); !t) {
                std::println("FAIL {} dispatch: {}", kName, t.error());
                ok = false;
            }
        };

        k::GemvArgs<F> a{.y = y, .x = x, .w = wts.w, .scales = {}, .n = n, .k = kk};
        bind_scales(a);
        run(*plain, a, k::decode_programs<F>(n));
        report(kName, n, kk, max_scaled_error(y.span(), dots));

        std::vector<double> ref(n);
        k::GemvResidualArgs<F> ar{.y = y, .x = x, .residual = res, .w = wts.w, .scales = {}, .n = n, .k = kk};
        bind_scales(ar);
        run(*residual, ar, k::decode_programs<F>(n));
        for (int r = 0; r < n; ++r) ref[r] = res.span()[r] + dots[r];
        report("  gemv_residual", n, kk, max_scaled_error(y.span(), ref));

        if (n % 2 == 0) {  // gate/up pairs: rows 2i and 2i + 1
            run(*swiglu, a, k::decode_programs<F>(n));
            std::vector<double> act(n / 2);
            for (int i = 0; i < n / 2; ++i) {
                const double gate = dots[2 * i], up = dots[2 * i + 1];
                act[i] = gate / (1.0 + std::exp(-gate)) * up;
            }
            report("  gemv_swiglu", n, kk, max_scaled_error(y.span(), act));
        }
    }
    return ok;
}

}  // namespace

int main() {
    const auto dev = unwrap(mr::Device::create(), "Metal device");
    bool ok = true;
    const auto decode_with = [](int k) {
        return plgpu::check_requirements<plgpu_kernels::gemv_decode<Format::q4>>({.n = 4, .k = k});
    };
    ok &= report(decode_with(512).empty() && !decode_with(520).empty(), "gemv_decode takes whole steps of 256 only");
    template for (constexpr auto e : kFormats) {
        ok &= check_format<([:e:])>(dev);  // a splice as a template argument needs parentheses
        ok &= check_decode<([:e:])>(dev);
    }
    return finish(ok);
}
