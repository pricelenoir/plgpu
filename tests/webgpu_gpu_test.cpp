// Every plgpu kernel, unchanged, emitted as WGSL and run under WebGPU (wgpu-native), against the same
// double-precision CPU references and tolerances as the Metal tests. Built a second time with PLGPU_TEST_OPENCL as
// opencl_gpu_test: the same checks on the OpenCL runtime, which has the same API. Built a third time with
// PLGPU_TEST_CUDA_EMU as cuda_emu_test: the CUDA output, compiled to PTX by clang and run on a CPU emulator
// (tests/cuda_emu). Built a fourth time with PLGPU_TEST_CUDA as cuda_gpu_test: the CUDA output on an NVIDIA GPU.
#include "gemv_harness.hpp"
#include "gpu_test.hpp"
#include "row_kernels_harness.hpp"
#include "runtimes.hpp"
#include "silu_mul_harness.hpp"

#include "../kernels/flash_attention.hpp"
#include "../kernels/gemm.hpp"
#include "../kernels/gemv.hpp"
#include "../kernels/layer_norm.hpp"
#include "../kernels/q4_gemm.hpp"
#include "../kernels/rms_norm.hpp"
#include "../kernels/scale_by.hpp"
#include "../kernels/silu_mul.hpp"
#include "../kernels/softmax.hpp"

#include <cmath>
#include <format>
#include <print>
#include <string>
#include <type_traits>
#include <vector>

namespace {

#ifdef PLGPU_TEST_OPENCL
namespace wr = plgpu::opencl_runtime;
constexpr bool kOpenCl = true;
#elif defined(PLGPU_TEST_CUDA_EMU)
namespace wr = plgpu::cuda_emu;
constexpr bool kOpenCl = false;
#elif defined(PLGPU_TEST_CUDA)
namespace wr = plgpu::cuda_runtime;
constexpr bool kOpenCl = false;
#else
#define PLGPU_TEST_WEBGPU
namespace wr = plgpu::webgpu_runtime;
constexpr bool kOpenCl = false;
#endif
using namespace plgpu_test;
namespace k = plgpu_kernels;

constexpr double kTolerance = 1e-5;

bool report(const std::string& label, double err) {
    const bool ok = err <= kTolerance;
    std::println("{} {:<46} err {:.3e}", ok ? "ok  " : "FAIL", label, err);
    return ok;
}

template <class T>
bool fail(const std::string& what, const std::expected<T, std::string>& r) {
    if (r) return false;
    std::println("FAIL {}: {}", what, r.error());
    return true;
}

// An upload writes the start of a buffer and keeps the rest; an empty one does nothing.
bool check_upload(const wr::Device& dev) {
    auto f = uploaded(dev, std::vector<float>{1, 2, 3, 4});
    dev.upload(f, std::vector<float>{9});
    dev.upload(f, std::vector<float>{});
    auto u = uploaded(dev, std::vector<std::uint8_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    dev.upload(u, std::vector<std::uint8_t>{21, 22, 23, 24, 25});  // ends inside the second 4-byte word
    const auto bytes = dev.download(u);
    const bool ok = dev.download(f) == std::vector<float>{9, 2, 3, 4} && bytes[4] == 25 && bytes[8] == 9 &&
                    bytes[11] == 12 && dev.download(dev.buffer<float>(0)).empty();
    std::println("{} partial and empty uploads", ok ? "ok  " : "FAIL");
    return ok;
}

// Source that doesn't compile is an error from load that names the kernel, and the device still works after it.
bool check_bad_source(const wr::Device& dev) {
    const auto r = dev.load<k::scale_by>("this is not a kernel");
    const bool ok = !r && r.error().contains("scale_by");
    std::println("{} source that doesn't compile: {}", ok ? "ok  " : "FAIL",
                 r ? std::string("accepted") : r.error().substr(0, r.error().find('\n')));
    return ok;
}

#ifdef PLGPU_TEST_WEBGPU
// Too many workgroups for WebGPU is an error from dispatch, not an abort inside wgpu.
bool check_grid_limit(const wr::Device& dev) {
    auto kernel = dev.load<k::gemm<32, 32, 32, 128>>();
    if (fail("gemm load", kernel)) return false;
    auto f = dev.buffer<float>(32 * 32);
    auto r =
        dev.dispatch(*kernel, {.c = f, .a = f, .b = f, .m = 32, .n = 32, .k = 32}, wr::Device::Groups{70000, 1, 1});
    std::println("{} 70000 workgroups: {}", r ? "FAIL" : "ok  ", r ? std::string("accepted") : r.error());
    return !r;
}
#endif

bool check_silu_mul(const wr::Device& dev) {
    constexpr int kN = 4, kInter = 3072;
    auto kernel = dev.load<k::silu_mul>();
    if (fail("silu_mul load", kernel)) return false;
    std::vector<float> gate_up(2 * kN * kInter);
    fill_inputs(gate_up);
    auto act = dev.buffer<float>(kN * kInter);
    auto gu = uploaded(dev, gate_up);
    if (fail("silu_mul dispatch",
             dev.dispatch(*kernel, {.act = act, .gate_up = gu, .n = kN, .inter = kInter}, act.size())))
        return false;
    const auto out = dev.download(act);
    return report("silu_mul 4x3072", compare(out, silu_mul_reference(gate_up, kN, kInter)).max_rel);
}

bool check_scale_by(const wr::Device& dev) {
    constexpr std::size_t kN = 10'000;  // not a multiple of 256: exercises the plgpu_count guard
    auto kernel = dev.load<k::scale_by>();
    if (fail("scale_by load", kernel)) return false;
    std::vector<float> xs(kN);
    for (std::size_t i = 0; i < kN; ++i) xs[i] = float(i) - 5000.0f;
    auto y = dev.buffer<float>(kN);
    auto x = uploaded(dev, xs);
    if (fail("scale_by dispatch", dev.dispatch(*kernel, {.y = y, .x = x, .factor = 2.5f}, kN))) return false;
    const auto out = dev.download(y);
    std::size_t bad = 0;
    for (std::size_t i = 0; i < kN; ++i) bad += out[i] != xs[i] * 2.5f;
    std::println("{} scale_by (slots y@2 x@0 factor@1): {} of {} wrong", bad ? "FAIL" : "ok  ", bad, kN);
    return bad == 0;
}

bool check_rms_norm(const wr::Device& dev) {
    auto kernel = dev.load<k::rms_norm>();
    if (fail("rms_norm load", kernel)) return false;
    bool ok = true;
    for (int n : {1024, 4096, 1000, 3000}) {
        constexpr int kRows = 8;
        const float eps = 1e-6f;
        const auto xs = random_floats(std::size_t(kRows) * n, -3, 3, n);
        const auto ws = random_floats(n, 0.5f, 1.5f, n + 1);
        auto y = dev.buffer<float>(xs.size());
        auto x = uploaded(dev, xs);
        auto w = uploaded(dev, ws);
        if (fail("rms_norm dispatch", dev.dispatch(*kernel, {.y = y, .x = x, .weight = w, .n = n, .eps = eps}, kRows)))
            return false;
        ok &= report(std::format("rms_norm 8x{}", n),
                     max_rel_error(dev.download(y), rms_norm_reference(xs, ws, kRows, n, eps)));
    }
    return ok;
}

template <auto Kernel>
bool check_layer_norm(const wr::Device& dev) {  // The LayerNorm variants, unchanged, under WebGPU
    auto kernel = dev.load<Kernel>();
    if (fail("layer_norm load", kernel)) return false;
    bool ok = true;
    for (int n : {1024, 4096, 1000, 3000, 1001, 3003}) {
        constexpr int kRows = 8;
        const float eps = 1e-5f;
        const auto xs = random_floats(std::size_t(kRows) * n, 97, 103, n);  // offset data: the stable form is needed
        const auto ws = random_floats(n, 0.5f, 1.5f, n + 1), bs = random_floats(n, -0.5f, 0.5f, n + 2);
        auto y = dev.buffer<float>(xs.size());
        auto x = uploaded(dev, xs);
        auto w = uploaded(dev, ws);
        auto b = uploaded(dev, bs);
        if (fail("layer_norm dispatch",
                 dev.dispatch(*kernel, {.y = y, .x = x, .weight = w, .bias = b, .n = n, .eps = eps}, kRows)))
            return false;
        ok &= report(std::format("{} 8x{} (offset x)", plgpu::kernel_name<Kernel>(), n),
                     max_scaled_error(dev.download(y), layer_norm_reference(xs, ws, bs, kRows, n, eps)));
    }
    return ok;
}

// A dispatch that fails its require() drops a Batch with an open compute pass; the device must still work after it.
bool check_failed_dispatch_recovers(const wr::Device& dev) {
    auto kernel = dev.load<k::layer_norm_row>();
    if (fail("layer_norm_row load", kernel)) return false;
    auto x = dev.buffer<float>(5000), w = dev.buffer<float>(5000), b = dev.buffer<float>(5000);
    auto y = dev.buffer<float>(5000);
    auto r = dev.dispatch(*kernel, {.y = y, .x = x, .weight = w, .bias = b, .n = 5000, .eps = 1e-5f}, 1);
    const bool rejected = !r && r.error() == "layer_norm_row: requires n <= 4096 (the row is one tile)";
    std::println("{} {:<46} {}", rejected ? "ok  " : "FAIL", "layer_norm_row n=5000 rejected by require()",
                 r ? std::string("no error") : r.error());
    return check_layer_norm<k::layer_norm_row>(dev) && rejected;  // the same device, right after the failure
}

template <auto Kernel>
bool check_softmax(const wr::Device& dev, std::initializer_list<int> lengths) {
    auto kernel = dev.load<Kernel>();
    if (fail("softmax load", kernel)) return false;
    bool ok = true;
    for (int n : lengths) {
        constexpr int kRows = 8;
        const auto xs = random_floats(std::size_t(kRows) * n, -10, 10, n + 3);
        auto y = dev.buffer<float>(xs.size());
        auto x = uploaded(dev, xs);
        if (fail("softmax dispatch", dev.dispatch(*kernel, {.y = y, .x = x, .n = n}, kRows))) return false;
        ok &= report(std::format("{} 8x{}", plgpu::kernel_name<Kernel>(), n),
                     max_rel_error(dev.download(y), softmax_reference(xs, kRows, n)));
    }
    return ok;
}

template <Format F>
bool check_gemv(const wr::Device& dev) {
    auto kernel = dev.load<k::gemv<F>>();
    if (fail(std::format("{} load", plgpu::kernel_name<k::gemv<F>>()), kernel)) return false;
    bool ok = true;
    for (auto [n, kk] : {std::pair{64, 4096}, std::pair{33, 1000}, std::pair{1, 32}, std::pair{5, 2052}}) {
        HostWeights<F> h = quantize<F>(n, kk, unsigned(n * 7 + kk));
        const auto xs = random_floats(kk, -1, 1, kk);
        auto y = dev.buffer<float>(n);
        auto w = uploaded(dev, h.w);
        auto scales = uploaded(dev, h.scales);
        auto x = uploaded(dev, xs);
        k::GemvArgs<F> args{.y = y, .x = x, .w = w, .scales = {}, .n = n, .k = kk};
        k::bind_scales<F>(args, scales);
        if (fail("gemv dispatch", dev.dispatch(*kernel, args, std::size_t(n)))) return false;
        ok &= report(std::format("{} {}x{}", plgpu::kernel_name<k::gemv<F>>(), n, kk),
                     gemv_error(dev.download(y), dequantize(h, std::size_t(n) * kk), xs, n, kk));
    }
    return ok;
}

// The unfused q4 GEMM kernels under WebGPU: dequant_q4 (narrow-type packed loads, a masked tail) bit-exact, and the
// bias + SiLU epilogue.
bool check_q4_gemm_parts(const wr::Device& dev) {
    auto dq = dev.load<k::dequant_q4>();
    auto epi = dev.load<k::bias_silu>();
    if (fail("dequant_q4 load", dq) || fail("bias_silu load", epi)) return false;
    constexpr int n = 96, kk = 160, count = n * kk;  // 15360: 7.5 tiles of 2048
    HostWeights<Format::q4> h = quantize<Format::q4>(n, kk, 11);
    auto wf = dev.buffer<float>(count);
    auto w = uploaded(dev, h.w);
    auto scales = uploaded(dev, h.scales);
    if (fail("dequant_q4 dispatch", dev.dispatch(*dq, {.wf = wf, .w = w, .scales = scales, .count = count},
                                                 std::size_t((count + k::kDequantBlock - 1) / k::kDequantBlock))))
        return false;
    const auto got = dev.download(wf), want = dequantize(h, count);
    double worst = 0;
    for (int i = 0; i < count; ++i) worst = worse(worst, std::abs(got[i] - want[i]));
    bool ok = report("dequant_q4 96x160 (max abs diff, want 0)", worst);
    const auto zs = random_floats(std::size_t(64) * n, -3, 3, 12), bs = random_floats(n, -0.5f, 0.5f, 13);
    auto y = dev.buffer<float>(zs.size());
    auto z = uploaded(dev, zs);
    auto bias = uploaded(dev, bs);
    if (fail("bias_silu dispatch", dev.dispatch(*epi, {.y = y, .z = z, .bias = bias, .n = n}, zs.size()))) return false;
    std::vector<double> ref(zs.size());
    for (std::size_t i = 0; i < zs.size(); ++i) {
        const double v = double(zs[i]) + bs[i % n];
        ref[i] = v / (1.0 + std::exp(-v));
    }
    ok &= report("bias_silu 64x96", max_scaled_error(dev.download(y), ref));
    return ok;
}

template <int BM, int BN, int BK, int T>
bool check_gemm(const wr::Device& dev, int m, int n, int kk) {
    constexpr auto kKernel = k::gemm<BM, BN, BK, T>;
    auto kernel = dev.load<kKernel>();
    if (fail("gemm load", kernel)) return false;
    const auto as = random_floats(std::size_t(m) * kk, -1, 1, m * 31 + kk);
    const auto bs = random_floats(std::size_t(kk) * n, -1, 1, n * 7 + kk);
    auto c = dev.buffer<float>(std::size_t(m) * n);
    auto a = uploaded(dev, as);
    auto b = uploaded(dev, bs);
    if (fail("gemm dispatch", dev.dispatch(*kernel, {.c = c, .a = a, .b = b, .m = m, .n = n, .k = kk},
                                           wr::Device::Groups{std::size_t(n / BN), std::size_t(m / BM), 1})))
        return false;
    return report(std::format("{} {}x{}x{}", plgpu::kernel_name<kKernel>(), m, n, kk),
                  gemm_error(dev.download(c), as, bs, m, n, kk));
}

}  // namespace

#ifdef PLGPU_HAVE_METAL
// Flash attention under WebGPU (WGSL's rows layout) vs. the same kernel on Metal, which flash_gpu_test checks against a
// CPU reference and the unfused path. Causal, 16 heads, GQA 2:1, head 64, random inputs.
template <auto K>
bool check_flash(const wr::Device& dev, const mr::Device& metal, int bq, int n) {
    constexpr int kH = 16, kKv = 8, kHd = 64, kQ = kH * kHd, kK = kKv * kHd;
    const auto hq = random_floats(std::size_t(n) * kQ, -1, 1, 1), hk = random_floats(std::size_t(n) * kK, -1, 1, 2),
               hv = random_floats(std::size_t(n) * kK, -1, 1, 3);
    const k::AttentionShape shape{n, kH, kKv, kHd, /*ldv=*/kK, /*v_col0=*/0};
    auto run = [&](const auto& device) -> std::vector<float> {
        auto kernel = device.template load<K>();
        if (fail("flash load", kernel)) return {};
        auto q = uploaded(device, hq), kb = uploaded(device, hk), v = uploaded(device, hv);
        auto out = device.template buffer<float>(hq.size());
        using Groups = typename std::remove_cvref_t<decltype(device)>::Groups;
        if (fail("flash dispatch", device.dispatch(*kernel, k::flash_args(shape, out, q, kb, v),
                                                   Groups{std::size_t(n / bq), std::size_t(kH), 1}))) {
            return {};
        }
        return device.download(out);
    };
    const auto w = run(dev), m = run(metal);
    if (w.empty() || m.empty()) return false;
    return report(std::format("{} S={} vs. Metal", plgpu::kernel_name<K>(), n),
                  max_scaled_error(w, std::vector<double>(m.begin(), m.end())));
}
#endif

int main() {
    const auto dev = unwrap(wr::Device::create(), "device");
#ifdef PLGPU_TEST_WEBGPU
    std::println("WebGPU adapter: {}; subgroup reductions: {}", dev.name(), dev.subgroups() ? "on" : "off");
#else
    std::println("Device: {}", dev.name());
#endif
    bool ok = check_upload(dev);
    ok &= check_bad_source(dev);
#ifdef PLGPU_TEST_WEBGPU
    ok &= check_grid_limit(dev);
#endif
    ok &= check_silu_mul(dev);
    ok &= check_scale_by(dev);
    ok &= check_rms_norm(dev);
    ok &= check_layer_norm<k::layer_norm>(dev);
    ok &= check_layer_norm<k::layer_norm_v4>(dev);
    if constexpr (!kOpenCl) {  // 1024 threads per program: Apple's OpenCL allows 256
        ok &= check_layer_norm<k::layer_norm_row>(dev);
        ok &= check_failed_dispatch_recovers(dev);
        ok &= check_softmax<k::softmax>(dev, {4096, 1000, 1});
    }
    ok &= check_q4_gemm_parts(dev);
    ok &= check_softmax<k::softmax_short>(dev, {1024, 1000, 1});
    template for (constexpr auto e : kFormats) { ok &= check_gemv<([:e:])>(dev); }
    ok &= check_gemm<32, 32, 32, 128>(dev, 256, 256, 256);
    ok &= check_gemm<32, 32, 32, 128>(dev, 64, 96, 160);
    ok &= check_gemm<64, 64, 32, 256>(dev, 256, 256, 256);
    ok &= check_gemm<64, 64, 32, 256>(dev, 128, 192, 96);
#ifdef PLGPU_HAVE_METAL
    if (auto metal = mr::Device::create(); metal) {
        ok &= check_flash<k::flash_attention_webgpu>(dev, *metal, k::kFlashQueries, 1024);
        ok &= check_flash<k::flash_attention_32_16_128>(dev, *metal, 32, 1024);
    } else {
        ok = false;
        std::println("FAIL Metal device for the flash cross-check: {}", metal.error());
    }
#endif
    return finish(ok);
}
