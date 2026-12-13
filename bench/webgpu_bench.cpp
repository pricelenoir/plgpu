// The same plgpu kernels on Metal (MSL) and on WebGPU (WGSL via wgpu-native). Both are timed the same way:
// wall clock around submitting `repeat` dispatches in one batch and waiting, divided by `repeat`; median over
// interleaved rounds. Built a second time with PLGPU_BENCH_OPENCL as opencl_bench: the same kernels on the OpenCL
// runtime (softmax's 1024-thread program skipped: the M1 Pro's OpenCL allows 256).
#include "bench_util.hpp"
#include "gemv_harness.hpp"
#include "row_kernels_harness.hpp"
#include "silu_mul_harness.hpp"

#include <plgpu/metal_runtime.hpp>
#ifdef PLGPU_BENCH_OPENCL
#include <plgpu/opencl_runtime.hpp>
#else
#include <plgpu/webgpu_runtime.hpp>
#endif

#include "../kernels/attention.hpp"
#include "../kernels/flash_attention.hpp"
#include "../kernels/gemm.hpp"
#include "../kernels/gemv.hpp"
#include "../kernels/rms_norm.hpp"
#include "../kernels/silu_mul.hpp"
#include "../kernels/softmax.hpp"

#include <functional>
#include <cstdlib>
#include <print>
#include <vector>

namespace {

namespace mr = plgpu::metal_runtime;
#ifdef PLGPU_BENCH_OPENCL
namespace wr = plgpu::opencl_runtime;
constexpr const char* kOther = "OpenCL";
#else
namespace wr = plgpu::webgpu_runtime;
constexpr const char* kOther = "WebGPU";
#endif
namespace k = plgpu_kernels;
using namespace plgpu_test;
using namespace plgpu_bench;

// One timed batch of `repeat` dispatches; returns seconds per dispatch.
using Batch = std::function<double(int repeat)>;

void compare(const char* what, double sol_seconds, double work, const char* unit, Batch metal, Batch webgpu, int repeat,
             int rounds = 7) {
    metal(1);
    webgpu(1);  // warm up
    std::vector<double> m, w;
    for (int r = 0; r < rounds; ++r) {
        m.push_back(metal(repeat));
        w.push_back(webgpu(repeat));
    }
    const double tm = median(m), tw = median(w);
    std::println("{:<34} Metal {:>11}  {} {:>11}  ratio {:4.2f}x   ({:.1f} / {:.1f} {}; SoL {})", what, us(tm), kOther,
                 us(tw), tw / tm, work / tm, work / tw, unit, us(sol_seconds));
}

template <class T>
Batch metal_batch(T&& run) {
    return [run](int repeat) { return wall_seconds([&] { run(repeat); }) / repeat; };
}
template <class T>
Batch webgpu_batch(T&& run) {
    return [run](int repeat) { return or_die(run(repeat)).seconds / repeat; };
}

}  // namespace

int main() {
    const auto md = or_die(mr::Device::create());
    // PLGPU_WGPU_UNCHECKED=1: shader modules without naga's runtime bounds checks.
#ifdef PLGPU_BENCH_OPENCL
    const auto wd = or_die(wr::Device::create());
#else
    const auto wd = or_die(wr::Device::create({.bounds_checks = std::getenv("PLGPU_WGPU_UNCHECKED") == nullptr}));
#endif
    std::println("Metal: {}; {}: {}", md.name(), kOther, wd.name());

    {  // silu_mul, 4096 x 3072 (151 MB)
        const int n = 4096, inter = 3072;
        const std::size_t elems = std::size_t(n) * inter;
        std::vector<float> gu(2 * elems);
        fill_inputs(gu);
        auto ma = md.buffer<float>(elems);
        auto mg = uploaded(md, gu);
        auto wa = wd.buffer<float>(elems);
        auto wg = uploaded(wd, gu);
        auto mk = or_die(md.load<k::silu_mul>());
        auto wk = or_die(wd.load<k::silu_mul>());
        const double bytes = 12.0 * elems;
        compare("silu_mul 4096x3072 (151 MB)", bytes / kSpecBandwidth, bytes / 1e9, "GB/s", metal_batch([&](int r) {
                    or_die(md.dispatch(mk, {.act = ma, .gate_up = mg, .n = n, .inter = inter}, elems, r));
                }),
                webgpu_batch([&](int r) {
                    return wd.dispatch(wk, {.act = wa, .gate_up = wg, .n = n, .inter = inter}, elems, r);
                }),
                10);
    }
    {  // RMSNorm 16384 x 1024 (134 MB)
        const int rows = 16384, n = 1024;
        const float eps = 1e-6f;
        const std::size_t elems = std::size_t(rows) * n;
        std::vector<float> xs(elems), ws(n);
        fill_uniform(xs, -3, 3, 1);
        fill_uniform(ws, 0.5f, 1.5f, 2);
        auto my = md.buffer<float>(elems);
        auto mx = uploaded(md, xs);
        auto mw = uploaded(md, ws);
        auto wy = wd.buffer<float>(elems);
        auto wx = uploaded(wd, xs);
        auto ww = uploaded(wd, ws);
        auto mk = or_die(md.load<k::rms_norm>());
        auto wk = or_die(wd.load<k::rms_norm>());
        const double bytes = 8.0 * elems;
        compare("rms_norm 16384x1024 (134 MB)", bytes / kSpecBandwidth, bytes / 1e9, "GB/s", metal_batch([&](int r) {
                    or_die(md.dispatch(mk, {.y = my, .x = mx, .weight = mw, .n = n, .eps = eps}, rows, r));
                }),
                webgpu_batch([&](int r) {
                    return wd.dispatch(wk, {.y = wy, .x = wx, .weight = ww, .n = n, .eps = eps}, rows, r);
                }),
                10);
    }
#ifndef PLGPU_BENCH_OPENCL
    {  // softmax 4096 x 4096 (134 MB)
        const int rows = 4096, n = 4096;
        const std::size_t elems = std::size_t(rows) * n;
        std::vector<float> xs(elems);
        fill_uniform(xs, -10, 10, 3);
        auto my = md.buffer<float>(elems);
        auto mx = uploaded(md, xs);
        auto wy = wd.buffer<float>(elems);
        auto wx = uploaded(wd, xs);
        auto mk = or_die(md.load<k::softmax>());
        auto wk = or_die(wd.load<k::softmax>());
        const double bytes = 8.0 * elems;
        compare("softmax 4096x4096 (134 MB)", bytes / kSpecBandwidth, bytes / 1e9, "GB/s",
                metal_batch([&](int r) { or_die(md.dispatch(mk, {.y = my, .x = mx, .n = n}, rows, r)); }),
                webgpu_batch([&](int r) { return wd.dispatch(wk, {.y = wy, .x = wx, .n = n}, rows, r); }), 10);
    }
#endif
    // GEMV, 14336 x 4096 per matrix; stacked copies so >= 200 MB is read (as in gemv_bench).
    auto gemv = [&]<Format F>(int copies) {
        const int n = 14336 * copies, kk = 4096;
        HostWeights<F> h = quantize<F>(n, kk, 11);
        std::vector<float> xs(kk, 0.5f);
        auto mw = uploaded(md, h.w);
        auto ms = uploaded(md, h.scales);
        auto my = md.buffer<float>(n);
        auto mx = uploaded(md, xs);
        auto wy = wd.buffer<float>(n);
        auto ww = uploaded(wd, h.w);
        auto ws = uploaded(wd, h.scales);
        auto wx = uploaded(wd, xs);
        auto mk = or_die(md.load<k::gemv<F>>());
        auto wk = or_die(wd.load<k::gemv<F>>());
        k::GemvArgs<F> margs{.y = my, .x = mx, .w = mw, .scales = {}, .n = n, .k = kk};
        k::GemvArgs<F> wargs{.y = wy, .x = wx, .w = ww, .scales = {}, .n = n, .k = kk};
        k::bind_scales<F>(margs, ms);
        k::bind_scales<F>(wargs, ws);
        const double bytes = double(n) * kk * k::kBytesPerWeight<F>;
        compare(plgpu::kernel_name<k::gemv<F>>(), bytes / kSpecBandwidth, bytes / 1e9, "GB/s",
                metal_batch([&](int r) { or_die(md.dispatch(mk, margs, std::size_t(n), r)); }),
                webgpu_batch([&](int r) { return wd.dispatch(wk, wargs, std::size_t(n), r); }), 4);
    };
    gemv.operator()<Format::f32>(1);
    gemv.operator()<Format::q8>(4);
    gemv.operator()<Format::q4>(6);
    // GEMM 2048^3, both configurations.
    auto gemm = [&]<int BM, int BN, int BK, int T>() {
        const int s = 2048;
        const std::size_t elems = std::size_t(s) * s;
        std::vector<float> as(elems), bs(elems);
        fill_uniform(as, -1, 1, 5);
        fill_uniform(bs, -1, 1, 6);
        auto mc = md.buffer<float>(elems);
        auto ma = uploaded(md, as);
        auto mb = uploaded(md, bs);
        auto wc = wd.buffer<float>(elems);
        auto wa = uploaded(wd, as);
        auto wb = uploaded(wd, bs);
        constexpr auto K = k::gemm<BM, BN, BK, T>;
        auto mk = or_die(md.load<K>());
        auto wk = or_die(wd.load<K>());
        const double flops = 2.0 * s * s * s;
        const std::size_t gx = s / BN, gy = s / BM;
        compare(plgpu::kernel_name<K>(), flops / kPeakFlops, flops / 1e12, "TFLOPS", metal_batch([&](int r) {
                    or_die(md.dispatch(mk, {.c = mc, .a = ma, .b = mb, .m = s, .n = s, .k = s},
                                       mr::Device::Groups{gx, gy, 1}, r));
                }),
                webgpu_batch([&](int r) {
                    return wd.dispatch(wk, {.c = wc, .a = wa, .b = wb, .m = s, .n = s, .k = s},
                                       wr::Device::Groups{gx, gy, 1}, r);
                }),
                3, 5);
    };
    gemm.operator()<32, 32, 32, 128>();
    gemm.operator()<64, 64, 32, 256>();

    // Causal attention (16 heads, GQA 2:1, head 64). WebGPU flash (WGSL rows layout) vs. WebGPU unfused (bgemm scores,
    // causal softmax, bgemm values) vs. Metal flash. Wall clock, `repeat` calls per batch, interleaved.
    auto attention = [&]<auto Softmax>(int n) {
        constexpr int kH = 16, kHd = 64, kQ = kH * kHd, kK = 8 * kHd;
        std::vector<float> hq(std::size_t(n) * kQ), hk(std::size_t(n) * kK);
        fill_uniform(hq, -1, 1, 7);
        fill_uniform(hk, -1, 1, 8);
        auto wo = wd.buffer<float>(hq.size());
        auto ws = wd.buffer<float>(std::size_t(kH) * n * n), wp = wd.buffer<float>(std::size_t(kH) * n * n);
        auto wq = uploaded(wd, hq);
        auto wk = uploaded(wd, hk);
        auto wv = uploaded(wd, hk);
        auto mo = md.buffer<float>(hq.size());
        auto mq = uploaded(md, hq);
        auto mk = uploaded(md, hk);
        auto wflash = or_die(wd.load<k::flash_attention_webgpu>());  // WebGPU's configuration
        auto mflash = or_die(md.load<k::flash_attention>());
        auto wscores = or_die(wd.load<k::attention_scores>());
        auto wsoftmax = or_die(wd.load<Softmax>());
        auto wvalues = or_die(wd.load<k::attention_values>());
        const k::AttentionShape shape{n, kH, 8, kHd, /*ldv=*/kK, /*v_col0=*/0};
        const auto wargs = k::flash_args(shape, wo, wq, wk, wv), margs = k::flash_args(shape, mo, mq, mk, mk);
        const std::size_t blocks = std::size_t(n / k::kFlashQueries);
        auto w_flash = [&](int r) {
            return wall_seconds([&] {
                       auto b = wd.batch();
                       for (int i = 0; i < r; ++i) or_die(b.dispatch(wflash, wargs, wr::Device::Groups{blocks, kH, 1}));
                       or_die(b.run());
                   }) /
                   r;
        };
        auto w_unfused = [&](int r) {
            return wall_seconds([&] {
                       auto b = wd.batch();
                       for (int i = 0; i < r; ++i) {
                           or_die(k::encode_unfused_attention(b, wscores, wsoftmax, wvalues, shape, wo, wq, wk, wv, ws,
                                                              wp));
                       }
                       or_die(b.run());
                   }) /
                   r;
        };
        auto m_flash = [&](int r) {
            return wall_seconds([&] { or_die(md.dispatch(mflash, margs, mr::Device::Groups{blocks, kH, 1}, r)); }) / r;
        };
        const int repeat = n <= 1024 ? 8 : 3;
        w_flash(1);
        w_unfused(1);
        m_flash(1);
        std::vector<double> a, b, c;
        for (int r = 0; r < 7; ++r) {
            a.push_back(w_flash(repeat));
            b.push_back(w_unfused(repeat));
            c.push_back(m_flash(repeat));
        }
        const double flops = 0.5 * 4.0 * kH * double(n) * n * kHd;
        std::println(
            "attention S={:<5} {} flash {} ({:.2f} TFLOPS)  unfused {} (flash {:.2f}x faster)  Metal "
            "flash {} (ratio {:.2f}x)",
            n, kOther, us(median(a)), flops / median(a) / 1e12, us(median(b)), median(b) / median(a), us(median(c)),
            median(a) / median(c));
    };
    attention.operator()<k::causal_softmax_1024>(1024);
    attention.operator()<k::causal_softmax_2048>(2048);
    return 0;
}
