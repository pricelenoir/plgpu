// WebGPU reductions with subgroups vs. the core-WGSL workgroup tree. Two devices in one process, one created with
// subgroups and one without, timed interleaved (wall clock around a batch of `repeat` dispatches, divided by repeat;
// median of rounds).
#include "bench_util.hpp"
#include "block_harness.hpp"
#include "gemv_harness.hpp"
#include "row_kernels_harness.hpp"

#include <plgpu/webgpu_runtime.hpp>

#include "../kernels/flash_attention.hpp"
#include "../kernels/gemv.hpp"
#include "../kernels/rms_norm.hpp"
#include "../kernels/softmax.hpp"
#include "../kernels/transformer_block.hpp"

#include <functional>
#include <print>
#include <vector>

namespace {

namespace wr = plgpu::webgpu_runtime;
namespace k = plgpu_kernels;
using namespace plgpu_test;
using namespace plgpu_bench;

// `run(dev, repeat)` encodes and runs one batch of `repeat` calls on `dev`. Prints both times and the speedup.
void compare(const char* what, double bytes_or_flops, const char* unit, int repeat,
             const std::function<void(const wr::Device&, int)>& run_on, const wr::Device& on, const wr::Device& off) {
    auto t = [&](const wr::Device& d) { return wall_seconds([&] { run_on(d, repeat); }) / repeat; };
    t(on);
    t(off);
    std::vector<double> a, b;
    for (int r = 0; r < 9; ++r) {
        a.push_back(t(on));
        b.push_back(t(off));
    }
    const double ta = median(a), tb = median(b);
    std::println("{:<30} subgroups {}  tree {}  speedup {:4.2f}x   ({:.1f} vs. {:.1f} {})", what, us(ta), us(tb),
                 tb / ta, bytes_or_flops / ta, bytes_or_flops / tb, unit);
}

// Per-device state for one benchmark: built lazily for each device the first time it's run.
template <class State>
struct PerDevice {
    std::function<State(const wr::Device&)> make;
    std::vector<std::pair<const wr::Device*, std::unique_ptr<State>>> states = {};
    State& operator()(const wr::Device& d) {
        for (auto& [dev, s] : states) {
            if (dev == &d) return *s;
        }
        states.push_back({&d, std::make_unique<State>(make(d))});
        return *states.back().second;
    }
};

}  // namespace

int main() {
    auto on = or_die(wr::Device::create());
    auto off = or_die(wr::Device::create({.subgroups = false}));
    if (!on.subgroups()) die("this device has no usable subgroups; nothing to compare");
    std::println("WebGPU {}: subgroups on vs. off", on.name());

    {  // rms_norm 16384 x 1024 (134 MB)
        const int rows = 16384, n = 1024;
        const std::size_t elems = std::size_t(rows) * n;
        std::vector<float> xs(elems), ws(n);
        fill_uniform(xs, -3, 3, 1);
        fill_uniform(ws, 0.5f, 1.5f, 2);
        struct S {
            wr::Kernel<k::rms_norm> kernel;
            wr::TypedBuffer<float> x, y, w;
        };
        PerDevice<S> st{[&](const wr::Device& d) {
            auto kernel = or_die(d.load<k::rms_norm>());
            S s{std::move(kernel), d.buffer<float>(elems), d.buffer<float>(elems), d.buffer<float>(n)};
            d.upload(s.x, xs);
            d.upload(s.w, ws);
            return s;
        }};
        compare(
            "rms_norm 16384x1024 (134 MB)", 8.0 * elems / 1e9, "GB/s", 10,
            [&](const wr::Device& d, int r) {
                auto& s = st(d);
                or_die(d.dispatch(s.kernel, {.y = s.y, .x = s.x, .weight = s.w, .n = n, .eps = 1e-6f}, rows, r));
            },
            on, off);
    }
    {  // softmax 4096 x 4096 (134 MB)
        const int rows = 4096, n = 4096;
        const std::size_t elems = std::size_t(rows) * n;
        std::vector<float> xs(elems);
        fill_uniform(xs, -10, 10, 3);
        struct S {
            wr::Kernel<k::softmax> kernel;
            wr::TypedBuffer<float> x, y;
        };
        PerDevice<S> st{[&](const wr::Device& d) {
            auto kernel = or_die(d.load<k::softmax>());
            S s{std::move(kernel), d.buffer<float>(elems), d.buffer<float>(elems)};
            d.upload(s.x, xs);
            return s;
        }};
        compare(
            "softmax 4096x4096 (134 MB)", 8.0 * elems / 1e9, "GB/s", 10,
            [&](const wr::Device& d, int r) {
                auto& s = st(d);
                or_die(d.dispatch(s.kernel, {.y = s.y, .x = s.x, .n = n}, rows, r));
            },
            on, off);
    }
    auto gemv = [&]<Format F>(int copies) {
        const int n = 14336 * copies, kk = 4096;
        HostWeights<F> h = quantize<F>(n, kk, 11);
        std::vector<float> xs(kk, 0.5f);
        struct S {
            wr::Kernel<k::gemv<F>> kernel;
            wr::TypedBuffer<k::storage_t<F>> w;
            wr::TypedBuffer<k::scale_t> scales;
            wr::TypedBuffer<float> x, y;
        };
        PerDevice<S> st{[&](const wr::Device& d) {
            auto kernel = or_die(d.template load<k::gemv<F>>());
            S s{std::move(kernel), d.template buffer<k::storage_t<F>>(h.w.size()),
                d.template buffer<k::scale_t>(h.scales.size()), d.template buffer<float>(kk),
                d.template buffer<float>(n)};
            d.upload(s.w, h.w);
            d.upload(s.scales, h.scales);
            d.upload(s.x, xs);
            return s;
        }};
        const double bytes = double(n) * kk * k::kBytesPerWeight<F>;
        compare(
            plgpu::kernel_name<k::gemv<F>>(), bytes / 1e9, "GB/s", 5,
            [&](const wr::Device& d, int r) {
                auto& s = st(d);
                k::GemvArgs<F> a{.y = s.y, .x = s.x, .w = s.w, .scales = {}, .n = n, .k = kk};
                k::bind_scales<F>(a, s.scales);
                or_die(d.dispatch(s.kernel, a, std::size_t(n), r));
            },
            on, off);
    };
    gemv.operator()<Format::f32>(1);
    gemv.operator()<Format::q4>(6);
    {  // flash attention S = 2048 (row reductions through shuffles vs. scratch)
        const int n = 2048, kH = 16, kQ = kH * 64, kK = 8 * 64;
        std::vector<float> hq(std::size_t(n) * kQ), hk(std::size_t(n) * kK);
        fill_uniform(hq, -1, 1, 7);
        fill_uniform(hk, -1, 1, 8);
        struct S {
            wr::Kernel<k::flash_attention_webgpu> kernel;
            wr::TypedBuffer<float> q, kv, out;
        };
        PerDevice<S> st{[&](const wr::Device& d) {
            auto kernel = or_die(d.load<k::flash_attention_webgpu>());
            S s{std::move(kernel), d.buffer<float>(hq.size()), d.buffer<float>(hk.size()), d.buffer<float>(hq.size())};
            d.upload(s.q, hq);
            d.upload(s.kv, hk);
            return s;
        }};
        const double flops = 0.5 * 4.0 * kH * double(n) * n * 64;
        compare(
            "flash attention S=2048", flops / 1e12, "TFLOPS", 2,
            [&](const wr::Device& d, int r) {
                auto& s = st(d);
                auto b = d.batch();
                for (int i = 0; i < r; ++i) {
                    or_die(b.dispatch(s.kernel,
                                      k::flash_args({n, kH, 8, 64, /*ldv=*/kK, /*v_col0=*/0}, s.out, s.q, s.kv, s.kv),
                                      wr::Device::Groups{std::size_t(n / k::kFlashQueries), std::size_t(kH), 1}));
                }
                or_die(b.run());
            },
            on, off);
    }
    {  // the transformer block (unfused attention), one submission
        const HostBlock host = make_host_block();
        struct S {
            k::BlockKernels<wr::Kernel> kernels;
            decltype(k::make_block_buffers(std::declval<const wr::Device&>())) buffers;
        };
        PerDevice<S> st{[&](const wr::Device& d) {
            auto kernels = or_die(k::load_block_kernels<wr::Kernel>(d));
            S s{std::move(kernels), k::make_block_buffers(d)};
            upload_block(d, s.buffers, host);
            return s;
        }};
        compare(
            "transformer block (S=256)", 6.71, "GFLOP/s x1e-3", 3,
            [&](const wr::Device& d, int r) {
                auto& s = st(d);
                auto b = d.batch();
                for (int i = 0; i < r; ++i) or_die(k::encode_block(b, s.kernels, s.buffers));
                or_die(b.run());
            },
            on, off);
    }
    return 0;
}
