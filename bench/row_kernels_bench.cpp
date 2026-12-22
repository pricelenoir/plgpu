// RMSNorm and softmax, plgpu-generated vs. hand-written vs. a copy kernel moving the same bytes, as time per dispatch
// and % of the 200 GB/s bandwidth speed of light. Kernels are measured interleaved (bench_util.hpp).
#include "bench_util.hpp"
#include "row_kernels_harness.hpp"

#include <plgpu/metal_runtime.hpp>
#include <plgpu/tensor.hpp>

#include "../kernels/layer_norm.hpp"
#include "../kernels/rms_norm.hpp"
#include "../kernels/softmax.hpp"

#include <cstdlib>
#include <span>

namespace {

namespace mr = plgpu::metal_runtime;
using namespace plgpu_test;
using namespace plgpu_bench;

// The same kernels from plain math (plgpu/tensor.hpp), for rows of any length and of at most MaxRow.
template <int MaxRow>
constexpr auto rms_norm_math(plgpu::tensor<2, MaxRow> x, plgpu::tensor<1> weight, plgpu::scalar eps) {
    return x * rsqrt(mean(x * x) + eps) * weight;
}
template <int MaxRow>
constexpr auto softmax_math(plgpu::tensor<2, MaxRow> x) {
    auto e = exp(x - max(x));
    return e / sum(e);
}

struct Shape {
    int rows, n;
    int singles, batches, batch_size;
};

void print_header(const char* what, const Shape& s, double bytes) {
    std::println("\n{} rows={} n={}: {:.1f} MB moved, speed of light {} at 200 GB/s", what, s.rows, s.n, bytes / 1e6,
                 us(bytes / kSpecBandwidth));
    std::println("  {:<22} {:>14} {:>14} {:>14} {:>10} {:>10}", "kernel", "GPU 1/cmdbuf", "GPU amortized",
                 "CPU roundtrip", "GB/s", "% SoL");
}

void print_rows(const char* const* names, const std::vector<Stats>& stats, double bytes) {
    for (std::size_t k = 0; k < stats.size(); ++k) {
        const Stats& s = stats[k];
        std::println("  {:<22} {:>14} {:>14} {:>14} {:>10.1f} {:>9.1f}%", names[k], us(s.gpu_single),
                     us(s.gpu_amortized), us(s.round_trip), bytes / s.gpu_amortized / 1e9,
                     100.0 * bytes / kSpecBandwidth / s.gpu_amortized);
    }
}

DispatchFn timed(std::function<std::expected<mr::DispatchTiming, std::string>(int)> f) {
    return [f](int repeat) { return or_die(f(repeat)).gpu_seconds; };
}

}  // namespace

int main() {
    const auto dev = or_die(mr::Device::create());
    std::println("device: {}", dev.name());
    auto rms = or_die(dev.load<plgpu_kernels::rms_norm>());
    auto sm = or_die(dev.load<plgpu_kernels::softmax>());
    auto sm_short = or_die(dev.load<plgpu_kernels::softmax_short>());
    auto rms_hand = or_die(dev.pipeline(kRmsNormHandwritten, "rms_norm_handwritten"));
    auto sm_hand = or_die(dev.pipeline(kSoftmaxHandwritten, "softmax_handwritten"));
    auto rms_any = or_die(dev.load<plgpu::plan<&rms_norm_math<0>>>());
    auto rms_1024 = or_die(dev.load<plgpu::plan<&rms_norm_math<1024>>>());
    auto sm_any = or_die(dev.load<plgpu::plan<&softmax_math<0>>>());
    auto sm_1024 = or_die(dev.load<plgpu::plan<&softmax_math<1024>>>());
    auto copy = or_die(dev.pipeline(kCopyMsl, "copy"));
    const float eps = 1e-6f;

    // 33.6 MB shapes partly stay in the GPU's system-level cache across repeated dispatches, so they read above DRAM
    // bandwidth; the 134 MB shapes don't, and are the speed-of-light comparison.
    for (const Shape s : {Shape{16384, 1024, 30, 10, 5}, Shape{4096, 4096, 30, 10, 5}, Shape{4096, 1024, 50, 5, 20},
                          Shape{1024, 4096, 50, 5, 20}, Shape{4, 1024, 300, 15, 1000}}) {
        const std::size_t elems = std::size_t(s.rows) * s.n;
        auto x = dev.buffer<float>(elems), y = dev.buffer<float>(elems), w = dev.buffer<float>(s.n);
        auto dst = dev.buffer<float>(elems);
        fill_uniform(x.span(), -3.0f, 3.0f, 1);
        fill_uniform(w.span(), 0.5f, 1.5f, 2);
        const int n = s.n;
        const mr::Binding hb[] = {mr::Binding::of(y), mr::Binding::of(x), mr::Binding::of(w), mr::Binding::value(n),
                                  mr::Binding::value(eps)};
        const mr::Binding cb[] = {mr::Binding::of(dst), mr::Binding::of(x)};
        const double bytes = 8.0 * double(elems) + 4.0 * s.n;
        print_header("RMSNorm", s, bytes);
        auto math = [&](const auto& kernel) {
            return timed([&](int r) {
                return dev.dispatch(kernel, {.out = y, .x = x, .weight = w, .eps = eps, .n = n}, std::size_t(s.rows),
                                    r);
            });
        };
        const char* names[] = {"plgpu rms_norm", "hand-written", "copy (same bytes)", "math, any length",
                               "math, limit 1024"};
        std::vector<DispatchFn> kernels = {
            timed([&](int r) {
                return dev.dispatch(rms, {.y = y, .x = x, .weight = w, .n = n, .eps = eps}, std::size_t(s.rows), r);
            }),
            timed([&](int r) { return dev.dispatch_groups(rms_hand, hb, {std::size_t(s.rows)}, 256, r); }),
            timed([&](int r) { return dev.dispatch(copy, cb, elems, r); }), math(rms_any)};
        if (n <= 1024) kernels.push_back(math(rms_1024));
        print_rows(names, measure(kernels, s.singles, s.batches, s.batch_size), bytes);
    }

    // The LayerNorm variants, 134 MB shapes only. x in, y out, plus weight and bias.
    auto ln = or_die(dev.load<plgpu_kernels::layer_norm>());
    auto ln_v4 = or_die(dev.load<plgpu_kernels::layer_norm_v4>());
    auto ln_row = or_die(dev.load<plgpu_kernels::layer_norm_row>());
    auto ln_hand = or_die(dev.pipeline(kLayerNormHandwritten, "layer_norm_handwritten"));
    for (const Shape s : {Shape{16384, 1024, 30, 10, 5}, Shape{4096, 4096, 30, 10, 5}}) {
        const std::size_t elems = std::size_t(s.rows) * s.n;
        auto x = dev.buffer<float>(elems), y = dev.buffer<float>(elems), dst = dev.buffer<float>(elems);
        auto w = dev.buffer<float>(s.n), b = dev.buffer<float>(s.n);
        fill_uniform(x.span(), -3.0f, 3.0f, 4);
        fill_uniform(w.span(), 0.5f, 1.5f, 5);
        fill_uniform(b.span(), -0.5f, 0.5f, 6);
        const int n = s.n;
        const plgpu_kernels::LayerNormArgs args{.y = y, .x = x, .weight = w, .bias = b, .n = n, .eps = eps};
        const mr::Binding hb[] = {mr::Binding::of(y), mr::Binding::of(x),    mr::Binding::of(w),
                                  mr::Binding::of(b), mr::Binding::value(n), mr::Binding::value(eps)};
        const mr::Binding cb[] = {mr::Binding::of(dst), mr::Binding::of(x)};
        const double bytes = 8.0 * double(elems) + 8.0 * s.n;
        const auto rows = std::size_t(s.rows);
        print_header("LayerNorm", s, bytes);
        const char* names[] = {"layer_norm", "layer_norm_v4", "layer_norm_row", "hand-written", "copy (same bytes)"};
        print_rows(names,
                   measure({timed([&](int r) { return dev.dispatch(ln, args, rows, r); }),
                            timed([&](int r) { return dev.dispatch(ln_v4, args, rows, r); }),
                            timed([&](int r) { return dev.dispatch(ln_row, args, rows, r); }),
                            timed([&](int r) { return dev.dispatch_groups(ln_hand, hb, {rows}, 256, r); }),
                            timed([&](int r) { return dev.dispatch(copy, cb, elems, r); })},
                           s.singles, s.batches, s.batch_size),
                   bytes);
    }
    if (std::getenv("PLGPU_LAYER_NORM_ONLY")) return 0;

    for (const Shape s : {Shape{4096, 4096, 30, 10, 5}, Shape{16384, 1000, 30, 10, 5}, Shape{4096, 1000, 50, 5, 20},
                          Shape{4, 4096, 300, 15, 1000}}) {
        const std::size_t elems = std::size_t(s.rows) * s.n;
        auto x = dev.buffer<float>(elems), y = dev.buffer<float>(elems), dst = dev.buffer<float>(elems);
        fill_uniform(x.span(), -10.0f, 10.0f, 3);
        const int n = s.n;
        const mr::Binding hb[] = {mr::Binding::of(y), mr::Binding::of(x), mr::Binding::value(n)};
        const mr::Binding cb[] = {mr::Binding::of(dst), mr::Binding::of(x)};
        const double bytes = 8.0 * double(elems);
        print_header("softmax", s, bytes);
        auto math = [&](const auto& kernel) {
            return timed(
                [&](int r) { return dev.dispatch(kernel, {.out = y, .x = x, .n = n}, std::size_t(s.rows), r); });
        };
        std::vector<DispatchFn> kernels = {
            timed([&](int r) { return dev.dispatch(sm, {.y = y, .x = x, .n = n}, std::size_t(s.rows), r); }),
            timed([&](int r) { return dev.dispatch_groups(sm_hand, hb, {std::size_t(s.rows)}, 1024, r); }),
            timed([&](int r) { return dev.dispatch(copy, cb, elems, r); }), math(sm_any)};
        if (n <= plgpu_kernels::kSoftmaxShortMaxRow) {  // the program<256> variant fits this row length
            kernels.push_back(
                timed([&](int r) { return dev.dispatch(sm_short, {.y = y, .x = x, .n = n}, std::size_t(s.rows), r); }));
            kernels.push_back(math(sm_1024));
        }
        const char* names[] = {"plgpu softmax",    "hand-written",        "copy (same bytes)",
                               "math, any length", "plgpu softmax_short", "math, limit 1024"};
        print_rows(names, measure(kernels, s.singles, s.batches, s.batch_size), bytes);
    }
    return 0;
}
