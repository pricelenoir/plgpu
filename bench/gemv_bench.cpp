// GEMV benchmark: every weight format (by reflection over Format), plgpu-generated vs. hand-written (vectorized) vs.
// a copy kernel moving the same bytes, against the bandwidth speed of light.
//
// Shape: Llama-3-8B's FFN up-projection, 14336×4096. To keep the system-level cache from flattering small formats, the
// benchmark multiplies C stacked copies at once, a (14336·C)×4096 GEMV with ≥ 200 MB of weights, and reports time per
// 14336×4096 matrix. Kernels are measured interleaved (bench_util.hpp).
#include "bench_util.hpp"
#include "gemv_harness.hpp"

#include <plgpu/metal_runtime.hpp>

#include <format>
#include <print>

namespace {

using namespace plgpu_test;
using namespace plgpu_bench;
using plgpu_kernels::gemv;

constexpr int kRows = 14336, kCols = 4096;

template <Format F>
void bench_format(const mr::Device& dev, const mr::Pipeline& copy) {
    constexpr const char* kName = plgpu::kernel_name<gemv<F>>();
    auto generated = or_die(dev.load<gemv<F>>());
    auto handwritten = or_die(dev.pipeline(kGemvHandwritten, std::format("gemv_handwritten_{}", kName + 5)));

    const double matrix_bytes = double(kRows) * kCols * plgpu_kernels::kBytesPerWeight<F>;
    const int copies = std::max(1, int(200e6 / matrix_bytes + 0.999));
    const int n = kRows * copies;
    Weights<F> wts = make_weights<F>(dev, n, kCols, 11);
    auto x = dev.buffer<float>(kCols);
    for (std::size_t i = 0; i < x.size(); ++i) x.span()[i] = float(i % 7) * 0.25f - 0.75f;
    auto y_gen = dev.buffer<float>(n), y_hand = dev.buffer<float>(n);

    plgpu_kernels::GemvArgs<F> args{.y = y_gen, .x = x, .w = wts.w, .scales = {}, .n = n, .k = kCols};
    plgpu_kernels::bind_scales<F>(args, wts.scales);
    const int k = kCols;
    const mr::Binding hb[] = {mr::Binding::of(y_hand),     mr::Binding::of(x),    mr::Binding::of(wts.w),
                              mr::Binding::of(wts.scales), mr::Binding::value(n), mr::Binding::value(k)};
    const std::size_t copy_elems = std::size_t(matrix_bytes * copies / 8);  // copy reads + writes the same bytes
    auto dst = dev.buffer<float>(copy_elems), src = dev.buffer<float>(copy_elems);
    const mr::Binding cb[] = {mr::Binding::of(dst), mr::Binding::of(src)};

    const auto stats = measure(
        {[&](int r) { return or_die(dev.dispatch(generated, args, std::size_t(n), r)).gpu_seconds; },
         [&](int r) { return or_die(dev.dispatch_groups(handwritten, hb, {std::size_t(n)}, 256, r)).gpu_seconds; },
         [&](int r) { return or_die(dev.dispatch(copy, cb, copy_elems, r)).gpu_seconds; }},
        20, 5, 4);

    const double sol = matrix_bytes / kSpecBandwidth;
    std::println("\n{}: {:.1f} MB per {}×{} matrix ({} stacked copies), speed of light {} per matrix", kName,
                 matrix_bytes / 1e6, kRows, kCols, copies, us(sol));
    std::println("  {:<20} {:>16} {:>16} {:>10} {:>9}", "kernel", "GPU 1/cmdbuf", "GPU amortized", "GB/s", "% SoL");
    const char* names[] = {"plgpu", "hand-written", "copy (same bytes)"};
    for (std::size_t i = 0; i < stats.size(); ++i) {
        const double single = stats[i].gpu_single / copies, amortized = stats[i].gpu_amortized / copies;
        std::println("  {:<20} {:>16} {:>16} {:>10.1f} {:>8.1f}%", names[i], us(single), us(amortized),
                     matrix_bytes / amortized / 1e9, 100.0 * sol / amortized);
    }
}

}  // namespace

int main() {
    const auto dev = or_die(mr::Device::create());
    std::println("device: {}", dev.name());
    auto copy = or_die(dev.pipeline(kCopyMsl, "copy"));
    template for (constexpr auto e : kFormats) { bench_format<([:e:])>(dev, copy); }
    return 0;
}
