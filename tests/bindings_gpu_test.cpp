// Reflected bindings on the GPU: kernels dispatched through the typed API, where the argument struct alone decides what
// binds where.
//   - scale_by uses shuffled slots (y@2, x@0, factor@1). If the host binder and the emitter disagreed, the kernel
//     would read the wrong buffer, and the check would fail.
//   - silu_mul through the typed API vs. its CPU reference.
//   - A missing buffer is reported as a runtime error naming the member.
#include "gpu_test.hpp"
#include "silu_mul_harness.hpp"

#include <plgpu/metal_runtime.hpp>

#include "../kernels/scale_by.hpp"
#include "../kernels/silu_mul.hpp"

#include <print>

namespace {

using plgpu_test::unwrap;

namespace mr = plgpu::metal_runtime;
using plgpu_kernels::scale_by;
using plgpu_kernels::silu_mul;

bool check_scale_by(const mr::Device& dev) {
    constexpr std::size_t kN = 10'000;  // not a multiple of the threadgroup size: exercises the grid tail
    auto k = dev.load<scale_by>();
    if (!k) {
        std::println("FAIL scale_by: {}", k.error());
        return false;
    }
    auto x = dev.buffer<float>(kN);
    auto y = dev.buffer<float>(kN);
    for (std::size_t i = 0; i < kN; ++i) x.span()[i] = static_cast<float>(i) - 5000.0f;
    auto t = dev.dispatch(*k, {.y = y, .x = x, .factor = 2.5f}, kN);
    if (!t) {
        std::println("FAIL scale_by: {}", t.error());
        return false;
    }
    std::size_t bad = 0;
    for (std::size_t i = 0; i < kN; ++i) bad += y.span()[i] != x.span()[i] * 2.5f;  // one rounding each side: exact
    std::println("{} scale_by (slots y@2 x@0 factor@1): {} of {} outputs wrong", bad == 0 ? "ok  " : "FAIL", bad, kN);
    return bad == 0;
}

bool check_silu_mul(const mr::Device& dev) {
    constexpr int kN = 4, kInter = 3072;
    auto k = dev.load<silu_mul>();
    if (!k) {
        std::println("FAIL silu_mul: {}", k.error());
        return false;
    }
    auto act = dev.buffer<float>(std::size_t{kN} * kInter);
    auto gate_up = dev.buffer<float>(2 * std::size_t{kN} * kInter);
    plgpu_test::fill_inputs(gate_up.span());
    auto t = dev.dispatch(*k, {.act = act, .gate_up = gate_up, .n = kN, .inter = kInter}, act.size());
    if (!t) {
        std::println("FAIL silu_mul: {}", t.error());
        return false;
    }
    const auto ref = plgpu_test::silu_mul_reference(std::span<const float>(gate_up.span()), kN, kInter);
    const auto err = plgpu_test::compare(std::span<const float>(act.span()), ref);
    const bool ok = err.max_rel <= 1e-5;
    std::println("{} silu_mul via typed dispatch: max rel err {:.3e}", ok ? "ok  " : "FAIL", err.max_rel);
    return ok;
}

bool check_missing_buffer(const mr::Device& dev) {
    auto k = dev.load<scale_by>();
    auto x = dev.buffer<float>(16);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"  // leaving `y` out is the point of this check
    auto t = dev.dispatch(*k, {.x = x, .factor = 1.0f}, 16);
#pragma GCC diagnostic pop
    const bool ok = !t && t.error() == "argument `y` has no buffer bound";
    std::println("{} unbound buffer reported: \"{}\"", ok ? "ok  " : "FAIL", t ? "(dispatched!)" : t.error());
    return ok;
}

}  // namespace

int main() {
    const auto dev = unwrap(mr::Device::create(), "Metal device");
    bool ok = check_scale_by(dev);
    ok &= check_silu_mul(dev);
    ok &= check_missing_buffer(dev);
    return plgpu_test::finish(ok);
}
