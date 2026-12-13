// GPU vs. CPU: run each silu_mul kernel on the Metal GPU and compare it with the double-precision CPU reference.
//
// Kernels checked:
//   - the hand-written MSL baseline (proves the host path, independent of the DSL);
//   - the plgpu-generated MSL.
// Each runs with Metal's default fast math, and with safe math to see how much of the error fast math causes.
//
// Tolerance: relative error 1e-5. float has a 24-bit significand, so one rounding is at most
// 2^-24 ~ 6e-8 relative. The kernel does ~5 roundings plus exp's own error, so 1e-5 leaves a wide margin.
#include "gpu_test.hpp"
#include "silu_mul_harness.hpp"

#include <plgpu/metal_runtime.hpp>
#include <plgpu/plgpu.hpp>

#include "../kernels/silu_mul.hpp"

#include <print>
#include <string_view>

namespace {

namespace mr = plgpu::metal_runtime;
using namespace plgpu_test;

constexpr int kN = 4;
constexpr int kInter = 3072;  // Qwen3-0.6B intermediate size
constexpr double kTolerance = 1e-5;

// The plgpu kernel: traced and emitted during this file's compilation.
constexpr const char* kSiluMulMsl = plgpu::compile<plgpu::metal, plgpu_kernels::silu_mul>();

bool check(const mr::Device& dev, std::string_view label, std::string_view msl, std::string_view entry,
           mr::MathMode math) {
    auto pso = dev.pipeline(msl, entry, {.math = math});
    if (!pso) {
        std::println("FAIL {}: {}", label, pso.error());
        return false;
    }
    Problem p = Problem::make(dev, kN, kInter);
    auto timing = p.run(dev, *pso);
    if (!timing) {
        std::println("FAIL {}: {}", label, timing.error());
        return false;
    }
    const auto ref = silu_mul_reference(p.gate_up.as<const float>(), kN, kInter);
    const auto err = compare(p.act.as<const float>(), ref);
    const bool ok = err.max_rel <= kTolerance;
    const std::size_t w = err.worst;
    std::println("{} {:<34} max rel err {:.3e}, max abs err {:.3e}  (worst at [{}]: gpu {:.9g}, ref {:.9g})",
                 ok ? "ok  " : "FAIL", label, err.max_rel, err.max_abs, w, p.act.as<const float>()[w], ref[w]);
    return ok;
}

}  // namespace

int main() {
    const auto dev = unwrap(mr::Device::create(), "Metal device");
    std::println("device: {}  (n={}, inter={}, tolerance {:.0e})", dev.name(), kN, kInter, kTolerance);

    bool ok = true;
    for (auto math : {mr::MathMode::fast, mr::MathMode::safe}) {
        const char* mode = math == mr::MathMode::fast ? "fast math" : "safe math";
        ok &= check(dev, std::string("hand-written, ") + mode, kHandwrittenMsl, "silu_mul_handwritten", math);
        ok &= check(dev, std::string("plgpu-generated, ") + mode, kSiluMulMsl, "silu_mul", math);
    }
    return finish(ok);
}
