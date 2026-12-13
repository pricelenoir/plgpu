// GPU vs. CPU for matmul: the hand-written simdgroup GEMM (tests/kernels/gemm_simdgroup.metal) and the
// plgpu-generated gemm<BM, BN, BK, Threads> (kernels/gemm.hpp) in two configurations, and gemm_wt (C = A·Wᵀ) with f32
// and half W. The half run's reference uses the half-rounded weights, so it checks the same bound. gemm_wt also runs on
// OpenCL and the CUDA emulator, half included.
//
// Error metric: gemm_error (gpu_test.hpp). Worst case ~K * 2^-24 (1.5e-5 at K=256), typical ~sqrt(K) * 2^-24 (1e-6), so
// the tolerance is 1e-5.
#include "gpu_test.hpp"

#include <plgpu/metal_runtime.hpp>
#include <plgpu/opencl_runtime.hpp>
#ifdef PLGPU_CUDA_EMU_CXX
#include "cuda_emu/runtime.hpp"
#endif

#include "../kernels/attention.hpp"
#include "../kernels/gemm.hpp"

#include <print>
#include <vector>

namespace {

using namespace plgpu_test;

namespace mr = plgpu::metal_runtime;

// unsigned char: #embed yields byte values 0..255, and UTF-8 bytes in comments would narrow into a char.
constexpr unsigned char kGemmMslBytes[] = {
#embed "kernels/gemm_simdgroup.metal" suffix(, )
    '\0'};
const char* const kGemmMsl = reinterpret_cast<const char*>(kGemmMslBytes);

constexpr unsigned kTile = 32;
constexpr double kTolerance = 1e-5;

// C = A·B for one (m, n, k), checked against a double CPU reference. `dispatch` runs the kernel.
template <class Dispatch>
bool check(const char* label, const mr::Device& dev, unsigned m, unsigned n, unsigned k, Dispatch&& dispatch);

bool run(const mr::Device& dev, const mr::Pipeline& pso, unsigned m, unsigned n, unsigned k) {
    return check("hand-written", dev, m, n, k, [&](const mr::Buffer& c, const mr::Buffer& a, const mr::Buffer& b) {
        const mr::Binding bindings[] = {mr::Binding::of(c),    mr::Binding::of(a),    mr::Binding::of(b),
                                        mr::Binding::value(m), mr::Binding::value(n), mr::Binding::value(k)};
        return dev.dispatch_groups(pso, bindings, {n / kTile, m / kTile, 1}, 128);
    });
}

template <int BM, int BN, int BK, int T>
bool run_plgpu(const mr::Device& dev, unsigned m, unsigned n, unsigned k) {
    constexpr auto kKernel = plgpu_kernels::gemm<BM, BN, BK, T>;
    static auto kernel = dev.load<kKernel>();
    if (!kernel) {
        std::println("FAIL {}: {}", plgpu::kernel_name<kKernel>(), kernel.error());
        return false;
    }
    return check(plgpu::kernel_name<kKernel>(), dev, m, n, k,
                 [&](const mr::Buffer& c, const mr::Buffer& a, const mr::Buffer& b) {
                     // The typed API takes TypedBuffers; this test's buffers are untyped, so bind by hand at the
                     // reflected slots.
                     const int mi = int(m), ni = int(n), ki = int(k);
                     const auto slots = plgpu::slot_table<plgpu_kernels::GemmArgs>();
                     const mr::Binding bindings[] = {
                         mr::Binding::of(c, slots[0]),     mr::Binding::of(a, slots[1]),
                         mr::Binding::of(b, slots[2]),     mr::Binding::value(mi, slots[3]),
                         mr::Binding::value(ni, slots[4]), mr::Binding::value(ki, slots[5])};
                     return dev.dispatch_groups(kernel->pipeline(), bindings, {n / BN, m / BM, 1}, T);
                 });
}

// gemm_wt: A [m, k] and W [n, k] as f32 or half; the reference multiplies the values as stored. Works on any runtime.
template <int BM, int BN, int BK, int T, plgpu_kernels::Precision P, template <auto> class KernelT = mr::Kernel,
          class Device>
bool run_wt(const Device& dev, unsigned m, unsigned n, unsigned k, std::string_view backend = "Metal") {
    namespace tk = plgpu_kernels;
    using W = tk::precision_t<P>;
    constexpr auto kKernel = tk::gemm_wt<BM, BN, BK, T, P>;
    auto kernel = dev.template load<kKernel>();
    if (!kernel) {
        std::println("FAIL {} {}: {}", backend, plgpu::kernel_name<kKernel>(), kernel.error());
        return false;
    }
    std::vector<float> af = random_floats(std::size_t{m} * k, -1.0f, 1.0f, m * 13 + n * 5 + k);
    std::vector<float> wf = random_floats(std::size_t{n} * k, -1.0f, 1.0f, m * 13 + n * 5 + k + 1);
    auto stored = [&](std::vector<float>& values) {  // uploads values and leaves what the GPU reads in them, as floats
        if constexpr (P == tk::Precision::f16) {
            std::vector<W> halves;
            for (float& v : values) v = halves.emplace_back(plgpu::half::from_float(v)).to_float();
            return uploaded(dev, halves);
        } else {
            return uploaded(dev, values);
        }
    };
    auto a = stored(af), w = stored(wf);
    auto c = dev.template buffer<float>(std::size_t{m} * n);
    if (auto t = dev.dispatch(*kernel, {.c = c, .a = a, .w = w, .m = int(m), .n = int(n), .k = int(k)},
                              typename Device::Groups{.x = n / BN, .y = m / BM});
        !t) {
        std::println("FAIL {} {}: {}", backend, plgpu::kernel_name<kKernel>(), t.error());
        return false;
    }
    const double worst = gemm_error(dev.download(c), af, wf, int(m), int(n), int(k), /*b_transposed=*/true);
    const bool ok = worst <= kTolerance;
    std::println("{} {} {:<20} {}x{}x{}: max normalized error {:.3e}", ok ? "ok  " : "FAIL", backend,
                 plgpu::kernel_name<kKernel>(), m, n, k, worst);
    return ok;
}

template <class Dispatch>
bool check(const char* label, const mr::Device& dev, unsigned m, unsigned n, unsigned k, Dispatch&& dispatch) {
    mr::Buffer a = dev.buffer(std::size_t{m} * k * 4), b = dev.buffer(std::size_t{k} * n * 4),
               c = dev.buffer(std::size_t{m} * n * 4);
    fill_uniform(a.as<float>(), -1.0f, 1.0f, m * 31 + n * 7 + k);
    fill_uniform(b.as<float>(), -1.0f, 1.0f, m * 31 + n * 7 + k + 1);

    auto t = dispatch(c, a, b);
    if (!t) {
        std::println("FAIL {}x{}x{}: {}", m, n, k, t.error());
        return false;
    }
    const double worst =
        gemm_error(c.as<const float>(), a.as<const float>(), b.as<const float>(), int(m), int(n), int(k));
    const bool ok = worst <= kTolerance;
    std::println("{} {:<20} {}x{}x{}: max normalized error {:.3e}", ok ? "ok  " : "FAIL", label, m, n, k, worst);
    return ok;
}

// Kernel K, with 64 x 32 x 16 blocks, accepts whole blocks and rejects each dimension that isn't, naming it.
template <auto K>
bool check_whole_blocks() {
    auto error = [](int m, int n, int k) {
        plgpu::args_of<K> args{};
        args.m = m;
        args.n = n;
        args.k = k;
        return plgpu::check_requirements<K>(args);
    };
    const bool ok = error(128, 96, 48).empty() && error(96, 96, 48).contains("m % BM == 0") &&
                    error(128, 80, 48).contains("n % BN == 0") && error(128, 96, 40).contains("k % BK == 0");
    std::println("{} {}: partial blocks are rejected", ok ? "ok  " : "FAIL", plgpu::kernel_name<K>());
    return ok;
}

}  // namespace

int main() {
    const auto dev = unwrap(mr::Device::create(), "Metal device");
    auto pso = dev.pipeline(kGemmMsl, "gemm_simdgroup");
    if (!pso) {
        std::println("FAIL: {}", pso.error());
        return 1;
    }
    bool ok = check_whole_blocks<plgpu_kernels::gemm<64, 32, 16, 256>>();
    ok &= check_whole_blocks<plgpu_kernels::gemm_wt<64, 32, 16, 256, plgpu_kernels::Precision::f32>>();
    ok &= check_whole_blocks<plgpu_kernels::bgemm<64, 32, 16, 256, true>>();
    ok &= run(dev, *pso, 256, 256, 256);
    ok &= run(dev, *pso, 64, 96, 160);  // non-square, to catch a transposed index
    ok &= run(dev, *pso, 32, 32, 32);   // one tile, one K step
    ok &= run_plgpu<32, 32, 32, 128>(dev, 256, 256, 256);
    ok &= run_plgpu<32, 32, 32, 128>(dev, 64, 96, 160);
    ok &= run_plgpu<32, 32, 32, 128>(dev, 32, 32, 32);
    ok &= run_plgpu<64, 64, 32, 256>(dev, 256, 256, 256);
    ok &= run_plgpu<64, 64, 32, 256>(dev, 128, 192, 96);
    ok &= run_wt<64, 64, 16, 256, plgpu_kernels::Precision::f32>(dev, 128, 192, 96);
    ok &= run_wt<64, 64, 16, 256, plgpu_kernels::Precision::f16>(dev, 128, 192, 96);
    ok &= run_wt<32, 32, 32, 128, plgpu_kernels::Precision::f16>(dev, 64, 96, 160);
    // Half A and W on OpenCL and the CUDA emulator (WGSL has no half).
    namespace cr = plgpu::opencl_runtime;
    const auto cd = unwrap(cr::Device::create(), "OpenCL device");
    ok &= run_wt<64, 64, 16, 256, plgpu_kernels::Precision::f16, cr::Kernel>(cd, 128, 192, 96, "OpenCL");
    ok &= run_wt<32, 32, 32, 128, plgpu_kernels::Precision::f16, cr::Kernel>(cd, 64, 96, 160, "OpenCL");
    ok &= run_wt<32, 32, 32, 128, plgpu_kernels::Precision::f32, cr::Kernel>(cd, 64, 96, 160, "OpenCL");
#ifdef PLGPU_CUDA_EMU_CXX
    namespace ce = plgpu::cuda_emu;
    const auto ed = unwrap(ce::Device::create(), "CUDA emulator");
    ok &= run_wt<32, 32, 32, 128, plgpu_kernels::Precision::f16, ce::Kernel>(ed, 64, 96, 160, "CUDA (emulator)");
#endif
    return finish(ok);
}
