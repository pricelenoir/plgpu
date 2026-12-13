// Compile-cost probe (tools/compile_cost.sh): the same kernel through each emitter.
// PLGPU_BACKEND: 0 none; 1 MSL rms_norm; 2 WGSL rms_norm; 3 MSL gemv_q4; 4 WGSL gemv_q4; 5 MSL gemm; 6 WGSL gemm.
#include "../../kernels/gemm.hpp"
#include "../../kernels/gemv.hpp"
#include "../../kernels/rms_norm.hpp"

#include <cstdio>

namespace k = plgpu_kernels;
#if PLGPU_BACKEND == 1
constexpr const char* kSrc = plgpu::compile<plgpu::metal, k::rms_norm>();
#elif PLGPU_BACKEND == 2
constexpr const char* kSrc = plgpu::compile<plgpu::wgsl, k::rms_norm>();
#elif PLGPU_BACKEND == 3
constexpr const char* kSrc = plgpu::compile<plgpu::metal, k::gemv<k::Format::q4> >();
#elif PLGPU_BACKEND == 4  // what the WebGPU runtime builds: both modules, plus the _aligned ones
constexpr const char* kSrc = plgpu::compile<plgpu::wgsl, k::gemv<k::Format::q4> >();
constexpr const char* kSub = plgpu::compile<plgpu::wgsl_subgroups, k::gemv<k::Format::q4> >();
constexpr const char* kAl = plgpu::compile_wgsl_aligned<k::gemv<k::Format::q4> >(false);
constexpr const char* kAlSub = plgpu::compile_wgsl_aligned<k::gemv<k::Format::q4> >(true);
#elif PLGPU_BACKEND == 5
constexpr const char* kSrc = plgpu::compile<plgpu::metal, k::gemm<32, 32, 32, 128> >();
#elif PLGPU_BACKEND == 6
constexpr const char* kSrc = plgpu::compile<plgpu::wgsl, k::gemm<32, 32, 32, 128> >();
#else
constexpr const char* kSrc = "";
#endif

int main() {
    std::fputs(kSrc, stdout);
#if PLGPU_BACKEND == 4
    for (const char* s : {kSub, kAl, kAlSub}) std::fputs(s, stdout);
#endif
}
