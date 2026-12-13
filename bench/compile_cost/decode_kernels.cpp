// Compile-cost probe for the decode step (tools/compile_cost.sh): PLGPU_KERNEL = 0 none; 1 gemv_norm<q4> (MSL); 2 the
// same (WGSL); 3 gemv_norm_swiglu<q4> (MSL); 4 decode_scores (MSL); 5 decode_scores (WGSL); 6 decode_values (MSL); 7
// decode_values (WGSL); 8 the whole q4 decode step's kernel set (MSL); 9 the same (WGSL); 10 the same (OpenCL C); 11
// the same (CUDA).
#include "../../kernels/decode_block.hpp"

#include <cstdio>

namespace k = plgpu_kernels;
using k::Format;
#if PLGPU_KERNEL == 1
constexpr const char* kSrc = plgpu::compile<plgpu::metal, k::gemv_norm<Format::q4>>();
#elif PLGPU_KERNEL == 2  // both modules and the _aligned ones, as the WebGPU runtime builds them
constexpr const char* kSrc = plgpu::compile<plgpu::wgsl, k::gemv_norm<Format::q4>>();
constexpr const char* kMore[] = {plgpu::compile<plgpu::wgsl_subgroups, k::gemv_norm<Format::q4>>(),
                                 plgpu::compile_wgsl_aligned<k::gemv_norm<Format::q4>>(false),
                                 plgpu::compile_wgsl_aligned<k::gemv_norm<Format::q4>>(true)};
#elif PLGPU_KERNEL == 3
constexpr const char* kSrc = plgpu::compile<plgpu::metal, k::gemv_norm_swiglu<Format::q4>>();
#elif PLGPU_KERNEL == 4
constexpr const char* kSrc = plgpu::compile<plgpu::metal, k::decode_scores<64>>();
#elif PLGPU_KERNEL == 5
constexpr const char* kSrc = plgpu::compile<plgpu::wgsl, k::decode_scores<64>>();
#elif PLGPU_KERNEL == 6
constexpr const char* kSrc = plgpu::compile<plgpu::metal, k::decode_values<64>>();
#elif PLGPU_KERNEL == 7
constexpr const char* kSrc = plgpu::compile<plgpu::wgsl, k::decode_values<64>>();
#elif PLGPU_KERNEL >= 8 && PLGPU_KERNEL <= 11
#if PLGPU_KERNEL == 8
using B = plgpu::metal;
#elif PLGPU_KERNEL == 9
using B = plgpu::wgsl_subgroups;
#elif PLGPU_KERNEL == 10
using B = plgpu::opencl;
#else
using B = plgpu::cuda;
#endif
#if PLGPU_KERNEL == 9     // the WebGPU runtime also builds the _aligned modules of the vector GEMVs
constexpr const char* kMore[] = {plgpu::compile_wgsl_aligned<k::gemv_norm<Format::q4>>(true),
                                 plgpu::compile_wgsl_aligned<k::gemv_residual<Format::q4>>(true),
                                 plgpu::compile_wgsl_aligned<k::gemv_norm_swiglu<Format::q4>>(true)};
#elif PLGPU_KERNEL == 10  // the OpenCL runtime builds the same _aligned variants
constexpr const char* kMore[] = {plgpu::compile_opencl_aligned<k::gemv_norm<Format::q4>>(),
                                 plgpu::compile_opencl_aligned<k::gemv_residual<Format::q4>>(),
                                 plgpu::compile_opencl_aligned<k::gemv_norm_swiglu<Format::q4>>()};
#elif PLGPU_KERNEL == 11
constexpr const char* kMore[] = {plgpu::compile_cuda_aligned<k::gemv_norm<Format::q4>>(),
                                 plgpu::compile_cuda_aligned<k::gemv_residual<Format::q4>>(),
                                 plgpu::compile_cuda_aligned<k::gemv_norm_swiglu<Format::q4>>()};
#endif
constexpr const char* kAll[] = {
    plgpu::compile<B, k::gemv_norm<Format::q4>>(),     plgpu::compile<B, k::decode_append<64>>(),
    plgpu::compile<B, k::decode_scores<64>>(),         plgpu::compile<B, k::decode_values<64>>(),
    plgpu::compile<B, k::gemv_residual<Format::q4>>(), plgpu::compile<B, k::gemv_norm_swiglu<Format::q4>>()};
constexpr const char* kSrc = kAll[0];
#else
constexpr const char* kSrc = "";
#endif

int main() {
    std::fputs(kSrc, stdout);
#if PLGPU_KERNEL == 2 || PLGPU_KERNEL >= 9
    for (const char* s : kMore)
        if (s) std::fputs(s, stdout);
#endif
}
