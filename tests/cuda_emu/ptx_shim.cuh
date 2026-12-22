// The CUDA declarations plgpu's emitted CUDA uses, for compiling it to PTX with clang alone: no CUDA SDK is installed
// here. Each declaration has CUDA's own name and signature (CUDA C++ Programming Guide: "Built-in Vector Types", "Warp
// Shuffle Functions", "Atomic Functions"; CUDA Math API: "Single Precision Mathematical Functions", "Type Casting
// Intrinsics", "Integer Mathematical Functions"), implemented over clang's NVVM builtins. With a real CUDA toolchain,
// cuda_runtime.h declares them instead.
//
//   clang++ -x cuda --cuda-device-only --cuda-gpu-arch=sm_80 -Xclang -target-feature -Xclang +ptx70 -nocudainc
//           -nocudalib -O2 -S -include ptx_shim.cuh kernel.cu -o kernel.ptx
#pragma once
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#define __align__(n) __attribute__((aligned(n)))
#include <__clang_cuda_builtin_vars.h>  // threadIdx, blockIdx, blockDim, gridDim

struct uint3 {
    unsigned int x, y, z;
};
struct __attribute__((aligned(8))) uint2 {
    unsigned int x, y;
};
struct __attribute__((aligned(16))) uint4 {
    unsigned int x, y, z, w;
};
struct __attribute__((aligned(16))) float4 {
    float x, y, z, w;
};
__device__ __forceinline__ uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z) { return {x, y, z}; }
__device__ __forceinline__ uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) {
    return {x, y, z, w};
}
__device__ __forceinline__ float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

__device__ __forceinline__ float expf(float x) { return __nvvm_ex2_approx_f(x * 1.4426950408889634f); }
__device__ __forceinline__ float logf(float x) { return __nvvm_lg2_approx_f(x) * 0.6931471805599453f; }
__device__ __forceinline__ float fabsf(float x) { return __nvvm_fabs_f(x); }
__device__ __forceinline__ float tanhf(float x) { return 1.0f - 2.0f / (expf(2.0f * x) + 1.0f); }
__device__ __forceinline__ float sqrtf(float x) { return __nvvm_sqrt_rn_f(x); }
__device__ __forceinline__ float rsqrtf(float x) { return __nvvm_rsqrt_approx_f(x); }
__device__ __forceinline__ float max(float a, float b) { return __nvvm_fmax_f(a, b); }
__device__ __forceinline__ float min(float a, float b) { return __nvvm_fmin_f(a, b); }
__device__ __forceinline__ int max(int a, int b) { return a > b ? a : b; }
__device__ __forceinline__ int min(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ unsigned int max(unsigned int a, unsigned int b) { return a > b ? a : b; }
__device__ __forceinline__ unsigned int min(unsigned int a, unsigned int b) { return a < b ? a : b; }

__device__ __forceinline__ float __int_as_float(int x) { return __builtin_bit_cast(float, x); }
__device__ __forceinline__ float __uint_as_float(unsigned int x) { return __builtin_bit_cast(float, x); }
__device__ __forceinline__ int __float_as_int(float x) { return __builtin_bit_cast(int, x); }
__device__ __forceinline__ unsigned int __float_as_uint(float x) { return __builtin_bit_cast(unsigned int, x); }

// cuda_fp16.h: a 16-bit storage type and its conversions, with the PTX cvt instructions cuda_fp16.hpp uses (PTX ISA,
// "cvt": .rn rounds to nearest even).
struct __attribute__((aligned(2))) __half {
    unsigned short x;
};
__device__ __forceinline__ float __half2float(const __half h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h.x));
    return f;
}
__device__ __forceinline__ __half __float2half_rn(const float f) {
    __half h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h.x) : "f"(f));
    return h;
}

__device__ __forceinline__ float __shfl_xor_sync(unsigned int mask, float v, int lane_mask, int width = 32) {
    return __nvvm_shfl_sync_bfly_f32(mask, v, lane_mask, ((32 - width) << 8) | 0x1f);
}
__device__ __forceinline__ int __shfl_xor_sync(unsigned int mask, int v, int lane_mask, int width = 32) {
    return __nvvm_shfl_sync_bfly_i32(mask, v, lane_mask, ((32 - width) << 8) | 0x1f);
}
__device__ __forceinline__ unsigned int __shfl_xor_sync(unsigned int mask, unsigned int v, int lane_mask,
                                                        int width = 32) {
    return static_cast<unsigned int>(
        __nvvm_shfl_sync_bfly_i32(mask, static_cast<int>(v), lane_mask, ((32 - width) << 8) | 0x1f));
}

__device__ __forceinline__ int atomicAdd(int* p, int v) { return __nvvm_atom_add_gen_i(p, v); }
__device__ __forceinline__ unsigned int atomicAdd(unsigned int* p, unsigned int v) {
    return static_cast<unsigned int>(__nvvm_atom_add_gen_i(reinterpret_cast<int*>(p), static_cast<int>(v)));
}
__device__ __forceinline__ float atomicAdd(float* p, float v) { return __nvvm_atom_add_gen_f(p, v); }
