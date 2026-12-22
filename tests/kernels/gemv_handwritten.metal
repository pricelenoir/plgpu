// Hand-written GEMV over four weight formats: y[r] = sum_c W[r, c] * x[c]. The baseline for kernels/gemv.hpp.
//
// Same data layout as the plgpu kernel: w holds the values, scales one bfloat per 32 weights of the flat n*k index; q4
// packs two weights per byte, the even one in the low nibble.
//
// Written the way a Metal programmer would for speed: one threadgroup (256 threads) per row, and each thread
// handles 8 consecutive weights per step with *vector* loads (float4, bfloat4, char4, or one uint holding 8
// nibbles). Fewer, wider loads mean fewer load instructions for the same bytes. Requires k % 8 == 0.
//
// MSL supports C++ templates, so the four formats are one kernel template plus four explicit instantiations, each
// named with [[host_name]].
#include <metal_stdlib>
using namespace metal;

constant constexpr uint kThreads = 256;
constant constexpr uint kQuantBlock = 32;

enum Format : uint { kF32, kBf16, kQ8, kQ4 };

// Weights [i, i+8) as two float4s. i is a multiple of 8, so all 8 share one quantization block.
template <uint F>
inline void load8(device const void* w, device const bfloat* scales, uint i, thread float4& lo, thread float4& hi) {
    if (F == kF32) {
        device const float4* p = reinterpret_cast<device const float4*>(static_cast<device const float*>(w) + i);
        lo = p[0];
        hi = p[1];
    } else if (F == kBf16) {
        device const bfloat4* p = reinterpret_cast<device const bfloat4*>(static_cast<device const bfloat*>(w) + i);
        lo = float4(p[0]);
        hi = float4(p[1]);
    } else if (F == kQ8) {
        device const char4* p = reinterpret_cast<device const char4*>(static_cast<device const char*>(w) + i);
        const float s = float(scales[i / kQuantBlock]);
        lo = float4(p[0]) * s;
        hi = float4(p[1]) * s;
    } else {  // kQ4: one 32-bit load holds 8 nibbles; weight i + j is bits 4j..4j+3
        const uint packed = static_cast<device const uint*>(w)[i / 8];
        const float s = float(scales[i / kQuantBlock]);
        lo = (float4(packed & 15, (packed >> 4) & 15, (packed >> 8) & 15, (packed >> 12) & 15) - 8.0f) * s;
        hi = (float4((packed >> 16) & 15, (packed >> 20) & 15, (packed >> 24) & 15, packed >> 28) - 8.0f) * s;
    }
}

template <uint F>
kernel void gemv_handwritten(device float* y [[buffer(0)]], device const float* x [[buffer(1)]],
                             device const void* w [[buffer(2)]], device const bfloat* scales [[buffer(3)]],
                             constant int& n [[buffer(4)]], constant int& k [[buffer(5)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[kThreads / 32];
    const uint len = uint(k);
    const uint base = row * len;
    float acc = 0.0f;
    for (uint c = tid * 8; c < len; c += kThreads * 8) {
        float4 lo, hi;
        load8<F>(w, scales, base + c, lo, hi);
        device const float4* xv = reinterpret_cast<device const float4*>(x + c);
        acc += dot(lo, xv[0]) + dot(hi, xv[1]);
    }
    acc = simd_sum(acc);
    if (lane == 0) partial[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc = simd_sum(lane < kThreads / 32 ? partial[lane] : 0.0f);
    if (tid == 0) y[row] = acc;
}

#define GEMV_INSTANTIATE(F, NAME)                                                                                \
    template [[host_name(NAME)]] kernel void gemv_handwritten<F>(                                                \
        device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const void* w [[buffer(2)]],  \
        device const bfloat* scales [[buffer(3)]], constant int& n [[buffer(4)]], constant int& k [[buffer(5)]], \
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                     \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
GEMV_INSTANTIATE(kF32, "gemv_handwritten_f32")
GEMV_INSTANTIATE(kBf16, "gemv_handwritten_bf16")
GEMV_INSTANTIATE(kQ8, "gemv_handwritten_q8")
GEMV_INSTANTIATE(kQ4, "gemv_handwritten_q4")
