// Hand-written LayerNorm with bias: y = (x - mean) * rsqrt(var + eps) * weight + bias. The baseline for
// kernels/layer_norm.hpp.
//
// The structure of rms_norm_handwritten.metal, with three strided loops over the row: Σx for the mean, Σ(x - mean)²
// for the variance (the centered form: E[x²] - mean² cancels when |mean| >> std), then the normalize loop. Each
// thread strides by 256, so each step of a simdgroup reads 32 consecutive floats (coalesced). The 2nd and 3rd reads of
// the row come from cache.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint kThreads = 256;

// The sum of v over the threadgroup: simd_sum within each simdgroup (MSL spec §6.9.2), then the 8 simdgroup totals
// through threadgroup memory. The trailing barrier lets the next call reuse `partial`.
static float block_sum(float v, threadgroup float* partial, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = simd_sum(lane < kThreads / 32 ? partial[lane] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

kernel void layer_norm_handwritten(device float* y [[buffer(0)]], device const float* x [[buffer(1)]],
                                   device const float* weight [[buffer(2)]], device const float* bias [[buffer(3)]],
                                   constant int& n [[buffer(4)]], constant float& eps [[buffer(5)]],
                                   uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[kThreads / 32];
    const uint len = uint(n);
    device const float* xr = x + row * len;
    device float* yr = y + row * len;

    float s = 0.0f;
    for (uint i = tid; i < len; i += kThreads) s += xr[i];
    const float mean = block_sum(s, partial, sg, lane) / float(len);

    float ss = 0.0f;
    for (uint i = tid; i < len; i += kThreads) {
        const float d = xr[i] - mean;
        ss += d * d;
    }
    const float rstd = rsqrt(block_sum(ss, partial, sg, lane) / float(len) + eps);

    for (uint i = tid; i < len; i += kThreads) yr[i] = (xr[i] - mean) * rstd * weight[i] + bias[i];
}
