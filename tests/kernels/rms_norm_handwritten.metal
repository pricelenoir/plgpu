// Hand-written RMSNorm: y[r, i] = x[r, i] * rsqrt(mean_i(x[r, i]^2) + eps) * weight[i]. The baseline for
// kernels/rms_norm.hpp.
//
// One threadgroup ("program") per row, 256 threads. Each thread strides through the row (tid, tid+256, ...), so
// for each step a simdgroup reads 32 consecutive floats: coalesced.
//
// The row's sum of squares needs every thread's partial sum. That takes two levels:
// * simd_sum (MSL spec §6.9.2, SIMD-group functions) adds a value across the 32 threads of a simdgroup, using
//   cross-lane register shuffles, with no memory traffic;
// * the 8 simdgroup totals go through threadgroup memory: lane 0 of each writes its total, a barrier makes the
//   writes visible, and every simdgroup reads all 8 and simd_sums them again. Every thread ends up with the full
//   sum.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint kThreads = 256;

kernel void rms_norm_handwritten(device float* y [[buffer(0)]], device const float* x [[buffer(1)]],
                                 device const float* weight [[buffer(2)]], constant int& n [[buffer(3)]],
                                 constant float& eps [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[kThreads / 32];
    const uint len = uint(n);
    device const float* xr = x + row * len;
    device float* yr = y + row * len;

    float sumsq = 0.0f;
    for (uint i = tid; i < len; i += kThreads) {
        const float v = xr[i];
        sumsq += v * v;
    }
    sumsq = simd_sum(sumsq);
    if (lane == 0) partial[sg] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumsq = simd_sum(lane < kThreads / 32 ? partial[lane] : 0.0f);

    const float rstd = rsqrt(sumsq / float(len) + eps);
    for (uint i = tid; i < len; i += kThreads) yr[i] = xr[i] * rstd * weight[i];
}
