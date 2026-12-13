// Hand-written row softmax: y[r, i] = exp(x[r, i] - max_i x[r, i]) / sum_i exp(x[r, i] - max). The baseline for
// kernels/softmax.hpp.
//
// One threadgroup of 1024 threads per row; rows up to 4096 long. Each thread keeps its 4 elements (positions
// tid, tid+1024, ...) in registers, so the row is read from memory once and written once: the minimum traffic.
// Positions past the row's end hold -INFINITY, which drops out of both the max and the sum (exp(-inf) = 0).
//
// Reductions work as in rms_norm_handwritten.metal: simd_max/simd_sum within each simdgroup, then across the 32
// simdgroups through threadgroup memory. The barrier after reading `partial` lets the second reduction reuse it.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint kThreads = 1024;
constant constexpr uint kPerThread = 4;

kernel void softmax_handwritten(device float* y [[buffer(0)]], device const float* x [[buffer(1)]],
                                constant int& n [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[kThreads / 32];
    const uint len = uint(n);
    device const float* xr = x + row * len;
    device float* yr = y + row * len;

    float v[kPerThread];
    float m = -INFINITY;
    for (uint e = 0; e < kPerThread; ++e) {
        const uint i = tid + kThreads * e;
        v[e] = i < len ? xr[i] : -INFINITY;
        m = max(m, v[e]);
    }
    m = simd_max(m);
    if (lane == 0) partial[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = simd_max(partial[lane]);  // 32 simdgroups: every lane reads one partial
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s = 0.0f;
    for (uint e = 0; e < kPerThread; ++e) {
        v[e] = exp(v[e] - m);
        s += v[e];
    }
    s = simd_sum(s);
    if (lane == 0) partial[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = simd_sum(partial[lane]);

    const float inv = 1.0f / s;
    for (uint e = 0; e < kPerThread; ++e) {
        const uint i = tid + kThreads * e;
        if (i < len) yr[i] = v[e] * inv;
    }
}
