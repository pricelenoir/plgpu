// Hand-written silu_mul: the baseline the plgpu-generated kernel is checked and timed against.
//
// One GPU thread computes one output element. MSL is C++14 with a few additions; the ones used here:
//
// * `kernel void`: an entry point the host can dispatch (a "compute function").
// * Address spaces. Every pointer or reference says which memory it points into:
//   - `device`: GPU-visible main memory, read/write. On Apple Silicon this is the same unified memory the CPU
//     uses, and the host shares it through an MTLBuffer.
//   - `constant`: read-only memory that every thread reads the same value of, cached aggressively. It's the
//     right place for scalars like `n` and `inter`.
//   - (`thread` is per-thread registers, the default for locals, and `threadgroup` is on-core memory shared by a
//     threadgroup. The row kernels use it.)
// * `[[buffer(i)]]`: this parameter reads whatever the host bound at slot i.
// * `[[thread_position_in_grid]]`: this thread's index in the dispatched grid, 0 .. threads-1. With a 1-D grid
//   of n * inter threads, it's simply the flat output index.
//
// Memory coalescing: neighboring threads (gid, gid+1, ...) read neighboring floats of `gate_up` and write
// neighboring floats of `act`. The hardware merges a simdgroup's 32 adjacent 4-byte accesses into a few wide
// memory transactions. That's why the one-thread-per-element layout reaches full bandwidth with no tricks.
#include <metal_stdlib>
using namespace metal;

kernel void silu_mul_handwritten(device float* act [[buffer(0)]], device const float* gate_up [[buffer(1)]],
                                 constant int& n [[buffer(2)]], constant int& inter [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
    const uint row = gid / inter;
    const uint col = gid % inter;
    const float gate = gate_up[row * 2 * inter + col];        // left half of the row: [gate | up]
    const float up = gate_up[row * 2 * inter + inter + col];  // right half
    act[gid] = gate / (1.0f + exp(-gate)) * up;               // silu(gate) * up
}
