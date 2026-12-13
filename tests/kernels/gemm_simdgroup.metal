// Hand-written tiled matmul: C = A · B, float32, row-major. The baseline for kernels/gemm.hpp.
//
// Why tiles. A naive matmul thread computes one C element and reads a whole row of A and a column of B from
// device memory, so every input element is read N (or M) times. Tiling makes a group of threads cooperate:
// they copy a block of A and of B into fast on-core memory once, then reuse each copied element many times.
//
// New GPU concepts here (see tests/kernels/silu_mul_handwritten.metal for the basics):
// * Threadgroup memory (`threadgroup float x[...]`): a small, fast scratchpad on each GPU core (32 KB on M1),
//   shared by the threads of one threadgroup and invisible to the others. It lives only while the threadgroup runs.
// * threadgroup_barrier(mem_flags::mem_threadgroup): wait until every thread of the threadgroup reaches this
//   point, with their threadgroup-memory writes visible. It's needed between "everyone writes the tile" and
//   "everyone reads the tile", and again before the tile is overwritten.
// * Simdgroups: the 32 threads that execute in lockstep. A 128-thread threadgroup is 4 simdgroups;
//   [[simdgroup_index_in_threadgroup]] says which one this thread is in.
// * simdgroup_matrix (MSL spec §6.7, "SIMD-group matrix functions"; Apple GPU family 7+, which includes M1): an
//   8×8 matrix held collectively by the 32 threads of a simdgroup, 2 elements per thread.
//   simdgroup_multiply_accumulate(d, a, b, c) computes d = a·b + c for 8×8 blocks as one cooperative
//   operation, the GPU's matrix-multiply unit. simdgroup_load/simdgroup_store move 8×8 blocks to and from memory.
// * [[threadgroup_position_in_grid]]: which threadgroup this is, so which 32×32 tile of C it owns.
//   [[thread_index_in_threadgroup]]: this thread's index inside its threadgroup, 0..127.
//
// Work split: each threadgroup computes one 32×32 tile of C. Its 4 simdgroups each own a 16×16 quarter, held as
// 2×2 accumulator matrices of 8×8. The K dimension is walked 32 at a time through threadgroup memory.
// Limits: M, N, K must be multiples of 32; no edge handling.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant constexpr uint kTile = 32;      // C tile is kTile × kTile; K is staged kTile at a time
constant constexpr uint kThreads = 128;  // 4 simdgroups

kernel void gemm_simdgroup(device float* c [[buffer(0)]], device const float* a [[buffer(1)]],
                           device const float* b [[buffer(2)]], constant uint& m [[buffer(3)]],
                           constant uint& n [[buffer(4)]], constant uint& k [[buffer(5)]],
                           uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float a_tile[kTile * kTile];  // A[row0 .. row0+32, k0 .. k0+32]
    threadgroup float b_tile[kTile * kTile];  // B[k0 .. k0+32, col0 .. col0+32]

    const uint row0 = group.y * kTile;
    const uint col0 = group.x * kTile;
    const uint sg_row = (sg / 2) * 16;  // this simdgroup's 16×16 quarter of the tile
    const uint sg_col = (sg % 2) * 16;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = 0; k0 < k; k0 += kTile) {
        // 128 threads copy 32×32 = 1024 elements of each tile, 8 apiece. Consecutive threads take consecutive
        // elements of a row, so the device-memory reads coalesce.
        for (uint e = tid; e < kTile * kTile; e += kThreads) {
            const uint r = e / kTile;
            const uint col = e % kTile;
            a_tile[e] = a[(row0 + r) * k + k0 + col];
            b_tile[e] = b[(k0 + r) * n + col0 + col];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // tiles fully written before anyone reads them

        for (uint kk = 0; kk < kTile; kk += 8) {
            simdgroup_float8x8 a_frag[2];
            simdgroup_float8x8 b_frag[2];
            for (uint i = 0; i < 2; ++i) simdgroup_load(a_frag[i], a_tile + (sg_row + 8 * i) * kTile + kk, kTile);
            for (uint j = 0; j < 2; ++j) simdgroup_load(b_frag[j], b_tile + kk * kTile + sg_col + 8 * j, kTile);
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // everyone done reading before the next copy overwrites
    }

    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], c + (row0 + sg_row + 8 * i) * n + col0 + sg_col + 8 * j, n);
        }
    }
}
