// gemm: C = A · B for row-major float matrices, A m×k, B k×n. The prefill-time matmul.
//
// Each program (threadgroup) computes one BM×BN block of C. It walks K in steps of BK: copy the A and B blocks into
// threadgroup memory (load_block), then accumulate their product on simdgroup_matrix 8×8 operations (dot). The emitter
// picks the layouts, splits the accumulator across simdgroups and places the barriers. Preconditions m % BM == 0, n %
// BN == 0, k % BK == 0, checked at dispatch (require).
// Hand-written baseline: tests/kernels/gemm_simdgroup.metal (the 32/32/32/128 configuration, line for line).
#pragma once

#include <plgpu/plgpu.hpp>

#include "precision.hpp"

namespace plgpu_kernels {

struct GemmArgs {
    plgpu::out<float> c;  // [m, n]
    plgpu::in<float> a;   // [m, k]
    plgpu::in<float> b;   // [k, n]
    plgpu::uniform<int> m;
    plgpu::uniform<int> n;
    plgpu::uniform<int> k;
};

// The preconditions of every GEMM here and of bgemm: each dimension is a whole number of blocks.
template <int BM, int BN, int BK, int Threads, class Args>
constexpr void require_whole_blocks(plgpu::program<Threads>& t, const Args& p) {
    t.require(p.m % BM == 0, "m % BM == 0 (whole row blocks)");
    t.require(p.n % BN == 0, "n % BN == 0 (whole column blocks)");
    t.require(p.k % BK == 0, "k % BK == 0 (whole K steps)");
}

// Block sizes and thread count are template parameters, so a configuration sweep is a list of instantiations.
// MSL names come from reflection: gemm_32_32_32_128, ...
template <int BM, int BN, int BK, int Threads>
constexpr void gemm(plgpu::program<Threads>& t, const GemmArgs& p) {
    require_whole_blocks<BM, BN, BK>(t, p);
    auto row0 = t.program_id(1) * BM;  // grid: x over column blocks, y over row blocks
    auto col0 = t.program_id(0) * BN;
    auto acc = t.for_range(0, p.k, BK, t.template zeros<float, BM, BN>(), [&](auto k0, auto acc) {
        auto a = t.template load_block<BM, BK>(p.a, row0, k0, p.k);
        auto b = t.template load_block<BK, BN>(p.b, k0, col0, p.n);
        return plgpu::dot(a, b, acc);
    });
    t.store_block(p.c, row0, col0, p.n, acc);
}

// P: the precision of both inputs. C is f32.
template <Precision P>
struct GemmWtArgs {
    plgpu::out<float> c;          // [m, n]
    plgpu::in<precision_t<P>> a;  // [m, k]
    plgpu::in<precision_t<P>> w;  // [n, k]: a weight matrix as stored, [out, in]
    plgpu::uniform<int> m;
    plgpu::uniform<int> n;
    plgpu::uniform<int> k;
};

// C = A · Wᵀ. W's blocks are staged in memory order and transposed by simdgroup_load.
// Grid: x over row blocks, y over column blocks. GPUs tend to start programs along x first, and the programs of one
// column block read the same part of W, the larger matrix: run together, they find it in the cache.
template <int BM, int BN, int BK, int Threads, Precision P>
constexpr void gemm_wt(plgpu::program<Threads>& t, const GemmWtArgs<P>& p) {
    require_whole_blocks<BM, BN, BK>(t, p);
    auto row0 = t.program_id(0) * BM;
    auto col0 = t.program_id(1) * BN;
    auto acc = t.for_range(0, p.k, BK, t.template zeros<float, BM, BN>(), [&](auto k0, auto acc) {
        auto a = t.template load_block<BM, BK>(p.a, row0, k0, p.k);
        auto w = t.template load_block_transposed<BK, BN>(p.w, col0, k0, p.k);  // (kk, j) = W[col0 + j, k0 + kk]
        return plgpu::dot(a, w, acc);
    });
    t.store_block(p.c, row0, col0, p.n, acc);
}

// gemm_wt with W stored as panels: BN rows of W at a time, transposed, so each program's whole share of W is one
// contiguous run of memory. W[j, kk] is at (j / BN * k + kk) * BN + j % BN. Faster than rows on Metal, where
// copying W is the largest cost next to the multiplies themselves.
template <int BM, int BN, int BK, int Threads, Precision P>
constexpr void gemm_panels(plgpu::program<Threads>& t, const GemmWtArgs<P>& p) {
    require_whole_blocks<BM, BN, BK>(t, p);
    auto row0 = t.program_id(0) * BM;
    auto panel = t.program_id(1);
    auto acc = t.for_range(0, p.k, BK, t.template zeros<float, BM, BN>(), [&](auto k0, auto acc) {
        auto a = t.template load_block<BM, BK>(p.a, row0, k0, p.k);
        auto w = t.template load_block<BK, BN>(p.w, panel * p.k + k0, 0, BN);
        return plgpu::dot(a, w, acc);
    });
    t.store_block(p.c, row0, panel * BN, p.n, acc);
}

}  // namespace plgpu_kernels
