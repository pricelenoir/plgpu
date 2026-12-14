// q4 GEMM with a bias + SiLU epilogue, Y = silu(X · Wᵀ + bias), W in q4.
//
// gemm_q4_bias_silu does it in one kernel: the q4 block is dequantized while it's staged (stage_transposed) and the
// bias is a 2-D gather. The unfused version is kept for comparison. It takes three kernels:
//   1. dequant_q4, once at load time: W q4 -> f32 [n, k], 6.3x the memory of the q4 weights;
//   2. gemm_wt (gemm.hpp): Z = X · Wᵀ;
//   3. bias_silu: Y = silu(Z + bias[col]), an elementwise pass over Z.
#pragma once

#include "gemv.hpp"
#include "precision.hpp"
#include "silu_mul.hpp"

#include <plgpu/plgpu.hpp>

#include <array>
#include <cstdint>

namespace plgpu_kernels {

struct DequantQ4Args {
    plgpu::out<float> wf;       // [count] f32
    plgpu::in<std::uint8_t> w;  // [count / 2] q4 nibbles
    plgpu::in<float> scales;    // [count / 32]
    plgpu::uniform<int> count;  // n * k
};

inline constexpr int kDequantBlock = 2048;  // weights per program: one chunk of 8 per thread (gemv's tile)

// One program per 2048 weights; the last program's tail is masked. Reuses gemv's dequant<q4>.
constexpr void dequant_q4(plgpu::program<256, 8>& t, const DequantQ4Args& p) {
    auto i = t.program_id() * kDequantBlock + t.arange<kDequantBlock>();
    auto ok = i < p.count;
    t.store(p.wf, i, dequant<Format::q4>(t, p, i, &ok), ok);
}

struct BiasSiluArgs {
    plgpu::out<float> y;    // [m, n]
    plgpu::in<float> z;     // [m, n]
    plgpu::in<float> bias;  // [n]
    plgpu::uniform<int> n;
};

// One thread per element: y = silu(z + bias[column]).
constexpr void bias_silu(plgpu::ctx& t, const BiasSiluArgs& p) {
    auto i = t.global_id();
    auto v = t.load(p.z, i) + t.load(p.bias, i % p.n);
    t.store(p.y, i, silu(v));
}

// X in precision P: f16 makes both dot operands half (W's block is rounded to half as it's staged), with float
// accumulation, like gemm_wt<..., f16>.
template <Precision P = Precision::f32>
struct GemmQ4ArgsT {
    plgpu::out<float> y;          // [m, n]
    plgpu::in<precision_t<P>> x;  // [m, k]
    plgpu::in<std::uint8_t> w;    // W [n, k] in q4 nibbles
    plgpu::in<float> scales;      // [n * k / 32]
    plgpu::in<float> bias;        // [n]
    plgpu::uniform<int> n;
    plgpu::uniform<int> k;
};
using GemmQ4Args = GemmQ4ArgsT<>;

// The fused kernel. One program per BM x BN block of Y (grid: n / BN x m / BM). Each step stages X's block and W's
// block, dequantized as it's copied (8 weights per step), in the transposed order load_block_transposed would use, so
// consecutive threads read consecutive bytes.
template <int BM, int BN, int BK, int Threads, Precision P = Precision::f32>
constexpr void gemm_q4_bias_silu(plgpu::program<Threads>& t, const GemmQ4ArgsT<P>& p) {
    t.require(p.k % BK == 0, "k is a multiple of BK");
    t.require(p.n % BN == 0, "n is a multiple of BN");
    auto m0 = t.program_id(1) * BM, n0 = t.program_id(0) * BN;
    auto acc = t.for_range(0, p.k, BK, t.template zeros<float, BM, BN>(), [&](auto k0, auto acc) {
        auto a = t.template load_block<BM, BK>(p.x, m0, k0, p.k);
        // 8 weights per staging step (j = 0, 8, ...): one scale and four bytes, low nibble first
        auto b = t.template stage_transposed<BK, BN, 8>([&](auto i, auto j) {
            auto idx = (n0 + i) * p.k + k0 + j;
            auto scale = t.load(p.scales, idx / kQuantBlock);
            auto at = idx / 2;
            auto lo = [&](auto byte) { return to_precision<P>((plgpu::cast<float>(byte & 15) - 8.0f) * scale); };
            auto hi = [&](auto byte) { return to_precision<P>((plgpu::cast<float>(byte >> 4) - 8.0f) * scale); };
            auto b0 = t.load(p.w, at), b1 = t.load(p.w, at + 1), b2 = t.load(p.w, at + 2), b3 = t.load(p.w, at + 3);
            return std::array{lo(b0), hi(b0), lo(b1), hi(b1), lo(b2), hi(b2), lo(b3), hi(b3)};
        });
        return plgpu::dot(a, b, acc);
    });
    auto v = acc + t.load(p.bias, n0 + t.template col_index<BM, BN>());
    t.store_block(p.y, m0, n0, p.n, silu(v));
}

}  // namespace plgpu_kernels
