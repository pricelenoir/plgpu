// silu_mul: the SwiGLU activation in Llama/Qwen-style MLPs (Shazeer, arXiv 2002.05202), as a plgpu kernel.
//
//   act[r, j] = silu(gate[r, j]) * up[r, j],   silu(x) = x / (1 + exp(-x))
//
// `gate_up` holds [gate | up] side by side for each of n rows, each half `inter` wide.
// Hand-written baseline: tests/kernels/silu_mul_handwritten.metal.
#pragma once

#include <plgpu/plgpu.hpp>

namespace plgpu_kernels {

// silu(v) = v / (1 + e^-v).
constexpr plgpu::value silu(const plgpu::value& v) { return v / (1.0f + plgpu::exp(-v)); }

// Kernel arguments, in buffer-slot order. Members become MSL parameters with these names.
struct SiluMulArgs {
    plgpu::out<float> act;     // [n, inter]
    plgpu::in<float> gate_up;  // [n, 2 * inter]
    plgpu::uniform<int> n;
    plgpu::uniform<int> inter;
};

// One GPU thread per output element. Runs once, at compile time, with tracer objects: every `auto` here is a
// plgpu::value naming a node in the op graph, not a number.
constexpr void silu_mul(plgpu::ctx& t, const SiluMulArgs& p) {
    auto i = t.global_id();
    auto r = i / p.inter, j = i % p.inter;
    auto g = t.load(p.gate_up, r * 2 * p.inter + j);
    auto u = t.load(p.gate_up, r * 2 * p.inter + p.inter + j);
    t.store(p.act, i, silu(g) * u);
}

}  // namespace plgpu_kernels
