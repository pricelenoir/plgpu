// Shared by the GPU test and the benchmark: inputs, the CPU reference, and one GPU run of a silu_mul kernel.
#pragma once

#include "gpu_test.hpp"

#include <plgpu/metal_runtime.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace plgpu_test {

namespace mr = plgpu::metal_runtime;

// The hand-written baseline, embedded at compile time (C++26 #embed, P1967) and NUL-terminated.
// unsigned char: #embed yields byte values 0..255, and UTF-8 bytes in comments would narrow into a char.
inline constexpr unsigned char kHandwrittenMslBytes[] = {
#embed "kernels/silu_mul_handwritten.metal" suffix(, )  // suffix: only add a comma if the file is non-empty
    '\0'};
inline const char* const kHandwrittenMsl = reinterpret_cast<const char*>(kHandwrittenMslBytes);

// CPU reference: act[r, j] = silu(gate[r, j]) * up[r, j], with silu(x) = x / (1 + exp(-x)).
// Computed in double from the same float inputs, so it's the exact answer the GPU's float math approximates.
inline std::vector<double> silu_mul_reference(std::span<const float> gate_up, int n, int inter) {
    std::vector<double> act(static_cast<std::size_t>(n) * inter);
    for (int r = 0; r < n; ++r) {
        for (int j = 0; j < inter; ++j) {
            const double g = gate_up[static_cast<std::size_t>(r) * 2 * inter + j];
            const double u = gate_up[static_cast<std::size_t>(r) * 2 * inter + inter + j];
            act[static_cast<std::size_t>(r) * inter + j] = g / (1.0 + std::exp(-g)) * u;
        }
    }
    return act;
}

// Gate and up values uniform in [-8, 8]: covers silu's curved region and both tails (exp(8) ~ 3000).
inline void fill_inputs(std::span<float> gate_up, unsigned seed = 2026) { fill_uniform(gate_up, -8.0f, 8.0f, seed); }

struct ErrorStats {
    double max_rel = 0;  // max |gpu - ref| / |ref|
    double max_abs = 0;
    std::size_t worst = 0;
};

inline ErrorStats compare(std::span<const float> gpu, std::span<const double> ref) {
    ErrorStats s;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double abs = std::abs(static_cast<double>(gpu[i]) - ref[i]);
        // Inputs are continuous random values, so |ref| is never exactly 0. Guard anyway.
        const double rel = worse(s.max_rel, abs / std::max(std::abs(ref[i]), 1e-30));
        if (rel > s.max_rel) {
            s.max_rel = rel;
            s.worst = i;
        }
        s.max_abs = worse(s.max_abs, abs);
    }
    return s;
}

// Device buffers for one problem size, filled with inputs.
struct Problem {
    int n, inter;
    mr::Buffer act, gate_up;

    static Problem make(const mr::Device& dev, int n, int inter) {
        const std::size_t elems = static_cast<std::size_t>(n) * inter;
        Problem p{n, inter, dev.buffer(elems * sizeof(float)), dev.buffer(2 * elems * sizeof(float))};
        fill_inputs(p.gate_up.as<float>());
        return p;
    }
    std::size_t elements() const { return static_cast<std::size_t>(n) * inter; }

    // Slot order matches the kernel parameters: act, gate_up, n, inter.
    std::expected<mr::DispatchTiming, std::string> run(const mr::Device& dev, const mr::Pipeline& pso,
                                                       int repeat = 1) const {
        const mr::Binding bindings[] = {mr::Binding::of(act), mr::Binding::of(gate_up), mr::Binding::value(n),
                                        mr::Binding::value(inter)};
        return dev.dispatch(pso, bindings, elements(), repeat);
    }
};

}  // namespace plgpu_test
