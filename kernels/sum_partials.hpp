// sum_partials: y[i] = sum_{p < parts} partial[p * count + i]. Finishes a split-K GEMM: bgemm writes one partial
// product per K-slice into a stacked buffer, and this adds them. One thread per output element; the parts loop is a
// runtime for_range with a scalar carry.
#pragma once

#include <plgpu/plgpu.hpp>

namespace plgpu_kernels {

struct SumPartialsArgs {
    plgpu::out<float> y;       // [count]
    plgpu::in<float> partial;  // [parts, count]
    plgpu::uniform<int> count;
    plgpu::uniform<int> parts;
};

constexpr void sum_partials(plgpu::ctx& t, const SumPartialsArgs& p) {
    auto i = t.global_id();
    auto total = t.for_range(0, p.parts, 1, 0.0f,
                             [&](auto part, auto acc) { return acc + t.load(p.partial, part * p.count + i); });
    t.store(p.y, i, total);
}

}  // namespace plgpu_kernels
