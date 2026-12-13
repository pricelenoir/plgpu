// add: y = a + b, elementwise. The transformer block's residual connections.
#pragma once

#include <plgpu/plgpu.hpp>

namespace plgpu_kernels {

struct AddArgs {
    plgpu::out<float> y;
    plgpu::in<float> a;
    plgpu::in<float> b;
};

constexpr void add(plgpu::ctx& t, const AddArgs& p) {
    auto i = t.global_id();
    t.store(p.y, i, t.load(p.a, i) + t.load(p.b, i));
}

}  // namespace plgpu_kernels
