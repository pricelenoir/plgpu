// scale_by: y = x * factor. Trivial math on purpose: it exists to test reflected bindings with non-sequential buffer
// slots, so a host binder that disagreed with the emitter would read the wrong buffers.
#pragma once

#include <plgpu/plgpu.hpp>

namespace plgpu_kernels {

struct ScaleArgs {
    [[= plgpu::slot{2}]] plgpu::out<float> y;  // explicit slots: y at 2, x at 0
    [[= plgpu::slot{0}]] plgpu::in<float> x;
    plgpu::uniform<float> factor;  // no annotation: previous member's slot + 1, so slot 1
};

constexpr void scale_by(plgpu::ctx& t, const ScaleArgs& p) {
    auto i = t.global_id();
    t.store(p.y, i, t.load(p.x, i) * p.factor);
}

}  // namespace plgpu_kernels
