// Must fail: an int buffer bound to an in<float> argument.
#include <plgpu/metal_runtime.hpp>
#include "../../kernels/scale_by.hpp"
void f(const plgpu::metal_runtime::Device& dev) {
    auto x = dev.buffer<int>(16);
    auto y = dev.buffer<float>(16);
    plgpu_kernels::ScaleArgs args{.y = y, .x = x, .factor = 1.0f};
}
