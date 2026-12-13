// Must fail: dispatching scale_by with silu_mul's argument struct.
#include <plgpu/metal_runtime.hpp>
#include "../../kernels/scale_by.hpp"
#include "../../kernels/silu_mul.hpp"
void f(const plgpu::metal_runtime::Device& dev, const plgpu::metal_runtime::Kernel<plgpu_kernels::scale_by>& k) {
    plgpu_kernels::SiluMulArgs wrong{};
    (void)dev.dispatch(k, wrong, 16);
}
