// Compile-cost probe (tools/compile_cost.sh): what reflected host bindings add on top of compile<>().
//   PLGPU_TYPED=0: compile<>() + a hand-bound dispatch (no reflection)
//   PLGPU_TYPED=1: Device::load<silu_mul>() + typed dispatch (host_bindings reflected from SiluMulArgs)
// Both include the same headers; neither runs (main only builds the calls).
#include <plgpu/metal_runtime.hpp>

#include "../../kernels/silu_mul.hpp"

namespace mr = plgpu::metal_runtime;

int main(int argc, char**) {
    auto dev = mr::Device::create();
    if (!dev || argc > 1) return 0;
    auto act = dev->buffer<float>(16);
    auto gate_up = dev->buffer<float>(32);
#if PLGPU_TYPED
    auto k = dev->load<plgpu_kernels::silu_mul>();
    if (k) (void)dev->dispatch(*k, {.act = act, .gate_up = gate_up, .n = 1, .inter = 16}, 16);
#else
    auto pso = dev->pipeline(plgpu::compile<plgpu::metal, plgpu_kernels::silu_mul>(), "silu_mul");
    const int n = 1, inter = 16;
    const mr::Binding b[] = {mr::Binding::of(act), mr::Binding::of(gate_up), mr::Binding::value(n),
                             mr::Binding::value(inter)};
    if (pso) (void)dev->dispatch(*pso, b, 16);
#endif
    return 0;
}
