// Compile-cost probe (tools/compile_cost.sh): PLGPU_KERNEL=0 includes the kernels without compiling any;
// 1 compiles rms_norm, 2 compiles softmax. LayerNorm: 3-5 compile layer_norm / layer_norm_v4 / layer_norm_row to MSL, 6
// layer_norm_row's checked MSL, 7-8 layer_norm / layer_norm_row to WGSL.
#include "../../kernels/layer_norm.hpp"
#include "../../kernels/rms_norm.hpp"
#include "../../kernels/softmax.hpp"

#include <plgpu/wgsl.hpp>

#include <cstdio>

namespace k = plgpu_kernels;
#if PLGPU_KERNEL == 1
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k::rms_norm>();
#elif PLGPU_KERNEL == 2
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k::softmax>();
#elif PLGPU_KERNEL == 3
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k::layer_norm>();
#elif PLGPU_KERNEL == 4
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k::layer_norm_v4>();
#elif PLGPU_KERNEL == 5
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k::layer_norm_row>();
#elif PLGPU_KERNEL == 6
constexpr const char* kMsl = plgpu::compile<plgpu::metal_checked, k::layer_norm_row>();
#elif PLGPU_KERNEL == 7
constexpr const char* kMsl = plgpu::compile<plgpu::wgsl, k::layer_norm>();
#elif PLGPU_KERNEL == 8
constexpr const char* kMsl = plgpu::compile<plgpu::wgsl, k::layer_norm_row>();
#else
constexpr const char* kMsl = "";
#endif

int main() { std::fputs(kMsl, stdout); }
