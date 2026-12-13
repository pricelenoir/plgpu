// Compile-cost probe for flash attention (tools/compile_cost.sh): PLGPU_KERNEL = 0 none; 1 flash_attention
// (64x32x256, the register path); 2 flash_attention_32_16_256 (the threadgroup path); 3 flash_attention_webgpu
// as WGSL (64x16x256: flash_attention itself needs more than 32 KB of workgroup memory there).
#include "../../kernels/flash_attention.hpp"

#include <cstdio>

namespace k = plgpu_kernels;
#if PLGPU_KERNEL == 1
constexpr const char* kSrc = plgpu::compile<plgpu::metal, k::flash_attention>();
#elif PLGPU_KERNEL == 2
constexpr const char* kSrc = plgpu::compile<plgpu::metal, k::flash_attention_32_16_256>();
#elif PLGPU_KERNEL == 3
constexpr const char* kSrc = plgpu::compile<plgpu::wgsl, k::flash_attention_webgpu>();
#else
constexpr const char* kSrc = "";
#endif

int main() { std::fputs(kSrc, stdout); }
