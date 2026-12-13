// Compile-cost probe (tools/compile_cost.sh): PLGPU_KERNEL = 0 none; 1 rope; 2 attention_scores (bgemm, Bᵀ);
// 3 causal_softmax_256; 4 add; 5 the whole block's kernel set (MSL); 6 the whole set (WGSL).
#include "../../kernels/transformer_block.hpp"

#include <cstdio>

namespace k = plgpu_kernels;
#if PLGPU_KERNEL == 1
constexpr const char* kSrc = plgpu::compile<plgpu::metal, k::rope>();
#elif PLGPU_KERNEL == 2
constexpr const char* kSrc = plgpu::compile<plgpu::metal, k::attention_scores>();
#elif PLGPU_KERNEL == 3
constexpr const char* kSrc = plgpu::compile<plgpu::metal, k::causal_softmax_256>();
#elif PLGPU_KERNEL == 4
constexpr const char* kSrc = plgpu::compile<plgpu::metal, k::add>();
#elif PLGPU_KERNEL == 5 || PLGPU_KERNEL == 6
#if PLGPU_KERNEL == 5
using B = plgpu::metal;
#else
using B = plgpu::wgsl;
#endif
constexpr const char* kAll[] = {plgpu::compile<B, k::rms_norm>(),
                                plgpu::compile<B, k::kBlockGemm>(),
                                plgpu::compile<B, k::rope>(),
                                plgpu::compile<B, k::attention_scores>(),
                                plgpu::compile<B, k::causal_softmax_256>(),
                                plgpu::compile<B, k::attention_values>(),
                                plgpu::compile<B, k::add>(),
                                plgpu::compile<B, k::silu_mul>()};
constexpr const char* kSrc = kAll[0];
#else
constexpr const char* kSrc = "";
#endif

int main() { std::fputs(kSrc, stdout); }
