// Compile-cost probe (tools/compile_cost.sh): PLGPU_KERNEL = 0 compiles nothing; 1..4 compile gemv<f32, bf16,
// q8, q4>; 5 compiles gemm<32, 32, 32, 128>; 6 compiles gemm<64, 64, 32, 256>.
#include "../../kernels/gemm.hpp"
#include "../../kernels/gemv.hpp"

#include <cstdio>

using plgpu_kernels::Format;
#if PLGPU_KERNEL == 1
constexpr const char* kMsl = plgpu::compile<plgpu::metal, plgpu_kernels::gemv<Format::f32>>();
#elif PLGPU_KERNEL == 2
constexpr const char* kMsl = plgpu::compile<plgpu::metal, plgpu_kernels::gemv<Format::bf16>>();
#elif PLGPU_KERNEL == 3
constexpr const char* kMsl = plgpu::compile<plgpu::metal, plgpu_kernels::gemv<Format::q8>>();
#elif PLGPU_KERNEL == 4
constexpr const char* kMsl = plgpu::compile<plgpu::metal, plgpu_kernels::gemv<Format::q4>>();
#elif PLGPU_KERNEL == 5
constexpr const char* kMsl = plgpu::compile<plgpu::metal, plgpu_kernels::gemm<32, 32, 32, 128>>();
#elif PLGPU_KERNEL == 6
constexpr const char* kMsl = plgpu::compile<plgpu::metal, plgpu_kernels::gemm<64, 64, 32, 256>>();
#else
constexpr const char* kMsl = "";
#endif

int main() { std::fputs(kMsl, stdout); }
