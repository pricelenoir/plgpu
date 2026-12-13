// Compile-cost probe (tools/compile_cost.sh). Built twice: with PLGPU_COMPILE=1 (trace + emit silu_mul) and
// with PLGPU_COMPILE=0 (the same includes and kernel definition, but no compile<>() call). The difference is
// what tracing and emitting cost the C++ compiler.
#include "../../kernels/silu_mul.hpp"

#include <cstdio>

#if PLGPU_COMPILE
constexpr const char* kMsl = plgpu::compile<plgpu::metal, plgpu_kernels::silu_mul>();
#else
constexpr const char* kMsl = "";
#endif

int main() { std::fputs(kMsl, stdout); }
