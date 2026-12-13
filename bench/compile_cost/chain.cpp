// Compile-cost scaling probe (tools/compile_cost.sh): a synthetic kernel that emits 2N + 2 lines of MSL.
// The C++ loop runs during tracing, so it unrolls into N multiply-adds: x = x * 1.0001f + 0.5f.
// PLGPU_CHAIN_N=0 still traces and emits (load + store), so the N=0 build is the fixed cost of compile<>().
#include <plgpu/plgpu.hpp>

#include <cstdio>

struct ChainArgs {
    plgpu::out<float> y;
    plgpu::in<float> x;
};

constexpr void chain(plgpu::ctx& t, const ChainArgs& p) {
    auto i = t.global_id();
    auto x = t.load(p.x, i);
    for (int k = 0; k < PLGPU_CHAIN_N; ++k) x = x * 1.0001f + 0.5f;
    t.store(p.y, i, x);
}

constexpr const char* kMsl = plgpu::compile<plgpu::metal, chain>();
int main() { std::fputs(kMsl, stdout); }
