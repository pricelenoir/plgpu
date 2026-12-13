// Must fail: `filter` is a WGSL reserved word, so the emitted kernel couldn't name the argument. The same kernel
// compiles for Metal, OpenCL and CUDA.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::in<float> filter;
};
constexpr void k(plgpu::ctx& t, const Args& p) { t.store(p.y, t.global_id(), t.load(p.filter, t.global_id())); }
constexpr const char* kSource = plgpu::compile<plgpu::wgsl, k>();
