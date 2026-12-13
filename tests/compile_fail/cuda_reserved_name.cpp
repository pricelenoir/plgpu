// Must fail: `threadIdx` is a CUDA built-in variable, so the emitted kernel couldn't name the argument. The same kernel
// compiles for Metal, WGSL and OpenCL.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::in<float> threadIdx;
};
constexpr void k(plgpu::ctx& t, const Args& p) { t.store(p.y, t.global_id(), t.load(p.threadIdx, t.global_id())); }
constexpr const char* kCuda = plgpu::compile<plgpu::cuda, k>();
