// Must fail: `local` is an OpenCL C address-space qualifier, so the emitted kernel couldn't name the argument. The same
// kernel compiles for Metal and WGSL.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::in<float> local;
};
constexpr void k(plgpu::ctx& t, const Args& p) { t.store(p.y, t.global_id(), t.load(p.local, t.global_id())); }
constexpr const char* kOpenCl = plgpu::compile<plgpu::opencl, k>();
