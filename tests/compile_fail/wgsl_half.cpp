// Must fail: plgpu::half buffers need Metal, OpenCL or CUDA; the WGSL emitter rejects them.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::in<plgpu::half> w;
};
constexpr void k(plgpu::ctx& t, const Args& p) {
    t.store(p.y, t.global_id(), plgpu::cast<float>(t.load(p.w, t.global_id())));
}
constexpr const char* kWgsl = plgpu::compile<plgpu::wgsl, k>();
