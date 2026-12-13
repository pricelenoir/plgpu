// Must fail: shared arrays hold int or unsigned (WGSL has no float atomics).
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> o;
};
constexpr void k(plgpu::program<256>& t, const Args& p) {
    auto h = t.shared<float, 256>();
    t.atomic_add(h, t.arange<256>(), 1.0f);
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
