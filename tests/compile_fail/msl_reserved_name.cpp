// Must fail: an argument named `max` would shadow the MSL function the emitted kernel calls.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::in<float> max;
};
constexpr void k(plgpu::ctx& t, const Args& p) {
    t.store(p.y, t.global_id(), plgpu::max(t.load(p.max, t.global_id()), 0.0f));
}
constexpr const char* kSource = plgpu::compile<plgpu::metal, k>();
