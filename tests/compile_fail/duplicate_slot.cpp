// Must fail: two arguments pinned to the same buffer slot.
#include <plgpu/plgpu.hpp>
struct Args {
    [[= plgpu::slot{1}]] plgpu::out<float> a;
    [[= plgpu::slot{1}]] plgpu::in<float> b;
};
constexpr void k(plgpu::ctx& t, const Args& p) { t.store(p.a, t.global_id(), t.load(p.b, t.global_id())); }
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
