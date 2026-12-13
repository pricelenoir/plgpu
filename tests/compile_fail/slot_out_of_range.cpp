// Must fail: Metal has 31 buffer slots (0..30).
#include <plgpu/plgpu.hpp>
struct Args {
    [[= plgpu::slot{31}]] plgpu::out<float> a;
};
constexpr void k(plgpu::ctx& t, const Args& p) { t.store(p.a, t.global_id(), 1.0f); }
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
