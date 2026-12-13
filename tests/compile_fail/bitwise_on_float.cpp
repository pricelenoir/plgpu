// Must fail: bitwise operators need integers.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::in<float> x;
};
constexpr void k(plgpu::ctx& t, const Args& p) { t.store(p.y, t.global_id(), t.load(p.x, t.global_id()) & 1); }
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
