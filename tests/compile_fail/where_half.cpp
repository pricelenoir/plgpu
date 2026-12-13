// Must fail: where() between two half values has no arithmetic type (they'd promote to int and lose their fractions).
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::in<plgpu::half> x;
};
constexpr void k(plgpu::ctx& t, const Args& p) {
    auto i = t.global_id();
    auto x = t.load(p.x, i);
    t.store(p.y, i, plgpu::cast<float>(plgpu::where(i < 2u, x, x)));
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
