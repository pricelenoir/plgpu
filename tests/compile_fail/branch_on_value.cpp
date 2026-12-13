// Must fail: C++ `if` on a traced value (there's no value at trace time).
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> o;
    plgpu::in<float> x;
};
constexpr void k(plgpu::ctx& t, const Args& p) {
    auto v = t.load(p.x, t.global_id());
    if (v) t.store(p.o, t.global_id(), v);
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
