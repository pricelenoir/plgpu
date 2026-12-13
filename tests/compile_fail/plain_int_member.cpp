// Must fail: a plain `int` argument member can't be traced.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> o;
    int n;
};
constexpr void k(plgpu::ctx& t, const Args& p) { t.store(p.o, t.global_id(), 1.0f); }
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
