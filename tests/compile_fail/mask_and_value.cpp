// Must fail: a mask combined with a non-mask value.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<int> o;
    plgpu::in<int> x;
};
constexpr void k(plgpu::ctx& t, const Args& p) {
    auto x = t.load(p.x, t.global_id());
    t.store(p.o, t.global_id(), plgpu::where((x > 0) & x, 1, 0));
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
