// Must fail: one buffer both atomically updated and stored to.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<int> o;
};
constexpr void k(plgpu::ctx& t, const Args& p) {
    t.atomic_add(p.o, 0, 1);
    t.store(p.o, t.global_id(), 2);
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
