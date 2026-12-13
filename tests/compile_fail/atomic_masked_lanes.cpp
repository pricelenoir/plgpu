// Must fail: an atomic_add of a masked load's tile without the mask would add the fill values.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<unsigned> counts;
    plgpu::in<unsigned> x;
    plgpu::uniform<int> n;
};
constexpr void k(plgpu::program<256>& t, const Args& p) {
    auto i = t.arange<1024>();
    t.atomic_add(p.counts, t.load(p.x, i, i < p.n, 0u), 1u);
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
