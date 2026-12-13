// Must fail: 0u is the right fill for an unsigned max, but x - 1u wraps it to 4294967295, which would win every max.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<unsigned> y;
    plgpu::in<unsigned> x;
    plgpu::uniform<int> n;
};
constexpr void k(plgpu::program<256>& t, const Args& p) {
    auto idx = t.arange<1024>();
    auto x = t.load(p.x, idx, idx < p.n, 0u);
    t.store(p.y, t.program_id(), plgpu::max(x - 1u));
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
