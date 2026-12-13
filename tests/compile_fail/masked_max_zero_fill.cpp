// Must fail: a max over a tile whose masked-off lanes hold 0 is wrong for all-negative rows.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::in<float> x;
    plgpu::uniform<int> n;
};
constexpr void k(plgpu::program<256>& t, const Args& p) {
    auto idx = t.arange<1024>();
    auto x = t.load(p.x, idx, idx < p.n, 0.0f);
    t.store(p.y, idx, x - plgpu::max(x), idx < p.n);
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
