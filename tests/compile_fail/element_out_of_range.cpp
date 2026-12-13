// Must fail: tile[k] past the tile's end.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> o;
    plgpu::in<float> x;
};
constexpr void k(plgpu::program<256>& t, const Args& p) {
    auto v = t.load(p.x, t.arange<512>());
    t.store(p.o, 0, v[512]);
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
