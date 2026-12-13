// Must fail: permute's index is an int or unsigned tile.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> o;
    plgpu::in<float> x;
};
constexpr void k(plgpu::program<256>& t, const Args& p) {
    auto v = t.load(p.x, t.arange<512>());
    t.store(p.o, t.arange<512>(), plgpu::permute(v, v));
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
