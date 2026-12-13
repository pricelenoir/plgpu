// Must fail: a stage() body computes one element; it can't make a tile.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> o;
    plgpu::in<float> x;
};
constexpr void k(plgpu::program<128>& t, const Args& p) {
    auto b = t.stage<32, 32>([&](auto r, auto c) { return plgpu::sum(t.load(p.x, r + t.arange<128>())); });
    t.store_block(p.o, 0, 0, 32, plgpu::dot(b, b, t.zeros<float, 32, 32>()));
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
