// Must fail: plgpu::named needs an identifier.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::in<float> x;
};
constexpr void k(plgpu::program<32>& t, const Args& p) {
    auto idx = t.arange<32>();
    t.store(p.y, idx, plgpu::named("row mean", t.load(p.x, idx) * 2.0f));
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
