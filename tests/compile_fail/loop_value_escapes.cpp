// Must fail: a value defined inside a for_range body is used after the loop.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::in<float> x;
    plgpu::uniform<int> n;
};
constexpr void k(plgpu::program<32>& t, const Args& p) {
    auto leaked = t.arange<32>();
    t.for_range(0, p.n, 32, [&](auto off) { leaked = off + t.arange<32>(); });
    t.store(p.y, t.arange<32>(), t.load(p.x, leaked));
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
