// Must fail with a hint: std::sqrt can't take a traced value; plgpu::sqrt can (a P2573 message).
#include <plgpu/plgpu.hpp>
#include <cmath>
struct Args {
    plgpu::out<float> y;
    plgpu::in<float> x;
};
constexpr void k(plgpu::program<32>& t, const Args& p) {
    auto idx = t.arange<32>();
    t.store(p.y, idx, std::sqrt(t.load(p.x, idx)));
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
