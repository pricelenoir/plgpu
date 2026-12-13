// Must fail: `x - mean` on masked-off lanes (fill 0) leaves -mean there, and the sum adds mean^2 per masked lane to the
// variance. Re-masking with where(in_row, x - mean, 0.0f) fixes it.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::in<float> x;
    plgpu::uniform<int> n;
};
constexpr void k(plgpu::program<256>& t, const Args& p) {
    auto idx = t.arange<1024>();
    auto x = t.load(p.x, idx, idx < p.n, 0.0f);
    auto d = x - plgpu::sum(x) / p.n;
    t.store(p.y, idx, d * plgpu::rsqrt(plgpu::sum(d * d) / p.n), idx < p.n);
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
