// Must fail: a value made inside a stage() body is used after it.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> o;
    plgpu::in<float> x;
};
constexpr void k(plgpu::program<128>& t, const Args& p) {
    plgpu::value keep = t.load(p.x, 0);
    auto b = t.stage<32, 32>([&](auto r, auto c) {
        keep = t.load(p.x, r * 32 + c);
        return keep;
    });
    t.store(p.o, 0, keep);
    (void)b;
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
