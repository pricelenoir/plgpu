// Must fail: a stage<R, C, W>() body returns W elements.
#include <plgpu/plgpu.hpp>
#include <array>
struct Args {
    plgpu::out<float> o;
    plgpu::in<float> x;
};
constexpr void k(plgpu::program<128>& t, const Args& p) {
    auto b = t.stage<32, 32, 4>([&](auto r, auto c) { return std::array{t.load(p.x, r * 32 + c), t.load(p.x, r)}; });
    t.store_block(p.o, 0, 0, 32, plgpu::dot(b, b, t.zeros<float, 32, 32>()));
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
