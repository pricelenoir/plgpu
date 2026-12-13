// Must fail: WGSL-family staging copies read whole u32 words, so a load_block of a bf16 (or 8-bit) buffer would stage
// wrong values. A stage() body unpacks them instead.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::in<plgpu::bf16> a;
    plgpu::in<float> b;
};
constexpr void k(plgpu::program<128>& t, const Args& p) {
    auto a = t.load_block<32, 32>(p.a, 0, 0, 32);
    auto b = t.load_block<32, 32>(p.b, 0, 0, 32);
    t.store_block(p.y, 0, 0, 32, plgpu::dot(plgpu::cast<float>(a), b, t.zeros<float, 32, 32>()));
}
constexpr const char* kWgsl = plgpu::compile<plgpu::wgsl, k>();
