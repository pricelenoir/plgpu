// Must fail: WGSL's rows layout needs T/R threads per row to be a whole power of two; 48 rows don't divide a 128-thread
// program.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> c;
    plgpu::in<float> a;
    plgpu::uniform<int> n;
};
constexpr void k(plgpu::program<128>& t, const Args& p) {
    auto acc = t.zeros<float, 48, 32>();
    t.store_block(p.c, 0, 0, p.n, acc * 2.0f);
}
constexpr const char* kWgsl = plgpu::compile<plgpu::wgsl, k>();
