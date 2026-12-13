// Must fail: a key-value sort of 4096 elements (32 KB of keys and positions) next to another 4 KB array.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> o;
    plgpu::out<unsigned> i;
    plgpu::in<float> x;
};
constexpr void k(plgpu::program<256>& t, const Args& p) {
    auto col = t.arange<4096>();
    auto [keys, order] = plgpu::sort_by_key(t.load(p.x, col), col);
    t.store(p.o, col, plgpu::permute(keys, col / 2u));
    t.store(p.i, col, order);
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
