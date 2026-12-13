// Must fail: sort takes a 1-D tile.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> o;
    plgpu::in<float> x;
};
constexpr void k(plgpu::program<256>& t, const Args& p) {
    auto v = t.load(p.x, t.row_index<16, 16>() * 16 + t.col_index<16, 16>());
    t.store(p.o, t.row_index<16, 16>() * 16 + t.col_index<16, 16>(), plgpu::sort(v));
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
