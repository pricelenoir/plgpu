// Must fail: a tile's length must be a multiple of the program's thread count.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<unsigned> y;
};
constexpr void k(plgpu::program<64>& t, const Args& p) { t.store(p.y, t.arange<32>(), t.arange<32>()); }
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
