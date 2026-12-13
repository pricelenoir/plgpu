// Must fail: elementwise ops need tiles of the same length.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<unsigned> y;
};
constexpr void k(plgpu::program<32>& t, const Args& p) {
    t.store(p.y, t.arange<32>(), t.arange<32>() + t.arange<64>());
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
