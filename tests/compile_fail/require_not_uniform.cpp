// Must fail: require() is evaluated on the host, which knows only the uniforms, not program_id.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::uniform<int> n;
};
constexpr void k(plgpu::program<32>& t, const Args& p) {
    t.require(t.program_id() < p.n, "program_id < n");
    t.store(p.y, t.arange<32>(), 1.0f);
}
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
