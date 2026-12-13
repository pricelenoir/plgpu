#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::in<float> x;
};
constexpr void twice(plgpu::ctx& t, const Args& p) { t.store(p.y, t.global_id(), t.load(p.x, t.global_id()) * 2.0f); }
int main() { return plgpu::compile<plgpu::metal, twice>()[0] == '\0'; }
