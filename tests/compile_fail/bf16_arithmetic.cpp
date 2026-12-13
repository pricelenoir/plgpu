// Must fail: bf16 is a storage type; cast it to float before arithmetic.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> y;
    plgpu::in<plgpu::bf16> w;
};
constexpr void k(plgpu::ctx& t, const Args& p) { t.store(p.y, t.global_id(), t.load(p.w, t.global_id()) * 2.0f); }
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
