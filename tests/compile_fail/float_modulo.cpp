// Must fail: % on floats is reported during tracing via trace_error.
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> o;
    plgpu::in<float> x;
};
constexpr void k(plgpu::ctx& t, const Args& p) { t.store(p.o, t.global_id(), t.load(p.x, t.global_id()) % 2.0f); }
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
