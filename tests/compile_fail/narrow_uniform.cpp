// Must fail: an 8-bit uniform (require() evaluates uniforms on the host as 32-bit values).
#include <plgpu/plgpu.hpp>
struct Args {
    plgpu::out<float> o;
    plgpu::uniform<std::uint8_t> bits;
};
constexpr void k(plgpu::ctx& t, const Args& p) { t.store(p.o, t.global_id(), plgpu::value(p.bits) * 1.0f); }
constexpr const char* kMsl = plgpu::compile<plgpu::metal, k>();
