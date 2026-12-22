// A GPU kernel in standard C++, turned into shader source while this file compiles.
// -DSHADER=metal, wgsl, opencl or cuda picks the language.
#include <plgpu/plgpu.hpp>

#include <cstdio>

struct RmsNormArgs {
    plgpu::out<float> y;  // [rows, n]
    plgpu::in<float> x;
    plgpu::uniform<int> n;
};

// One program (256 GPU threads) per row: y = x / sqrt(mean(x * x)).
constexpr void rms_norm(plgpu::program<256>& t, const RmsNormArgs& p) {
    t.require(p.n <= 1024, "a row is at most 1024 long");
    auto col = t.arange<1024>();  // spread over the threads, 4 each
    auto in_row = col < p.n;
    auto x = t.load(p.x, t.program_id() * p.n + col, in_row, 0.0f);
    auto scale = plgpu::named("scale", plgpu::rsqrt(plgpu::sum(x * x) / plgpu::cast<float>(p.n)));
    t.store(p.y, t.program_id() * p.n + col, x * scale, in_row);
    // Mistakes are compile errors. Try max(x) instead of sum(x * x): the lanes past the row's end hold 0, not
    // -infinity.
}

int main() { std::puts(plgpu::compile<plgpu::SHADER, rms_norm>()); }
