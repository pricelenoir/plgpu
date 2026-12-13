// softmax: y[r, i] = exp(x[r, i] - max_i x[r, i]) / sum_i exp(x[r, i] - max), over each row of length n <= 4096.
// The max is subtracted first so exp never overflows (the standard "safe softmax").
// Hand-written baseline: tests/kernels/softmax_handwritten.metal.
#pragma once

#include <plgpu/plgpu.hpp>

#include <limits>

namespace plgpu_kernels {

struct SoftmaxArgs {
    plgpu::out<float> y;  // [rows, n]
    plgpu::in<float> x;   // [rows, n]
    plgpu::uniform<int> n;
};

// The kernel body, for a program of `Threads` threads whose single tile covers rows up to `MaxRow` long.
// One program per row: the whole row is one tile, so it's read once and written once. Positions past n load
// -infinity, which drops out of the max and contributes exp(-inf) = 0 to the sum.
template <int Threads, int MaxRow>
constexpr void softmax_row(plgpu::program<Threads>& t, const SoftmaxArgs& p) {
    t.require(p.n <= MaxRow, "n <= the kernel's MaxRow (the row is one tile)");
    auto base = t.program_id() * p.n;
    auto idx = t.template arange<MaxRow>();  // `template`: t's type depends on Threads
    auto in_row = idx < p.n;
    auto x = t.load(p.x, base + idx, in_row, -std::numeric_limits<float>::infinity());
    auto e = plgpu::exp(x - plgpu::max(x));
    t.store(p.y, base + idx, e / plgpu::sum(e), in_row);
}

// Rows up to 4096 long: 1024 threads, 4 elements each. Precondition n <= kSoftmaxMaxRow, checked at dispatch.
inline constexpr int kSoftmaxMaxRow = 4096;
constexpr void softmax(plgpu::program<1024>& t, const SoftmaxArgs& p) { softmax_row<1024, kSoftmaxMaxRow>(t, p); }

// Rows up to 1024 long: 256 threads, 4 elements each. For short rows, softmax's 1024 threads would mostly idle.
// Precondition n <= kSoftmaxShortMaxRow, checked at dispatch.
inline constexpr int kSoftmaxShortMaxRow = 1024;
constexpr void softmax_short(plgpu::program<256>& t, const SoftmaxArgs& p) {
    softmax_row<256, kSoftmaxShortMaxRow>(t, p);
}

}  // namespace plgpu_kernels
