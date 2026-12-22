// Shared by the GEMV test and benchmark: quantizing weights into each format's arrays, the CPU reference, and
// the error metric.
#pragma once

#include "gpu_test.hpp"
#include "runtimes.hpp"

#include "../kernels/gemv.hpp"
#include "../kernels/quantize.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <meta>
#include <span>
#include <vector>

namespace plgpu_test {

using plgpu_kernels::Format;

// unsigned char: #embed yields byte values 0..255.
inline constexpr unsigned char kGemvHandwrittenBytes[] = {
#embed "kernels/gemv_handwritten.metal" suffix(, )
    '\0'};
inline const char* const kGemvHandwritten = reinterpret_cast<const char*>(kGemvHandwrittenBytes);

// Every format, by reflection over the enum: adding an enumerator adds it to every test and benchmark.
inline constexpr auto kFormats = std::define_static_array(std::meta::enumerators_of(^^plgpu_kernels::Format));

using plgpu_kernels::HostWeights;
using plgpu_kernels::quantize_values;

template <Format F>
HostWeights<F> quantize(int n, int k, unsigned seed) {
    return quantize_values<F>(random_floats(std::size_t(n) * k, -1.0f, 1.0f, seed));
}

// The first `count` weights a kernel reads from h, as float: what it should compute with.
template <Format F>
std::vector<float> dequantize(const HostWeights<F>& h, std::size_t count) {
    std::vector<float> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        if constexpr (F == Format::f32) {
            out[i] = h.w[i];
        } else if constexpr (F == Format::bf16) {
            out[i] = h.w[i].to_float();
        } else if constexpr (F == Format::q8) {
            out[i] = float(h.w[i]) * h.scales[i / plgpu_kernels::kQuantBlock].to_float();
        } else {
            static_assert(F == Format::q4);
            const int nibble = i % 2 ? h.w[i / 2] >> 4 : h.w[i / 2] & 0x0f;
            out[i] = float(nibble - 8) * h.scales[i / plgpu_kernels::kQuantBlock].to_float();
        }
    }
    return out;
}

#ifdef PLGPU_HAVE_METAL
// One weight matrix in format F, on the Metal GPU, plus its dequantized values.
template <Format F>
struct Weights {
    mr::TypedBuffer<plgpu_kernels::storage_t<F>> w;
    mr::TypedBuffer<plgpu_kernels::scale_t> scales;  // empty for f32/bf16
    std::vector<float> dequantized;                  // [n * k]
};

template <Format F>
Weights<F> make_weights(const mr::Device& dev, int n, int k, unsigned seed) {
    HostWeights<F> h = quantize<F>(n, k, seed);
    Weights<F> out{dev.buffer<plgpu_kernels::storage_t<F>>(h.w.size()),
                   dev.buffer<plgpu_kernels::scale_t>(h.scales.size()), dequantize(h, std::size_t(n) * k)};
    std::copy(h.w.begin(), h.w.end(), out.w.span().begin());
    std::copy(h.scales.begin(), h.scales.end(), out.scales.span().begin());
    return out;
}
#endif

// The error of y = W · x: a matmul with one column.
inline double gemv_error(std::span<const float> y, std::span<const float> w, std::span<const float> x, int n, int k) {
    return gemm_error(y, w, x, n, 1, k);
}

}  // namespace plgpu_test
