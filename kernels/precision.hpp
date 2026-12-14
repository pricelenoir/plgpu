// The element type of a buffer a kernel can take in either precision: float, or half (WGSL rejects half). An enum, not
// a type parameter, so kernel names spell it (gemm_wt_..._f16): readable_name spells every type argument as `x`.
#pragma once

#include <plgpu/plgpu.hpp>

#include <type_traits>

namespace plgpu_kernels {

enum class Precision { f32, f16 };
template <Precision P>
using precision_t = std::conditional_t<P == Precision::f16, plgpu::half, float>;

// v converted for a store into a precision-P buffer (a no-op for f32, so f32 kernels emit no cast).
template <Precision P, class V>
constexpr auto to_precision(const V& v) {
    if constexpr (P == Precision::f16) {
        return plgpu::cast<plgpu::half>(v);
    } else {
        return v;
    }
}

// v, loaded from a precision-P buffer, converted to float for math (a no-op for f32).
template <Precision P, class V>
constexpr auto from_precision(const V& v) {
    if constexpr (P == Precision::f16) {
        return plgpu::cast<float>(v);
    } else {
        return v;
    }
}

}  // namespace plgpu_kernels
