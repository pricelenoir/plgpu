// Weight formats: how a matrix is stored, and its weights as floats in a kernel. And the two float precisions of a
// buffer.
//
// Quantized formats store weights as two arrays: `w` holds the quantized values, `scales` one bf16 per 32 consecutive
// weights (counted over the flat n*k element index). Weight i is:
//   q8: float(w[i]) * scales[i / 32]                              (w is int8)
//   q4: (float(nibble i) - 8) * scales[i / 32]  (nibble i: the low half of byte i/2 for even i, else the high half)
#pragma once

#include <plgpu/plgpu.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace plgpu::model {

enum class Format { f32, bf16, q8, q4 };

template <Format F>
struct weight_storage {
    using type = float;
};
template <>
struct weight_storage<Format::bf16> {
    using type = plgpu::bf16;
};
template <>
struct weight_storage<Format::q8> {
    using type = std::int8_t;
};
template <>
struct weight_storage<Format::q4> {
    using type = std::uint8_t;  // two 4-bit weights per byte
};
template <Format F>
using storage_t = typename weight_storage<F>::type;

inline constexpr int kQuantBlock = 32;  // weights per scale
using scale_t = plgpu::bf16;            // 16 bits: a float would be a fifth of q4's bytes

// Whether F has scales. f32 and bf16 kernels never read theirs, so the argument stays unbound.
template <Format F>
inline constexpr bool kQuantized = F == Format::q8 || F == Format::q4;

// The elements `count` weights take in `w` and in `scales`.
template <Format F>
constexpr std::size_t stored_weights(std::size_t count) {
    return F == Format::q4 ? (count + 1) / 2 : count;
}
template <Format F>
constexpr std::size_t stored_scales(std::size_t count) {
    return kQuantized<F> ? (count + kQuantBlock - 1) / kQuantBlock : 0;
}

// Bytes per weight, its share of a scale included.
template <Format F>
inline constexpr double kBytesPerWeight = (F == Format::q4 ? 0.5 : double(sizeof(storage_t<F>))) +
                                          (kQuantized<F> ? double(sizeof(scale_t)) / kQuantBlock : 0.0);

// Bind a quantized format's scales.
template <Format F, class Args, class Buffer>
void bind_scales(Args& args, const Buffer& scales) {
    if constexpr (kQuantized<F>) args.scales = scales;
}

// The element type of a buffer a kernel can take in either precision: float, or half (WGSL rejects half). An enum, not
// a type parameter, so kernel names spell it (gemm_wt_..._f16): readable_name spells every type argument as `x`.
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

// buffer[index]; with ok (a mask), only where it's true, else fill.
template <class Program, class T, class Fill>
constexpr plgpu::value load_where(Program& t, const plgpu::in<T>& buffer, const plgpu::value& index,
                                  const plgpu::value* ok, Fill fill) {
    return ok ? t.load(buffer, index, *ok, fill) : t.load(buffer, index);
}

// The scale of weight i.
template <class Program, class Args>
constexpr plgpu::value load_scale(Program& t, const Args& p, const plgpu::value& i, const plgpu::value* ok = nullptr) {
    return plgpu::cast<float>(load_where(t, p.scales, i / kQuantBlock, ok, 0.0f));
}

// Weight i (a tile of flat indices) as float, for format F. With `ok` (a mask), positions past the row's end read
// nothing and give 0; without it, every position must be in bounds.
// Args: any argument struct with members `w` (in<storage_t<F>>) and `scales` (in<scale_t>).
template <Format F, class Program, class Args>
constexpr plgpu::value dequant(Program& t, const Args& p, const plgpu::value& i, const plgpu::value* ok) {
    if constexpr (F == Format::f32) {
        return load_where(t, p.w, i, ok, 0.0f);
    } else if constexpr (F == Format::bf16) {
        return plgpu::cast<float>(load_where(t, p.w, i, ok, 0.0f));
    } else if constexpr (F == Format::q8) {
        return plgpu::cast<float>(load_where(t, p.w, i, ok, 0)) * load_scale(t, p, i, ok);
    } else {
        auto byte = load_where(t, p.w, i / 2, ok, 0);
        // The high half is masked where it stands and divided by 16 as a float: a shift per weight costs more time than
        // reading the weight.
        auto low = (i & 1) == 0;
        auto level = plgpu::cast<float>(byte & plgpu::where(low, 15, 240)) * plgpu::where(low, 1.0f, 1.0f / 16);
        return (level - 8.0f) * load_scale(t, p, i, ok);
    }
}

// Weights i .. i + 7 as floats, for a scalar i that is a multiple of 8: one scale, and 4 (q4) or 8 (q8) bytes. For the
// staging steps of t.stage<R, C, 8>().
template <Format F, class Program, class Args>
constexpr std::array<plgpu::value, 8> dequant8(Program& t, const Args& p, const plgpu::value& i) {
    return [&]<std::size_t... E>(std::index_sequence<E...>) {
        if constexpr (F == Format::f32 || F == Format::bf16) {
            return std::array<plgpu::value, 8>{plgpu::cast<float>(t.load(p.w, i + int(E)))...};
        } else if constexpr (F == Format::q8) {
            auto scale = load_scale(t, p, i);
            return std::array<plgpu::value, 8>{plgpu::cast<float>(t.load(p.w, i + int(E))) * scale...};
        } else {
            auto scale = load_scale(t, p, i), at = i / 2;
            const plgpu::value bytes[4] = {t.load(p.w, at), t.load(p.w, at + 1), t.load(p.w, at + 2),
                                           t.load(p.w, at + 3)};
            auto nibble = [&](int e) { return e % 2 == 0 ? bytes[e / 2] & 15 : bytes[e / 2] >> 4; };  // low one first
            return std::array<plgpu::value, 8>{(plgpu::cast<float>(nibble(int(E))) - 8.0f) * scale...};
        }
    }(std::make_index_sequence<8>{});
}

}  // namespace plgpu::model
