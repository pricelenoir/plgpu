// Shared benchmark helpers: medians, wall-clock timing, and interleaved measurement of several kernels.
//
// Apple GPU clocks ramp up under load and drop when idle, so measuring kernels one after another makes whichever runs
// first look slower (up to a fake 2x gap). measure() takes one sample of every kernel per round instead.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <format>
#include <functional>
#include <print>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace plgpu_bench {

inline constexpr double kSpecBandwidth = 200e9;  // bytes/s, Apple's M1 Pro spec
// FLOP/s: 16 GPU cores x 128 FP32 lanes x 2 FLOP per FMA x 1.296 GHz. Commonly reported M1 Pro figures, not
// Apple-documented ones.
inline constexpr double kPeakFlops = 16 * 128 * 2 * 1.296e9;

// The bandwidth baseline: one 4-byte read and one 4-byte write per thread.
inline constexpr const char* kCopyMsl = R"(
#include <metal_stdlib>
using namespace metal;
kernel void copy(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]],
                 uint gid [[thread_position_in_grid]]) {
  dst[gid] = src[gid];
}
)";

inline double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <class F>
inline double wall_seconds(F&& f) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

[[noreturn]] inline void die(const std::string& what) {
    std::println("error: {}", what);
    std::exit(1);
}

// r's value (nothing for void). An error ends the benchmark.
template <class T>
T or_die(std::expected<T, std::string> r) {
    if (!r) die(r.error());
    if constexpr (!std::is_void_v<T>) return std::move(*r);
}

// Fill a Metal buffer with a non-zero pattern: never-written pages might be backed by a shared zero page and read like
// cache hits. 0x3c bytes are small finite numbers in every weight format (f32 ~0.0115, int8 60, q4 nibbles 3 and 12).
template <class B>
void fill_pattern(const B& b) {
    std::ranges::fill(std::as_writable_bytes(b.span()), std::byte{0x3c});
}

struct Stats {
    double gpu_single, gpu_amortized, round_trip;
};

// A dispatch function: run `repeat` dispatches in one command buffer, return its GPU seconds.
using DispatchFn = std::function<double(int)>;

// A DispatchFn (Metal) that runs encode(batch) `repeat` times in one command buffer.
template <class Device, class Encode>
DispatchFn batched(const Device& dev, Encode encode) {
    return [&dev, encode](int repeat) {
        auto b = dev.batch();
        for (int r = 0; r < repeat; ++r) or_die(encode(b));
        return or_die(b.run()).gpu_seconds;
    };
}

// Measures all kernels *interleaved*, one sample of each per round, so that GPU clock changes (Apple GPUs drop
// clocks when idle and ramp up under load) hit every kernel equally instead of whichever happens to run first.
inline std::vector<Stats> measure(const std::vector<DispatchFn>& kernels, int singles, int batches, int batch_size) {
    for (int i = 0; i < 20; ++i) {
        for (const auto& k : kernels) k(1);  // warm up: first dispatches pay pipeline and page-mapping costs
    }
    const std::size_t n = kernels.size();
    std::vector<std::vector<double>> gpu(n), wall(n), amortized(n);
    for (int i = 0; i < singles; ++i) {
        for (std::size_t k = 0; k < n; ++k) {
            double g = 0;
            wall[k].push_back(wall_seconds([&] { g = kernels[k](1); }));
            gpu[k].push_back(g);
        }
    }
    for (int i = 0; i < batches; ++i) {
        for (std::size_t k = 0; k < n; ++k) amortized[k].push_back(kernels[k](batch_size) / batch_size);
    }
    std::vector<Stats> out;
    for (std::size_t k = 0; k < n; ++k) out.push_back({median(gpu[k]), median(amortized[k]), median(wall[k])});
    return out;
}

inline std::string us(double s) { return std::format("{:8.2f} µs", s * 1e6); }

}  // namespace plgpu_bench
