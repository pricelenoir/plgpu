// What both fuzz drivers share: names a generated kernel body calls on either side (plgpu's tracer types or host.hpp's
// vectors), the runtimes to run on, and the element-by-element comparison.
#pragma once

#include "host.hpp"

#include "backends.hpp"

#include <cstddef>
#include <format>
#include <print>
#include <type_traits>

// A generated body calls these unqualified on both sides; ADL picks plgpu:: or hf::.
template <class A, class B>
constexpr auto plmax(const A& a, const B& b) {
    return max(a, b);
}
template <class A, class B>
constexpr auto plmin(const A& a, const B& b) {
    return min(a, b);
}
template <class A>
constexpr auto plmax1(const A& a) {
    return max(a);
}
template <class A>
constexpr auto plmin1(const A& a) {
    return min(a);
}
using hf::cast;
using plgpu::cast;

// `descending` converts to either side's tag.
struct both_descending {
    constexpr operator plgpu::descending_t() const { return {}; }
    constexpr operator hf::descending_t() const { return {}; }
};
inline constexpr both_descending descending;

inline int failures = 0, runs = 0;

// The kernel as the build's variant loads it: plain, with Metal's out-of-bounds checks, or with Metal's safe math.
template <auto K, class Device>
auto load_kernel(const Device& dev) {
#if defined(FUZZ_METAL_CHECKED)
    return dev.template load_checked<K>();
#elif defined(FUZZ_METAL_SAFE)
    return dev.template load<K>({.math = plgpu::metal_runtime::MathMode::safe});
#else
    return dev.template load<K>();
#endif
}

// run(name, device) on each runtime the build's variant covers. The default is every runtime.
template <class Run>
void on_variant_backends(Run run) {
    namespace mr = plgpu::metal_runtime;
#if defined(FUZZ_METAL_CHECKED) || defined(FUZZ_METAL_SAFE)
    run("Metal", plgpu_test::unwrap(mr::Device::create(), "Metal device"));
#elif defined(FUZZ_WEBGPU_PLAIN)
    run("WebGPU (no subgroups)",
        plgpu_test::unwrap(plgpu::webgpu_runtime::Device::create({.subgroups = false}), "WebGPU device"));
#elif defined(FUZZ_HALF)  // WGSL has no half
    run("Metal", plgpu_test::unwrap(mr::Device::create(), "Metal device"));
    run("OpenCL", plgpu_test::unwrap(plgpu::opencl_runtime::Device::create(), "OpenCL device"));
    run("CUDA (emulator)", plgpu_test::unwrap(plgpu::cuda_emu::Device::create(), "CUDA emulator"));
#else
    plgpu_test::on_every_backend([&]<template <auto> class>(const char* name, const auto& dev) {
        run(name, dev);
        return true;
    });
#endif
}

// Element-by-element equality of what the GPU wrote and what the host computed. Prints the first difference.
template <class Got, class Want, class Where>
bool same(const Got& got, const Want& want, Where where) {
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (!(got[i] == want[i])) {
            std::println("MISMATCH {}: got {}, want {}", where(i), got[i], want[i]);
            return false;
        }
    }
    return true;
}
