// Running one test on every runtime: Metal, WebGPU, OpenCL and, when the build links it, the CUDA emulator.
#pragma once

#include "gpu_test.hpp"

#include <plgpu/metal_runtime.hpp>
#include <plgpu/opencl_runtime.hpp>
#include <plgpu/webgpu_runtime.hpp>

#include <optional>
#include <print>
#include <string_view>
#include <utility>
#include <vector>

#ifdef PLGPU_CUDA_EMU_CXX
#include "cuda_emu/runtime.hpp"
#endif

namespace plgpu_test {

// What a test of many kernels on one backend needs. A failed load or dispatch prints FAIL and clears `ok`.
template <template <auto> class KernelT, class Device>
struct Backend {
    const Device& dev;
    const char* name;
    bool ok = true;

    template <class T>
    auto upload(const std::vector<T>& v) const {
        return uploaded(dev, v);
    }
    template <auto K>
    std::optional<KernelT<K>> load() {
        auto k = dev.template load<K>();
        if (!k) {
            std::println("FAIL {} {} load: {}", name, plgpu::kernel_name<K>(), k.error());
            ok = false;
            return std::nullopt;
        }
        return std::move(*k);
    }
    template <class R>
    bool ran(const R& r, std::string_view what) {
        if (!r) std::println("FAIL {} {} dispatch: {}", name, what, r.error());
        ok &= bool(r);
        return bool(r);
    }
    void report(std::string_view what, bool pass, std::string_view detail) {
        std::println("{} {:<7} {:<43} {}", pass ? "ok  " : "FAIL", name, what, detail);
        ok &= pass;
    }
};

// test<KernelT>(backend name, device) on each runtime, KernelT being its kernel type. True if every call returned true.
template <class Test>
bool on_every_backend(Test test) {
    namespace mr = plgpu::metal_runtime;
    namespace wr = plgpu::webgpu_runtime;
    namespace cr = plgpu::opencl_runtime;
    bool ok = test.template operator()<mr::Kernel>("Metal", unwrap(mr::Device::create(), "Metal device"));
    ok &= test.template operator()<wr::Kernel>("WebGPU", unwrap(wr::Device::create(), "WebGPU device"));
    ok &= test.template operator()<cr::Kernel>("OpenCL", unwrap(cr::Device::create(), "OpenCL device"));
#ifdef PLGPU_CUDA_EMU_CXX
    namespace ce = plgpu::cuda_emu;  // the CUDA output, compiled to PTX and run on a CPU emulator
    ok &= test.template operator()<ce::Kernel>("CUDA (emulator)", unwrap(ce::Device::create(), "CUDA emulator"));
#endif
    return ok;
}

}  // namespace plgpu_test
