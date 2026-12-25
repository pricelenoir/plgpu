// plgpu/cuda_runtime.hpp: a minimal CUDA host runtime for NVIDIA GPUs.
//
// Shaped like opencl_runtime.hpp, so the GPU tests that take a Device run on it unchanged: Device::create(), typed
// buffers, upload() / download(), load<K>(), a typed dispatch that takes the kernel's own argument struct, and
// batch() / commit() / wait().
// * The host is plain C++ over two C APIs: the CUDA driver API (<cuda.h>, libcuda, which comes with the driver) runs
//   kernels, and NVRTC (<nvrtc.h>, libnvrtc) compiles the CUDA C++ plgpu generated, at run time. No nvcc. CMake target
//   plgpu_cuda; without CMake, define PLGPU_CUDA_INCLUDE_DIR as the directory of cuda_fp16.h if kernels use half.
// * NVRTC makes PTX, NVIDIA's virtual instruction set, for the newest architecture that both it and the GPU know. The
//   driver compiles PTX to the GPU's own instructions, and takes PTX for older architectures than the GPU's.
// * Kernel arguments are positional: the used members of the argument struct in member order, then the hidden
//   plgpu_count when the kernel has one. Slots don't apply.
// * Everything goes through the context's default stream (a stream is CUDA's queue), so uploads, dispatches and
//   downloads happen in the order they're written. Timing is wall clock.
// * CUDA makes a context current per thread: use a Device, its buffers and its kernels on the thread that created it.
#pragma once

#include <cuda.h>
#include <nvrtc.h>

#include <plgpu/detail/runtime.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace plgpu::cuda_runtime {

namespace detail {

// A CUdeviceptr is an integer: buffers hold it as a pointer, which the host never reads through.
inline CUdeviceptr device_pointer(void* p) { return static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(p)); }

// Queued work may still use what's released here, so wait for it first.
inline void release_memory(void* p) {
    cuCtxSynchronize();
    cuMemFree(device_pointer(p));
}
inline void release_module(CUmodule m) {
    cuCtxSynchronize();
    cuModuleUnload(m);
}
using Memory = plgpu::detail::Owned<void*, release_memory>;
using Module = plgpu::detail::Owned<CUmodule, release_module>;

inline std::string error(std::string_view what, CUresult code) {
    const char* name = nullptr;
    cuGetErrorName(code, &name);
    return std::string(what) + " failed (" + (name ? name : std::to_string(int(code))) + ")";
}

// For failures that leave nothing to return.
inline void check(CUresult code, std::string_view what) {
    if (code == CUDA_SUCCESS) return;
    std::fprintf(stderr, "plgpu: %s\n", error(what, code).c_str());
    std::abort();
}

}  // namespace detail

template <class T>
using TypedBuffer = plgpu::detail::StorageBuffer<T, detail::Memory>;

// A compiled plgpu kernel, and its `<name>_aligned` variant when the source has one.
template <auto K>
class Kernel {
private:
    friend class Device;
    detail::Module module_, aligned_module_;
    CUfunction function_ = nullptr, aligned_function_ = nullptr;  // owned by the modules
};

using DispatchTiming = plgpu::detail::WallClockTiming;

class Device {
public:
    using Backend = plgpu::cuda;  // the language its kernels are compiled to
    using Groups = plgpu::detail::Groups;

    // The first GPU (CUDA_VISIBLE_DEVICES picks another).
    static std::expected<Device, std::string> create() {
        if (CUresult e = cuInit(0); e != CUDA_SUCCESS) return std::unexpected(detail::error("cuInit", e));
        CUdevice device = 0;
        if (CUresult e = cuDeviceGet(&device, 0); e != CUDA_SUCCESS) {
            return std::unexpected(detail::error("cuDeviceGet", e));
        }
        int major = 0, minor = 0;
        cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
        cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
        int count = 0;
        nvrtcGetNumSupportedArchs(&count);
        std::vector<int> architectures(static_cast<std::size_t>(count));
        if (count > 0) nvrtcGetSupportedArchs(architectures.data());
        int best = 0;
        for (int a : architectures) {
            if (a <= major * 10 + minor) best = std::max(best, a);
        }
        if (best == 0) {
            return std::unexpected("this NVRTC can't compile for compute capability " + std::to_string(major) + "." +
                                   std::to_string(minor));
        }
        // The device's primary context, kept for the life of the process: buffers and kernels may outlive the Device.
        CUcontext context = nullptr;
        if (CUresult e = cuDevicePrimaryCtxRetain(&context, device); e != CUDA_SUCCESS) {
            return std::unexpected(detail::error("cuDevicePrimaryCtxRetain", e));
        }
        if (CUresult e = cuCtxSetCurrent(context); e != CUDA_SUCCESS) {
            return std::unexpected(detail::error("cuCtxSetCurrent", e));
        }
        return Device(device, best);
    }

    std::string name() const {
        char n[256] = {};
        cuDeviceGetName(n, sizeof n - 1, device_);
        return n;
    }

    // A zero-filled buffer of `count` elements of T. Allocation failure stops here.
    template <class T>
    TypedBuffer<T> buffer(std::size_t count) const {
        const std::size_t bytes = TypedBuffer<T>::bytes_for(count);
        CUdeviceptr p = 0;
        detail::check(cuMemAlloc(&p, bytes), "allocating a " + std::to_string(bytes) + "-byte CUDA buffer");
        detail::Memory m(reinterpret_cast<void*>(static_cast<std::uintptr_t>(p)));
        detail::check(cuMemsetD8(p, 0, bytes), "zeroing a CUDA buffer");
        return TypedBuffer<T>(std::move(m), count);
    }

    // Copy host data into a buffer. More data than the buffer holds is a programming error.
    template <class T>
    void upload(const TypedBuffer<T>& b, std::span<const T> data) const {
        plgpu::detail::check_upload(data.size(), b.size());
        if (data.empty()) return;
        detail::check(cuMemcpyHtoD(detail::device_pointer(b.native_handle()), data.data(), data.size_bytes()),
                      "CUDA upload");
    }
    template <class T>
    void upload(const TypedBuffer<T>& b, const std::vector<T>& data) const {
        upload(b, std::span<const T>(data));
    }

    // Copy a buffer back to the host (after everything queued before it).
    template <class T>
    std::vector<T> download(const TypedBuffer<T>& b) const {
        std::vector<T> out(b.size());
        if (out.empty()) return out;
        detail::check(cuMemcpyDtoH(out.data(), detail::device_pointer(b.native_handle()), b.size() * sizeof(T)),
                      "CUDA download");
        return out;
    }

    // Compile kernel K's CUDA C++ (generated at build time by plgpu::compile<cuda, K>()).
    template <auto K>
    std::expected<Kernel<K>, std::string> load() const {
        const char* aligned = plgpu::compile_cuda_aligned<K>();
        return load<K>(plgpu::compile<plgpu::cuda, K>(), aligned ? std::string_view(aligned) : std::string_view());
    }

    // Compile K from the given source instead (for experiments; the arguments and entry point name must be K's).
    template <auto K>
    std::expected<Kernel<K>, std::string> load(std::string_view source, std::string_view aligned_source = {}) const {
        Kernel<K> kernel;
        const std::string name(plgpu::kernel_name<K>());
        if (auto e = build(source, name, kernel.module_, kernel.function_); !e) return std::unexpected(e.error());
        if (!aligned_source.empty()) {
            if (auto e = build(aligned_source, name + "_aligned", kernel.aligned_module_, kernel.aligned_function_);
                !e) {
                return std::unexpected(e.error());
            }
        }
        return kernel;
    }

    // Launch kernel K with its argument struct. `count` is threads for an elementwise kernel (plgpu::ctx), programs
    // for a 1-D program kernel.
    template <auto K>
    std::expected<DispatchTiming, std::string> dispatch(const Kernel<K>& kernel, const plgpu::args_of<K>& args,
                                                        std::size_t count, int repeat = 1) const {
        return plgpu::detail::run_repeated(batch(), kernel, args, count, repeat);
    }

    // A program kernel over a 2-D or 3-D grid of programs.
    template <auto K>
        requires(plgpu::detail::kernel_traits<decltype(K)>::threads > 0)
    std::expected<DispatchTiming, std::string> dispatch(const Kernel<K>& kernel, const plgpu::args_of<K>& args,
                                                        Groups groups, int repeat = 1) const {
        return plgpu::detail::run_repeated(batch(), kernel, args, groups, repeat);
    }

    // Many dispatches, one wait. The stream is in order, so each kernel sees the previous one's writes.
    using Batch = plgpu::detail::QueueBatch<Device>;
    Batch batch() const { return Batch(*this); }

private:
    Device(CUdevice device, int architecture) : device_(device), architecture_(architecture) {}

    friend Batch;
    template <auto K>
    std::expected<void, std::string> launch(const Kernel<K>& kernel, const plgpu::args_of<K>& args, Groups groups,
                                            unsigned count) const {
        const bool aligned = kernel.aligned_function_ && plgpu::detail::fits_aligned<K>(args);
        // cuLaunchKernel takes a pointer to each parameter's value; a buffer's value is its device pointer.
        std::array<CUdeviceptr, plgpu::used_params<K>().size()> pointers;
        std::vector<void*> params;
        auto bound = plgpu::detail::bind_arguments<K>(args, [&](const plgpu::HostBinding& h) {
            CUdeviceptr& pointer = pointers[params.size()];
            pointer = detail::device_pointer(h.buffer);
            params.push_back(h.bytes ? const_cast<void*>(h.bytes) : &pointer);
        });
        if (!bound) return bound;
        if constexpr (plgpu::needs_count<K>()) params.push_back(&count);
        constexpr unsigned kThreads = static_cast<unsigned>(plgpu::detail::kGroupThreads<K>);
        const CUresult e =
            cuLaunchKernel(aligned ? kernel.aligned_function_ : kernel.function_, static_cast<unsigned>(groups.x),
                           static_cast<unsigned>(groups.y), static_cast<unsigned>(groups.z), kThreads, 1, 1, 0, nullptr,
                           params.data(), nullptr);
        if (e != CUDA_SUCCESS) return std::unexpected(detail::error("cuLaunchKernel", e));
        return {};
    }
    void flush() const {}  // a launch starts by itself
    std::expected<void, std::string> finish() const {
        if (CUresult e = cuCtxSynchronize(); e != CUDA_SUCCESS) {
            return std::unexpected(detail::error("cuCtxSynchronize", e));
        }
        return {};
    }

    std::expected<void, std::string> build(std::string_view source, const std::string& name, detail::Module& module,
                                           CUfunction& function) const {
        nvrtcProgram program = nullptr;
        if (nvrtcResult e =
                nvrtcCreateProgram(&program, std::string(source).c_str(), (name + ".cu").c_str(), 0, nullptr, nullptr);
            e != NVRTC_SUCCESS) {
            return std::unexpected(std::string("nvrtcCreateProgram failed: ") + nvrtcGetErrorString(e));
        }
        const std::string architecture = "--gpu-architecture=compute_" + std::to_string(architecture_);
        std::vector<const char*> options{architecture.c_str()};
#ifdef PLGPU_CUDA_INCLUDE_DIR
        options.push_back("-I" PLGPU_CUDA_INCLUDE_DIR);  // cuda_fp16.h
#endif
        const nvrtcResult compiled = nvrtcCompileProgram(program, static_cast<int>(options.size()), options.data());
        std::string text;  // the PTX, or the compiler's errors
        std::size_t size = 0;
        if (compiled == NVRTC_SUCCESS) {
            nvrtcGetPTXSize(program, &size);
            text.resize(size);
            nvrtcGetPTX(program, text.data());
        } else {
            nvrtcGetProgramLogSize(program, &size);
            text.resize(size);
            nvrtcGetProgramLog(program, text.data());
        }
        nvrtcDestroyProgram(&program);
        if (compiled != NVRTC_SUCCESS) return std::unexpected("CUDA build of " + name + " failed:\n" + text);

        CUmodule m = nullptr;
        if (CUresult e = cuModuleLoadData(&m, text.c_str()); e != CUDA_SUCCESS) {
            return std::unexpected(detail::error("cuModuleLoadData", e) + " for " + name);
        }
        module = detail::Module(m);
        if (CUresult e = cuModuleGetFunction(&function, m, name.c_str()); e != CUDA_SUCCESS) {
            return std::unexpected(detail::error("cuModuleGetFunction", e) + " for " + name);
        }
        return {};
    }

    CUdevice device_;
    int architecture_;  // what NVRTC compiles for: compute capability 7.5 is 75
};

}  // namespace plgpu::cuda_runtime
