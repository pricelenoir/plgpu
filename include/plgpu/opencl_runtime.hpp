// plgpu/opencl_runtime.hpp: a minimal OpenCL 1.2 host runtime.
//
// Shaped like webgpu_runtime.hpp, so the GPU tests that take a Device run on it unchanged: Device::create(), typed
// buffers, upload() / download(), load<K>(), a typed dispatch that takes the kernel's own argument struct, and
// batch() / commit() / wait().
// * GCC compiles against the SDK's <OpenCL/opencl.h> (plain C) and links -framework OpenCL: CMake target
//   plgpu_opencl. Apple deprecated OpenCL in macOS 10.14; CL_SILENCE_DEPRECATION hides the warnings.
// * Kernel arguments are positional: the used members of the argument struct in member order (the emitter declares
//   exactly those, by plgpu::used_params' rule), then the hidden plgpu_count when the kernel has one. Slots don't
//   apply.
// * OpenCL 1.2 has no non-uniform work-groups (clEnqueueNDRangeKernel: the global size must be a multiple of the
//   local size), so the global size is rounded up and plgpu_count stops the excess, as in WGSL.
// * One in-order queue: a batch enqueues as it goes, commit() flushes, wait() is clFinish. Timing is wall clock.
#pragma once

#ifndef CL_SILENCE_DEPRECATION
#define CL_SILENCE_DEPRECATION
#endif
#include <OpenCL/opencl.h>

#include <plgpu/detail/runtime.hpp>

#include <algorithm>
#include <chrono>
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

namespace plgpu::opencl_runtime {

namespace detail {

using plgpu::detail::Owned;
using Context = Owned<cl_context, clReleaseContext>;
using Queue = Owned<cl_command_queue, clReleaseCommandQueue>;
using Memory = Owned<cl_mem, clReleaseMemObject>;
using Program = Owned<cl_program, clReleaseProgram>;
using KernelHandle = Owned<cl_kernel, clReleaseKernel>;

inline std::string error(const char* what, cl_int code) {
    return std::string(what) + " failed (" + std::to_string(code) + ")";
}

}  // namespace detail

template <class T>
using TypedBuffer = plgpu::detail::StorageBuffer<T, detail::Memory>;

// A compiled plgpu kernel, and its `<name>_aligned` variant when the source has one.
template <auto K>
class Kernel {
private:
    friend class Device;
    detail::Program program_, aligned_program_;
    detail::KernelHandle kernel_, aligned_kernel_;
};

struct DispatchTiming {
    double seconds;  // wall clock: flush + finish
};

class Device {
public:
    struct Groups {
        std::size_t x = 1, y = 1, z = 1;
    };

    static std::expected<Device, std::string> create() {
        cl_platform_id platform = nullptr;
        cl_uint platforms = 0;
        if (clGetPlatformIDs(1, &platform, &platforms) != CL_SUCCESS || platforms == 0) {
            return std::unexpected("no OpenCL platform");
        }
        cl_device_id device = nullptr;
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr) != CL_SUCCESS) {
            return std::unexpected("no OpenCL GPU device");
        }
        cl_int err = CL_SUCCESS;
        detail::Context context(clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err));
        if (err != CL_SUCCESS) return std::unexpected(detail::error("clCreateContext", err));
        detail::Queue queue(clCreateCommandQueue(context.get(), device, 0, &err));
        if (err != CL_SUCCESS) return std::unexpected(detail::error("clCreateCommandQueue", err));
        return Device(device, std::move(context), std::move(queue));
    }

    std::string name() const {
        char n[256] = {};
        clGetDeviceInfo(device_, CL_DEVICE_NAME, sizeof n - 1, n, nullptr);
        return n;
    }

    // A zero-filled buffer of `count` elements of T. Allocation failure stops here.
    template <class T>
    TypedBuffer<T> buffer(std::size_t count) const {
        const std::size_t bytes = TypedBuffer<T>::bytes_for(count);
        cl_int err = CL_SUCCESS;
        detail::Memory m(clCreateBuffer(context_.get(), CL_MEM_READ_WRITE, bytes, nullptr, &err));
        if (err == CL_SUCCESS) {
            const std::vector<unsigned char> zeros(bytes);
            err = clEnqueueWriteBuffer(queue_.get(), m.get(), CL_TRUE, 0, bytes, zeros.data(), 0, nullptr, nullptr);
        }
        if (err != CL_SUCCESS) {
            std::fprintf(stderr, "plgpu: allocating a %zu-byte OpenCL buffer failed (%d)\n", bytes, err);
            std::abort();
        }
        return TypedBuffer<T>(std::move(m), count);
    }

    // Copy host data into a buffer. More data than the buffer holds is a programming error.
    template <class T>
    void upload(const TypedBuffer<T>& b, std::span<const T> data) const {
        plgpu::detail::check_upload(data.size(), b.size());
        if (data.empty()) return;  // OpenCL rejects a write of 0 bytes
        const cl_int err = clEnqueueWriteBuffer(queue_.get(), static_cast<cl_mem>(b.native_handle()), CL_TRUE, 0,
                                                data.size_bytes(), data.data(), 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            std::fprintf(stderr, "plgpu: OpenCL upload failed (%d)\n", err);
            std::abort();
        }
    }
    template <class T>
    void upload(const TypedBuffer<T>& b, const std::vector<T>& data) const {
        upload(b, std::span<const T>(data));
    }

    // Copy a buffer back to the host (after everything queued before it).
    template <class T>
    std::vector<T> download(const TypedBuffer<T>& b) const {
        std::vector<T> out(b.size());
        if (out.empty()) return out;  // OpenCL rejects a read of 0 bytes
        const cl_int err = clEnqueueReadBuffer(queue_.get(), static_cast<cl_mem>(b.native_handle()), CL_TRUE, 0,
                                               b.size() * sizeof(T), out.data(), 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {  // zeros would look like a result
            std::fprintf(stderr, "plgpu: OpenCL download failed (%d)\n", err);
            std::abort();
        }
        return out;
    }

    // Build kernel K's OpenCL C (generated at build time by plgpu::compile<opencl, K>()).
    template <auto K>
    std::expected<Kernel<K>, std::string> load() const {
        const char* aligned = plgpu::compile_opencl_aligned<K>();
        return load<K>(plgpu::compile<plgpu::opencl, K>(), aligned ? std::string_view(aligned) : std::string_view());
    }

    // Build K from the given source instead (for experiments; the arguments and entry point name must be K's).
    template <auto K>
    std::expected<Kernel<K>, std::string> load(std::string_view source, std::string_view aligned_source = {}) const {
        Kernel<K> kernel;
        const std::string name(plgpu::kernel_name<K>());
        if (auto e = build(source, name, kernel.program_, kernel.kernel_); !e) return std::unexpected(e.error());
        if (!aligned_source.empty()) {
            if (auto e = build(aligned_source, name + "_aligned", kernel.aligned_program_, kernel.aligned_kernel_);
                !e) {
                return std::unexpected(e.error());
            }
        }
        // The device may allow fewer threads per work-group than K's program has (256 on the M1 Pro).
        constexpr std::size_t kThreads = plgpu::detail::kGroupThreads<K>;
        std::size_t most = 0;
        clGetKernelWorkGroupInfo(kernel.kernel_.get(), device_, CL_KERNEL_WORK_GROUP_SIZE, sizeof most, &most, nullptr);
        if (most < kThreads) {
            return std::unexpected(name + " needs " + std::to_string(kThreads) +
                                   " threads per work-group; this OpenCL device allows " + std::to_string(most));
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

    // Many dispatches, one flush. The queue is in order, so each kernel sees the previous one's writes.
    class Batch {
    public:
        using Groups = Device::Groups;
        template <auto K>
        std::expected<void, std::string> dispatch(const Kernel<K>& kernel, const plgpu::args_of<K>& args,
                                                  std::size_t count) {
            const std::size_t groups = std::max<std::size_t>(plgpu::detail::groups_for<K>(count), 1);
            return enqueue(kernel, args, {groups, 1, 1}, static_cast<cl_uint>(count));
        }
        template <auto K>
            requires(plgpu::detail::kernel_traits<decltype(K)>::threads > 0)
        std::expected<void, std::string> dispatch(const Kernel<K>& kernel, const plgpu::args_of<K>& args,
                                                  Groups groups) {
            return enqueue(kernel, args, groups, static_cast<cl_uint>(groups.x));
        }

        // A flushed batch the CPU hasn't waited for yet.
        class InFlight {
        public:
            std::expected<DispatchTiming, std::string> wait() {
                const cl_int err = clFinish(dev_->queue_.get());
                waited_ = true;
                if (err != CL_SUCCESS) return std::unexpected(detail::error("clFinish", err));
                return DispatchTiming{std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count()};
            }
            InFlight(InFlight&& o) noexcept : dev_(o.dev_), t0_(o.t0_), waited_(std::exchange(o.waited_, true)) {}
            InFlight& operator=(InFlight&&) = delete;
            ~InFlight() {
                if (!waited_) clFinish(dev_->queue_.get());
            }

        private:
            friend class Batch;
            InFlight(const Device* dev, std::chrono::steady_clock::time_point t0) : dev_(dev), t0_(t0) {}
            const Device* dev_;
            std::chrono::steady_clock::time_point t0_;
            bool waited_ = false;
        };

        InFlight commit() {
            clFlush(dev_->queue_.get());
            return InFlight(dev_, t0_);
        }
        std::expected<DispatchTiming, std::string> run() { return commit().wait(); }

    private:
        friend class Device;
        explicit Batch(const Device& dev) : dev_(&dev), t0_(std::chrono::steady_clock::now()) {}

        template <auto K>
        std::expected<void, std::string> enqueue(const Kernel<K>& kernel, const plgpu::args_of<K>& args, Groups groups,
                                                 cl_uint count) {
            const bool aligned = kernel.aligned_kernel_ && plgpu::detail::fits_aligned<K>(args);
            cl_kernel k = (aligned ? kernel.aligned_kernel_ : kernel.kernel_).get();
            cl_uint index = 0;
            std::string failed;
            auto bound = plgpu::detail::bind_arguments<K>(args, [&](const plgpu::HostBinding& h) {
                cl_mem m = static_cast<cl_mem>(h.buffer);
                const cl_int err =
                    h.bytes ? clSetKernelArg(k, index, h.size, h.bytes) : clSetKernelArg(k, index, sizeof m, &m);
                if (err != CL_SUCCESS)
                    failed = detail::error("clSetKernelArg", err) + " for `" + std::string(h.name) + "`";
                ++index;
            });
            if (!bound) return bound;
            if (!failed.empty()) return std::unexpected(std::move(failed));
            if constexpr (plgpu::needs_count<K>()) {
                if (cl_int err = clSetKernelArg(k, index, sizeof count, &count); err != CL_SUCCESS) {
                    return std::unexpected(detail::error("clSetKernelArg (plgpu_count)", err));
                }
            }
            constexpr std::size_t kThreads = plgpu::detail::kGroupThreads<K>;
            const std::size_t global[3] = {groups.x * kThreads, groups.y, groups.z}, local[3] = {kThreads, 1, 1};
            const cl_int err =
                clEnqueueNDRangeKernel(dev_->queue_.get(), k, 3, nullptr, global, local, 0, nullptr, nullptr);
            if (err != CL_SUCCESS) return std::unexpected(detail::error("clEnqueueNDRangeKernel", err));
            return {};
        }
        const Device* dev_;
        std::chrono::steady_clock::time_point t0_;
    };
    Batch batch() const { return Batch(*this); }

private:
    Device(cl_device_id d, detail::Context c, detail::Queue q)
        : device_(d), context_(std::move(c)), queue_(std::move(q)) {}

    std::expected<void, std::string> build(std::string_view source, const std::string& name, detail::Program& program,
                                           detail::KernelHandle& kernel) const {
        const char* text = source.data();
        const std::size_t length = source.size();
        cl_int err = CL_SUCCESS;
        program = detail::Program(clCreateProgramWithSource(context_.get(), 1, &text, &length, &err));
        if (err != CL_SUCCESS) return std::unexpected(detail::error("clCreateProgramWithSource", err));
        if (clBuildProgram(program.get(), 1, &device_, "-cl-std=CL1.2", nullptr, nullptr) != CL_SUCCESS) {
            std::size_t size = 0;
            clGetProgramBuildInfo(program.get(), device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
            std::string log(size, '\0');
            clGetProgramBuildInfo(program.get(), device_, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr);
            return std::unexpected("OpenCL C build of " + name + " failed:\n" + log);
        }
        kernel = detail::KernelHandle(clCreateKernel(program.get(), name.c_str(), &err));
        if (err != CL_SUCCESS) return std::unexpected(detail::error("clCreateKernel", err) + " for " + name);
        return {};
    }

    cl_device_id device_;
    detail::Context context_;
    detail::Queue queue_;
};

}  // namespace plgpu::opencl_runtime
