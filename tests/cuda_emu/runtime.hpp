// A Device for plgpu's CUDA output with no NVIDIA GPU: the WebGPU and OpenCL runtimes' API over a CPU emulator, so
// the templated GPU tests run the emitted CUDA unchanged.
//
// load<K>() writes compile<cuda, K>() to a temporary directory and then
//   1. compiles it to PTX with clang's CUDA front end (PLGPU_CUDA_CLANG, if set) and tests/cuda_emu/ptx_shim.cuh:
//      the source must be valid CUDA;
//   2. compiles the same text as host C++ (PLGPU_CUDA_EMU_CXX) with tests/cuda_emu/device.hpp force-included, as a
//      shared library with a launcher, and dlopens it.
// Dispatches run synchronously on the CPU. Test infrastructure, not part of the library: a real CUDA runtime (driver
// API + NVRTC) would have this shape, with cuLaunchKernel in place of the launcher.
#pragma once
#include <dlfcn.h>
#include <unistd.h>  // mkdtemp
#include <plgpu/detail/runtime.hpp>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <fstream>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#ifndef PLGPU_CUDA_EMU_CXX
#error "define PLGPU_CUDA_EMU_CXX (the host C++ compiler) and PLGPU_CUDA_EMU_DIR (tests/cuda_emu)"
#endif
#ifndef PLGPU_CUDA_CLANG
#define PLGPU_CUDA_CLANG ""
#endif

namespace plgpu::cuda_emu {

template <class T>
using TypedBuffer = plgpu::detail::StorageBuffer<T, std::shared_ptr<std::byte>>;

using LaunchFn = void (*)(void**, const unsigned*, unsigned);

template <auto K>
class Kernel {
private:
    friend class Device;
    std::shared_ptr<void> library_, aligned_library_;
    LaunchFn launch_ = nullptr, aligned_launch_ = nullptr;
};

struct DispatchTiming {
    double seconds;  // wall clock on the CPU: meaningless as GPU time
};

namespace detail {
inline std::string read_file(const std::string& path) {
    std::ifstream f(path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}
}  // namespace detail

class Device {
public:
    struct Groups {
        std::size_t x = 1, y = 1, z = 1;
    };

    static std::expected<Device, std::string> create() {
        const char* tmp = std::getenv("TMPDIR");
        std::string dir = std::string(tmp && *tmp ? tmp : "/tmp") + "/plgpu_cuda_emu_XXXXXX";
        if (!mkdtemp(dir.data())) return std::unexpected("cuda_emu: mkdtemp failed for " + dir);
        return Device(std::move(dir));
    }
    std::string name() const { return "CPU emulator of CUDA"; }

    template <class T>
    TypedBuffer<T> buffer(std::size_t count) const {
        constexpr std::align_val_t kAlign{64};
        std::shared_ptr<std::byte> storage(new (kAlign) std::byte[TypedBuffer<T>::bytes_for(count)](),
                                           [](std::byte* p) { ::operator delete[](p, kAlign); });
        return TypedBuffer<T>(std::move(storage), count);
    }
    template <class T>
    void upload(const TypedBuffer<T>& b, std::span<const T> data) const {
        plgpu::detail::check_upload(data.size(), b.size());
        std::memcpy(b.native_handle(), data.data(), data.size_bytes());
    }
    template <class T>
    void upload(const TypedBuffer<T>& b, const std::vector<T>& data) const {
        upload(b, std::span<const T>(data));
    }
    template <class T>
    std::vector<T> download(const TypedBuffer<T>& b) const {
        std::vector<T> out(b.size());
        std::memcpy(out.data(), b.native_handle(), b.size() * sizeof(T));
        return out;
    }

    template <auto K>
    std::expected<Kernel<K>, std::string> load() const {
        const char* aligned = plgpu::compile_cuda_aligned<K>();
        return load<K>(plgpu::compile<plgpu::cuda, K>(), aligned ? std::string_view(aligned) : std::string_view());
    }
    template <auto K>
    std::expected<Kernel<K>, std::string> load(std::string_view source, std::string_view aligned_source = {}) const {
        Kernel<K> kernel;
        const std::string name(plgpu::kernel_name<K>());
        if (auto e = build(source, name, kernel.library_, kernel.launch_); !e) return std::unexpected(e.error());
        if (!aligned_source.empty()) {
            if (auto e = build(aligned_source, name + "_aligned", kernel.aligned_library_, kernel.aligned_launch_);
                !e) {
                return std::unexpected(e.error());
            }
        }
        return kernel;
    }

    template <auto K>
    std::expected<DispatchTiming, std::string> dispatch(const Kernel<K>& kernel, const plgpu::args_of<K>& args,
                                                        std::size_t count, int repeat = 1) const {
        return plgpu::detail::run_repeated(batch(), kernel, args, count, repeat);
    }
    template <auto K>
        requires(plgpu::detail::kernel_traits<decltype(K)>::threads > 0)
    std::expected<DispatchTiming, std::string> dispatch(const Kernel<K>& kernel, const plgpu::args_of<K>& args,
                                                        Groups groups, int repeat = 1) const {
        return plgpu::detail::run_repeated(batch(), kernel, args, groups, repeat);
    }

    // Dispatches run as they're added (in order, as on a GPU queue); commit/wait only report the time.
    class Batch {
    public:
        using Groups = Device::Groups;
        template <auto K>
        std::expected<void, std::string> dispatch(const Kernel<K>& kernel, const plgpu::args_of<K>& args,
                                                  std::size_t count) {
            const std::size_t blocks = std::max<std::size_t>(plgpu::detail::groups_for<K>(count), 1);
            return run_kernel(kernel, args, {blocks, 1, 1}, static_cast<unsigned>(count));
        }
        template <auto K>
            requires(plgpu::detail::kernel_traits<decltype(K)>::threads > 0)
        std::expected<void, std::string> dispatch(const Kernel<K>& kernel, const plgpu::args_of<K>& args,
                                                  Groups groups) {
            return run_kernel(kernel, args, groups, static_cast<unsigned>(groups.x));
        }
        class InFlight {
        public:
            std::expected<DispatchTiming, std::string> wait() {
                return DispatchTiming{std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count()};
            }

        private:
            friend class Batch;
            explicit InFlight(std::chrono::steady_clock::time_point t0) : t0_(t0) {}
            std::chrono::steady_clock::time_point t0_;
        };
        InFlight commit() { return InFlight(t0_); }
        std::expected<DispatchTiming, std::string> run() { return commit().wait(); }

    private:
        friend class Device;
        Batch() : t0_(std::chrono::steady_clock::now()) {}

        template <auto K>
        std::expected<void, std::string> run_kernel(const Kernel<K>& kernel, const plgpu::args_of<K>& args,
                                                    Groups groups, unsigned count) {
            const bool aligned = kernel.aligned_launch_ && plgpu::detail::fits_aligned<K>(args);
            std::array<void*, plgpu::used_params<K>().size()> pointers;  // a buffer parameter's value: its pointer
            std::vector<void*> params;                                   // what each parameter's value is read from
            auto bound = plgpu::detail::bind_arguments<K>(args, [&](const plgpu::HostBinding& h) {
                void*& pointer = pointers[params.size()];
                pointer = h.buffer;
                params.push_back(h.bytes ? const_cast<void*>(h.bytes) : &pointer);
            });
            if (!bound) return bound;
            if constexpr (plgpu::needs_count<K>()) params.push_back(&count);
            const unsigned grid[] = {static_cast<unsigned>(groups.x), static_cast<unsigned>(groups.y),
                                     static_cast<unsigned>(groups.z)};
            (aligned ? kernel.aligned_launch_ : kernel.launch_)(params.data(), grid,
                                                                static_cast<unsigned>(plgpu::detail::kGroupThreads<K>));
            return {};
        }
        std::chrono::steady_clock::time_point t0_;
    };
    Batch batch() const { return Batch(); }

private:
    explicit Device(std::string dir) : dir_(std::move(dir)) {}

    std::expected<void, std::string> build(std::string_view source, const std::string& name,
                                           std::shared_ptr<void>& library, LaunchFn& launch) const {
        const std::string key = name + '\n' + std::string(source);  // tests load the same kernel many times
        if (auto it = cache_->find(key); it != cache_->end()) {
            std::tie(library, launch) = it->second;
            return {};
        }
        const std::string base = dir_ + "/" + name + "_" + std::to_string(++*counter_);
        {
            std::ofstream(base + ".cu") << source;
            std::ofstream(base + "_cpu.cpp") << "#include \"" << base << ".cu\"\n"
                                             << "extern \"C\" void plgpu_emu_launch(void** a, const unsigned* g, "
                                                "unsigned t) { plgpu_emu::launch(&"
                                             << name << ", a, g, t); }\n";
        }
        const std::string clang = PLGPU_CUDA_CLANG;
        if (!clang.empty()) {  // 1. valid CUDA: clang's CUDA front end to PTX
            const std::string cmd = clang +
                                    " -x cuda --cuda-device-only --cuda-gpu-arch=sm_80 -Xclang -target-feature -Xclang "
                                    "+ptx70 -nocudainc -nocudalib -O2 -S -Werror -I " PLGPU_CUDA_EMU_DIR
                                    "/include -include " PLGPU_CUDA_EMU_DIR "/ptx_shim.cuh '" +
                                    base + ".cu' -o '" + base + ".ptx' 2> '" + base + "_ptx.log'";
            if (std::system(cmd.c_str()) != 0) {
                return std::unexpected("clang rejected the CUDA of " + name + " (" + base + ".cu):\n" +
                                       detail::read_file(base + "_ptx.log"));
            }
        }
        // 2. the same text as host C++, with CUDA's execution model emulated
        const std::string cmd = std::string(PLGPU_CUDA_EMU_CXX) +
                                " -std=c++20 -O1 -fPIC -shared -I " PLGPU_CUDA_EMU_DIR "/include -include " +
                                PLGPU_CUDA_EMU_DIR "/device.hpp '" + base + "_cpu.cpp' -o '" + base + ".so' 2> '" +
                                base + "_cpu.log'";
        if (std::system(cmd.c_str()) != 0) {
            return std::unexpected("the host compiler rejected the CUDA of " + name + " (" + base + ".cu):\n" +
                                   detail::read_file(base + "_cpu.log"));
        }
        void* handle = dlopen((base + ".so").c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) return std::unexpected("dlopen failed for " + base + ".so: " + dlerror());
        library = std::shared_ptr<void>(handle, [](void* h) { dlclose(h); });
        launch = reinterpret_cast<LaunchFn>(dlsym(handle, "plgpu_emu_launch"));
        if (!launch) return std::unexpected("no launcher in " + base + ".so");
        (*cache_)[key] = {library, launch};
        return {};
    }

    std::string dir_;
    std::shared_ptr<int> counter_ = std::make_shared<int>(0);
    std::shared_ptr<std::map<std::string, std::pair<std::shared_ptr<void>, LaunchFn>>> cache_ =
        std::make_shared<std::map<std::string, std::pair<std::shared_ptr<void>, LaunchFn>>>();
};

}  // namespace plgpu::cuda_emu
