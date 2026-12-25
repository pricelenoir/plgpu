// plgpu/metal_runtime.hpp: a minimal Metal host runtime in plain C++.
//
// What this does: create the GPU device, compile MSL source into a pipeline, allocate buffers, dispatch a kernel,
// wait for it, and report how long the GPU took.
//
// How: Metal's API is Objective-C, and GCC can't compile Objective-C against Apple's SDK. But every Objective-C
// method call `[obj doThing:x]` is, underneath, a C call: `objc_msgSend(obj, sel_registerName("doThing:"), x)`.
// That runtime API is plain C (<objc/message.h>), so we call it directly from C++. Apple's metal-cpp works the same
// way; this header carries only the ~15 calls plgpu needs.
//
// The cost of doing it this way: the calls are untyped. A misspelled selector, or a wrong argument type, is a
// runtime failure, not a compile error. Every selector here is copied from the SDK header that declares it (named
// next to each call) and exercised by the GPU tests.
//
// ---- GPU fundamentals used below (Metal terms) ---------------------------------------------------------------
// * Device (MTLDevice): the GPU. On Apple Silicon, CPU and GPU share one physical memory ("unified memory").
// * Buffer (MTLBuffer): a block of memory the GPU can read and write. With StorageModeShared, the CPU sees the same
//   bytes through `contents()`, with no copy. We write inputs there, dispatch, then read outputs there.
// * Library / function / pipeline: MSL source compiles (in the OS's Metal compiler, at runtime) into a library of
//   functions. A *compute pipeline state* is one kernel function compiled down to GPU machine code and ready to
//   launch. Compiling is slow (milliseconds), so you make the pipeline once and dispatch it many times.
// * Command queue -> command buffer -> compute encoder: the GPU runs work asynchronously. You *record* commands
//   into a command buffer (through an encoder), then `commit` it to the queue. The GPU runs it later, and
//   `waitUntilCompleted` blocks the CPU until the GPU has finished.
// * Dispatch, threads, threadgroups: a dispatch launches a *grid* of threads, all running the same kernel
//   function. Each thread finds its own index via `[[thread_position_in_grid]]` in MSL. Threads are batched into
//   *threadgroups* (up to 1024 threads on M1), which run together on one GPU core and can share fast threadgroup
//   memory. Inside a threadgroup, the hardware runs threads in lockstep batches of 32, called *simdgroups*.
//   An elementwise kernel uses no sharing, so the threadgroup size only has to be a multiple of 32 that keeps
//   the cores busy.
// * Binding: a kernel parameter `device float* act [[buffer(0)]]` reads whatever the host bound at slot 0 with
//   `setBuffer:offset:atIndex:0`. Small scalars (`constant int& n [[buffer(2)]]`) can be copied in directly with
//   `setBytes:length:atIndex:`, without making a buffer.
#pragma once

#include <plgpu/detail/runtime.hpp>

#include <objc/message.h>
#include <objc/runtime.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Exported by Metal.framework as a plain C function (Metal/MTLDevice.h).
extern "C" void* MTLCreateSystemDefaultDevice();

namespace plgpu::metal_runtime {

namespace detail {

// Send an Objective-C message: `send<R>(obj, "sel:with:", a, b)` is `[obj sel:a with:b]` returning R.
// objc_msgSend must be cast to the exact function type of the method, or arguments are passed wrongly. On arm64
// one objc_msgSend handles struct returns and double returns alike, so no _stret/_fpret variants are needed.
template <class R = void*, class... A>
R send(void* obj, const char* selector, A... args) {
    using Fn = R (*)(void*, SEL, A...);
    return reinterpret_cast<Fn>(objc_msgSend)(obj, sel_registerName(selector), args...);
}

inline void* objc_class(const char* name) { return reinterpret_cast<void*>(objc_getClass(name)); }

// Same layout as MTLSize (Metal/MTLTypes.h): three NSUIntegers.
struct MtlSize {
    unsigned long width, height, depth;
};

// Values from the SDK headers.
inline constexpr unsigned long kUtf8Encoding = 4;            // NSUTF8StringEncoding (Foundation/NSString.h)
inline constexpr unsigned long kStorageModeShared = 0;       // MTLResourceStorageModeShared (Metal/MTLResource.h)
inline constexpr unsigned long kCommandBufferCompleted = 4;  // MTLCommandBufferStatusCompleted (MTLCommandBuffer.h)

inline void release(void* obj) { send<void>(obj, "release"); }

}  // namespace detail

// Owns one Objective-C object reference and releases it on destruction.
// Objects returned by `alloc`/`new…`/`copy` belong to the caller (Cocoa's ownership rule), so we wrap those.
// Objects returned by other methods are "autoreleased": a surrounding AutoreleasePool frees them.
using Owned = plgpu::detail::Owned<void*, detail::release>;

// Frees autoreleased objects created while it's alive (Foundation/NSAutoreleasePool.h).
class AutoreleasePool {
public:
    AutoreleasePool() : pool_(detail::send(detail::send(detail::objc_class("NSAutoreleasePool"), "alloc"), "init")) {}
    ~AutoreleasePool() { detail::send<void>(pool_, "drain"); }
    AutoreleasePool(const AutoreleasePool&) = delete;
    AutoreleasePool& operator=(const AutoreleasePool&) = delete;

private:
    void* pool_;
};

namespace detail {

inline Owned ns_string(std::string_view s) {
    void* str = send(objc_class("NSString"), "alloc");
    return Owned(send(str, "initWithBytes:length:encoding:", static_cast<const void*>(s.data()),
                      static_cast<unsigned long>(s.size()), kUtf8Encoding));
}

inline std::string to_string(void* ns_string) {
    if (!ns_string) return {};
    const char* utf8 = send<const char*>(ns_string, "UTF8String");
    return utf8 ? std::string(utf8) : std::string();
}

inline std::string describe(void* ns_error) {
    return ns_error ? to_string(send(ns_error, "localizedDescription")) : std::string("unknown error");
}

}  // namespace detail

// A GPU buffer in shared storage: the CPU reads and writes it through `data()`, and the GPU sees the same memory.
class Buffer {
public:
    void* handle() const { return obj_.get(); }
    std::size_t bytes() const { return bytes_; }
    template <class T>
    std::span<T> as() const {
        return {static_cast<T*>(contents_), bytes_ / sizeof(T)};
    }

private:
    friend class Device;
    Buffer(Owned obj, std::size_t bytes)
        : obj_(std::move(obj)), contents_(detail::send(obj_.get(), "contents")), bytes_(bytes) {}
    Owned obj_;
    void* contents_;
    std::size_t bytes_;
};

// A Buffer of `size()` elements of T. It's what binds to a kernel's plgpu::in<T> / out<T> argument (it satisfies
// plgpu::buffer_of<TypedBuffer<T>, T>), so the element types are checked at compile time.
template <class T>
class TypedBuffer : public Buffer {
public:
    using value_type = T;
    void* native_handle() const { return handle(); }
    std::size_t size() const { return bytes() / sizeof(T); }
    std::span<T> span() const { return as<T>(); }

private:
    friend class Device;
    explicit TypedBuffer(Buffer b) : Buffer(std::move(b)) {}
};

// One compiled kernel, ready to dispatch.
class Pipeline {
public:
    void* handle() const { return pso_.get(); }
    // The most threads one threadgroup can have for this kernel (MTLComputePipeline.h). It depends on the kernel's
    // register use, up to 1024 on M1.
    std::size_t max_threads_per_threadgroup() const {
        return detail::send<unsigned long>(pso_.get(), "maxTotalThreadsPerThreadgroup");
    }

private:
    friend class Device;
    explicit Pipeline(Owned pso) : pso_(std::move(pso)) {}
    Owned pso_;
};

// A plgpu kernel compiled for this device. Dispatching it takes exactly its argument struct. Checked: loaded by
// Device::load_checked; a compile-time property, so an unchecked kernel's dispatch never instantiates the checked path
// (it cost 0.21 s of build time per TU as a runtime branch).
template <auto K, bool Checked = false>
class Kernel {
public:
    const Pipeline& pipeline() const { return pipeline_; }
    // The _aligned specialization, if the kernel has one.
    const Pipeline* aligned() const { return aligned_ ? &*aligned_ : nullptr; }
    // A checked kernel's fault word (Device::load_checked), or null.
    const Buffer* fault() const { return fault_ ? &*fault_ : nullptr; }

private:
    friend class Device;
    Kernel(Pipeline p, std::optional<Pipeline> aligned) : pipeline_(std::move(p)), aligned_(std::move(aligned)) {}
    Pipeline pipeline_;
    std::optional<Pipeline> aligned_;
    std::optional<Buffer> fault_;
};

// One kernel argument. It's bound at `slot`, or, if that's kPositional, at its position in the bindings list.
struct Binding {
    static constexpr std::size_t kPositional = ~std::size_t{0};
    void* buffer = nullptr;       // an MTLBuffer, or
    const void* bytes = nullptr;  // a small value copied into the command (setBytes, limit 4 KB)
    std::size_t size = 0;
    std::size_t slot = kPositional;

    static Binding of(const Buffer& b, std::size_t slot = kPositional) { return {b.handle(), nullptr, 0, slot}; }
    static Binding of_native(void* mtl_buffer, std::size_t slot) { return {mtl_buffer, nullptr, 0, slot}; }
    template <class T>
    static Binding value(const T& v, std::size_t slot = kPositional) {
        return {nullptr, &v, sizeof(T), slot};
    }
};

// Math mode for the Metal compiler (MTLLibrary.h, MTLMathMode). The default is fast: it may reassociate
// floating-point math, uses faster, less precise versions of functions like exp, and may skip a rounding to half:
// float(half(a * b)) with half a and b can keep the float product. Use safe when that rounding matters.
enum class MathMode : long { safe = 0, relaxed = 1, fast = 2 };

struct CompileOptions {
    MathMode math = MathMode::fast;
};

struct DispatchTiming {
    double gpu_seconds;  // GPUEndTime - GPUStartTime for the whole command buffer
};

class Device {
public:
    using Backend = plgpu::metal;  // the language its kernels are compiled to
    // A grid of threadgroups (programs): x, y, z counts.
    struct Groups {
        std::size_t x = 1, y = 1, z = 1;
    };

    static std::expected<Device, std::string> create() {
        Owned device(MTLCreateSystemDefaultDevice());
        if (!device) return std::unexpected("MTLCreateSystemDefaultDevice returned nil (no Metal GPU?)");
        Owned queue(detail::send(device.get(), "newCommandQueue"));  // MTLDevice.h
        if (!queue) return std::unexpected("newCommandQueue failed");
        return Device(std::move(device), std::move(queue));
    }

    std::string name() const {
        AutoreleasePool pool;
        return detail::to_string(detail::send(device_.get(), "name"));
    }

    // A zero-filled buffer in shared storage (MTLDevice.h newBufferWithLength:options:).
    // Allocation failure is a programming error (a shape too big for the device), not a recoverable one: it stops here
    // with the size, rather than as a crash on the first write through a null span.
    // An empty buffer (gemv<f32>'s unused scales) is fine: Metal returns nil for length 0, so it gets 1 byte, and
    // size() still reports 0.
    Buffer buffer(std::size_t bytes) const {
        Owned b(detail::send(device_.get(), "newBufferWithLength:options:",
                             static_cast<unsigned long>(std::max<std::size_t>(bytes, 1)), detail::kStorageModeShared));
        if (!b) {
            std::fprintf(stderr, "plgpu: Metal couldn't allocate a %zu-byte buffer\n", bytes);
            std::abort();
        }
        return Buffer(std::move(b), bytes);
    }

    // A zero-filled buffer of `count` elements of T, for binding to plgpu::in<T> / out<T> arguments.
    template <class T>
    TypedBuffer<T> buffer(std::size_t count) const {
        return TypedBuffer<T>(buffer(count * sizeof(T)));
    }

    // Copy host data into a buffer, and a buffer back to the host: WebGPU's Device has the same two, so code over
    // either runtime moves data one way. Shared storage makes both a memcpy. More data than the buffer holds stops
    // here. Call them only while no submitted work uses the buffer.
    template <class T>
    void upload(const TypedBuffer<T>& b, std::span<const T> data) const {
        plgpu::detail::check_upload(data.size(), b.size());
        std::copy(data.begin(), data.end(), b.span().begin());
    }
    template <class T>
    void upload(const TypedBuffer<T>& b, const std::vector<T>& data) const {
        upload(b, std::span<const T>(data));
    }
    template <class T>
    std::vector<T> download(const TypedBuffer<T>& b) const {
        return {b.span().begin(), b.span().end()};
    }

    // Compile plgpu kernel K: its MSL was generated at build time by plgpu::compile<metal, K>(), and its entry
    // point is the C++ function's name.
    template <auto K>
    std::expected<Kernel<K>, std::string> load(CompileOptions options = {}) const {
        AutoreleasePool pool;                                            // library()'s NSError is autoreleased
        auto lib = library(plgpu::compile<plgpu::metal, K>(), options);  // one MSL compile for both entry points
        if (!lib) return std::unexpected(lib.error());
        auto p = pipeline_from(*lib, plgpu::kernel_name<K>());
        if (!p) return std::unexpected(p.error());
        std::optional<Pipeline> aligned;
        if constexpr (plgpu::has_aligned_variant<K>()) {
            auto a = pipeline_from(*lib, std::string(plgpu::kernel_name<K>()) + "_aligned");
            if (!a) return std::unexpected(a.error());
            aligned = std::move(*a);
        }
        return Kernel<K>(std::move(*p), std::move(aligned));
    }

    // Kernel K with every buffer access bounds-checked: a debugging mode. An out-of-bounds access is skipped (a write)
    // or reads 0, and dispatch / InFlight::wait fail with
    // "<kernel>: out-of-bounds write to `y`". It uses buffer slots 29 and 30.
    template <auto K>
    std::expected<Kernel<K, true>, std::string> load_checked(CompileOptions options = {}) const {
        static_assert(std::ranges::max(plgpu::slot_table<plgpu::args_of<K>>()) < 29,
                      "plgpu: checked mode needs buffer slots 29 and 30 free");
        auto p = pipeline(plgpu::compile<plgpu::metal_checked, K>(), plgpu::kernel_name<K>(), options);
        if (!p) return std::unexpected(p.error());
        Kernel<K, true> kernel(std::move(*p), std::nullopt);
        kernel.fault_ = buffer(sizeof(unsigned));
        return kernel;
    }

    // Launch kernel K with `args`, its own argument struct, filled in on the host:
    //     dev.dispatch(k, {.act = act, .gate_up = gate_up, .n = 4, .inter = 3072}, count);
    // `count` is in the kernel's own unit: threads for an elementwise kernel (plgpu::ctx), programs (threadgroups
    // of T threads) for a plgpu::program<T> kernel.
    // Each member binds at the slot the shader was emitted with (plgpu::host_bindings, one shared slot table).
    // A typed dispatch is a one-kernel Batch: bound once, then dispatched `repeat` times back to back.
    template <auto K, bool C>
    std::expected<DispatchTiming, std::string> dispatch(const Kernel<K, C>& kernel, const plgpu::args_of<K>& args,
                                                        std::size_t count, int repeat = 1) const {
        Batch b = batch();
        if (auto e = b.dispatch_n(kernel, args, count, repeat); !e) return std::unexpected(e.error());
        return b.run();
    }

    // A program kernel over a 2-D or 3-D grid of programs: program_id(0..2) ranges over groups.x, .y, .z.
    template <auto K, bool C>
        requires(plgpu::detail::kernel_traits<decltype(K)>::threads > 0)
    std::expected<DispatchTiming, std::string> dispatch(const Kernel<K, C>& kernel, const plgpu::args_of<K>& args,
                                                        Groups groups, int repeat = 1) const {
        Batch b = batch();
        if (auto e = b.dispatch_n(kernel, args, groups, repeat); !e) return std::unexpected(e.error());
        return b.run();
    }

    // A checked kernel's fault word to read after the GPU finishes, and how to describe it.
    struct Check {
        Owned buffer;    // the fault word's MTLBuffer, retained (NSObject `retain`)
        unsigned* bits;  // its contents
        std::string (*take)(unsigned* bits);
    };
    static constexpr std::size_t kLengthsSlot = 29, kFaultSlot = 30;

    // Many dispatches, one submission: `auto b = dev.batch(); b.dispatch(k1, args1, n); ...; b.run();` All dispatches
    // go into one serial compute encoder, so each sees the previous ones' writes (MTLDispatchTypeSerial, the default
    // for computeCommandEncoder, Metal/MTLCommandBuffer.h), and the CPU waits once instead of per kernel.
    class Batch {
    public:
        using Groups = Device::Groups;
        Batch(const Batch&) = delete;
        Batch& operator=(const Batch&) = delete;

        // Ends an uncommitted batch's encoder (e.g. after a dispatch error), as Metal expects before release.
        ~Batch() {
            if (enc_) detail::send<void>(enc_, "endEncoding");
        }

        template <auto K, bool C>
        std::expected<void, std::string> dispatch(const Kernel<K, C>& kernel, const plgpu::args_of<K>& args,
                                                  std::size_t count) {
            return dispatch_n(kernel, args, count, 1);
        }

        template <auto K, bool C>
            requires(plgpu::detail::kernel_traits<decltype(K)>::threads > 0)
        std::expected<void, std::string> dispatch(const Kernel<K, C>& kernel, const plgpu::args_of<K>& args,
                                                  Groups groups) {
            return dispatch_n(kernel, args, groups, 1);
        }

        // A committed batch the CPU hasn't waited for yet. It holds its own reference to the command buffer (NSObject's
        // `retain`, objc/NSObject.h), so the buffer outlives the Batch and its autorelease pool.
        class InFlight {
        public:
            // Block until the GPU has finished this batch. GPU time covers the whole batch.
            std::expected<DispatchTiming, std::string> wait() {
                detail::send<void>(cmd_.get(), "waitUntilCompleted");
                if (detail::send<unsigned long>(cmd_.get(), "status") != detail::kCommandBufferCompleted) {
                    return std::unexpected("command buffer failed: " +
                                           detail::describe(detail::send(cmd_.get(), "error")));
                }
                for (const Check& c : checks_) {  // checked kernels
                    if (std::string fault = c.take(c.bits); !fault.empty()) return std::unexpected(std::move(fault));
                }
                return DispatchTiming{detail::send<double>(cmd_.get(), "GPUEndTime") -
                                      detail::send<double>(cmd_.get(), "GPUStartTime")};
            }

        private:
            friend class Batch;
            InFlight(void* retained, std::vector<Check> checks) : cmd_(retained), checks_(std::move(checks)) {}
            Owned cmd_;
            std::vector<Check> checks_;
        };

        // Submit without waiting. Command buffers on one queue run in commit order, and Metal tracks hazards on buffers
        // by default, so a later batch sees this one's writes.
        InFlight commit() {
            detail::send<void>(enc_, "endEncoding");
            enc_ = nullptr;
            void* retained = detail::send(cmd_, "retain");
            detail::send<void>(cmd_, "commit");
            return InFlight(retained, std::move(checks_));
        }

        // Commit and wait.
        std::expected<DispatchTiming, std::string> run() { return commit().wait(); }

    private:
        friend class Device;
        explicit Batch(const Device& dev)
            : cmd_(detail::send(dev.queue_.get(), "commandBuffer")),
              enc_(detail::send(cmd_, "computeCommandEncoder")) {}

        // Bind kernel K once and dispatch it `repeat` times. `grid` is a thread count for an elementwise kernel
        // (plgpu::ctx), or programs (a count or Groups) for a program kernel.
        template <auto K, bool C, class Grid>
        std::expected<void, std::string> dispatch_n(const Kernel<K, C>& kernel, const plgpu::args_of<K>& args,
                                                    Grid grid, int repeat) {
            auto bindings = Device::bind(kernel, args);
            if (!bindings) return std::unexpected(bindings.error());
            constexpr int kThreads = plgpu::detail::kernel_traits<decltype(K)>::threads;
            if constexpr (kThreads == 0) {
                const Pipeline& pso = kernel.pipeline();
                const std::size_t tg = std::min<std::size_t>(256, pso.max_threads_per_threadgroup());
                encode_checked(kernel, args, pso, *bindings);
                for (int i = 0; i < repeat; ++i) {
                    detail::send<void>(enc_, "dispatchThreads:threadsPerThreadgroup:", detail::MtlSize{grid, 1, 1},
                                       detail::MtlSize{tg, 1, 1});
                }
            } else {
                const Groups groups = [&] {
                    if constexpr (std::same_as<Grid, Groups>) {
                        return grid;
                    } else {
                        return Groups{grid, 1, 1};
                    }
                }();
                const Pipeline& pso =
                    kernel.aligned() && plgpu::detail::fits_aligned<K>(args) ? *kernel.aligned() : kernel.pipeline();
                if (static_cast<std::size_t>(kThreads) > pso.max_threads_per_threadgroup()) {
                    return std::unexpected(
                        "the kernel's thread count exceeds this pipeline's maxTotalThreadsPerThreadgroup");
                }
                encode_checked(kernel, args, pso, *bindings);
                for (int i = 0; i < repeat; ++i) {
                    detail::send<void>(enc_, "dispatchThreadgroups:threadsPerThreadgroup:",
                                       detail::MtlSize{groups.x, groups.y, groups.z},
                                       detail::MtlSize{static_cast<std::size_t>(kThreads), 1, 1});
                }
            }
            return {};
        }

        // A checked kernel also binds its buffers' lengths and fault word; wait() reads the word.
        template <auto K, bool C>
        void encode_checked(const Kernel<K, C>& kernel, const plgpu::args_of<K>& args, const Pipeline& pso,
                            std::span<const Binding> bindings) {
            if constexpr (!C) {
                encode(pso, bindings);
            } else {
                const auto lengths = Device::buffer_lengths(args);
                encode(pso, Device::with_checks(bindings, lengths, *kernel.fault()));
                // A retained reference: the fault word outlives the Kernel, which may move or die before wait().
                const Buffer& fault = *kernel.fault();
                checks_.push_back({Owned(detail::send(fault.handle(), "retain")), fault.as<unsigned>().data(),
                                   &Device::take_fault<K>});
            }
        }

        void encode(const Pipeline& pso, std::span<const Binding> bindings) {
            detail::send<void>(enc_, "setComputePipelineState:", pso.handle());
            Device::encode_bindings(enc_, bindings);
        }

        AutoreleasePool pool_;  // first member: alive before the autoreleased command buffer and encoder below
        void* cmd_;
        void* enc_;
        std::vector<Check> checks_;
    };
    Batch batch() const { return Batch(*this); }

    // Passing a different kernel's argument struct is a compile error with a message, not an overload-resolution dump.
    template <auto K, bool C, class Other>
        requires(!std::same_as<std::remove_cvref_t<Other>, plgpu::args_of<K>>)
    std::expected<DispatchTiming, std::string> dispatch(const Kernel<K, C>&, const Other&, std::size_t, int = 1) const =
        delete ("plgpu: these arguments aren't this kernel's argument struct (plgpu::args_of<K>)");

    // Compile MSL source and make a pipeline for one of its kernel functions.
    std::expected<Pipeline, std::string> pipeline(std::string_view msl, std::string_view entry,
                                                  CompileOptions options = {}) const {
        AutoreleasePool pool;  // the NSError objects below are autoreleased
        auto lib = library(msl, options);
        if (!lib) return std::unexpected(lib.error());
        return pipeline_from(*lib, entry);
    }

    // Launch `threads` threads of `pipeline`, `repeat` times back to back in one command buffer, and wait.
    // Bindings go to slots 0, 1, 2, ... in order.
    //
    // dispatchThreads lets the grid size be any number, not just a multiple of the threadgroup size: the hardware
    // trims the last threadgroup. Apple GPUs from family 4 on support this ("nonuniform threadgroup size" in Apple's
    // Metal feature set tables), and the M1 is Apple family 7. So kernels don't need an `if (gid >= n) return;`
    // guard for the grid tail.
    std::expected<DispatchTiming, std::string> dispatch(const Pipeline& pipeline, std::span<const Binding> bindings,
                                                        std::size_t threads, int repeat = 1) const {
        // 256 threads per threadgroup (8 simdgroups) is a common choice for elementwise kernels: enough threads per
        // core to hide memory latency, and well under the 1024 limit.
        const std::size_t tg = std::min<std::size_t>(256, pipeline.max_threads_per_threadgroup());
        return run(pipeline, bindings, repeat, [&](void* enc) {
            detail::send<void>(enc, "dispatchThreads:threadsPerThreadgroup:",  // MTLComputeCommandEncoder.h
                               detail::MtlSize{threads, 1, 1}, detail::MtlSize{tg, 1, 1});
        });
    }

    // Launch a grid of `groups` threadgroups, each `threads_per_group` threads (1-D), and wait.
    // Tile kernels think in threadgroups: each threadgroup owns one output tile and finds it with
    // [[threadgroup_position_in_grid]]; its threads cooperate through threadgroup memory.
    std::expected<DispatchTiming, std::string> dispatch_groups(const Pipeline& pipeline,
                                                               std::span<const Binding> bindings, Groups groups,
                                                               std::size_t threads_per_group, int repeat = 1) const {
        if (threads_per_group > pipeline.max_threads_per_threadgroup()) {
            return std::unexpected("threads_per_group exceeds this pipeline's maxTotalThreadsPerThreadgroup");
        }
        return run(pipeline, bindings, repeat, [&](void* enc) {
            detail::send<void>(enc, "dispatchThreadgroups:threadsPerThreadgroup:",  // MTLComputeCommandEncoder.h
                               detail::MtlSize{groups.x, groups.y, groups.z}, detail::MtlSize{threads_per_group, 1, 1});
        });
    }

private:
    Device(Owned device, Owned queue) : device_(std::move(device)), queue_(std::move(queue)) {}

    // Compile MSL source into a library (the OS's Metal compiler, at runtime). Call inside an AutoreleasePool.
    std::expected<Owned, std::string> library(std::string_view msl, CompileOptions options) const {
        Owned opts(detail::send(detail::send(detail::objc_class("MTLCompileOptions"), "alloc"), "init"));
        detail::send<void>(opts.get(), "setMathMode:", static_cast<long>(options.math));  // MTLLibrary.h, macOS 15+
        void* error = nullptr;
        Owned source = detail::ns_string(msl);
        Owned lib(detail::send(device_.get(), "newLibraryWithSource:options:error:", source.get(), opts.get(), &error));
        if (!lib) return std::unexpected("MSL compile failed: " + detail::describe(error));
        return lib;
    }

    // A pipeline for one kernel function of a library. Call inside an AutoreleasePool.
    std::expected<Pipeline, std::string> pipeline_from(const Owned& lib, std::string_view entry) const {
        Owned name = detail::ns_string(entry);
        Owned function(detail::send(lib.get(), "newFunctionWithName:", name.get()));  // MTLLibrary.h
        if (!function) return std::unexpected("no kernel function named '" + std::string(entry) + "' in the MSL");
        void* error = nullptr;
        Owned pso(detail::send(device_.get(), "newComputePipelineStateWithFunction:error:", function.get(), &error));
        if (!pso) return std::unexpected("pipeline creation failed: " + detail::describe(error));
        return Pipeline(std::move(pso));
    }

    // Set each binding at its slot (or its position, for kPositional): a buffer, or a small value copied in.
    static void encode_bindings(void* enc, std::span<const Binding> bindings) {
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            const Binding& b = bindings[i];
            const auto slot = static_cast<unsigned long>(b.slot == Binding::kPositional ? i : b.slot);
            if (b.buffer) {
                detail::send<void>(enc, "setBuffer:offset:atIndex:", b.buffer, 0ul, slot);
            } else if (b.bytes) {
                detail::send<void>(enc, "setBytes:length:atIndex:", b.bytes, static_cast<unsigned long>(b.size), slot);
            }  // else: an unused argument with nothing bound
        }
    }

    // A checked kernel's bindings plus its buffer lengths (slot 29) and fault word (slot 30). `lengths` must outlive
    // the encoding; setBytes copies it then.
    static std::vector<Binding> with_checks(std::span<const Binding> bindings, const std::array<unsigned, 31>& lengths,
                                            const Buffer& fault) {
        std::vector<Binding> all(bindings.begin(), bindings.end());
        all.push_back(Binding::value(lengths, kLengthsSlot));
        all.push_back(Binding::of(fault, kFaultSlot));
        return all;
    }

    // The encoder bindings for a typed dispatch, from the reflected slot table. An unbound buffer is an error only if
    // the kernel uses it; unused, unbound arguments are skipped (left as an empty binding at their slot).
    template <auto K, bool C>
    static std::expected<std::array<Binding, plgpu::detail::argument_members<plgpu::args_of<K>>().size()>, std::string>
    bind(const Kernel<K, C>&, const plgpu::args_of<K>& args) {
        std::array<Binding, plgpu::detail::argument_members<plgpu::args_of<K>>().size()> bindings{};
        std::size_t used = 0;
        auto bound = plgpu::detail::bind_arguments<K>(args, [&](const plgpu::HostBinding& h) {
            bindings[used++] = {h.buffer, h.bytes, h.size, static_cast<std::size_t>(h.slot)};
        });
        if (!bound) return std::unexpected(std::move(bound.error()));
        return bindings;
    }

    // Checked mode. Each argument's buffer length in elements, by member index (uniforms: 0).
    template <class Args>
    static std::array<unsigned, 31> buffer_lengths(const Args& args) {
        std::array<unsigned, 31> lengths{};
        const auto host = plgpu::host_bindings(args);
        for (std::size_t i = 0; i < host.size(); ++i) {
            lengths[i] = static_cast<unsigned>(std::min<std::size_t>(host[i].length, ~0u));
        }
        return lengths;
    }
    // Read and clear a checked kernel's fault word: "" or "<kernel>: out-of-bounds write to `y`, read of `x`".
    template <auto K>
    static std::string take_fault(unsigned* word) {
        unsigned& bits = *word;
        if (bits == 0) return {};
        std::string message = std::string(plgpu::kernel_name<K>()) + ": out-of-bounds";
        std::size_t i = 0;
        bool first = true;
        template for (constexpr auto m : plgpu::detail::argument_members<plgpu::args_of<K>>()) {
            if (bits & (1u << i)) {
                using M = typename[:std::meta::type_of(m):];
                message += first ? " " : ", ";
                message += plgpu::detail::member_traits<M>::kind == plgpu::ParamKind::out ? "write to `" : "read of `";
                message += std::meta::identifier_of(m);
                message += '`';
                first = false;
            }
            ++i;
        }
        bits = 0;
        return message;
    }
    // Encode: set the pipeline and bindings, call `encode_dispatch(encoder)` `repeat` times, commit, wait.
    template <class EncodeDispatch>
    std::expected<DispatchTiming, std::string> run(const Pipeline& pipeline, std::span<const Binding> bindings,
                                                   int repeat, EncodeDispatch&& encode_dispatch) const {
        AutoreleasePool pool;                                     // the command buffer and encoder are autoreleased
        void* cmd = detail::send(queue_.get(), "commandBuffer");  // MTLCommandQueue.h
        void* enc = detail::send(cmd, "computeCommandEncoder");   // MTLCommandBuffer.h
        detail::send<void>(enc, "setComputePipelineState:", pipeline.handle());
        encode_bindings(enc, bindings);
        for (int i = 0; i < repeat; ++i) encode_dispatch(enc);
        detail::send<void>(enc, "endEncoding");
        detail::send<void>(cmd, "commit");
        detail::send<void>(cmd, "waitUntilCompleted");
        if (detail::send<unsigned long>(cmd, "status") != detail::kCommandBufferCompleted) {
            return std::unexpected("command buffer failed: " + detail::describe(detail::send(cmd, "error")));
        }
        const double start = detail::send<double>(cmd, "GPUStartTime");  // CFTimeInterval, seconds
        const double end = detail::send<double>(cmd, "GPUEndTime");
        return DispatchTiming{end - start};
    }
    Owned device_;
    Owned queue_;
};

}  // namespace plgpu::metal_runtime
