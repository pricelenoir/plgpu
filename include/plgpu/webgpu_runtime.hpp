// plgpu/webgpu_runtime.hpp: a minimal WebGPU host runtime over wgpu-native's C API.
//
// Shaped like metal_runtime.hpp: Device::create(), typed buffers, load<K>(), and a typed dispatch that takes the
// kernel's own argument struct. Differences that come from WebGPU itself:
// * Storage buffers aren't host-visible: data goes in with upload() (queue write) and comes out with download()
//   (a copy into a mappable staging buffer, then map).
// * Everything is asynchronous with callbacks. This runtime waits for each one (a callback flag plus non-blocking
//   wgpuDevicePoll), which is fine for tests and benchmarks.
// * A pipeline's automatic bind-group layout contains only the bindings its shader actually uses, so dispatch binds
//   exactly the used arguments (plgpu::used_params<K>()) plus the hidden plgpu_count uniform when the WGSL has
//   one.
// * Validation and shader-compilation errors arrive through the device's uncaptured-error callback; they're
//   collected and returned as std::expected errors.
// * Timing is wall clock around submit + wait (timestamp queries are optional in WebGPU).
#pragma once

#include <plgpu/detail/runtime.hpp>

#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace plgpu::webgpu_runtime {

namespace detail {

// The subgroup probe's arguments and a stand-in plgpu kernel (Device::subgroup_probe_ok supplies its WGSL).
struct SubgroupProbeArgs {
    plgpu::out<unsigned> ok;
};
constexpr void subgroup_probe(plgpu::ctx& t, const SubgroupProbeArgs& p) { t.store(p.ok, t.global_id(), 1u); }

inline WGPUStringView view(std::string_view s) { return {s.data(), s.size()}; }
inline std::string str(WGPUStringView s) { return s.data ? std::string(s.data, s.length) : std::string(); }

using plgpu::detail::Owned;

using Instance = Owned<WGPUInstance, wgpuInstanceRelease>;
using Adapter = Owned<WGPUAdapter, wgpuAdapterRelease>;
using DeviceHandle = Owned<WGPUDevice, wgpuDeviceRelease>;
using Queue = Owned<WGPUQueue, wgpuQueueRelease>;
using BufferHandle = Owned<WGPUBuffer, wgpuBufferRelease>;
using ShaderModule = Owned<WGPUShaderModule, wgpuShaderModuleRelease>;
using ComputePipeline = Owned<WGPUComputePipeline, wgpuComputePipelineRelease>;
using BindGroupLayout = Owned<WGPUBindGroupLayout, wgpuBindGroupLayoutRelease>;
using BindGroup = Owned<WGPUBindGroup, wgpuBindGroupRelease>;
using CommandEncoder = Owned<WGPUCommandEncoder, wgpuCommandEncoderRelease>;
using CommandBuffer = Owned<WGPUCommandBuffer, wgpuCommandBufferRelease>;
using ComputePass = Owned<WGPUComputePassEncoder, wgpuComputePassEncoderRelease>;

// Errors reported by the device's uncaptured-error callback since the last take().
struct ErrorSink {
    std::string messages;
    std::string take() { return std::exchange(messages, {}); }
};

// The largest workgroup count per grid dimension WebGPU guarantees (maxComputeWorkgroupsPerDimension).
inline constexpr std::size_t kMaxGroupsPerDim = 65535;

}  // namespace detail

template <class T>
using TypedBuffer = plgpu::detail::StorageBuffer<T, detail::BufferHandle>;

// A compiled plgpu kernel.
template <auto K>
class Kernel {
private:
    friend class Device;  // (and Device::Batch, a member of Device)
    // Aligned: the `<name>_aligned` entry point, when K has one. Each pipeline has its own automatic bind-group layout,
    // and a bind group only works with the layout it was made from, so both are kept.
    detail::ComputePipeline pipeline_, aligned_pipeline_;
    detail::BindGroupLayout layout_, aligned_layout_;
};

struct DispatchTiming {
    double seconds;  // wall clock: submit + wait
};

class Device {
public:
    struct Groups {
        std::size_t x = 1, y = 1, z = 1;
    };

    struct Options {
        // Use the optional subgroups feature for reductions when the adapter has it and its subgroups are at least 32
        // lanes wide. When false: core WGSL only, for comparison.
        bool subgroups = true;
        // When false, shader modules are created "trusted", without naga's runtime bounds checks
        // (wgpuDeviceCreateShaderModuleTrusted, wgpu.h). For measuring what the checks cost; an out-of-bounds access is
        // then undefined behavior, so keep it on outside experiments.
        bool bounds_checks = true;
    };

    static std::expected<Device, std::string> create() { return create(Options{}); }
    static std::expected<Device, std::string> create(Options options) {
        detail::Instance instance(wgpuCreateInstance(nullptr));
        if (!instance) return std::unexpected("wgpuCreateInstance failed");

        WGPUAdapter adapter = nullptr;
        std::string message;
        struct AdapterResult {
            WGPUAdapter* adapter;
            std::string* message;
        } ar{&adapter, &message};
        WGPURequestAdapterCallbackInfo acb{};
        acb.mode = WGPUCallbackMode_AllowSpontaneous;
        acb.callback = [](WGPURequestAdapterStatus status, WGPUAdapter a, WGPUStringView msg, void* u, void*) {
            auto* r = static_cast<AdapterResult*>(u);
            if (status == WGPURequestAdapterStatus_Success) {
                *r->adapter = a;
            } else {
                *r->message = detail::str(msg);
            }
        };
        acb.userdata1 = &ar;
        wgpuInstanceRequestAdapter(instance.get(), nullptr, acb);
        for (int i = 0; i < 1000 && !adapter && message.empty(); ++i) wgpuInstanceProcessEvents(instance.get());
        if (!adapter) return std::unexpected("no WebGPU adapter: " + message);
        detail::Adapter adapter_owned(adapter);

        // Request the adapter's own limits: WebGPU's defaults (256 invocations per workgroup, 128 MiB storage bindings)
        // are too small for softmax's 1024 threads and the GEMV weights.
        WGPULimits limits{};
        wgpuAdapterGetLimits(adapter, &limits);
        auto errors = std::make_unique<detail::ErrorSink>();
        WGPUDeviceDescriptor dd{};
        dd.requiredLimits = &limits;
        // Subgroups. wgpu-native v29 exposes them as a native feature (wgpu.h WGPUNativeFeature_Subgroup; the standard
        // WGPUFeatureName_Subgroups reads as absent) and reports subgroup sizes of 0, so the generated reductions' two
        // assumptions are checked by a probe kernel once the device exists (subgroup_probe_ok below).
        const auto subgroup_feature = static_cast<WGPUFeatureName>(WGPUNativeFeature_Subgroup);
        const bool request_subgroups = options.subgroups && wgpuAdapterHasFeature(adapter, subgroup_feature);
        if (request_subgroups) {
            dd.requiredFeatureCount = 1;
            dd.requiredFeatures = &subgroup_feature;
        }
        dd.uncapturedErrorCallbackInfo.callback = [](WGPUDevice const*, WGPUErrorType, WGPUStringView msg, void* u,
                                                     void*) {
            static_cast<detail::ErrorSink*>(u)->messages += detail::str(msg) + "\n";
        };
        dd.uncapturedErrorCallbackInfo.userdata1 = errors.get();
        WGPUDevice device = nullptr;
        struct DeviceResult {
            WGPUDevice* device;
            std::string* message;
        } dr{&device, &message};
        WGPURequestDeviceCallbackInfo dcb{};
        dcb.mode = WGPUCallbackMode_AllowSpontaneous;
        dcb.callback = [](WGPURequestDeviceStatus status, WGPUDevice d, WGPUStringView msg, void* u, void*) {
            auto* r = static_cast<DeviceResult*>(u);
            if (status == WGPURequestDeviceStatus_Success) {
                *r->device = d;
            } else {
                *r->message = detail::str(msg);
            }
        };
        dcb.userdata1 = &dr;
        wgpuAdapterRequestDevice(adapter, &dd, dcb);
        for (int i = 0; i < 1000 && !device && message.empty(); ++i) wgpuInstanceProcessEvents(instance.get());
        if (!device) return std::unexpected("WebGPU device request failed: " + message);
        detail::DeviceHandle device_owned(device);
        detail::Queue queue(wgpuDeviceGetQueue(device));
        Device out(std::move(instance), std::move(adapter_owned), std::move(device_owned), std::move(queue),
                   std::move(errors));
        out.subgroups_ = request_subgroups && out.subgroup_probe_ok();
        out.bounds_checks_ = options.bounds_checks;
        return out;
    }

    std::string name() const {
        WGPUAdapterInfo info{};
        wgpuAdapterGetInfo(adapter_.get(), &info);
        std::string n = detail::str(info.device);
        wgpuAdapterInfoFreeMembers(info);
        return n;
    }

    // A zero-filled storage buffer of `count` elements of T. Allocation failure (a size over the adapter's limits, say)
    // stops here.
    template <class T>
    TypedBuffer<T> buffer(std::size_t count) const {
        const std::size_t bytes = TypedBuffer<T>::bytes_for(count);
        WGPUBufferDescriptor d{};
        d.size = bytes;
        d.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
        detail::BufferHandle b(wgpuDeviceCreateBuffer(device_.get(), &d));
        if (const std::string e = errors_->take(); !e.empty() || !b) {
            std::fprintf(stderr, "plgpu: allocating a %zu-byte WebGPU buffer failed: %s\n", bytes, e.c_str());
            std::abort();
        }
        return TypedBuffer<T>(std::move(b), count);
    }

    // Copy host data to the start of a buffer. WebGPU writes whole 4-byte words, so up to 3 bytes after narrow data are
    // zeroed. More data than the buffer holds is a programming error and stops here.
    template <class T>
    void upload(const TypedBuffer<T>& b, std::span<const T> data) const {
        plgpu::detail::check_upload(data.size(), b.size());
        const WGPUBuffer buffer = static_cast<WGPUBuffer>(b.native_handle());
        const std::size_t whole = data.size_bytes() / 4 * 4, tail = data.size_bytes() - whole;
        if (whole > 0) wgpuQueueWriteBuffer(queue_.get(), buffer, 0, data.data(), whole);
        if (tail > 0) {
            std::uint32_t word = 0;
            std::memcpy(&word, reinterpret_cast<const unsigned char*>(data.data()) + whole, tail);
            wgpuQueueWriteBuffer(queue_.get(), buffer, whole, &word, sizeof word);
        }
    }
    template <class T>
    void upload(const TypedBuffer<T>& b, const std::vector<T>& data) const {
        upload(b, std::span<const T>(data));
    }

    // Copy a buffer back to the host.
    template <class T>
    std::vector<T> download(const TypedBuffer<T>& b) const {
        WGPUBufferDescriptor d{};
        d.size = b.bytes();
        d.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
        detail::BufferHandle staging(wgpuDeviceCreateBuffer(device_.get(), &d));
        detail::CommandEncoder enc(wgpuDeviceCreateCommandEncoder(device_.get(), nullptr));
        wgpuCommandEncoderCopyBufferToBuffer(enc.get(), static_cast<WGPUBuffer>(b.native_handle()), 0, staging.get(), 0,
                                             b.bytes());
        detail::CommandBuffer cmd(wgpuCommandEncoderFinish(enc.get(), nullptr));
        const WGPUCommandBuffer cmds[] = {cmd.get()};
        wgpuQueueSubmit(queue_.get(), 1, cmds);
        bool mapped = false;
        std::atomic<bool> done{false};
        WGPUBufferMapCallbackInfo mcb{};
        mcb.mode = WGPUCallbackMode_AllowSpontaneous;
        mcb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void* u, void* d) {
            *static_cast<bool*>(u) = status == WGPUMapAsyncStatus_Success;
            static_cast<std::atomic<bool>*>(d)->store(true, std::memory_order_release);
        };
        mcb.userdata1 = &mapped;
        mcb.userdata2 = &done;
        wgpuBufferMapAsync(staging.get(), WGPUMapMode_Read, 0, b.bytes(), mcb);
        spin_until(done);
        if (!mapped) {  // a lost device or a bad buffer: zeros would look like a result
            std::fprintf(stderr, "plgpu: mapping a %zu-byte buffer for download failed\n", b.bytes());
            std::abort();
        }
        std::vector<T> out(b.size());
        std::memcpy(out.data(), wgpuBufferGetConstMappedRange(staging.get(), 0, b.bytes()), b.size() * sizeof(T));
        wgpuBufferUnmap(staging.get());
        return out;
    }

    // Whether kernels use the subgroups feature for their reductions.
    bool subgroups() const { return subgroups_; }

    // Compile plgpu kernel K's WGSL (generated at build time by plgpu::compile<wgsl, K>(), or its subgroups
    // variant on a device that has them; both are in the binary).
    template <auto K>
    std::expected<Kernel<K>, std::string> load() const {
        const char* aligned = subgroups_ ? plgpu::compile_wgsl_aligned<K>(true) : plgpu::compile_wgsl_aligned<K>(false);
        return load<K>(subgroups_ ? plgpu::compile<plgpu::wgsl_subgroups, K>() : plgpu::compile<plgpu::wgsl, K>(),
                       aligned ? std::string_view(aligned) : std::string_view());
    }

    // Compile K from the given WGSL source instead (for experiments on modified emitter output; the bindings and
    // entry point name must be K's).
    // With `aligned_source`: K's `<name>_aligned` module, chosen per dispatch by use_aligned().
    template <auto K>
    std::expected<Kernel<K>, std::string> load(std::string_view wgsl_source,
                                               std::string_view aligned_source = {}) const {
        const std::string name(plgpu::kernel_name<K>());
        Kernel<K> kernel;
        if (auto e = build(wgsl_source, name, kernel.pipeline_, kernel.layout_); !e) return std::unexpected(e.error());
        if (!aligned_source.empty()) {
            if (auto e = build(aligned_source, name + "_aligned", kernel.aligned_pipeline_, kernel.aligned_layout_);
                !e) {
                return std::unexpected(e.error());
            }
        }
        return kernel;
    }

    // Whether a dispatch with these arguments uses K's _aligned entry point: every int uniform a multiple of V.
    template <auto K>
    static bool use_aligned(const Kernel<K>& kernel, const plgpu::args_of<K>& args) {
        return kernel.aligned_pipeline_ && plgpu::detail::fits_aligned<K>(args);
    }

    // Launch kernel K with its argument struct. `count` is threads for an elementwise kernel (plgpu::ctx), programs
    // for a 1-D program kernel. A typed dispatch is a one-kernel Batch: one bind group, `repeat` dispatches.
    template <auto K>
    std::expected<DispatchTiming, std::string> dispatch(const Kernel<K>& kernel, const plgpu::args_of<K>& args,
                                                        std::size_t count, int repeat = 1) const {
        Batch b = batch();
        // Fold a 1-D grid into (x, y): at most 65535 workgroups per dimension; plgpu_count stops the excess.
        if (auto e = b.encode(kernel, args, folded_grid<K>(count), static_cast<std::uint32_t>(count), repeat); !e) {
            return std::unexpected(e.error());
        }
        return b.run();
    }

    // A program kernel over a 2-D or 3-D grid of programs (no folding: program_id(axis) is the workgroup id).
    template <auto K>
        requires(plgpu::detail::kernel_traits<decltype(K)>::threads > 0)
    std::expected<DispatchTiming, std::string> dispatch(const Kernel<K>& kernel, const plgpu::args_of<K>& args,
                                                        Groups groups, int repeat = 1) const {
        Batch b = batch();
        if (auto e = b.encode(kernel, args, groups, static_cast<std::uint32_t>(groups.x), repeat); !e)
            return std::unexpected(e.error());
        return b.run();
    }

private:
    Device(detail::Instance i, detail::Adapter a, detail::DeviceHandle d, detail::Queue q,
           std::unique_ptr<detail::ErrorSink> e)
        : instance_(std::move(i)),
          adapter_(std::move(a)),
          device_(std::move(d)),
          queue_(std::move(q)),
          errors_(std::move(e)) {}
    bool subgroups_ = false;
    bool bounds_checks_ = true;
    // Waiting: wgpuDevicePoll(wait = true) added ~1.1 ms to every wait on Metal (a trivial round trip:
    // 1.38 ms blocking vs. 0.31 ms polling). So waits register a completion callback and spin on non-blocking polls
    // until it fires, yielding the core between polls.
    void spin_until(const std::atomic<bool>& done) const {
        while (!done.load(std::memory_order_acquire)) {
            wgpuDevicePoll(device_.get(), false, nullptr);
            std::this_thread::yield();
        }
    }
    // A flag set when every submission so far has finished (queues run in order, so: when the last one has).
    std::unique_ptr<std::atomic<bool>> work_done_flag() const {
        auto flag = std::make_unique<std::atomic<bool>>(false);
        WGPUQueueWorkDoneCallbackInfo info{};
        info.mode = WGPUCallbackMode_AllowSpontaneous;
        info.callback = [](WGPUQueueWorkDoneStatus, WGPUStringView, void* u, void*) {
            static_cast<std::atomic<bool>*>(u)->store(true, std::memory_order_release);
        };
        info.userdata1 = flag.get();
        wgpuQueueOnSubmittedWorkDone(queue_.get(), info);
        return flag;
    }
    // Compile one WGSL module and make the pipeline of its entry point `name`, with its automatic bind-group layout.
    std::expected<void, std::string> build(std::string_view source, const std::string& name,
                                           detail::ComputePipeline& pipeline, detail::BindGroupLayout& layout) const {
        errors_->take();
        WGPUShaderSourceWGSL wgsl{};
        wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
        wgsl.code = detail::view(source);
        WGPUShaderModuleDescriptor md{};
        md.nextInChain = &wgsl.chain;
        const detail::ShaderModule module(
            bounds_checks_ ? wgpuDeviceCreateShaderModule(device_.get(), &md)
                           : wgpuDeviceCreateShaderModuleTrusted(device_.get(), &md, WGPUShaderRuntimeChecks_None));
        WGPUComputePipelineDescriptor pd{};
        pd.compute.module = module.get();
        pd.compute.entryPoint = detail::view(name);
        pipeline = detail::ComputePipeline(wgpuDeviceCreateComputePipeline(device_.get(), &pd));
        if (const std::string e = errors_->take(); !e.empty() || !pipeline) {
            return std::unexpected("WGSL compile of " + name + " failed: " + e);
        }
        layout = detail::BindGroupLayout(wgpuComputePipelineGetBindGroupLayout(pipeline.get(), 0));
        return {};
    }

    // The generated subgroup reductions assume (1) subgroups of at least 32 lanes, so one-simdgroup programs and rows
    // of up to 32 lanes fit in one, and (2) subgroups laid out linearly: lane = local_invocation_index % size. WGSL
    // guarantees neither. One 256-thread workgroup checks both, lane by lane.
    bool subgroup_probe_ok() const {
        // No `enable subgroups;`: naga in wgpu-native v29 rejects the directive ("not yet implemented",
        // gfx-rs/wgpu#5555) but accepts the subgroup builtins once the native feature is enabled.
        static constexpr const char* kProbe = R"(@group(0) @binding(0) var<storage, read_write> ok: array<u32>;
@group(0) @binding(31) var<uniform> plgpu_count: u32;
@compute @workgroup_size(256)
fn subgroup_probe(@builtin(local_invocation_index) lid: u32, @builtin(subgroup_invocation_id) lane: u32,
                  @builtin(subgroup_size) size: u32) {
  if (lid >= plgpu_count) { return; }
  ok[lid] = select(0u, 1u, size >= 32u && lane == lid % size);
}
)";
        auto kernel = load<detail::subgroup_probe>(kProbe);
        if (!kernel) return false;
        auto flags = buffer<unsigned>(256);
        if (!dispatch(*kernel, {.ok = flags}, 256)) return false;
        for (unsigned f : download(flags)) {
            if (f != 1) return false;
        }
        return true;
    }

    // A batch's uniform arguments: 16-byte bindings 256 bytes apart (WebGPU's default minUniformBufferOffsetAlignment)
    // in 64 KB buffers, each written with one queue write at submission: a buffer and a queue write per uniform would
    // cost more CPU time than the rest of a dispatch.
    struct UniformArena {
        static constexpr std::size_t kStride = 256, kSlots = 256;
        std::vector<detail::BufferHandle> buffers;
        std::vector<unsigned char> host;  // the last buffer's contents, written by flush()
        std::size_t used = kSlots;        // slots taken in the last buffer (full: the next put makes a buffer)
    };
    void flush(UniformArena& a) const {
        if (!a.buffers.empty() && a.used > 0) {
            wgpuQueueWriteBuffer(queue_.get(), a.buffers.back().get(), 0, a.host.data(),
                                 a.used * UniformArena::kStride);
        }
    }
    // A slot holding `bytes` (at most 16): its buffer and byte offset.
    std::pair<WGPUBuffer, std::uint64_t> put_uniform(UniformArena& a, const void* bytes, std::size_t size) const {
        if (a.used == UniformArena::kSlots) {
            flush(a);
            WGPUBufferDescriptor d{};
            d.size = UniformArena::kStride * UniformArena::kSlots;
            d.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
            a.buffers.emplace_back(wgpuDeviceCreateBuffer(device_.get(), &d));
            a.host.assign(d.size, 0);
            a.used = 0;
        }
        const std::size_t offset = a.used++ * UniformArena::kStride;
        std::memcpy(a.host.data() + offset, bytes, std::min<std::size_t>(size, 16));
        return {a.buffers.back().get(), offset};
    }

    // The bind group for one typed dispatch: the used arguments at their slots, plus plgpu_count if the WGSL has it.
    // Uniforms go into the batch's arena, which must stay alive until the dispatch has run.
    template <auto K>
    std::expected<detail::BindGroup, std::string> make_bind_group(const Kernel<K>& kernel,
                                                                  const plgpu::args_of<K>& args, std::uint32_t count,
                                                                  UniformArena& arena) const {
        errors_->take();
        std::vector<WGPUBindGroupEntry> entries;
        auto bound = plgpu::detail::bind_arguments<K>(args, [&](const plgpu::HostBinding& h) {
            WGPUBindGroupEntry e{};
            e.binding = static_cast<std::uint32_t>(h.slot);
            if (h.bytes) {
                std::tie(e.buffer, e.offset) = put_uniform(arena, h.bytes, h.size);
                e.size = 16;
            } else {
                e.buffer = static_cast<WGPUBuffer>(h.buffer);
                e.size = WGPU_WHOLE_SIZE;
            }
            entries.push_back(e);
        });
        if (!bound) return std::unexpected(std::move(bound.error()));
        if constexpr (plgpu::needs_count<K>()) {
            WGPUBindGroupEntry e{};
            e.binding = plgpu::wgsl_emit::kCountBinding;
            std::tie(e.buffer, e.offset) = put_uniform(arena, &count, sizeof(count));
            e.size = 16;
            entries.push_back(e);
        }
        WGPUBindGroupDescriptor bgd{};
        bgd.layout = (use_aligned(kernel, args) ? kernel.aligned_layout_ : kernel.layout_).get();
        bgd.entryCount = entries.size();
        bgd.entries = entries.data();
        detail::BindGroup group(wgpuDeviceCreateBindGroup(device_.get(), &bgd));
        if (std::string e = errors_->take(); !e.empty() || !group) return std::unexpected("bind group: " + e);
        return group;
    }

    // The grid for `count` threads (elementwise) or programs (1-D program kernel), folded under 65535 per dimension.
    template <auto K>
    static Groups folded_grid(std::size_t count) {
        const std::size_t groups = plgpu::detail::groups_for<K>(count);
        const std::size_t x = std::max<std::size_t>(1, std::min(groups, detail::kMaxGroupsPerDim));
        return {x, (groups + x - 1) / x, 1};
    }

public:
    // Many dispatches, one submission: one compute pass, in which each dispatch is its own usage scope, so its storage
    // writes are visible to the next dispatch (WebGPU spec, usage scopes).
    class Batch {
    public:
        using Groups = Device::Groups;
        template <auto K>
        std::expected<void, std::string> dispatch(const Kernel<K>& kernel, const plgpu::args_of<K>& args,
                                                  std::size_t count) {
            return encode(kernel, args, folded_grid<K>(count), static_cast<std::uint32_t>(count), 1);
        }
        template <auto K>
            requires(plgpu::detail::kernel_traits<decltype(K)>::threads > 0)
        std::expected<void, std::string> dispatch(const Kernel<K>& kernel, const plgpu::args_of<K>& args,
                                                  Groups groups) {
            return encode(kernel, args, groups, static_cast<std::uint32_t>(groups.x), 1);
        }
        // A submitted batch the CPU hasn't waited for yet. It keeps the batch's bind groups and uniform buffers alive
        // until then.
        class InFlight {
        public:
            // Block until this submission is done: its work-done callback was registered right after it was submitted,
            // so later submissions stay queued while a loop waits for step t - depth (not wgpuDevicePoll(wait = true),
            // which added ~1.1 ms per wait). Seconds: commit to done.
            std::expected<DispatchTiming, std::string> wait() {
                dev_->spin_until(*done_);
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
                kept_.clear();
                uniforms_.clear();
                if (std::string e = dev_->errors_->take(); !e.empty()) return std::unexpected("batch: " + e);
                return DispatchTiming{seconds};
            }

            InFlight(InFlight&&) noexcept = default;
            InFlight& operator=(InFlight&&) = delete;
            // A submission dropped without wait() (an early return) is waited for here: the work-done callback still
            // points at done_, and the GPU still reads the bind groups in kept_.
            ~InFlight() {
                if (done_) dev_->spin_until(*done_);
            }

        private:
            friend class Batch;
            InFlight(const Device* dev, std::vector<detail::BindGroup> kept, std::vector<detail::BufferHandle> uniforms,
                     std::chrono::steady_clock::time_point t0, std::unique_ptr<std::atomic<bool>> done)
                : dev_(dev), kept_(std::move(kept)), uniforms_(std::move(uniforms)), t0_(t0), done_(std::move(done)) {}
            const Device* dev_;
            std::vector<detail::BindGroup> kept_;
            std::vector<detail::BufferHandle> uniforms_;  // the batch's uniform arena buffers
            std::chrono::steady_clock::time_point t0_;
            std::unique_ptr<std::atomic<bool>> done_;  // set by the queue's work-done callback for this submission
        };

        // Submit without waiting; WebGPU queues execute submissions in order.
        InFlight commit() {
            const auto t0 = std::chrono::steady_clock::now();
            wgpuComputePassEncoderEnd(pass_.get());
            detail::CommandBuffer cmd(wgpuCommandEncoderFinish(enc_.get(), nullptr));
            const WGPUCommandBuffer cmds[] = {cmd.get()};
            dev_->flush(uniforms_);  // queue writes run before the submission that follows them
            wgpuQueueSubmit(dev_->queue_.get(), 1, cmds);
            return InFlight(dev_, std::move(kept_), std::move(uniforms_.buffers), t0, dev_->work_done_flag());
        }

        // Submit and wait.
        std::expected<DispatchTiming, std::string> run() { return commit().wait(); }

    private:
        friend class Device;
        explicit Batch(const Device& dev)
            : dev_(&dev),
              enc_(wgpuDeviceCreateCommandEncoder(dev.device_.get(), nullptr)),
              pass_(wgpuCommandEncoderBeginComputePass(enc_.get(), nullptr)) {}
        // One bind group, `repeat` dispatches (Device::dispatch's repeat: benchmarks time back-to-back dispatches).
        template <auto K>
        std::expected<void, std::string> encode(const Kernel<K>& kernel, const plgpu::args_of<K>& args, Groups groups,
                                                std::uint32_t count, int repeat) {
            if (std::max({groups.x, groups.y, groups.z}) > detail::kMaxGroupsPerDim) {
                return std::unexpected("a WebGPU grid has at most 65535 workgroups per dimension");
            }
            auto group = dev_->make_bind_group(kernel, args, count, uniforms_);
            if (!group) return std::unexpected(group.error());
            wgpuComputePassEncoderSetPipeline(
                pass_.get(), (Device::use_aligned(kernel, args) ? kernel.aligned_pipeline_ : kernel.pipeline_).get());
            wgpuComputePassEncoderSetBindGroup(pass_.get(), 0, group->get(), 0, nullptr);
            for (int r = 0; r < repeat; ++r) {
                wgpuComputePassEncoderDispatchWorkgroups(pass_.get(), static_cast<std::uint32_t>(groups.x),
                                                         static_cast<std::uint32_t>(groups.y),
                                                         static_cast<std::uint32_t>(groups.z));
            }
            kept_.push_back(std::move(*group));  // bind groups live until the batch has run
            return {};
        }
        const Device* dev_;
        detail::CommandEncoder enc_;
        detail::ComputePass pass_;
        std::vector<detail::BindGroup> kept_;
        UniformArena uniforms_;
    };
    Batch batch() const { return Batch(*this); }

private:
    detail::Instance instance_;
    detail::Adapter adapter_;
    detail::DeviceHandle device_;
    detail::Queue queue_;
    std::unique_ptr<detail::ErrorSink> errors_;  // stable address: the device's error callback points at it
};

}  // namespace plgpu::webgpu_runtime
