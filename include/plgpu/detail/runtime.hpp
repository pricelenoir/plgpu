// plgpu/detail/runtime.hpp: the rules every host runtime follows, written once so they can't come to differ: a
// buffer's size, the upload check, how many work-groups a count makes, which entry point a dispatch takes and which
// arguments it binds.
#pragma once

#include <plgpu/binding.hpp>
#include <plgpu/detail/owned.hpp>
#include <plgpu/plgpu.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <string>
#include <utility>

namespace plgpu::detail {

// A device buffer of `size()` elements of T, for the runtimes whose buffers the host can't address. Handle owns the
// native object. Satisfies plgpu::buffer_of<StorageBuffer<T, H>, T>, so it binds to a kernel's in<T> / out<T> argument
// and the element types are checked at compile time.
template <class T, class Handle>
class StorageBuffer {
public:
    using value_type = T;
    // The bytes of a buffer of `count` elements: whole 4-byte words (the shaders read narrow types as words), and at
    // least one, because the APIs reject empty buffers.
    static constexpr std::size_t bytes_for(std::size_t count) {
        return std::max<std::size_t>(4, (count * sizeof(T) + 3) / 4 * 4);
    }

    StorageBuffer(Handle handle, std::size_t count) : handle_(std::move(handle)), count_(count) {}
    void* native_handle() const { return static_cast<void*>(handle_.get()); }
    std::size_t size() const { return count_; }
    std::size_t bytes() const { return bytes_for(count_); }

private:
    Handle handle_;
    std::size_t count_;
};

// Uploading more data than the buffer holds is a programming error: stop here.
inline void check_upload(std::size_t elements, std::size_t room) {
    if (elements > room) {
        std::fprintf(stderr, "plgpu: upload of %zu elements into a %zu-element buffer\n", elements, room);
        std::abort();
    }
}

// Threads per work-group: the program's, or 256 for an elementwise kernel (8 simdgroups: enough threads to hide memory
// latency, and what every backend allows).
template <auto K>
inline constexpr std::size_t kGroupThreads =
    kernel_traits<decltype(K)>::threads > 0 ? static_cast<std::size_t>(kernel_traits<decltype(K)>::threads) : 256;

// Work-groups for a dispatch of `count`: programs, or an elementwise kernel's threads, rounded up.
template <auto K>
constexpr std::size_t groups_for(std::size_t count) {
    return kernel_traits<decltype(K)>::threads > 0 ? count : (count + kGroupThreads<K> - 1) / kGroupThreads<K>;
}

// Whether these arguments meet the _aligned entry point's condition: every integer uniform a multiple of V.
template <auto K>
constexpr bool fits_aligned(const args_of<K>& args) {
    return uniforms_multiple_of(args, kernel_traits<decltype(K)>::vector);
}

// Check K's require()s, then call bind(HostBinding) for each argument the shader uses, in member order. Unused
// arguments may stay unbound; a used buffer may not.
template <auto K, class Bind>
std::expected<void, std::string> bind_arguments(const args_of<K>& args, Bind bind) {
    if (std::string failed = check_requirements<K>(args); !failed.empty()) return std::unexpected(std::move(failed));
    static constexpr auto kUsed = used_params<K>();
    const auto host = host_bindings(args);
    for (std::size_t i = 0; i < host.size(); ++i) {
        if (!kUsed[i]) continue;
        if (!host[i].bytes && !host[i].buffer) {
            return std::unexpected("argument `" + std::string(host[i].name) + "` has no buffer bound");
        }
        bind(host[i]);
    }
    return {};
}

// A grid of programs.
struct Groups {
    std::size_t x = 1, y = 1, z = 1;
};

// The largest workgroup count per grid dimension WebGPU guarantees (maxComputeWorkgroupsPerDimension).
inline constexpr std::size_t kMaxWebGpuGroups = 65535;

// WebGPU's grid for a 1-D dispatch of `count` threads (elementwise) or programs: folded into (x, y) to stay under the
// limit. The shader's plgpu_count stops the excess.
template <auto K>
constexpr Groups folded_grid(std::size_t count) {
    const std::size_t groups = groups_for<K>(count);
    const std::size_t x = std::max<std::size_t>(1, std::min(groups, kMaxWebGpuGroups));
    return {x, (groups + x - 1) / x, 1};
}

struct WallClockTiming {
    double seconds;  // from the batch's creation to the end of its work, on the host's clock
};

// Many dispatches in one go, for a runtime with one in-order queue: each dispatch is queued as it's added and sees the
// previous one's writes. Device has launch(kernel, args, groups, count), flush() (start what's queued) and finish()
// (wait for all of it).
template <class Device>
class QueueBatch {
public:
    using Groups = plgpu::detail::Groups;

    explicit QueueBatch(const Device& dev) : dev_(&dev), t0_(std::chrono::steady_clock::now()) {}

    // `count` is threads for an elementwise kernel, programs for a program kernel.
    template <template <auto> class KernelT, auto K>
    std::expected<void, std::string> dispatch(const KernelT<K>& kernel, const args_of<K>& args, std::size_t count) {
        const std::size_t groups = std::max<std::size_t>(groups_for<K>(count), 1);
        return dev_->launch(kernel, args, Groups{groups, 1, 1}, static_cast<unsigned>(count));
    }
    template <template <auto> class KernelT, auto K>
        requires(kernel_traits<decltype(K)>::threads > 0)
    std::expected<void, std::string> dispatch(const KernelT<K>& kernel, const args_of<K>& args, Groups groups) {
        return dev_->launch(kernel, args, groups, static_cast<unsigned>(groups.x));
    }

    // A submitted batch the CPU hasn't waited for yet.
    class InFlight {
    public:
        std::expected<WallClockTiming, std::string> wait() {
            waited_ = true;
            if (auto e = dev_->finish(); !e) return std::unexpected(e.error());
            return WallClockTiming{std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count()};
        }
        InFlight(InFlight&& o) noexcept : dev_(o.dev_), t0_(o.t0_), waited_(std::exchange(o.waited_, true)) {}
        InFlight& operator=(InFlight&&) = delete;
        ~InFlight() {
            if (!waited_) (void)dev_->finish();
        }

    private:
        friend class QueueBatch;
        InFlight(const Device* dev, std::chrono::steady_clock::time_point t0) : dev_(dev), t0_(t0) {}
        const Device* dev_;
        std::chrono::steady_clock::time_point t0_;
        bool waited_ = false;
    };

    InFlight commit() {
        dev_->flush();
        return InFlight(dev_, t0_);
    }
    std::expected<WallClockTiming, std::string> run() { return commit().wait(); }

private:
    const Device* dev_;
    std::chrono::steady_clock::time_point t0_;
};

// Device::dispatch for a runtime whose batches have no repeat count of their own.
template <class Batch, class Kernel, class Args, class Grid>
auto run_repeated(Batch batch, const Kernel& kernel, const Args& args, Grid grid, int repeat) -> decltype(batch.run()) {
    for (int r = 0; r < repeat; ++r) {
        if (auto e = batch.dispatch(kernel, args, grid); !e) return std::unexpected(e.error());
    }
    return batch.run();
}

}  // namespace plgpu::detail
