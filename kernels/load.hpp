// Loading a set of kernels on one device: gather() makes the set from load() results, or returns the first error.
#pragma once

#include <expected>
#include <string>
#include <utility>

namespace plgpu_kernels {

struct NoKernel {};  // the slot of a kernel that a shape or configuration doesn't use

// dev.load<K>() if Used, else a NoKernel.
template <bool Used, auto K, class Device>
auto load_if(const Device& dev) {
    if constexpr (Used) {
        return dev.template load<K>();
    } else {
        return std::expected<NoKernel, std::string>{};
    }
}

// Kernels{part...}, or the error of the first part that failed.
template <class Kernels, class... Part>
std::expected<Kernels, std::string> gather(std::expected<Part, std::string>... part) {
    const std::string* error = nullptr;
    ((error = error || part ? error : &part.error()), ...);
    if (error) return std::unexpected(*error);
    return Kernels{std::move(*part)...};
}

}  // namespace plgpu_kernels
