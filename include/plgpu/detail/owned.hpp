// plgpu/detail/owned.hpp: the host runtimes' owner of one native object (an OpenCL, WebGPU or Objective-C handle).
#pragma once

#include <utility>

namespace plgpu::detail {

// Owns handle p and calls Release(p) on destruction. Move-only.
template <class T, auto Release>
class Owned {
public:
    Owned() = default;
    explicit Owned(T p) : p_(p) {}
    Owned(Owned&& o) noexcept : p_(std::exchange(o.p_, nullptr)) {}
    Owned& operator=(Owned&& o) noexcept {
        if (this != &o) {
            if (p_) Release(p_);
            p_ = std::exchange(o.p_, nullptr);
        }
        return *this;
    }
    Owned(const Owned&) = delete;
    Owned& operator=(const Owned&) = delete;
    ~Owned() {
        if (p_) Release(p_);
    }
    T get() const { return p_; }
    explicit operator bool() const { return p_ != nullptr; }

private:
    T p_ = nullptr;
};

}  // namespace plgpu::detail
