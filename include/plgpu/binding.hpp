// plgpu/binding.hpp: the host side of reflected bindings.
//
// host_bindings(args) reflects over a kernel's argument struct, as filled in on the host, and lists what to bind
// where: each buffer member's native handle, or each uniform's bytes, at the slot slot_table<Args>() assigned.
// The emitter printed the shader's [[buffer(i)]] attributes from that same table, so the two can't disagree.
// Backend-neutral: metal_runtime turns each entry into setBuffer / setBytes.
#pragma once

#include <plgpu/slots.hpp>
#include <plgpu/trace.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <meta>
#include <string_view>

namespace plgpu {

struct HostBinding {
    std::string_view name;  // the member name, for error messages
    int slot;
    void* buffer = nullptr;       // a native buffer handle, or
    const void* bytes = nullptr;  // a uniform's value
    std::size_t size = 0;         // bytes of the uniform
    std::size_t length = 0;       // elements in the buffer (checked mode's bounds)
};

template <class Args>
constexpr std::array<HostBinding, detail::argument_members<Args>().size()> host_bindings(const Args& args) {
    constexpr auto slots = slot_table<Args>();
    std::array<HostBinding, detail::argument_members<Args>().size()> out{};
    std::size_t i = 0;
    template for (constexpr auto m : detail::argument_members<Args>()) {
        using M = typename[:std::meta::type_of(m):];
        const auto& member = args.[:m:];
        out[i].name = std::meta::identifier_of(m);
        out[i].slot = slots[i];
        if constexpr (detail::member_traits<M>::kind == ParamKind::uniform) {
            out[i].bytes = detail::access::bytes(member);
            out[i].size = sizeof(typename detail::member_traits<M>::element);
        } else {
            out[i].buffer = detail::access::native(member);
            out[i].length = detail::access::length(member);
        }
        ++i;
    }
    return out;
}

// Whether every int/unsigned uniform in `args` is a multiple of `v`: the condition for dispatching a kernel's _aligned
// specialization.
template <class Args>
constexpr bool uniforms_multiple_of(const Args& args, int v) {
    bool ok = true;
    template for (constexpr auto m : detail::argument_members<Args>()) {
        using M = typename[:std::meta::type_of(m):];
        if constexpr (detail::member_traits<M>::kind == ParamKind::uniform) {
            using E = typename detail::member_traits<M>::element;
            if constexpr (std::same_as<E, int> || std::same_as<E, unsigned>) {
                ok = ok && (*detail::access::bytes(args.[:m:]) % static_cast<E>(v) == 0);
            }
        }
    }
    return ok;
}

}  // namespace plgpu
