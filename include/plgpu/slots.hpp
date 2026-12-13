// plgpu/slots.hpp: which buffer slot each kernel argument binds to.
//
// A kernel parameter `device float* x [[buffer(3)]]` reads whatever the host bound at slot 3. If the shader and
// the host disagree about a number, the kernel silently reads the wrong data. So there's exactly one function
// that assigns slots, slot_table<Args>(), and both the MSL emitter and the host binder read it.
//
// Rules, like enum values: a member annotated [[=plgpu::slot{n}]] gets slot n; any other member gets the previous
// member's slot + 1, and the first defaults to 0.
#pragma once

#include <plgpu/detail/format.hpp>

#include <array>
#include <cstddef>
#include <meta>
#include <string>
#include <string_view>

namespace plgpu {

// Annotation (P3394): [[=plgpu::slot{2}]] on an argument member pins its buffer slot.
struct slot {
    int index;
};

namespace detail {

// Metal's buffer argument table has 31 entries per kernel function (Apple, "Metal feature set tables": "Maximum
// number of entries in the buffer argument table, per graphics or kernel function").
inline constexpr int kMaxBufferSlots = 31;

template <class Args>
consteval auto argument_members() {
    return std::define_static_array(std::meta::nonstatic_data_members_of(^^Args, std::meta::access_context::current()));
}

template <class Args>
consteval std::array<int, argument_members<Args>().size()> compute_slots() {
    std::array<int, argument_members<Args>().size()> slots{};
    int next = 0;
    std::size_t i = 0;
    for (std::meta::info m : argument_members<Args>()) {
        int s = next;
        for (std::meta::info a : std::meta::annotations_of(m)) {
            // Annotation values reflect as `const T`.
            if (std::meta::type_of(a) == ^^const plgpu::slot) s = std::meta::extract<plgpu::slot>(a).index;
        }
        slots[i++] = s;
        next = s + 1;
    }
    return slots;
}

// "" if the slot table is valid; otherwise a message naming the offending members.
template <class Args>
consteval std::string slot_error() {
    constexpr auto slots = compute_slots<Args>();
    const auto members = argument_members<Args>();
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const std::string name(std::meta::display_string_of(members[i]));
        if (slots[i] < 0 || slots[i] >= kMaxBufferSlots) {
            return "plgpu: argument `" + name + "` uses buffer slot " + format_int(slots[i]) +
                   ", outside Metal's 0..30 (31 buffer slots per kernel)";
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (slots[j] == slots[i]) {
                return "plgpu: arguments `" + std::string(std::meta::display_string_of(members[j])) + "` and `" + name +
                       "` both use buffer slot " + format_int(slots[i]);
            }
        }
    }
    return "";
}

}  // namespace detail

// The buffer slot of each member of Args, in member order. Invalid tables are a compile error.
template <class Args>
consteval auto slot_table() {
    static_assert(detail::slot_error<Args>().empty(),
                  std::string_view(std::define_static_string(detail::slot_error<Args>())));
    return detail::compute_slots<Args>();
}

}  // namespace plgpu
