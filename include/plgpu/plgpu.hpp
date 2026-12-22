// plgpu: GPU tile kernels written in standard C++26, turned into shader source at compile time.
//
//     constexpr const char* kMsl = plgpu::compile<plgpu::metal, my_kernel>();
//
// compile<>() runs entirely inside the C++ compiler:
//   1. trace<>(): call the kernel with tracer objects; it records an op graph (trace.hpp, graph.hpp);
//   2. msl::emit() (or the WGSL emitter, wgsl.hpp): walk the graph and write shader source into a constexpr text
//      buffer (detail/text.hpp);
//   3. std::define_static_string (P3491): copy that text into static storage, so it survives the constant
//      evaluation and ends up as a plain `const char[]` in the binary.
// At runtime, hand the text to the OS's Metal compiler (metal_runtime.hpp), WebGPU (webgpu_runtime.hpp) or OpenCL
// (opencl_runtime.hpp).
#pragma once

#include <plgpu/binding.hpp>
#include <plgpu/graph.hpp>
#include <plgpu/msl.hpp>
#include <plgpu/wgsl.hpp>
#include <plgpu/trace.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <span>
#include <meta>
#include <string>

namespace plgpu {

// The argument struct of a kernel `constexpr void k(plgpu::ctx&, const Args&)`.
template <auto Kernel>
using args_of = typename detail::kernel_traits<decltype(Kernel)>::args;

namespace detail {

// A template argument spelled for an identifier: an enumerator's or a function's name, an integer in decimal, true or false. Arguments
// of any other type are all spelled "x".
consteval std::string spell_template_argument(std::meta::info arg) {
    if (std::meta::is_type(arg) || std::meta::is_template(arg)) return "x";  // type_of would throw
    const std::meta::info type = std::meta::dealias(std::meta::type_of(arg));
    if (std::meta::is_enum_type(type)) {
        for (std::meta::info e : std::meta::enumerators_of(type)) {
            if (std::meta::constant_of(e) == arg) return std::string(std::meta::identifier_of(e));
        }
    }
    if (type == ^^int) return format_int(std::meta::extract<int>(arg));
    if (type == ^^unsigned) return format_uint(std::meta::extract<unsigned>(arg));
    if (type == ^^bool) return std::meta::extract<bool>(arg) ? "true" : "false";
    if (std::meta::is_pointer_type(type) && std::meta::is_function_type(std::meta::remove_pointer(type))) {
        // Its name in the compiler's spelling, without scopes and template arguments: "ns::f<int>" -> "f".
        std::string_view text = std::meta::display_string_of(arg);
        text = text.substr(0, text.find('<'));
        return std::string(text.substr(text.find_last_of(":&* (") + 1));  // npos + 1 = 0
    }
    return "x";
}

// A name for a function or type: its identifier, or for a template specialization the template's name plus its
// spelled arguments, joined with '_' (gemv<Format::q8> -> gemv_q8).
consteval std::string readable_name(std::meta::info r) {
    if (std::meta::has_identifier(r)) return std::string(std::meta::identifier_of(r));
    std::string name(std::meta::identifier_of(std::meta::template_of(r)));
    for (std::meta::info arg : std::meta::template_arguments_of(r)) name += "_" + spell_template_argument(arg);
    return name;
}

}  // namespace detail

// The kernel's MSL entry point name: the C++ function's name, or for a template specialization the template's name plus
// its arguments.
template <auto Kernel>
consteval const char* kernel_name() {
    return std::define_static_string(detail::readable_name(std::meta::reflect_function(*Kernel)));
}

// The i-th template argument of a kernel, an int: a block size of gemm<64, 64, 32, 256>, say, for its dispatch grid.
template <auto Kernel>
consteval int template_argument(std::size_t i) {
    return std::meta::extract<int>(std::meta::template_arguments_of(std::meta::reflect_function(*Kernel))[i]);
}

// Which argument members the kernel actually reads or writes, in member order. An unused buffer may stay unbound
// at dispatch (gemv<f32> has no scales).
template <auto Kernel>
consteval auto used_params() {
    std::array<bool, detail::argument_members<args_of<Kernel>>().size()> used{};
    try {
        Graph g;
        trace<Kernel>(g);
        std::ranges::copy(shader_params(g), used.begin());
    } catch (const detail::trace_failure&) {  // reported by compile<>()
    }
    return used;
}

// Whether the WGSL, OpenCL or CUDA text of `Kernel` takes the hidden plgpu_count: its runtime must then pass it.
template <auto Kernel>
consteval bool needs_count() {
    Graph g;
    try {
        trace<Kernel>(g);
    } catch (const detail::trace_failure&) {  // reported by compile<>()
        return false;
    }
    return wgsl_emit::needs_count(g);
}

namespace detail {

// "name(plgpu::program<T, V>&, const Args&)": the kernel's C++ signature, noted in the emitted header.
template <auto Kernel>
consteval std::string source_signature() {
    using Args = args_of<Kernel>;
    constexpr int kThreads = kernel_traits<decltype(Kernel)>::threads;
    constexpr int kVector = kernel_traits<decltype(Kernel)>::vector;
    const std::string context = kThreads == 0 ? std::string("plgpu::ctx&")
                                              : "plgpu::program<" + format_int(kThreads) +
                                                    (kVector > 1 ? ", " + format_int(kVector) : std::string()) + ">&";
    // dealias: ^^Args reflects the alias `Args` itself, whose name is "Args".
    return std::string(kernel_name<Kernel>()) + "(" + context + ", const " + readable_name(std::meta::dealias(^^Args)) +
           "&)";
}

// Both WGSL modules of a kernel, emitted once. `subgroups` is null when the kernel has no reductions (the two modules
// would be identical).
struct WgslSources {
    const char* plain;
    const char* subgroups;
    const char* error = nullptr;  // a trace_failure's message

    // The subgroups module, or the plain one if the kernel has no reductions.
    consteval const char* best() const { return subgroups ? subgroups : plain; }
};
// Each emission is its own variable template, so each is a separate constant evaluation with its own
// -fconstexpr-ops-limit budget (the limit is per evaluation): the base and _aligned modules of a
// large kernel exceed it in one evaluation. The _aligned entry point is a separate, self-contained module rather than
// appended to the base one: concatenating two large texts during constant evaluation is slow. D: the same emission
// spelled as OpenCL C or CUDA C++, in `plain`.
template <auto Kernel, bool Aligned, wgsl_emit::Dialect D = wgsl_emit::Dialect::wgsl>
consteval WgslSources emit_wgsl_part() {
    msl::check_layouts<args_of<Kernel>>();
    try {
        Graph g;
        trace<Kernel>(g);
        if (Aligned && !wgsl_emit::vector_layout(g)) return {nullptr, nullptr};
        const std::string name = std::string(kernel_name<Kernel>()) + (Aligned ? "_aligned" : "");
        const wgsl_emit::Modules m = wgsl_emit::emit_modules(g, name, source_signature<Kernel>(), Aligned, D);
        return {std::define_static_string(m.plain.view()),
                m.differ ? std::define_static_string(m.subgroups.view()) : nullptr};
    } catch (const trace_failure& f) {
        return {nullptr, nullptr, f.message};
    }
}

// compile<metal, K>'s text, or the trace_failure's message.
struct MslSource {
    const char* text = nullptr;
    const char* error = nullptr;
};
template <auto Kernel, bool Checked>
consteval MslSource emit_msl() {
    msl::check_layouts<args_of<Kernel>>();
    try {
        Graph g;
        trace<Kernel>(g);
        const std::string_view name = kernel_name<Kernel>();
        const std::string source = source_signature<Kernel>();
        text out = msl::emit(g, name, source, {.checked = Checked});
        if (!Checked && detail::wants_aligned_variant(g)) {  // a second entry point, chosen at dispatch
            out += msl::emit(g, std::string(name) + "_aligned", source, {.aligned = true, .prelude = false}).view();
        }
        return {std::define_static_string(out.view())};
    } catch (const trace_failure& f) {
        return {nullptr, f.message};
    }
}
template <auto Kernel, bool Checked>
inline constexpr MslSource kMslSource = emit_msl<Kernel, Checked>();

// The message of a failed trace, for static_assert (P2741 takes anything with data() and size()): the error, the
// kernel, and how to find the line.
template <auto Kernel>
consteval std::string_view error_text(const char* e) {
    if (!e) return {};
    return std::define_static_string(std::string(e) + " (in kernel `" + kernel_name<Kernel>() +
                                     "`; build with -DPLGPU_TRACE_LOCATION to see the line)");
}
template <auto Kernel, bool Aligned, wgsl_emit::Dialect D = wgsl_emit::Dialect::wgsl>
inline constexpr WgslSources kWgslPart = emit_wgsl_part<Kernel, Aligned, D>();
template <auto Kernel>
inline constexpr WgslSources kWgslSources = kWgslPart<Kernel, false>;

}  // namespace detail

// Trace `Kernel` and emit it for `Backend`. The argument struct is deduced from the kernel's signature.
template <class Backend, auto Kernel>
consteval const char* compile() {
    static_assert(std::same_as<Backend, metal> || std::same_as<Backend, metal_checked> || std::same_as<Backend, wgsl> ||
                      std::same_as<Backend, wgsl_subgroups> || std::same_as<Backend, opencl> ||
                      std::same_as<Backend, cuda>,
                  "plgpu: the backends are plgpu::metal, metal_checked, wgsl, wgsl_subgroups, opencl and cuda");
    // A kernel error is reported here, as the first error line; -DPLGPU_TRACE_LOCATION shows where.
    if constexpr (std::same_as<Backend, wgsl>) {
        constexpr detail::WgslSources s = detail::kWgslSources<Kernel>;
        static_assert(!s.error, detail::error_text<Kernel>(s.error));
        return s.plain;
    } else if constexpr (std::same_as<Backend, opencl>) {
        constexpr detail::WgslSources s = detail::kWgslPart<Kernel, false, wgsl_emit::Dialect::opencl>;
        static_assert(!s.error, detail::error_text<Kernel>(s.error));
        return s.plain;
    } else if constexpr (std::same_as<Backend, cuda>) {
        constexpr detail::WgslSources s = detail::kWgslPart<Kernel, false, wgsl_emit::Dialect::cuda>;
        static_assert(!s.error, detail::error_text<Kernel>(s.error));
        return s.plain;
    } else if constexpr (std::same_as<Backend, wgsl_subgroups>) {
        constexpr detail::WgslSources s = detail::kWgslSources<Kernel>;
        static_assert(!s.error, detail::error_text<Kernel>(s.error));
        return s.best();
    } else {
        constexpr detail::MslSource s = detail::kMslSource<Kernel, std::same_as<Backend, metal_checked>>;
        static_assert(!s.error, detail::error_text<Kernel>(s.error));
        return s.text;
    }
}

// K's `<name>_aligned` WGSL module, or null if K has none: dispatched when every int uniform is a multiple of the
// vector width. With `subgroups`, the variant for devices with subgroups.
template <auto Kernel>
consteval const char* compile_wgsl_aligned(bool subgroups) {
    constexpr detail::WgslSources s = detail::kWgslPart<Kernel, true>;
    static_assert(!s.error, detail::error_text<Kernel>(s.error));
    return subgroups ? s.best() : s.plain;
}

// K's `<name>_aligned` OpenCL C source (the same condition as WGSL's), or null if K has none.
template <auto Kernel>
consteval const char* compile_opencl_aligned() {
    constexpr detail::WgslSources s = detail::kWgslPart<Kernel, true, wgsl_emit::Dialect::opencl>;
    static_assert(!s.error, detail::error_text<Kernel>(s.error));
    return s.plain;
}

// K's `<name>_aligned` CUDA C++ source, or null if K has none.
template <auto Kernel>
consteval const char* compile_cuda_aligned() {
    constexpr detail::WgslSources s = detail::kWgslPart<Kernel, true, wgsl_emit::Dialect::cuda>;
    static_assert(!s.error, detail::error_text<Kernel>(s.error));
    return s.plain;
}

// Whether compile<metal, K>() also emits K's `<name>_aligned` specialization.
template <auto Kernel>
consteval bool has_aligned_variant() {
    try {
        Graph g;
        trace<Kernel>(g);
        return detail::wants_aligned_variant(g);
    } catch (const detail::trace_failure&) {  // reported by compile<>()
        return false;
    }
}

// Host-checked preconditions: each t.require(cond, message) of kernel K, as a small expression over uniforms and
// literals, copied out of the trace into static storage so the host can evaluate it at dispatch.
struct RequireNode {
    Op op;
    Type type;
    int a = -1, b = -1;  // operands: indices into the same table
    int param = -1;      // Op::param: the argument member's index
    long long imm_i = 0;
    float imm_f = 0.0f;
};
struct Requirement {
    int root;             // index of the condition in the node table
    const char* message;  // the require() message
};

namespace detail {
struct RequireTables {
    std::vector<RequireNode> nodes;
    std::vector<Requirement> requirements;
};
template <auto Kernel>
consteval RequireTables require_tables() {
    RequireTables out;
    try {
        Graph g;
        trace<Kernel>(g);
        std::vector<int> remap(g.nodes.size(), -1);  // graph node -> table index
        auto copy = [&](auto& self, int x) -> int {
            if (remap[static_cast<std::size_t>(x)] >= 0) return remap[static_cast<std::size_t>(x)];
            const Node& n = g.nodes[static_cast<std::size_t>(x)];
            const int a = n.a >= 0 ? self(self, n.a) : -1;
            const int b = n.b >= 0 && n.op != Op::cast && n.op != Op::neg ? self(self, n.b) : -1;
            out.nodes.push_back({n.op, n.type, a, b, n.param, n.imm_i, n.imm_f});
            return remap[static_cast<std::size_t>(x)] = static_cast<int>(out.nodes.size()) - 1;
        };
        for (const Node& n : g.nodes) {
            if (n.op == Op::require) {
                out.requirements.push_back({copy(copy, n.a), std::define_static_string(std::string_view(n.text))});
            }
        }
    } catch (const trace_failure&) {  // reported by compile<>()
    }
    return out;
}
// Both tables from one constant evaluation, so a kernel is traced for them once.
struct RequireSpans {
    std::span<const RequireNode> nodes;
    std::span<const Requirement> requirements;
};
template <auto Kernel>
consteval RequireSpans require_spans() {
    const RequireTables t = require_tables<Kernel>();
    return {std::define_static_array(t.nodes), std::define_static_array(t.requirements)};
}
template <auto Kernel>
inline constexpr RequireSpans kRequire = require_spans<Kernel>();

// One evaluated value, in the C++ type the GPU computes it in. int and unsigned are a 32-bit pattern, so that their
// conversions and wraparound match C++/MSL exactly: (0 - 1) < 5u is false, as in the kernel.
struct HostValue {
    Type type = Type::i32;   // i32, u32 or f32 (a comparison gives i32 0 / 1)
    std::uint32_t bits = 0;  // i32 / u32
    float f = 0.0f;          // f32
};

constexpr std::int32_t as_signed(std::uint32_t b) { return static_cast<std::int32_t>(b); }  // modular (C++20)

// C++'s conversion of v to t: int <-> unsigned keeps the bits; to and from float converts the value.
constexpr HostValue convert(HostValue v, Type t) {
    if (t != Type::f32 && t != Type::u32) t = Type::i32;  // i8 / u8 / b1 promote to int
    if (v.type == t) return v;
    if (t == Type::f32) {
        return {t, 0, v.type == Type::u32 ? static_cast<float>(v.bits) : static_cast<float>(as_signed(v.bits))};
    }
    if (v.type == Type::f32) {
        return {t,
                t == Type::u32 ? static_cast<std::uint32_t>(v.f)
                               : static_cast<std::uint32_t>(static_cast<std::int32_t>(v.f)),
                0};
    }
    return {t, v.bits, 0};
}

constexpr HostValue eval_require(std::span<const RequireNode> nodes, int x, std::span<const HostBinding> args) {
    const RequireNode& n = nodes[static_cast<std::size_t>(x)];
    if (n.op == Op::constant) {
        return n.type == Type::f32 ? HostValue{Type::f32, 0, n.imm_f}
                                   : convert({Type::i32, static_cast<std::uint32_t>(n.imm_i), 0}, n.type);
    }
    if (n.op == Op::param) {
        const void* p = args[static_cast<std::size_t>(n.param)].bytes;
        if (n.type == Type::f32) return {Type::f32, 0, *static_cast<const float*>(p)};
        if (n.type == Type::u32) return {Type::u32, *static_cast<const unsigned*>(p), 0};
        return {Type::i32, static_cast<std::uint32_t>(*static_cast<const int*>(p)), 0};
    }
    const HostValue a0 = eval_require(nodes, n.a, args);
    if (n.op == Op::cast) return convert(a0, n.type);
    if (n.op == Op::lnot) return {Type::i32, a0.bits == 0 ? 1u : 0u, 0};
    if (n.op == Op::neg) {
        const HostValue a = convert(a0, n.type);
        return a.type == Type::f32 ? HostValue{a.type, 0, -a.f} : HostValue{a.type, 0u - a.bits, 0};
    }
    const HostValue b0 = eval_require(nodes, n.b, args);
    auto truth = [](bool v) { return HostValue{Type::i32, v ? 1u : 0u, 0}; };
    if (is_comparison(n.op)) {  // compared in the operands' usual arithmetic conversion, as in C++
        const Type t = promote(nodes[static_cast<std::size_t>(n.a)].type, nodes[static_cast<std::size_t>(n.b)].type);
        const HostValue a = convert(a0, t), b = convert(b0, t);
        auto cmp = [&](auto x, auto y) {
            switch (n.op) {
                case Op::lt:
                    return x < y;
                case Op::le:
                    return x <= y;
                case Op::gt:
                    return x > y;
                case Op::ge:
                    return x >= y;
                case Op::eq:
                    return x == y;
                default:
                    return x != y;
            }
        };
        if (t == Type::f32) return truth(cmp(a.f, b.f));
        if (t == Type::u32) return truth(cmp(a.bits, b.bits));
        return truth(cmp(as_signed(a.bits), as_signed(b.bits)));
    }
    if (n.type == Type::b1) {  // two masks combined with & | ^
        const bool x = a0.bits != 0, y = b0.bits != 0;
        return truth(n.op == Op::bit_and ? x && y : n.op == Op::bit_or ? x || y : x != y);
    }
    if (n.op == Op::shl || n.op == Op::shr) {  // the left operand's type; a count >= 32 is masked, as GPUs do
        const HostValue a = convert(a0, n.type);
        const unsigned count = convert(b0, Type::u32).bits & 31u;
        if (n.op == Op::shl) return {a.type, a.bits << count, 0};
        return a.type == Type::u32 ? HostValue{a.type, a.bits >> count, 0}
                                   : HostValue{a.type, static_cast<std::uint32_t>(as_signed(a.bits) >> count), 0};
    }
    const HostValue a = convert(a0, n.type), b = convert(b0, n.type);  // arithmetic: in the result type
    if (a.type == Type::f32) {
        switch (n.op) {
            case Op::add:
                return {a.type, 0, a.f + b.f};
            case Op::sub:
                return {a.type, 0, a.f - b.f};
            case Op::mul:
                return {a.type, 0, a.f * b.f};
            case Op::div:
                return {a.type, 0, a.f / b.f};
            case Op::max:
                return {a.type, 0, a.f > b.f ? a.f : b.f};
            case Op::min:
                return {a.type, 0, a.f < b.f ? a.f : b.f};
            default:
                return {};
        }
    }
    const bool is_unsigned = a.type == Type::u32;
    const bool a_less = is_unsigned ? a.bits < b.bits : as_signed(a.bits) < as_signed(b.bits);
    switch (n.op) {
        case Op::add:
            return {a.type, a.bits + b.bits, 0};  // modular, like the GPU (no signed-overflow UB here)
        case Op::sub:
            return {a.type, a.bits - b.bits, 0};
        case Op::mul:
            return {a.type, a.bits * b.bits, 0};
        case Op::div:
        case Op::mod: {
            // Division by zero is undefined in C++ and MSL; the check treats it as 0 (which fails `== 0`-style tests
            // only if the user's condition says so). INT_MIN / -1 likewise.
            if (b.bits == 0 || (!is_unsigned && as_signed(a.bits) == INT32_MIN && as_signed(b.bits) == -1)) {
                return {a.type, 0, 0};
            }
            if (is_unsigned) return {a.type, n.op == Op::div ? a.bits / b.bits : a.bits % b.bits, 0};
            const std::int32_t q =
                n.op == Op::div ? as_signed(a.bits) / as_signed(b.bits) : as_signed(a.bits) % as_signed(b.bits);
            return {a.type, static_cast<std::uint32_t>(q), 0};
        }
        case Op::max:
            return a_less ? b : a;
        case Op::min:
            return a_less ? a : b;
        case Op::bit_and:
            return {a.type, a.bits & b.bits, 0};
        case Op::bit_or:
            return {a.type, a.bits | b.bits, 0};
        case Op::bit_xor:
            return {a.type, a.bits ^ b.bits, 0};
        default:
            return {};
    }
}
}  // namespace detail

// The first failed require() of kernel K for these arguments, as "<kernel>: requires <message>", or empty. Both
// runtimes call it before encoding a dispatch.
template <auto Kernel>
std::string check_requirements(const args_of<Kernel>& args) {
    if constexpr (detail::kRequire<Kernel>.requirements.empty()) {
        return {};
    } else {
        const auto host = host_bindings(args);
        for (const Requirement& r : detail::kRequire<Kernel>.requirements) {
            if (detail::eval_require(detail::kRequire<Kernel>.nodes, r.root, host).bits == 0) {
                return std::string(kernel_name<Kernel>()) + ": requires " + r.message;
            }
        }
        return {};
    }
}

}  // namespace plgpu
