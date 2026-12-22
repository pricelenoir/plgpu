// plgpu/trace.hpp: tracer types. Calling a kernel with these records what it computes into a Graph.
//
// How tracing works. A kernel is an ordinary constexpr C++ function:
//
//     constexpr void silu_mul(plgpu::ctx& t, const SiluMulArgs& p) {
//       auto g = t.load(p.gate_up, t.global_id());
//       t.store(p.act, t.global_id(), g * 2.0f);
//     }
//
// compile<>() calls it once, during constant evaluation, with a ctx and an argument struct whose members are
// wired to a Graph. Nothing is computed: `t.load` appends a load node and returns a `value` naming it, and
// `g * 2.0f` appends a mul node. When the function returns, the graph holds the kernel's whole dataflow. It's the
// same idea as JAX's tracing, except that it runs inside the C++ compiler.
//
// Consequences of tracing:
// * Ordinary C++ control flow runs *during tracing*. A `for (int k = 0; k < 4; ++k)` loop unrolls into 4 copies
//   of its body, which is often what you want for GPU code.
// * A branch on a traced value can't work: at trace time there's no number to branch on. `if (g > 0)` fails to
//   compile (a comparison gives a traced mask, whose bool conversion is deleted with a message). Runtime choices
//   are DSL constructs instead: plgpu::where (select) and ctx::for_range (a loop with a runtime trip count).
//
// Program kernels take a plgpu::program<T>&: one threadgroup of T threads runs each program instance, and values come
// in two kinds (Node::size):
// * a scalar is the same in every thread of the program. Scalars are built only from literals, uniforms, program_id,
//   scalar loads, reductions and other scalars, so they're uniform by construction;
// * a tile of N elements is spread across the threads, with thread tid holding positions tid + T*e. Combining a scalar
//   with a tile broadcasts it.
#pragma once

#include <plgpu/graph.hpp>
#include <plgpu/slots.hpp>

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <meta>
#include <stdfloat>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

namespace plgpu {

// A bfloat16 value: the top 16 bits of a float32 (8-bit exponent, 7-bit mantissa). It's a buffer element type for
// half-width weights (MSL `bfloat`, Metal 3.1+). Kernels cast it to float before doing math with it.
struct bf16 {
    std::uint16_t bits = 0;
    // Round to nearest even (NaN not special-cased: test and weight data are finite).
    static constexpr bf16 from_float(float f) {
        const auto u = std::bit_cast<std::uint32_t>(f);
        return {static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16)};
    }
    constexpr float to_float() const { return std::bit_cast<float>(std::uint32_t{bits} << 16); }
};

// An IEEE binary16 value (MSL `half`): a buffer element type for half-width weights, cast to float before math, like
// bf16. Metal, OpenCL and CUDA only: the WGSL emitter rejects it.
struct half {
    std::uint16_t bits = 0;
    static constexpr half from_float(float f) { return {std::bit_cast<std::uint16_t>(static_cast<std::float16_t>(f))}; }
    constexpr float to_float() const { return static_cast<float>(std::bit_cast<std::float16_t>(bits)); }
};

namespace detail {
struct access;

template <class T>
consteval Type element_type() {
    if constexpr (std::same_as<T, float>) {
        return Type::f32;
    } else if constexpr (std::same_as<T, int>) {
        return Type::i32;
    } else if constexpr (std::same_as<T, unsigned>) {
        return Type::u32;
    } else if constexpr (std::same_as<T, std::int8_t>) {
        return Type::i8;
    } else if constexpr (std::same_as<T, std::uint8_t>) {
        return Type::u8;
    } else if constexpr (std::same_as<T, plgpu::bf16>) {
        return Type::bf16;
    } else if constexpr (std::same_as<T, plgpu::half>) {
        return Type::f16;
    } else {
        static_assert(false,
                      "plgpu: element types are float, int, unsigned, int8_t, uint8_t, plgpu::bf16 or plgpu::half");
    }
}

// C++'s integer promotion: arithmetic on 8-bit integers happens in int.
constexpr Type promote_one(Type t) { return t == Type::i8 || t == Type::u8 ? Type::i32 : t; }

// The C++ usual arithmetic conversions for int, unsigned and float. MSL (C++14-based) and our emitted types agree
// on them. (b1 never reaches here: binary() rejects masks in arithmetic.)
constexpr Type promote(Type a, Type b) {
    a = promote_one(a);
    b = promote_one(b);
    if (a == Type::f32 || b == Type::f32) return Type::f32;
    if (a == Type::u32 || b == Type::u32) return Type::u32;
    return Type::i32;
}
}  // namespace detail

// A value computed by the kernel, during tracing: a handle to one node of the graph.
class value {
public:
    constexpr Type type() const { return g_->nodes[id_].type; }
    constexpr int size() const { return g_->nodes[id_].size; }  // 0 for a scalar, N for a tile
    constexpr int cols() const { return g_->nodes[id_].cols; }  // 0 unless a 2-D tile

    // `if (v)` would need the runtime value, which doesn't exist at trace time.
    explicit operator bool() const = delete (
        "plgpu: a traced value has no value at compile time, so C++ `if` can't branch on it; "
        "runtime choices need a plgpu construct (where/for_range)");
    // std::sqrt(v), std::exp(v), float f = v: there's no number yet. Deleted with a hint (P2573), so the error is one
    // line instead of a libstdc++ overload list.
    operator float() const = delete (
        "plgpu: a traced value isn't a number at compile time; use plgpu's math (plgpu::sqrt, plgpu::rsqrt, "
        "plgpu::exp, plgpu::log, plgpu::tanh, plgpu::abs, plgpu::max, plgpu::min) instead of std:: functions");

    // Element k of a 1-D tile as a scalar, the same in every thread. k is a C++ int, so it's known while tracing:
    // `x[0]`, `x[N - 1]`. Program kernels only; float, int or unsigned tiles.
    constexpr value operator[](int k) const;

private:
    friend struct detail::access;
    constexpr value(Graph* g, int id) : g_(g), id_(id) {}
    Graph* g_;
    int id_;
};

// Kernel argument members. Each has two lives:
//   - while tracing, it names a kernel parameter (and a uniform turns into a graph value when used);
//   - on the host, it holds what gets bound: a buffer handle, or a value.
// So the one argument struct is both the kernel's parameter list and the host's call arguments.

// A host buffer that can bind to an argument with element type T: metal_runtime::TypedBuffer<T>, or any backend's
// buffer with the same three members.
template <class B, class T>
concept buffer_of = std::same_as<typename B::value_type, T> && requires(const B& b) {
    { b.native_handle() } -> std::convertible_to<void*>;
    { b.size() } -> std::convertible_to<std::size_t>;
};

namespace detail {
// Anything that looks like a buffer, whatever its element type. It lets a mismatched element type reach a
// constructor with a clear static_assert, instead of a "no viable conversion" error.
template <class B>
concept any_buffer = requires(const B& b) {
    typename B::value_type;
    { b.native_handle() } -> std::convertible_to<void*>;
};
template <class B, class T, template <class> class Arg>
consteval std::string_view buffer_mismatch() {
    return std::define_static_string(
        "plgpu: a buffer of `" +
        std::string(std::meta::display_string_of(std::meta::dealias(^^typename B::value_type))) +
        "` can't bind to a `" + std::string(std::meta::display_string_of(^^Arg<T>)) +
        "` argument: the element types must match");
}
}  // namespace detail

// A read-only GPU buffer of T. In MSL: `device const T* name [[buffer(slot)]]`.
template <class T>
class in {
public:
    constexpr in() = default;
    template <detail::any_buffer B>
    in(const B& b) : native_(b.native_handle()), size_(b.size()) {  // NOLINT: implicit on purpose ({.x = buf})
        static_assert(buffer_of<B, T>, detail::buffer_mismatch<B, T, in>());
    }

private:
    friend struct detail::access;
    void* native_ = nullptr;  // host: the bound buffer
    std::size_t size_ = 0;    // host: its length in elements
    int param_ = -1;          // tracing: index into Graph::params
};

// A writable GPU buffer of T. In MSL: `device T* name [[buffer(slot)]]`.
template <class T>
class out {
public:
    constexpr out() = default;
    template <detail::any_buffer B>
    out(const B& b) : native_(b.native_handle()), size_(b.size()) {  // NOLINT: implicit on purpose
        static_assert(buffer_of<B, T>, detail::buffer_mismatch<B, T, out>());
    }

private:
    friend struct detail::access;
    void* native_ = nullptr;
    std::size_t size_ = 0;
    int param_ = -1;
};

// One value of T shared by every thread. In MSL: `constant T& name [[buffer(slot)]]`. While tracing, using it in
// arithmetic reads it, so it converts to a traced value. On the host it holds the value to send.
template <class T>
class uniform {
    // require() reads uniforms on the host as 32-bit values (eval_require), so narrower types would read padding.
    static_assert(std::same_as<T, int> || std::same_as<T, unsigned> || std::same_as<T, float>,
                  "plgpu: uniform<T> takes int, unsigned or float");

public:
    constexpr uniform() = default;
    constexpr uniform(T v) : value_(v) {}  // NOLINT: implicit on purpose ({.n = 4})
    constexpr operator value() const;

private:
    friend struct detail::access;
    T value_{};           // host: the value every thread sees
    Graph* g_ = nullptr;  // tracing
    int param_ = -1;      // tracing
};

// A zero-filled array of N ints or unsigneds in threadgroup memory, one per program: made by t.shared<T, N>(), updated
// with t.atomic_add(array, index, v) and read with t.load(array, index).
template <class T>
class shared_array {
private:
    friend struct detail::access;
    int node_ = -1;  // the shared node
};

namespace detail {

template <class T>
inline constexpr bool is_uniform = false;
template <class T>
inline constexpr bool is_uniform<uniform<T>> = true;

template <class T>
concept traced = std::same_as<T, value> || is_uniform<T>;
// Literals are checked in lift(), so that a double literal gets a useful message rather than "no operator+".
template <class T>
concept operand = traced<T> || std::is_arithmetic_v<T>;

// The one place that touches the tracer types' internals.
struct access {
    static constexpr value make(Graph& g, const Node& n) { return value(&g, g.push(n)); }
    static constexpr value wrap(Graph& g, int id) { return value(&g, id); }
    static constexpr int id(const value& v) { return v.id_; }

    template <class T>
    static constexpr Graph* graph_of(const T& x) {
        if constexpr (std::same_as<T, value> || is_uniform<T>) {
            return x.g_;
        } else {
            return nullptr;
        }
    }

    template <class T>
    static constexpr int param(const in<T>& b) {
        return b.param_;
    }
    template <class T>
    static constexpr int param(const out<T>& b) {
        return b.param_;
    }

    // Wire one argument member to the graph (tracing setup, in trace<>()).
    template <class T>
    static constexpr void bind(in<T>& m, Graph&, int p) {
        m.param_ = p;
    }
    template <class T>
    static constexpr void bind(out<T>& m, Graph&, int p) {
        m.param_ = p;
    }
    template <class T>
    static constexpr void bind(uniform<T>& m, Graph& g, int p) {
        m.g_ = &g;
        m.param_ = p;
    }
    // Host side: what to bind for one member (binding.hpp).
    template <class T>
    static constexpr void* native(const in<T>& b) {
        return b.native_;
    }
    template <class T>
    static constexpr void* native(const out<T>& b) {
        return b.native_;
    }
    template <class T>
    static constexpr const T* bytes(const uniform<T>& u) {
        return &u.value_;
    }
    template <class T>
    static constexpr std::size_t length(const in<T>& b) {
        return b.size_;
    }
    template <class T>
    static constexpr std::size_t length(const out<T>& b) {
        return b.size_;
    }

    template <class T>
    static constexpr int node(const shared_array<T>& a) {
        return a.node_;
    }
    template <class T>
    static constexpr shared_array<T> make_shared(int node) {
        shared_array<T> a;
        a.node_ = node;
        return a;
    }

    template <class T>
    static constexpr value read(const uniform<T>& u) {
        return make(*u.g_, {.op = Op::param, .type = element_type<T>(), .param = u.param_});
    }
};

// Turn any operand into a graph value: literals become constant nodes.
template <operand T>
constexpr value lift(Graph& g, const T& x) {
    if constexpr (std::same_as<T, value>) {
        return x;
    } else if constexpr (is_uniform<T>) {
        return access::read(x);
    } else if constexpr (std::same_as<T, double>) {
        static_assert(false, "plgpu: Apple GPUs have no double; write a float literal (1.0f)");
        return access::make(g, {});
    } else if constexpr (!std::same_as<T, int> && !std::same_as<T, unsigned> && !std::same_as<T, float>) {
        static_assert(false, "plgpu: literals in kernels must be int, unsigned or float");
        return access::make(g, {});
    } else if constexpr (std::same_as<T, float>) {
        return access::make(g, {.op = Op::constant, .type = Type::f32, .imm_f = x});
    } else {
        return access::make(g, {.op = Op::constant, .type = element_type<T>(), .imm_i = x});
    }
}

// The size of an op's result: scalars (size 0) broadcast; two tiles must have the same length.
constexpr int combined_size(int a, int b) {
    if (a == 0) return b;
    if (b == 0 || a == b) return a;
    trace_error("plgpu: tiles of different lengths can't be combined");
    return a;
}

// The shape of an elementwise op's result. Scalars broadcast; 1-D tiles must match; 2-D tiles must match, except that a
// column vector (R x 1) broadcasts across an R x C tile, as in flash attention's
// `s - m_new`. A 1-D tile and a 2-D tile don't combine.
struct Shape {
    int size = 0;
    int cols = 0;
};
constexpr Shape combine(Shape a, Shape b) {
    if (a.size == 0) return b;
    if (b.size == 0) return a;
    if (a.cols == 0 && b.cols == 0) return {combined_size(a.size, b.size), 0};
    if (a.cols == 0 || b.cols == 0) {
        trace_error("plgpu: a 1-D tile and a 2-D tile can't be combined");
        return a;
    }
    if (a.size == b.size && a.cols == b.cols) return a;
    if (b.cols == 1 && b.size == a.size / a.cols) return a;  // column vector broadcast across a's columns
    if (a.cols == 1 && a.size == b.size / b.cols) return b;
    trace_error("plgpu: 2-D tiles of different shapes can't be combined (only an R x 1 column vector broadcasts)");
    return a;
}
constexpr Shape shape_of(const Node& n) { return {n.size, n.cols}; }
constexpr Shape shape_of(const value& v) { return {v.size(), v.cols()}; }

constexpr bool is_comparison(Op op) {
    return op == Op::lt || op == Op::le || op == Op::gt || op == Op::ge || op == Op::eq || op == Op::ne;
}
constexpr bool is_bitwise(Op op) {
    return op == Op::bit_and || op == Op::bit_or || op == Op::bit_xor || op == Op::shl || op == Op::shr;
}

// Whether node x is computed from uniforms and literals only, with ops the host evaluator knows.
constexpr bool host_computable(const Graph& g, int x) {
    const Node& n = g.nodes[x];
    switch (n.op) {
        case Op::constant:
        case Op::param:
            return true;
        case Op::neg:
        case Op::cast:
        case Op::lnot:
            return host_computable(g, n.a);
        case Op::add:
        case Op::sub:
        case Op::mul:
        case Op::div:
        case Op::mod:
        case Op::max:
        case Op::min:
        case Op::lt:
        case Op::le:
        case Op::gt:
        case Op::ge:
        case Op::eq:
        case Op::ne:
        case Op::bit_and:
        case Op::bit_or:
        case Op::bit_xor:
        case Op::shl:
        case Op::shr:
            return host_computable(g, n.a) && host_computable(g, n.b);
        default:
            return false;
    }
}

// `(x >= lo) & (x < hi)` as one unsigned compare. Metal's compiler doesn't fold the pair (it can't know hi >= lo).
// unsigned(x - lo) < (hi > lo ? unsigned(hi - lo) : 0) is exact for every int
// or unsigned x when lo and hi are uniform (the width is computed once per program).
struct RangeTest {
    int x = -1, bound = -1;
    bool lower = false;
};
constexpr RangeTest range_test(const Graph& g, int id) {
    const Node& n = g.nodes[id];
    auto integer = [&](int v) { return g.nodes[v].type == Type::i32 || g.nodes[v].type == Type::u32; };
    if (n.op != Op::ge && n.op != Op::le && n.op != Op::lt && n.op != Op::gt) return {};
    if (!integer(n.a) || !integer(n.b)) return {};
    // x >= lo, lo <= x: lower bounds; x < hi, hi > x: upper bounds. The bound must be uniform and x not.
    const bool x_first = n.op == Op::ge || n.op == Op::lt;
    const int x = x_first ? n.a : n.b, bound = x_first ? n.b : n.a;
    if (!host_computable(g, bound) || host_computable(g, x)) return {};
    return {x, bound, n.op == Op::ge || n.op == Op::le};
}
constexpr void and_leaves(const Graph& g, int id, std::vector<int>& out) {
    const Node& n = g.nodes[id];
    if (n.op == Op::bit_and && n.type == Type::b1) {
        and_leaves(g, n.a, out);
        and_leaves(g, n.b, out);
    } else {
        out.push_back(id);
    }
}

template <class A, class B>
constexpr Graph& graph_of_either(const A& a, const B& b) {
    return access::graph_of(a) ? *access::graph_of(a) : *access::graph_of(b);
}

// The & of masks x and y with each lower/upper bound pair on one value folded into one unsigned compare, or -1 when
// there's no pair. The leaves of the & chain are rebuilt left to right; the replaced compares are left unused, and
// host_only() skips them.
constexpr int fold_ranges(Graph& g, int x, int y) {
    std::vector<int> leaves;
    and_leaves(g, x, leaves);
    and_leaves(g, y, leaves);
    std::vector<int> terms;
    std::vector<bool> used(leaves.size(), false);
    bool any = false;
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        if (used[i]) continue;
        const RangeTest lo = range_test(g, leaves[i]);
        std::size_t match = leaves.size();
        if (lo.x >= 0) {
            for (std::size_t j = i + 1; j < leaves.size() && match == leaves.size(); ++j) {
                const RangeTest hi = range_test(g, leaves[j]);
                if (!used[j] && hi.x == lo.x && hi.lower != lo.lower &&
                    promote(g.nodes[lo.x].type, g.nodes[lo.bound].type) ==
                        promote(g.nodes[hi.x].type, g.nodes[hi.bound].type)) {
                    match = j;
                }
            }
        }
        if (match == leaves.size()) {
            terms.push_back(leaves[i]);
            continue;
        }
        used[match] = true;
        any = true;
        const RangeTest other = range_test(g, leaves[match]);
        const int lo_id = lo.lower ? lo.bound : other.bound, hi_id = lo.lower ? other.bound : lo.bound;
        const Node xn = g.nodes[lo.x];  // a copy: push() may reallocate the node vector
        // The compares' own type (C++'s usual conversions): unsigned if either side is.
        const Type t = promote(promote(xn.type, g.nodes[lo_id].type), g.nodes[hi_id].type);
        auto make = [&](const Node& n) { return g.push(n); };
        auto as_u32 = [&](int v) {
            return g.nodes[v].type == Type::u32 ? v
                                                : make({.op = Op::cast,
                                                        .type = Type::u32,
                                                        .a = v,
                                                        .size = g.nodes[v].size,
                                                        .cols = g.nodes[v].cols});
        };
        auto as_t = [&](int v) { return g.nodes[v].type == t ? v : make({.op = Op::cast, .type = t, .a = v}); };
        const bool lo_zero =
            g.nodes[lo_id].op == Op::constant && g.nodes[lo_id].imm_i == 0 && g.nodes[lo_id].type != Type::f32;
        const int nonempty = make({.op = Op::gt, .type = Type::b1, .a = as_t(hi_id), .b = as_t(lo_id)});
        int width = as_u32(hi_id);
        if (!lo_zero) width = make({.op = Op::sub, .type = Type::u32, .a = width, .b = as_u32(lo_id)});
        const int zero = make({.op = Op::constant, .type = Type::u32, .imm_i = 0});
        width = make({.op = Op::select, .type = Type::u32, .a = nonempty, .b = width, .c = zero});
        int offset = as_u32(lo.x);
        if (!lo_zero) {
            offset = make(
                {.op = Op::sub, .type = Type::u32, .a = offset, .b = as_u32(lo_id), .size = xn.size, .cols = xn.cols});
        }
        terms.push_back(
            make({.op = Op::lt, .type = Type::b1, .a = offset, .b = width, .size = xn.size, .cols = xn.cols}));
    }
    if (!any) return -1;
    int result = terms[0];
    for (std::size_t i = 1; i < terms.size(); ++i) {
        const Shape s = combine(shape_of(g.nodes[result]), shape_of(g.nodes[terms[i]]));
        result =
            g.push({.op = Op::bit_and, .type = Type::b1, .a = result, .b = terms[i], .size = s.size, .cols = s.cols});
    }
    return result;
}

template <operand A, operand B>
constexpr value binary(Op op, const A& a, const B& b) {
    Graph& g = graph_of_either(a, b);
    const value x = lift(g, a);
    const value y = lift(g, b);
    const Shape shape = combine(shape_of(x), shape_of(y));
    if (x.type() == Type::b1 || y.type() == Type::b1) {
        // Two masks combine with & | ^; anything else with a mask is a mistake.
        if (x.type() != Type::b1 || y.type() != Type::b1 ||
            !(op == Op::bit_and || op == Op::bit_or || op == Op::bit_xor)) {
            trace_error(
                "plgpu: a mask (comparison result) can only be combined with another mask (& | ^ !), or used by "
                "where() and as a load/store mask");
        }
        if (op == Op::bit_and) {
            if (const int folded = fold_ranges(g, access::id(x), access::id(y)); folded >= 0) {
                return access::wrap(g, folded);
            }
        }
        return access::make(g, {.op = op,
                                .type = Type::b1,
                                .a = access::id(x),
                                .b = access::id(y),
                                .size = shape.size,
                                .cols = shape.cols});
    }
    if (x.type() == Type::bf16 || y.type() == Type::bf16 || x.type() == Type::f16 || y.type() == Type::f16) {
        trace_error("plgpu: cast a bf16 or half value to float (plgpu::cast<float>) before doing arithmetic with it");
    }
    // Shifts take the (promoted) type of their left operand, like C++; everything else uses the usual conversions.
    const Type t = (op == Op::shl || op == Op::shr) ? promote_one(x.type()) : promote(x.type(), y.type());
    if (op == Op::mod && t == Type::f32) trace_error("plgpu: % needs integer operands");
    if (is_bitwise(op) && t == Type::f32) trace_error("plgpu: bitwise operators need integer operands");
    return access::make(g, {.op = op,
                            .type = is_comparison(op) ? Type::b1 : t,
                            .a = access::id(x),
                            .b = access::id(y),
                            .size = shape.size,
                            .cols = shape.cols});
}

template <traced A>
constexpr value unary(Op op, const A& a, bool float_only) {
    const value x = a;
    if (x.type() == Type::b1 || x.type() == Type::bf16 || x.type() == Type::f16 ||
        (float_only && x.type() != Type::f32)) {
        trace_error(
            "plgpu: exp, log, sqrt, rsqrt, tanh and abs need float operands; negation needs a number (cast bf16 first)");
    }
    return access::make(
        *access::graph_of(x),
        {.op = op, .type = promote_one(x.type()), .a = access::id(x), .size = x.size(), .cols = x.cols()});
}

// A reduction adds in every lane, so masked-off lanes must hold its identity: 0 for a sum, -inf for a max. A masked
// load's fill value that went through math (such as `x - mean` on fill-0 lanes) is caught here.
constexpr void check_masked_lanes(const Graph& g, Op op, int x) {
    const Lanes l = g.nodes[x].lanes;
    if (!l.masked) return;
    const Type t = g.nodes[x].type;
    if (op == Op::reduce_argmax) op = Op::reduce_max;
    if (op == Op::scan_sum) op = Op::reduce_sum;
    if (t != Type::f32 && op != Op::reduce_sum) {  // integers: the type's lowest (max) or highest (min) value
        const float lowest = t == Type::u32 ? 0.0f : -2147483648.0f;
        const float highest = t == Type::u32 ? 4294967040.0f : 2147483520.0f;  // within float rounding of the max
        if (op == Op::reduce_max && !(l.known && l.v <= lowest)) {
            trace_error(
                "plgpu: max/argmax of an integer tile whose masked-off lanes aren't the type's lowest value; load "
                "with that fill (INT_MIN, or 0u), or re-mask with where()");
        }
        if (op == Op::reduce_min && !(l.known && l.v >= highest)) {
            trace_error(
                "plgpu: min of an integer tile whose masked-off lanes aren't the type's highest value; load with "
                "that fill (INT_MAX, or 0xffffffffu), or re-mask with where()");
        }
        return;
    }
    if (op == Op::reduce_min && !(l.known && l.v >= kFloor)) {
        trace_error(
            "plgpu: min of a tile whose masked-off lanes aren't +infinity; load with a "
            "std::numeric_limits<float>::infinity() fill, or re-mask: where(mask, v, infinity)");
    }
    if (op == Op::reduce_sum && !(l.known && l.v == 0.0f)) {
        trace_error(
            "plgpu: sum of a tile whose masked-off lanes aren't 0 (a masked load's fill value went through "
            "math, e.g. `x - mean`); re-mask before reducing: where(mask, v, 0.0f)");
    }
    if (op == Op::reduce_max && !(l.known && l.v <= -kFloor)) {  // -inf, or a floor such as -1e30f
        trace_error(
            "plgpu: max of a tile whose masked-off lanes aren't -infinity; load with a "
            "-std::numeric_limits<float>::infinity() fill, or re-mask: where(mask, v, -infinity)");
    }
}

template <traced A>
constexpr value reduce(Op op, const A& a) {
    const value x = a;
    Graph& g = *access::graph_of(x);
    if (g.threads == 0) trace_error("plgpu: reductions need a program kernel (plgpu::program<T>)");
    if (x.size() == 0) trace_error("plgpu: sum/max of one argument reduce a tile; this value is a scalar");
    if (x.cols() > 0) trace_error("plgpu: sum/max/min/cumsum reduce a 1-D tile; for a 2-D tile use row_sum/row_max");
    if (x.type() != Type::f32 && x.type() != Type::i32 && x.type() != Type::u32) {
        trace_error("plgpu: reductions and scans take float, int or unsigned tiles (cast narrow types first)");
    }
    check_masked_lanes(g, op, access::id(x));
    if (op == Op::scan_sum) {  // a tile like its input
        return access::make(g, {.op = op, .type = x.type(), .a = access::id(x), .size = x.size()});
    }
    // result: a scalar; argmax's is the position, its value a second node (argmax_value)
    return access::make(g, {.op = op, .type = op == Op::reduce_argmax ? Type::u32 : x.type(), .a = access::id(x)});
}

template <traced A>
constexpr value row_reduce(Op op, const A& a) {
    const value x = a;
    Graph& g = *access::graph_of(x);
    if (g.threads == 0) trace_error("plgpu: row reductions need a program kernel (plgpu::program<T>)");
    if (x.cols() <= 1) trace_error("plgpu: row_sum/row_max reduce a 2-D tile's rows");
    if (x.type() != Type::f32) trace_error("plgpu: row reductions support float tiles");
    check_masked_lanes(g, op == Op::row_sum ? Op::reduce_sum : Op::reduce_max, access::id(x));
    // result: a column vector, one value per row
    return access::make(g, {.op = op, .type = Type::f32, .a = access::id(x), .size = x.size() / x.cols(), .cols = 1});
}

}  // namespace detail

template <class T>
constexpr uniform<T>::operator value() const {
    return detail::access::read(*this);
}

constexpr value value::operator[](int k) const {
    const Node& n = g_->nodes[id_];
    if (g_->threads == 0) detail::trace_error("plgpu: tile[k] needs a program kernel (plgpu::program<T>)");
    if (n.size == 0 || n.cols > 0) detail::trace_error("plgpu: tile[k] reads an element of a 1-D tile");
    if (n.type != Type::f32 && n.type != Type::i32 && n.type != Type::u32) {
        detail::trace_error("plgpu: tile[k] reads float, int or unsigned tiles (cast narrow types first)");
    }
    if (k < 0 || k >= n.size) detail::trace_error("plgpu: tile[k] with k outside the tile");
    return detail::access::make(*g_, {.op = Op::element, .type = n.type, .a = id_, .imm_i = k});
}

// Arithmetic and comparisons, elementwise on tiles. Each operator needs at least one traced operand (otherwise it's
// plain C++ arithmetic, computed now). A comparison gives a mask, for where() and load/store.
#define PLGPU_BINARY_OPERATOR(symbol, op)                     \
    template <detail::operand A, detail::operand B>           \
        requires(detail::traced<A> || detail::traced<B>)      \
    constexpr value operator symbol(const A& a, const B& b) { \
        return detail::binary(Op::op, a, b);                  \
    }
PLGPU_BINARY_OPERATOR(+, add)
PLGPU_BINARY_OPERATOR(-, sub)
PLGPU_BINARY_OPERATOR(*, mul)
PLGPU_BINARY_OPERATOR(/, div)
PLGPU_BINARY_OPERATOR(%, mod)
PLGPU_BINARY_OPERATOR(<, lt)
PLGPU_BINARY_OPERATOR(<=, le)
PLGPU_BINARY_OPERATOR(>, gt)
PLGPU_BINARY_OPERATOR(>=, ge)
PLGPU_BINARY_OPERATOR(==, eq)
PLGPU_BINARY_OPERATOR(!=, ne)
PLGPU_BINARY_OPERATOR(&, bit_and)
PLGPU_BINARY_OPERATOR(|, bit_or)
PLGPU_BINARY_OPERATOR(^, bit_xor)
PLGPU_BINARY_OPERATOR(<<, shl)
PLGPU_BINARY_OPERATOR(>>, shr)
#undef PLGPU_BINARY_OPERATOR

// Convert to T (float, int, unsigned): MSL `T(x)`. The way out of the storage types: plgpu::cast<float>(q).
template <class T, detail::traced A>
constexpr value cast(const A& a) {
    const value x = a;
    return detail::access::make(*detail::access::graph_of(x), {.op = Op::cast,
                                                               .type = detail::element_type<T>(),
                                                               .a = detail::access::id(x),
                                                               .size = x.size(),
                                                               .cols = x.cols()});
}

template <detail::traced A>
constexpr value operator-(const A& a) {
    return detail::unary(Op::neg, a, false);
}

// Math functions, elementwise on tiles.
template <detail::traced A>
constexpr value exp(const A& a) {
    return detail::unary(Op::exp, a, true);
}
template <detail::traced A>
constexpr value rsqrt(const A& a) {
    return detail::unary(Op::rsqrt, a, true);
}
template <detail::traced A>
constexpr value sqrt(const A& a) {
    return detail::unary(Op::sqrt, a, true);
}
template <detail::traced A>
constexpr value log(const A& a) {  // natural
    return detail::unary(Op::log, a, true);
}
template <detail::traced A>
constexpr value tanh(const A& a) {
    return detail::unary(Op::tanh, a, true);
}
template <detail::traced A>
constexpr value abs(const A& a) {
    return detail::unary(Op::abs, a, true);
}
template <detail::operand A, detail::operand B>
    requires(detail::traced<A> || detail::traced<B>)
constexpr value max(const A& a, const B& b) {
    return detail::binary(Op::max, a, b);
}
template <detail::operand A, detail::operand B>
    requires(detail::traced<A> || detail::traced<B>)
constexpr value min(const A& a, const B& b) {
    return detail::binary(Op::min, a, b);
}

// Reductions over a whole tile, across every thread of the program: the result is a scalar.
template <detail::traced A>
constexpr value sum(const A& tile) {
    return detail::reduce(Op::reduce_sum, tile);
}
template <detail::traced A>
constexpr value max(const A& tile) {
    return detail::reduce(Op::reduce_max, tile);
}

template <detail::traced A>
constexpr value min(const A& tile) {
    return detail::reduce(Op::reduce_min, tile);
}

// The largest element of a tile and its position (unsigned, 0 .. N-1 as arange numbers them; the lowest on ties), in
// one reduction: `auto [best, index] = plgpu::argmax(x);`.
struct argmax_result {
    value best;
    value index;
};
template <detail::traced A>
constexpr argmax_result argmax(const A& tile) {
    const value index = detail::reduce(Op::reduce_argmax, tile);
    Graph& g = *detail::access::graph_of(index);
    const value best = detail::access::make(
        g, {.op = Op::argmax_value, .type = g.nodes[detail::access::id(tile)].type, .a = detail::access::id(index)});
    return {best, index};
}

// The inclusive prefix sum of a 1-D tile in tile-position order, across the whole program:
// element i of the result is x[0] + ... + x[i]. Float, int or unsigned.
template <detail::traced A>
constexpr value cumsum(const A& tile) {
    return detail::reduce(Op::scan_sum, tile);
}

// Sorting and permuting a 1-D tile across the whole program, through threadgroup memory:
// * `plgpu::sort(x[, plgpu::descending])`: floats by IEEE total order (-NaN first, +NaN last, -0 before +0).
// * `auto [k, v] = plgpu::sort_by_key(keys, values[, plgpu::descending])`: a stable sort of keys carrying values along
//   (argsort: values = t.arange<N>()).
// * `plgpu::permute(x, index)`: element i is x[index[i]], with indices clamped to N - 1.
struct descending_t {};
inline constexpr descending_t descending{};

namespace detail {
template <traced A>
constexpr value sortable(const A& a, const char* what) {
    const value x = a;
    if (access::graph_of(x)->threads == 0) trace_error("plgpu: sort, sort_by_key and permute need a program kernel");
    if (x.size() == 0 || x.cols() > 0) trace_error("plgpu: sort, sort_by_key and permute take 1-D tiles");
    if (x.type() != Type::f32 && x.type() != Type::i32 && x.type() != Type::u32) trace_error(what);
    return x;
}
constexpr value sort_impl(const value& x, bool desc) {
    return access::make(*access::graph_of(x),
                        {.op = Op::sort, .type = x.type(), .a = access::id(x), .size = x.size(), .imm_i = desc});
}
}  // namespace detail

template <detail::traced A>
constexpr value sort(const A& tile) {
    return detail::sort_impl(detail::sortable(tile, "plgpu: sort takes float, int or unsigned tiles"), false);
}
template <detail::traced A>
constexpr value sort(const A& tile, descending_t) {
    return detail::sort_impl(detail::sortable(tile, "plgpu: sort takes float, int or unsigned tiles"), true);
}

struct sort_result {
    value keys;
    value values;
};
namespace detail {
template <traced K, traced V>
constexpr sort_result sort_by_key_impl(const K& keys, const V& values, bool desc) {
    const value k = sortable(keys, "plgpu: sort_by_key takes float, int or unsigned keys");
    const value v = sortable(values, "plgpu: sort_by_key takes float, int or unsigned values");
    if (k.size() != v.size()) trace_error("plgpu: sort_by_key's keys and values must be the same size");
    Graph& g = *access::graph_of(k);
    const value sorted = access::make(
        g,
        {.op = Op::sort_kv, .type = k.type(), .a = access::id(k), .b = access::id(v), .size = k.size(), .imm_i = desc});
    const value carried =
        access::make(g, {.op = Op::sort_kv_value, .type = v.type(), .a = access::id(sorted), .size = v.size()});
    return {sorted, carried};
}
}  // namespace detail
template <detail::traced K, detail::traced V>
constexpr sort_result sort_by_key(const K& keys, const V& values) {
    return detail::sort_by_key_impl(keys, values, false);
}
template <detail::traced K, detail::traced V>
constexpr sort_result sort_by_key(const K& keys, const V& values, descending_t) {
    return detail::sort_by_key_impl(keys, values, true);
}

template <detail::traced A, detail::traced I>
constexpr value permute(const A& tile, const I& index) {
    const value x = detail::sortable(tile, "plgpu: permute takes float, int or unsigned tiles");
    const value i = detail::sortable(index, "plgpu: permute's index is an int or unsigned tile");
    if (i.type() == Type::f32) detail::trace_error("plgpu: permute's index is an int or unsigned tile");
    if (i.size() != x.size()) detail::trace_error("plgpu: permute's index must be the same size as the tile");
    return detail::access::make(*detail::access::graph_of(x), {.op = Op::permute,
                                                               .type = x.type(),
                                                               .a = detail::access::id(x),
                                                               .b = detail::access::id(i),
                                                               .size = x.size()});
}

// !mask.
template <detail::traced A>
constexpr value operator!(const A& a) {
    const value x = a;
    if (x.type() != Type::b1) detail::trace_error("plgpu: ! negates a mask (a comparison result)");
    return detail::access::make(
        *detail::access::graph_of(x),
        {.op = Op::lnot, .type = Type::b1, .a = detail::access::id(x), .size = x.size(), .cols = x.cols()});
}

// Give a computed value a name for the emitted shader: its local is spelled `name_N` instead of `vN`. Purely cosmetic;
// literals, uniforms and positions are spelled inline and keep their spelling.
template <detail::traced A>
constexpr value named(const char* name_literal, const A& a) {
    const value x = a;
    const std::string_view name = name_literal;
    bool ok = !name.empty() && !(name[0] >= '0' && name[0] <= '9') && !name.starts_with("plgpu_");
    for (char c : name)
        ok = ok && ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_');
    if (!ok) detail::trace_error("plgpu::named needs an identifier (letters, digits, _) not starting with plgpu_");
    detail::access::graph_of(x)->nodes[detail::access::id(x)].text = name_literal;
    return x;
}

// Per-row reductions of a 2-D tile: an R x C tile gives an R x 1 column vector.
template <detail::traced A>
constexpr value row_sum(const A& tile) {
    return detail::row_reduce(Op::row_sum, tile);
}
template <detail::traced A>
constexpr value row_max(const A& tile) {
    return detail::row_reduce(Op::row_max, tile);
}

// mask ? a : b, elementwise. The runtime replacement for `if` on traced values.
template <detail::traced M, detail::operand A, detail::operand B>
constexpr value where(const M& mask, const A& a, const B& b) {
    const value m = mask;
    Graph& g = *detail::access::graph_of(m);
    const value x = detail::lift(g, a);
    const value y = detail::lift(g, b);
    if (m.type() != Type::b1) detail::trace_error("plgpu::where needs a mask (a comparison result) first");
    if (x.type() == Type::b1 || y.type() == Type::b1) detail::trace_error("plgpu::where selects numbers, not masks");
    for (Type t : {x.type(), y.type()}) {
        if (t == Type::bf16 || t == Type::f16)
            detail::trace_error("plgpu::where: cast a bf16 or half value to float first");
    }
    const detail::Shape shape =
        detail::combine(detail::combine(detail::shape_of(m), detail::shape_of(x)), detail::shape_of(y));
    return detail::access::make(g, {.op = Op::select,
                                    .type = detail::promote(x.type(), y.type()),
                                    .a = detail::access::id(m),
                                    .b = detail::access::id(x),
                                    .c = detail::access::id(y),
                                    .size = shape.size,
                                    .cols = shape.cols});
}

// acc + a * b for 2-D tiles: a is R x K, b is K x C, acc is R x C. acc is float; a and b are float or half (half
// fragments, float accumulation). The emitter runs it on simdgroup_matrix 8x8 operations, with a and b staged in
// threadgroup memory.
template <detail::traced A, detail::traced B, detail::traced C>
constexpr value dot(const A& a_tile, const B& b_tile, const C& acc_tile) {
    const value a = a_tile, b = b_tile, acc = acc_tile;
    Graph& g = *detail::access::graph_of(a);
    if (a.cols() == 0 || b.cols() == 0 || acc.cols() == 0) detail::trace_error("plgpu::dot takes three 2-D tiles");
    const int r = a.size() / a.cols(), k = a.cols(), c = b.cols();
    if (b.size() / b.cols() != k || acc.size() / acc.cols() != r || acc.cols() != c) {
        detail::trace_error("plgpu::dot shapes: a is R x K, b is K x C, acc is R x C");
    }
    auto floating = [](Type x) { return x == Type::f32 || x == Type::f16; };
    if (!floating(a.type()) || !floating(b.type()) || acc.type() != Type::f32) {
        detail::trace_error("plgpu::dot multiplies float or half tiles into a float accumulator");
    }
    if (r % 8 != 0 || k % 8 != 0 || c % 8 != 0) detail::trace_error("plgpu::dot dimensions must be multiples of 8");
    return detail::access::make(g, {.op = Op::dot,
                                    .type = Type::f32,
                                    .a = detail::access::id(a),
                                    .b = detail::access::id(b),
                                    .c = detail::access::id(acc),
                                    .size = acc.size(),
                                    .cols = acc.cols()});
}

namespace detail {

// v as a T: a literal converts now, a traced value through plgpu::cast.
template <class T, operand V>
constexpr auto as(const V& v) {
    if constexpr (std::is_arithmetic_v<V>) {
        return static_cast<T>(v);
    } else {
        return plgpu::cast<T>(v);
    }
}

// What every kernel context can do: memory access and runtime loops.
class context_base {
public:
    // buffer[index]. A tile index loads a tile.
    template <class T, operand I>
    constexpr value load(const in<T>& buffer, const I& index) {
        return load_impl<T>(access::param(buffer), lift(*g_, index), -1, -1);
    }
    // buffer[index] where mask is true, else fill. Masked-off elements read no memory, so a tile can run past the end
    // of a row or buffer.
    template <class T, operand I, operand M, operand F>
    constexpr value load(const in<T>& buffer, const I& index, const M& mask, const F& fill) {
        const value m = lift(*g_, mask);
        value f = lift(*g_, fill);
        if (m.type() != Type::b1) trace_error("plgpu: a load mask must be a comparison result");
        if (f.type() != element_type<T>()) {
            // Storage types (int8_t, bf16, ...) have no literals, so a literal fill converts to the element type.
            if (g_->nodes[access::id(f)].op != Op::constant) {
                trace_error("plgpu: a load's fill must have the buffer's element type (or be a literal)");
            }
            f = access::make(*g_, {.op = Op::cast, .type = element_type<T>(), .a = access::id(f)});
        }
        return load_impl<T>(access::param(buffer), lift(*g_, index), access::id(m), access::id(f));
    }

    // A shared array's elements at index: a gather from threadgroup memory, after every earlier atomic_add to it (the
    // emitters put a barrier in between).
    template <class T, operand I>
    constexpr value load(const shared_array<T>& array, const I& index) {
        return shared_load_impl<T>(access::node(array), lift(*g_, index), -1, -1);
    }
    template <class T, operand I, operand M, operand F>
    constexpr value load(const shared_array<T>& array, const I& index, const M& mask, const F& fill) {
        const value m = lift(*g_, mask);
        const value f = lift(*g_, as<T>(fill));
        if (m.type() != Type::b1) trace_error("plgpu: a load mask must be a comparison result");
        return shared_load_impl<T>(access::node(array), lift(*g_, index), access::id(m), access::id(f));
    }
    // array[index] += v atomically, in threadgroup memory.
    template <class T, operand I, operand V>
    constexpr void atomic_add(const shared_array<T>& array, const I& index, const V& v) {
        shared_add_impl<T>(access::node(array), lift(*g_, index), lift(*g_, v), -1);
    }
    template <class T, operand I, operand V, operand M>
    constexpr void atomic_add(const shared_array<T>& array, const I& index, const V& v, const M& mask) {
        const value m = lift(*g_, mask);
        if (m.type() != Type::b1) trace_error("plgpu: an atomic_add mask must be a comparison result");
        shared_add_impl<T>(access::node(array), lift(*g_, index), lift(*g_, v), access::id(m));
    }

    // buffer[index] = v. A tile index stores a tile (a scalar v is broadcast).
    template <class T, operand I, operand V>
    constexpr void store(const out<T>& buffer, const I& index, const V& v) {
        store_impl<T>(access::param(buffer), lift(*g_, index), lift(*g_, v), -1);
    }
    // buffer[index] = v only where mask is true.
    template <class T, operand I, operand V, operand M>
    constexpr void store(const out<T>& buffer, const I& index, const V& v, const M& mask) {
        const value m = lift(*g_, mask);
        if (m.type() != Type::b1) trace_error("plgpu: a store mask must be a comparison result");
        store_impl<T>(access::param(buffer), lift(*g_, index), lift(*g_, v), access::id(m));
    }

    // buffer[index] += v as a relaxed atomic add: int, unsigned or float buffers. A tile index adds each element at its
    // index; a scalar index (in a program kernel) adds once per program. With a mask, only where it's true. Results are
    // visible to later dispatches. The buffer is declared atomic in the shader, so it can't also be written with
    // store(); zero it on the host first if it's a fresh sum.
    template <class T, operand I, operand V>
    constexpr void atomic_add(const out<T>& buffer, const I& index, const V& v) {
        atomic_impl<T>(access::param(buffer), lift(*g_, index), lift(*g_, v), -1);
    }
    template <class T, operand I, operand V, operand M>
    constexpr void atomic_add(const out<T>& buffer, const I& index, const V& v, const M& mask) {
        const value m = lift(*g_, mask);
        if (m.type() != Type::b1) trace_error("plgpu: an atomic_add mask must be a comparison result");
        atomic_impl<T>(access::param(buffer), lift(*g_, index), lift(*g_, v), access::id(m));
    }

    // A precondition on the arguments, checked on the host before every dispatch: the dispatch fails with "<kernel>:
    // requires <message>" instead of computing garbage. `cond` is a comparison of uniforms and literals (the host has
    // nothing else), e.g. t.require(p.n <= 4096, "n <= 4096").
    template <operand M>
    constexpr void require(const M& cond, const char* message) {
        const value m = lift(*g_, cond);
        if (m.type() != Type::b1 || m.size() != 0) trace_error("plgpu: require() takes a scalar comparison");
        if (!host_computable(*g_, access::id(m))) {
            trace_error("plgpu: require() conditions may only use uniforms and literals (they're checked on the host)");
        }
        access::make(*g_, {.op = Op::require, .type = Type::b1, .a = access::id(m), .text = message});
    }

    // for (index = lo; index < hi; index += step) body(index);
    // A runtime loop: lo and hi are scalars, step is a compile-time int. The body is traced once.
    template <operand L, operand H, class Body>
    constexpr void for_range(const L& lo, const H& hi, int step, Body&& body) {
        const value index = begin_loop(lift(*g_, lo), lift(*g_, hi), step);
        body(index);
        end_loop(index);
    }

    // The same with several loop-carried values: init is a std::tuple, and the body takes
    // (index, carry...) and returns a std::tuple of the next values. Returns the final values as a std::tuple.
    template <operand L, operand H, class... C, class Body>
    constexpr auto for_range(const L& lo, const H& hi, int step, const std::tuple<C...>& init, Body&& body) {
        auto carries =
            std::apply([&](const auto&... start) { return std::tuple{make_carry(lift(*g_, start))...}; }, init);
        const value index = begin_loop(lift(*g_, lo), lift(*g_, hi), step);
        auto next = std::apply([&](const auto&... c) { return body(index, c...); }, carries);
        // Copy every carry returned as-is *before* the first yield: yields are sequential, so a swap
        // `return {b, a}` would otherwise read a carry that was already overwritten.
        const auto nexts = [&]<std::size_t... I>(std::index_sequence<I...>) {
            return std::array<value, sizeof...(C)>{copy_if_carry(lift(*g_, std::get<I>(next)))...};
        }(std::index_sequence_for<C...>{});
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (yield_to(std::get<I>(carries), nexts[I]), ...);
        }(std::index_sequence_for<C...>{});
        end_loop(index);
        return carries;
    }

    // The same, with a loop-carried value: body(index, carry) returns the next carry, and for_range returns the final
    // one. Values made inside the body can't be used after the loop; the carry is the way out.
    template <operand L, operand H, operand C, class Body>
    constexpr value for_range(const L& lo, const H& hi, int step, const C& init, Body&& body) {
        return std::get<0>(
            for_range(lo, hi, step, std::tuple{lift(*g_, init)},
                      [&](const value& index, const value& c) { return std::tuple{lift(*g_, body(index, c))}; }));
    }

protected:
    explicit constexpr context_base(Graph& g) : g_(&g) {}
    Graph* g_;

private:
    friend struct loop_parts;  // tensor.hpp's loops, whose number of carries isn't known from a type

    static constexpr void check_index(const value& index) {
        if (index.type() == Type::f32 || index.type() == Type::b1) {
            trace_error("plgpu: a buffer or array index must be an integer");
        }
    }

    // The elements a store or atomic_add of v at index writes, mask included.
    constexpr int masked_size(const value& index, const value& v, int mask) const {
        const int size = combined_size(index.size(), v.size());
        return mask >= 0 ? combined_size(size, g_->nodes[mask].size) : size;
    }

    // What atomic_add needs of its operands, on a buffer or a shared array of `element`.
    constexpr void check_atomic_add(Type element, const value& index, const value& v, int mask) const {
        check_index(index);
        if (index.cols() > 0 || v.cols() > 0) trace_error("plgpu: atomic_add takes scalars or 1-D tiles");
        if (v.type() != element) trace_error("plgpu: atomic_add's value type != the buffer's or array's");
        if (index.size() == 0 && v.size() > 0) trace_error("plgpu: a tile can't be added at a scalar index");
        // Masked-off lanes of a masked load hold its fill, so they'd add the fill at the fill's index: pass the mask.
        if (mask < 0 && (index.size() > 0 || v.size() > 0) &&
            (g_->nodes[access::id(index)].lanes.masked || g_->nodes[access::id(v)].lanes.masked)) {
            trace_error(
                "plgpu: atomic_add of a tile with masked-off lanes needs a mask (pass the load's mask), or they'd "
                "add their fill values");
        }
    }

    template <class T>
    constexpr value shared_load_impl(int array, const value& index, int mask, int fill) {
        check_index(index);
        if (index.cols() > 0) trace_error("plgpu: a shared array is read with a scalar or 1-D tile index");
        int size = index.size();
        if (mask >= 0) size = combined_size(size, g_->nodes[mask].size);
        return access::make(*g_, {.op = Op::shared_load,
                                  .type = element_type<T>(),
                                  .a = access::id(index),
                                  .b = mask,
                                  .c = fill,
                                  .d = array,
                                  .size = size});
    }

    template <class T>
    constexpr void shared_add_impl(int array, const value& index, const value& v, int mask) {
        check_atomic_add(element_type<T>(), index, v, mask);
        access::make(*g_, {.op = Op::shared_add,
                           .type = v.type(),
                           .a = access::id(index),
                           .b = access::id(v),
                           .c = mask,
                           .d = array,
                           .size = masked_size(index, v, mask)});
    }

    template <class T>
    constexpr void atomic_impl(int param, const value& index, const value& v, int mask) {
        if constexpr (!std::same_as<T, int> && !std::same_as<T, unsigned> && !std::same_as<T, float>) {
            static_assert(false, "plgpu: atomic_add works on int, unsigned or float buffers");
        }
        check_atomic_add(element_type<T>(), index, v, mask);
        for (const Node& n : g_->nodes) {
            if ((n.op == Op::store || n.op == Op::store_block) && n.param == param) {
                trace_error("plgpu: a buffer updated with atomic_add can't also be written with store");
            }
        }
        g_->params[static_cast<std::size_t>(param)].atomic = true;
        access::make(*g_, {.op = Op::atomic_add,
                           .type = v.type(),
                           .a = access::id(index),
                           .b = access::id(v),
                           .c = mask,
                           .param = param,
                           .size = masked_size(index, v, mask)});
    }

    template <class T>
    constexpr value load_impl(int param, const value& index, int mask, int fill) {
        check_index(index);
        // A 2-D index gathers a 2-D tile in the rows layout, e.g. a per-column bias:
        // t.load(p.bias, n0 + t.col_index<R, C>()).
        if (index.cols() > 0 && g_->threads == 0) trace_error("plgpu: a 2-D gather needs a program kernel");
        Shape shape{index.size(), index.cols()};
        if (mask >= 0) shape = combine(shape, shape_of(g_->nodes[mask]));
        return access::make(*g_, {.op = Op::load,
                                  .type = element_type<T>(),
                                  .a = access::id(index),
                                  .b = mask,
                                  .c = fill,
                                  .param = param,
                                  .size = shape.size,
                                  .cols = shape.cols});
    }

    template <class T>
    constexpr void store_impl(int param, const value& index, const value& v, int mask) {
        check_index(index);
        // 2-D: each element of the tile at its own index, e.g. to leave out a block's elements past the matrix.
        if (index.cols() != v.cols()) trace_error("plgpu: store takes an index and a value of the same shape");
        if (index.cols() > 0 && g_->threads == 0) trace_error("plgpu: a 2-D store needs a program kernel");
        if (v.type() != element_type<T>()) trace_error("plgpu: stored value's type != buffer's");
        if (index.size() == 0 && v.size() > 0) trace_error("plgpu: a tile can't be stored at a scalar index");
        if (g_->params[static_cast<std::size_t>(param)].atomic) {
            trace_error("plgpu: a buffer updated with atomic_add can't also be written with store");
        }
        access::make(*g_, {.op = Op::store,
                           .type = v.type(),
                           .a = access::id(index),
                           .b = access::id(v),
                           .c = mask,
                           .param = param,
                           .size = masked_size(index, v, mask)});
    }

    constexpr value make_carry(const value& start) {
        return access::make(*g_, {.op = Op::carry,
                                  .type = start.type(),
                                  .a = access::id(start),
                                  .size = start.size(),
                                  .cols = start.cols()});
    }

    // A carry used as a yield value, copied (a same-type cast) so that sequential yields can't read an overwritten
    // carry. Metal and naga fold the copy away.
    constexpr value copy_if_carry(const value& v) {
        if (g_->nodes[access::id(v)].op != Op::carry) return v;
        return access::make(*g_,
                            {.op = Op::cast, .type = v.type(), .a = access::id(v), .size = v.size(), .cols = v.cols()});
    }

    constexpr void yield_to(const value& carry, const value& next) {
        if (next.type() != carry.type() || next.size() != carry.size() || next.cols() != carry.cols()) {
            trace_error("plgpu: a for_range body must return values of its carries' types and shapes");
        }
        // The carry's masked-lane state covers every iteration's value. Shortcut: uses of the carry inside the body
        // were checked with the state before this join; enough for reductions after the loop, where they are.
        Lanes& c = g_->nodes[access::id(carry)].lanes;
        const Lanes n = g_->nodes[access::id(next)].lanes;
        if (c != n) c = (c.masked || n.masked) ? Lanes{true, false, 0.0f} : Lanes{};
        access::make(*g_, {.op = Op::yield, .type = carry.type(), .a = access::id(carry), .b = access::id(next)});
    }

    constexpr value begin_loop(const value& lo, const value& hi, int step) {
        if (lo.size() != 0 || hi.size() != 0) trace_error("plgpu: for_range bounds must be scalars, not tiles");
        const Type t = promote(lo.type(), hi.type());
        if (t == Type::f32 || lo.type() == Type::b1 || hi.type() == Type::b1) {
            trace_error("plgpu: for_range bounds must be integers");
        }
        if (step <= 0) trace_error("plgpu: a for_range step must be positive");
        const value index = access::make(
            *g_, {.op = Op::loop_begin, .type = t, .a = access::id(lo), .b = access::id(hi), .imm_i = step});
        g_->open_loops.push_back(access::id(index));
        return index;
    }

    constexpr void end_loop(const value& index) {
        access::make(*g_, {.op = Op::loop_end, .type = index.type(), .a = access::id(index)});
        g_->open_loops.pop_back();
    }
};

}  // namespace detail

// A half-open range [lo, hi) of a matrix's rows or columns, for a masked load_block.
template <class L, class H>
struct bounds {
    L lo;
    H hi;
};
template <class L, class H>
bounds(L, H) -> bounds<L, H>;

// The context of an elementwise kernel: one GPU thread per element.
class ctx : public detail::context_base {
public:
    // This thread's index in the 1-D grid: 0 .. (threads dispatched - 1).
    constexpr value global_id() { return detail::access::make(*g_, {.op = Op::global_id, .type = Type::u32}); }

private:
    template <auto Kernel>
    friend consteval void trace(Graph& g);
    explicit constexpr ctx(Graph& g) : context_base(g) {}
};

// The context of a program kernel: each program instance runs on one threadgroup of Threads threads, and the host
// dispatches one program per row (or per block of work).
//
// Vector: with Vector = 1 (the default), thread tid holds tile positions tid + T*e, so each load instruction of a
// simdgroup touches 32 consecutive elements. With Vector = V > 1, a thread holds chunks of V contiguous positions,
// chunk c of thread tid starting at (tid + T*c) * V, and the emitter turns loads at contiguous indices into packed
// vector loads (V elements per thread per instruction).
template <int Threads, int Vector = 1>
class program : public detail::context_base {
    static_assert(Threads >= 32 && Threads <= 1024 && Threads % 32 == 0,
                  "plgpu: a program has 32..1024 threads, a multiple of 32 (one simdgroup)");
    static_assert(Vector == 1 || Vector == 4 || Vector == 8, "plgpu: a program's vector width is 1, 4 or 8");

public:
    static constexpr int threads = Threads;
    static constexpr int vector = Vector;

    // This program's index in the grid along `axis` (0, 1 or 2): 0 .. (programs dispatched along it - 1). A scalar.
    constexpr value program_id(int axis = 0) {
        if (axis < 0 || axis > 2) detail::trace_error("plgpu: program_id's axis is 0, 1 or 2");
        return detail::access::make(*g_, {.op = Op::program_id, .type = Type::u32, .imm_i = axis});
    }

    // The tile [0, 1, ..., N-1] (unsigned): element positions, to offset into a row.
    template <int N>
    constexpr value arange() {
        check_length<N>();
        return detail::access::make(*g_, {.op = Op::arange, .type = Type::u32, .size = N});
    }

    // A tile of N copies of v.
    template <int N, detail::operand V>
    constexpr value full(const V& v) {
        check_length<N>();
        const value x = detail::lift(*g_, v);
        if (x.size() != 0) detail::trace_error("plgpu: full() takes a scalar");
        return detail::access::make(*g_, {.op = Op::full, .type = x.type(), .a = detail::access::id(x), .size = N});
    }

    template <class T, int N>
    constexpr value zeros() {
        return full<N>(T{0});
    }
    // A tile of N copies of v converted to T: the spelling that matches zeros<T, N>().
    template <class T, int N, detail::operand V>
    constexpr value full(const V& v) {
        return full<N>(detail::as<T>(v));
    }

    // A 2-D R x C tile of zeros: a dot accumulator, or a rows-layout tile.
    template <class T, int R, int C>
    constexpr value zeros() {
        return full<R, C>(T{0});
    }

    template <class T, int R, int C, detail::operand V>
    constexpr value full(const V& v) {
        return full<R, C>(detail::as<T>(v));
    }

    // A 2-D R x C tile of copies of v (C = 1: a column vector, one value per row).
    template <int R, int C, detail::operand V>
    constexpr value full(const V& v) {
        static_assert(R > 0 && C > 0, "plgpu: 2-D tile dimensions must be positive");
        const value x = detail::lift(*g_, v);
        if (x.size() != 0) detail::trace_error("plgpu: full() takes a scalar");
        return detail::access::make(
            *g_, {.op = Op::full, .type = x.type(), .a = detail::access::id(x), .size = R * C, .cols = C});
    }

    // 2-D tiles of each element's row and column (unsigned): positions, for masks such as causal attention's.
    template <int R, int C>
    constexpr value row_index() {
        return detail::access::make(*g_, {.op = Op::row_index, .type = Type::u32, .size = R * C, .cols = C});
    }
    template <int R, int C>
    constexpr value col_index() {
        return detail::access::make(*g_, {.op = Op::col_index, .type = Type::u32, .size = R * C, .cols = C});
    }

    // A zero-filled array of N ints or unsigneds in threadgroup memory, for atomic_add and load: a per-program
    // histogram. At the top level of the kernel only.
    template <class T, int N>
    constexpr shared_array<T> shared() {
        static_assert(std::same_as<T, int> || std::same_as<T, unsigned>,
                      "plgpu: a shared array holds int or unsigned (no float atomics in WGSL)");
        static_assert(N > 0, "plgpu: a shared array needs at least one element");
        if (!g_->open_loops.empty()) detail::trace_error("plgpu: make shared arrays at the kernel's top level");
        const value n = detail::access::make(*g_, {.op = Op::shared, .type = detail::element_type<T>(), .imm_i = N});
        return detail::access::make_shared<T>(detail::access::id(n));
    }

    // An R x C staged block (a dot operand) computed element by element: element (r, c) is f(r, c), with r and c
    // unsigned scalars. The body may load at any index and do elementwise math on scalars; it's evaluated inside the
    // program's staging copy, so it can't make tiles, loop, store, reduce or use atomics. It returns float or
    // plgpu::half. A dequantizing load_block: t.stage<BK, BN>([&](auto r, auto c) { return dequant(...); }). With W >
    // 1, f(r, c) computes elements c .. c + W - 1 (c a multiple of W) and returns them as a std::array of W values: one
    // index computation and shared loads (a q4 byte, its scale) per W elements.
    template <int R, int C, int W = 1, class F>
    constexpr value stage(F&& f) {
        return stage_impl<R, C, W>(f, false);
    }
    // ...with element (r, c) = f(c, r): f runs over a C x R grid in row-major order, so consecutive threads read along
    // f's second argument. For X · Wᵀ with W [n, k], f(i, j) is W[n0 + i, k0 + j], as
    // load_block_transposed<BK, BN>(w, n0, k0, k) would read it.
    template <int R, int C, int W = 1, class F>
    constexpr value stage_transposed(F&& f) {
        return stage_impl<R, C, W>(f, true);
    }

    // The R x C block of a row-major matrix starting at (row, col), with `ld` elements per matrix row.
    // The whole program copies it cooperatively into threadgroup memory; rows and columns must be in bounds (load_block
    // has no masking).
    template <int R, int C, class T, detail::operand Row, detail::operand Col, detail::operand Ld>
    constexpr value load_block(const in<T>& buffer, const Row& row, const Col& col, const Ld& ld) {
        return load_block_impl<R, C>(buffer, row, col, ld, false);
    }

    // The R x C block of the *transpose* of a row-major matrix: element (r, c) is buffer[(row + c) * ld + col + r]. For
    // Q·Kᵀ: K's rows (keys) become the block's columns.
    template <int R, int C, class T, detail::operand Row, detail::operand Col, detail::operand Ld>
    constexpr value load_block_transposed(const in<T>& buffer, const Row& row, const Col& col, const Ld& ld) {
        return load_block_impl<R, C>(buffer, row, col, ld, true);
    }

    // Masked blocks: only memory rows in [rows.lo, rows.hi) and columns in [cols.lo, cols.hi) are read; every other
    // element is `fill`, a C++ number. row and col may then run outside the matrix (negative too: use int coordinates),
    // e.g. a convolution's taps at the image border.
    template <int R, int C, class T, detail::operand Row, detail::operand Col, detail::operand Ld, class RL, class RH,
              class CL, class CH, class F>
    constexpr value load_block(const in<T>& buffer, const Row& row, const Col& col, const Ld& ld,
                               const bounds<RL, RH>& rows, const bounds<CL, CH>& cols, F fill) {
        return load_block_impl<R, C>(buffer, row, col, ld, false, masked_bounds(rows, cols, fill), float(fill));
    }
    // ...of the transpose: the bounds are the memory matrix's rows and columns, as row/col are.
    template <int R, int C, class T, detail::operand Row, detail::operand Col, detail::operand Ld, class RL, class RH,
              class CL, class CH, class F>
    constexpr value load_block_transposed(const in<T>& buffer, const Row& row, const Col& col, const Ld& ld,
                                          const bounds<RL, RH>& rows, const bounds<CL, CH>& cols, F fill) {
        return load_block_impl<R, C>(buffer, row, col, ld, true, masked_bounds(rows, cols, fill), float(fill));
    }
    // Row bounds only: columns aren't tested, so every column must be in bounds. Cheaper than testing both when
    // the columns can't leave the matrix.
    template <int R, int C, class T, detail::operand Row, detail::operand Col, detail::operand Ld, class RL, class RH,
              class F>
        requires std::is_arithmetic_v<F>
    constexpr value load_block(const in<T>& buffer, const Row& row, const Col& col, const Ld& ld,
                               const bounds<RL, RH>& rows, F fill) {
        return load_block_impl<R, C>(buffer, row, col, ld, false, masked_bounds(rows, fill), float(fill));
    }
    template <int R, int C, class T, detail::operand Row, detail::operand Col, detail::operand Ld, class RL, class RH,
              class F>
        requires std::is_arithmetic_v<F>
    constexpr value load_block_transposed(const in<T>& buffer, const Row& row, const Col& col, const Ld& ld,
                                          const bounds<RL, RH>& rows, F fill) {
        return load_block_impl<R, C>(buffer, row, col, ld, true, masked_bounds(rows, fill), float(fill));
    }

private:
    template <int R, int C, int W, class F>
    constexpr value stage_impl(F& f, bool transposed) {
        static_assert(R % 8 == 0 && C % 8 == 0, "plgpu: 2-D tile dimensions must be multiples of 8 (simdgroup_matrix)");
        // R and C are multiples of 8, so W always divides the direction the step runs along
        static_assert(W == 1 || W == 2 || W == 4 || W == 8, "plgpu: a stage() step computes 1, 2, 4 or 8 elements");
        static_assert((R * C) % Threads == 0, "plgpu: a block's element count must be a multiple of the thread count");
        if (g_->open_stage >= 0) detail::trace_error("plgpu: stage() bodies don't nest");
        const value begin =
            detail::access::make(*g_, {.op = Op::stage_begin, .type = Type::u32, .imm_i = transposed ? 1 : 0});
        const int b = detail::access::id(begin);
        g_->open_loops.push_back(b);  // the body's values are scoped to it, as a loop body's are
        g_->open_stage = b;
        const value i = detail::access::make(*g_, {.op = Op::stage_index, .type = Type::u32, .a = b, .imm_i = 0});
        const value j = detail::access::make(*g_, {.op = Op::stage_index, .type = Type::u32, .a = b, .imm_i = 1});
        int ids[W];  // the step's elements (value has no default state)
        if constexpr (W == 1) {
            ids[0] = detail::access::id(detail::lift(*g_, f(i, j)));
        } else {
            const auto out = f(i, j);
            static_assert(std::tuple_size_v<std::remove_cvref_t<decltype(out)>> == W,
                          "plgpu: a stage<R, C, W>() body returns a std::array of W elements");
            for (int w = 0; w < W; ++w)
                ids[w] = detail::access::id(detail::lift(*g_, out[static_cast<std::size_t>(w)]));
        }
        const Type type = g_->nodes[static_cast<std::size_t>(ids[0])].type;
        for (const int id : ids) {
            const Node& x = g_->nodes[static_cast<std::size_t>(id)];
            if (x.size != 0) detail::trace_error("plgpu: a stage() body returns scalar elements");
            if (x.type != Type::f32 && x.type != Type::f16) {
                detail::trace_error("plgpu: a stage() body returns float or plgpu::half (a dot operand)");
            }
            if (x.type != type) detail::trace_error("plgpu: a stage() step's elements share one type");
        }
        for (int w = 1; w < W; ++w) {  // elements 1 .. W - 1 of each step, written inside the body
            detail::access::make(*g_, {.op = Op::stage_lane, .type = type, .a = ids[w], .b = b, .imm_i = w});
        }
        g_->open_loops.pop_back();
        g_->open_stage = -1;
        return detail::access::make(*g_, {.op = Op::stage_end,
                                          .type = type,
                                          .a = ids[0],
                                          .b = b,
                                          .size = R * C,
                                          .cols = C,
                                          .imm_i = transposed ? 1 : 0});
    }

    template <class RL, class RH, class CL, class CH, class F>
    constexpr int masked_bounds(const bounds<RL, RH>& rows, const bounds<CL, CH>& cols, F) {
        static_assert(std::is_arithmetic_v<F>, "plgpu: a masked load_block's fill is a C++ number, such as 0.0f");
        const int lo = bound_id(rows.lo), hi = bound_id(rows.hi);
        const int col_lo = bound_id(cols.lo), col_hi = bound_id(cols.hi);
        return bounds_node(lo, hi, col_lo, col_hi);
    }
    template <class RL, class RH, class F>
    constexpr int masked_bounds(const bounds<RL, RH>& rows, F) {  // no column operands
        const int lo = bound_id(rows.lo), hi = bound_id(rows.hi);
        return bounds_node(lo, hi, -1, -1);
    }
    template <class B>
    constexpr int bound_id(const B& bound) {
        const value v = detail::lift(*g_, bound);
        if (v.size() != 0 || v.type() == Type::f32 || v.type() == Type::b1) {
            detail::trace_error("plgpu: load_block bounds are integer scalars");
        }
        return detail::access::id(v);
    }
    constexpr int bounds_node(int lo, int hi, int col_lo, int col_hi) {
        return detail::access::id(detail::access::make(
            *g_, {.op = Op::block_bounds, .type = Type::i32, .a = lo, .b = hi, .c = col_lo, .d = col_hi}));
    }

    template <int R, int C, class T, detail::operand Row, detail::operand Col, detail::operand Ld>
    constexpr value load_block_impl(const in<T>& buffer, const Row& row, const Col& col, const Ld& ld, bool transposed,
                                    int masked = -1, float fill = 0.0f) {
        static_assert(R % 8 == 0 && C % 8 == 0, "plgpu: 2-D tile dimensions must be multiples of 8 (simdgroup_matrix)");
        static_assert((R * C) % Threads == 0, "plgpu: a block's element count must be a multiple of the thread count");
        const value r = detail::lift(*g_, row), c = detail::lift(*g_, col), l = detail::lift(*g_, ld);
        check_block_indices(r, c, l);
        return detail::access::make(*g_, {.op = Op::load_block,
                                          .type = detail::element_type<T>(),
                                          .a = detail::access::id(r),
                                          .b = detail::access::id(c),
                                          .c = detail::access::id(l),
                                          .d = masked,
                                          .param = detail::access::param(buffer),
                                          .size = R * C,
                                          .cols = C,
                                          .imm_i = transposed ? 1 : 0,
                                          .imm_f = fill});
    }

public:
    // Write a 2-D tile (a dot result) to the block at (row, col) of a row-major matrix with `ld` elements per row.
    template <class T, detail::operand Row, detail::operand Col, detail::operand Ld, detail::traced V>
    constexpr void store_block(const out<T>& buffer, const Row& row, const Col& col, const Ld& ld, const V& tile) {
        const value r = detail::lift(*g_, row), c = detail::lift(*g_, col), l = detail::lift(*g_, ld);
        const value v = tile;
        check_block_indices(r, c, l);
        if (v.cols() == 0) detail::trace_error("plgpu: store_block stores a 2-D tile");
        if (g_->params[static_cast<std::size_t>(detail::access::param(buffer))].atomic) {
            detail::trace_error("plgpu: a buffer updated with atomic_add can't also be written with store");
        }
        if (v.type() != detail::element_type<T>()) detail::trace_error("plgpu: stored value's type != buffer's");
        detail::access::make(*g_, {.op = Op::store_block,
                                   .type = v.type(),
                                   .a = detail::access::id(r),
                                   .b = detail::access::id(c),
                                   .c = detail::access::id(l),
                                   .d = detail::access::id(v),
                                   .param = detail::access::param(buffer),
                                   .size = v.size(),
                                   .cols = v.cols()});
    }

private:
    static constexpr void check_block_indices(const value& r, const value& c, const value& l) {
        for (const value* v : {&r, &c, &l}) {
            if (v->size() != 0) detail::trace_error("plgpu: block coordinates and leading dimension must be scalars");
            if (v->type() == Type::f32 || v->type() == Type::b1) {
                detail::trace_error("plgpu: block coordinates must be integers");
            }
        }
    }

    template <int N>
    static consteval void check_length() {
        static_assert(N > 0 && N % (Threads * Vector) == 0,
                      "plgpu: a tile's length must be a positive multiple of the program's thread count "
                      "times its vector width");
    }

    template <auto Kernel>
    friend consteval void trace(Graph& g);
    explicit constexpr program(Graph& g) : context_base(g) {}
};

namespace detail {

template <class Fn>
struct kernel_traits {
    static_assert(false,
                  "plgpu: a kernel must be `constexpr void name(plgpu::ctx& or plgpu::program<T>&, const Args&)`");
};
template <class Args>
struct kernel_traits<void (*)(ctx&, const Args&)> {
    using args = Args;
    using context = ctx;
    static constexpr int threads = 0;
    static constexpr int vector = 1;
};
template <int Threads, int Vector, class Args>
struct kernel_traits<void (*)(program<Threads, Vector>&, const Args&)> {
    using args = Args;
    using context = program<Threads, Vector>;
    static constexpr int threads = Threads;
    static constexpr int vector = Vector;
};

template <class M>
struct member_traits {
    static constexpr bool ok = false;
};
template <class T>
struct member_traits<in<T>> {
    static constexpr bool ok = true;
    static constexpr ParamKind kind = ParamKind::in;
    using element = T;
};
template <class T>
struct member_traits<out<T>> {
    static constexpr bool ok = true;
    static constexpr ParamKind kind = ParamKind::out;
    using element = T;
};
template <class T>
struct member_traits<uniform<T>> {
    static constexpr bool ok = true;
    static constexpr ParamKind kind = ParamKind::uniform;
    using element = T;
};

}  // namespace detail

// Trace `Kernel` into `g`: reflect over its argument struct, wire each member to a kernel parameter, and call it. A
// reflection-driven loop (`template for`) needs its range as a constant, hence define_static_array.
template <auto Kernel>
consteval void trace(Graph& g) {
    using Traits = detail::kernel_traits<decltype(Kernel)>;
    using Args = typename Traits::args;
    constexpr auto slots = slot_table<Args>();  // the one slot assignment, shared with the host binder
    Args args{};
    std::size_t index = 0;
    template for (constexpr auto m : std::define_static_array(
                      std::meta::nonstatic_data_members_of(^^Args, std::meta::access_context::current()))) {
        using M = typename[:std::meta::type_of(m):];
        // A C++26 static_assert message can be computed (P2741), so the error names the offending member.
        static_assert(detail::member_traits<M>::ok,
                      std::string_view(std::define_static_string(std::string("plgpu: kernel argument member `") +
                                                                 std::string(std::meta::display_string_of(m)) +
                                                                 "` must be plgpu::in<T>, out<T> or uniform<T>")));
        if constexpr (detail::member_traits<M>::ok) {  // skip the follow-on errors for a bad member
            using MemberTraits = detail::member_traits<M>;
            g.params.push_back({std::meta::identifier_of(m), MemberTraits::kind,
                                detail::element_type<typename MemberTraits::element>(), slots[index]});
            detail::access::bind(args.[:m:], g, static_cast<int>(index));  // index into g.params
        }
        ++index;
    }
    g.threads = Traits::threads;
    g.vector = Traits::vector;
    typename Traits::context t(g);
    Kernel(t, args);
}

}  // namespace plgpu
