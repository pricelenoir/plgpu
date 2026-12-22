#pragma once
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

// plgpu/binding.hpp: the host side of reflected bindings.
//
// host_bindings(args) reflects over a kernel's argument struct, as filled in on the host, and lists what to bind
// where: each buffer member's native handle, or each uniform's bytes, at the slot slot_table<Args>() assigned.
// The emitter printed the shader's [[buffer(i)]] attributes from that same table, so the two can't disagree.
// Backend-neutral: metal_runtime turns each entry into setBuffer / setBytes.

// plgpu/slots.hpp: which buffer slot each kernel argument binds to.
//
// A kernel parameter `device float* x [[buffer(3)]]` reads whatever the host bound at slot 3. If the shader and
// the host disagree about a number, the kernel silently reads the wrong data. So there's exactly one function
// that assigns slots, slot_table<Args>(), and both the MSL emitter and the host binder read it.
//
// Rules, like enum values: a member annotated [[=plgpu::slot{n}]] gets slot n; any other member gets the previous
// member's slot + 1, and the first defaults to 0.

// plgpu/detail/format.hpp: number formatting usable in constant evaluation.
//
// The emitters build shader text at compile time, but std::to_string isn't constexpr and std::to_chars is constexpr
// only for integers (P2291), not floating point. So we format by hand.

#include <bit>
#include <cstdint>
#include <string>

namespace plgpu::detail {

constexpr std::string format_uint(unsigned long long v) {
    char buf[24] = {};
    int len = 0;
    do {
        buf[len++] = static_cast<char>('0' + v % 10);
        v /= 10;
    } while (v != 0);
    std::string s;
    while (len > 0) s += buf[--len];
    return s;
}

constexpr std::string format_int(long long v) {
    // Negate in unsigned arithmetic so LLONG_MIN doesn't overflow.
    return v < 0 ? "-" + format_uint(0ull - static_cast<unsigned long long>(v)) : format_uint(v);
}

constexpr std::string format_hex(std::uint32_t v) {
    constexpr char kDigits[] = "0123456789abcdef";
    std::string s = "0x";
    for (int shift = 28; shift >= 0; shift -= 4) s += kDigits[(v >> shift) & 0xf];
    return s;
}

// x * 10^e, in double. Exact powers up to 10^22, close enough beyond (see format_float).
constexpr double scale10(double x, int e) {
    double p = 1.0;
    for (int i = 0; i < (e < 0 ? -e : e); ++i) p *= 10.0;
    return e < 0 ? x / p : x * p;
}

// The shortest decimal that reads back as exactly `f`, with no type suffix: "1.0", "0.1", "3.1415927",
// "1.0e-10". The emitter adds the backend's suffix. `f` must be finite; emitters spell inf and NaN themselves.
//
// Method: for p = 1, 2, ..., 9 significant digits, round f to p digits and check whether that decimal converts back to
// f. Nine digits always round-trip for float (FLT_DECIMAL_DIG = 9). The rounding works in double, whose 53-bit
// significand is so much finer than float's 24 bits that its own rounding error (~1e-15 relative) can't change which
// float a candidate converts to, except in extremely rare ties. tests/format_test.cpp checks round-tripping against
// strtof on random floats.
constexpr std::string format_float(float f) {
    const bool negative = (std::bit_cast<std::uint32_t>(f) >> 31) != 0;
    std::string out = negative ? "-" : "";
    if (f == 0.0f) return out + "0.0";
    const double x = negative ? -static_cast<double>(f) : static_cast<double>(f);

    int e = 0;  // decimal exponent: 10^e <= x < 10^(e+1)
    while (scale10(x, -e) >= 10.0) ++e;
    while (scale10(x, -e) < 1.0) --e;

    unsigned long long digits = 0;
    int exponent = e;
    for (int p = 1; p <= 9; ++p) {
        // digits * 10^(e - p + 1) is x rounded to p significant digits.
        unsigned long long d = static_cast<unsigned long long>(scale10(x, p - 1 - e) + 0.5);
        int de = e;
        if (d >= static_cast<unsigned long long>(scale10(1.0, p))) {  // rounding carried: 9.96 -> 10.0
            d /= 10;
            ++de;
        }
        if (p == 9 || static_cast<float>(scale10(static_cast<double>(d), de - p + 1)) == static_cast<float>(x)) {
            digits = d;
            exponent = de;
            break;
        }
    }

    std::string s = format_uint(digits);  // s[0] is the digit at 10^exponent
    while (s.size() > 1 && s.back() == '0') s.pop_back();
    const std::string tail = s.size() > 1 ? s.substr(1) : "0";
    if (exponent >= 0 && exponent < 7) {  // 1.5, 1234.0, 1234567.0
        const auto int_digits = static_cast<std::size_t>(exponent) + 1;
        std::string int_part = s.substr(0, int_digits);
        while (int_part.size() < int_digits) int_part += '0';
        return out + int_part + "." + (s.size() > int_digits ? s.substr(int_digits) : "0");
    }
    if (exponent < 0 && exponent >= -4) {  // 0.5, 0.0001
        return out + "0." + std::string(static_cast<std::size_t>(-exponent - 1), '0') + s;
    }
    return out + s.substr(0, 1) + "." + tail + "e" + format_int(exponent);  // 1.0e-10, 3.4028235e38
}

}  // namespace plgpu::detail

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

// plgpu/graph.hpp: the op graph that tracing builds and emitters read.
//
// SSA form: each Node is one value, defined once, and refers to its operands by index into Graph::nodes.
// Operands always come before their users, so emitting in index order is already a valid schedule.
//
// Loops are bracketed in the node list:
//     carry*  loop_begin  <body nodes>  yield*  loop_end
// A carry node is a mutable variable declared before the loop: inside the body it reads the current iteration's
// value, and after the loop it holds the final one. Values defined inside a loop are scoped to it: push() rejects
// a use after the loop closes.
//
// The whole graph lives inside one constant evaluation (`compile<>()`): built by tracing, then turned into text.
// Only the final string leaves the compiler, via std::define_static_string. That's why std::vector is fine here:
// C++20 allows it in constant evaluation as long as nothing it allocates outlives it.

#include <limits>
#include <string_view>
#include <vector>

namespace plgpu {

namespace detail {
// A kernel error found while tracing or emitting. trace_error throws it during constant evaluation (C++26 constexpr
// exceptions, P3068); compile<>() catches it and static_asserts with the message, so the compiler's first error line is
// the message itself. Nothing throws at runtime: tracing only happens inside compile<>().
struct trace_failure {
    const char* message;
};
#ifdef PLGPU_TRACE_LOCATION
// The location mode, for finding *where* a kernel failed: a call to a non-constexpr function stops the
// evaluation at the call, and the compiler's notes walk from compile<>() down to the kernel line. The message is
// the last line of that output (so it must be a literal at each call site).
inline void trace_error(const char* /*message*/) {}
#else
constexpr void trace_error(const char* message) { throw trace_failure{message}; }
#endif
}  // namespace detail

// Scalar element types. Apple GPUs have no 64-bit float, so there's no f64. b1 is a comparison result (a mask). i8, u8,
// bf16 and f16 are storage types for quantized and half-width weights: arithmetic on i8/u8 promotes to i32 as in C++,
// and bf16 / f16 must be cast to float before arithmetic.
enum class Type : unsigned char { i32, u32, f32, b1, i8, u8, bf16, f16 };

// Bytes per element in GPU memory (a b1 tile stored in threadgroup memory takes a byte, as MSL's bool does).
constexpr int bytes_of(Type t) {
    return t == Type::i8 || t == Type::u8 || t == Type::b1 ? 1 : t == Type::bf16 || t == Type::f16 ? 2 : 4;
}

// The most threadgroup (MSL) / workgroup (WGSL) memory a kernel may declare. It's what Metal
// (maxThreadgroupMemoryLength) and wgpu (maxComputeWorkgroupStorageSize) report on Apple GPUs. Neither rejects a shader
// over it, so the emitters check it.
inline constexpr int kMaxWorkgroupBytes = 32768;

enum class Op : unsigned char {
    constant,       // a literal: imm_i or imm_f
    param,          // read the uniform kernel argument params[param]
    global_id,      // this thread's index in the grid (elementwise kernels)
    program_id,     // this program's (threadgroup's) index in the grid along axis imm_i (program kernels)
    arange,         // tile: element positions 0 .. size-1
    full,           // tile: every element is scalar a
    load,           // params[param][a]; if b >= 0, masked: mask b, fill c for masked-off elements
    store,          // params[param][a] = b; if c >= 0, only where mask c is true   (no result value)
    neg,            // -a
    exp,            // e^a
    rsqrt,          // 1 / sqrt(a)
    sqrt,           // sqrt(a)
    log,            // the natural logarithm of a
    tanh,           // tanh(a)
    abs,            // |a|, for floats
    add,            // a + b
    sub,            // a - b
    mul,            // a * b
    div,            // a / b
    mod,            // a % b   (integers only)
    max,            // max(a, b), elementwise
    min,            // min(a, b), elementwise
    lt,             // a < b    (b1)
    le,             // a <= b
    gt,             // a > b
    ge,             // a >= b
    eq,             // a == b
    ne,             // a != b
    bit_and,        // a & b   (integers)
    bit_or,         // a | b
    bit_xor,        // a ^ b
    shl,            // a << b
    shr,            // a >> b
    cast,           // convert a to `type`
    select,         // a ? b : c   (plgpu::where)
    reduce_sum,     // the sum of all elements of tile a, across the whole program (scalar)
    reduce_max,     // the max of all elements of tile a, across the whole program (scalar)
    reduce_min,     // the min of all elements of tile a (scalar)
    reduce_argmax,  // the position (u32) of tile a's largest element, lowest on ties (scalar)
    argmax_value,   // the largest element of reduce_argmax a's tile (scalar; emitted with a)
    scan_sum,       // tile: the inclusive prefix sum of 1-D tile a in tile-position order
    element,        // scalar: element imm_i of 1-D tile a, the same in every thread
    lnot,           // !a, for a mask
    atomic_add,     // params[param][a] += b atomically; if c >= 0, only where mask c is true (no result)
    block_bounds,   // load_block's bounds (not a value): memory rows [a, b), columns [c, d) (c < 0: rows only)
    row_index,      // 2-D tile (R x C): each element's row
    col_index,      // 2-D tile (R x C): each element's column
    row_sum,        // 2-D tile a (R x C) -> column vector (R x 1): the sum of each row
    row_max,        // 2-D tile a (R x C) -> column vector (R x 1): the max of each row
    load_block,     // 2-D tile: rows [a, a+R) x cols [b, b+C) of row-major params[param] with leading dimension c;
                    // imm_i = 1: of its transpose, element (r, c) = params[param][(a + c) * ld + b + r];
                    // d >= 0: masked by block_bounds d (elements outside read imm_f)
    dot,            // 2-D tile: a (R x K) times b (K x C) plus c (R x C), on simdgroup_matrix
    store_block,    // params[param] rows [a, a+R) x cols [b, b+C), leading dimension c, = 2-D tile d   (no result)
    carry,          // a loop-carried variable, initialized to a
    loop_begin,     // for (index = a; index < b; index += imm_i): this node's value is the index
    yield,          // at the end of each iteration, carry a takes the value b
    loop_end,       // closes loop_begin a
    require,        // a host-checked precondition: scalar mask a over uniforms and literals; text = message
    // A staged block computed element by element (plgpu's stage / stage_transposed). Bracketed like a loop:
    // stage_begin  <body: scalars, evaluated once per element inside the staging copy>  stage_end.
    stage_begin,  // opens the body (not a value); imm_i = 1 for stage_transposed
    stage_index,  // scalar u32: the body's coordinate imm_i (0: first lambda argument, 1: second) of stage_begin a
    stage_end,    // 2-D staged tile (R x C): element values a of stage_begin b; imm_i = 1: transposed
    stage_lane,   // element imm_i of each step of stage_begin b is value a (elements 1 .. W - 1; no result)
    shared,       // a zero-filled threadgroup array of imm_i elements of `type` (int or unsigned; not a value)
    shared_add,   // shared array d [a] += b atomically; if c >= 0, only where mask c is true (no result)
    shared_load,  // shared array d [a]; if b >= 0, masked: mask b, fill c (like load)
    // Permutations of a 1-D tile through threadgroup memory (bitonic sorts).
    sort,           // tile a sorted; imm_i = 1: descending. Floats by IEEE total order
    sort_kv,        // keys a sorted, stably, carrying values b; this node is the sorted keys; imm_i = 1: descending
    sort_kv_value,  // the values of sort_kv a, in its order (emitted with a)
    permute,        // tile: a[min(b[i], N - 1)] for each position i (b int or unsigned)
};

// What a tile holds on its masked-off lanes. A masked load fills them with its fill value, and later math carries that
// value along; a reduction over the tile adds it in. `masked` = some masked load feeds this tile; `known` = the masked
// lanes' value is the literal `v`. Unmasked tiles have masked = false.
inline constexpr float kFloor = 1e30f;  // a fill this far from 0 acts as -inf/+inf for max/min

struct Lanes {
    bool masked = false;
    bool known = false;
    float v = 0.0f;
    constexpr bool operator==(const Lanes&) const = default;
};

struct Node {
    Op op;
    Type type;                   // the result type (for store: the stored value's type)
    int a = -1, b = -1, c = -1;  // operand node indices
    int d = -1;                  // a fourth operand (store_block's tile)
    int param = -1;              // for param/load/store: index into Graph::params
    int size = 0;                // 0: a scalar (the same in every thread); N: a tile of N elements
    int cols = 0;                // 0: a scalar or 1-D tile; C: a 2-D tile of size / C rows and C columns
    long long imm_i = 0;         // integer constants; loop_begin's step
    float imm_f = 0.0f;          // float constants
    Lanes lanes{};               // what the masked-off lanes hold (computed by Graph::push)
    const char* text = nullptr;  // a local's user-given name (plgpu::named), or a require node's message
};

constexpr bool is_tile(const Node& n) { return n.size > 0; }

constexpr bool is_2d(const Node& n) { return n.cols > 0; }

// How a kernel argument is passed. Buffers are arrays in GPU memory; a uniform is one value shared by all threads.
enum class ParamKind : unsigned char { in, out, uniform };

struct Param {
    std::string_view name;  // the C++ member name (identifier_of returns static storage, so a view is safe)
    ParamKind kind;
    Type type;            // element type for buffers, value type for uniforms
    int slot;             // the [[buffer(slot)]] index
    bool atomic = false;  // an out buffer updated by atomic_add, declared atomic by the emitters
};

struct Graph {
    std::vector<Param> params;  // in member order
    std::vector<Node> nodes;
    int threads = 0;  // 0: one thread per element (plgpu::ctx); T: programs of T threads (plgpu::program<T>)
    int vector = 1;   // program<T, V>: each thread holds tiles in chunks of V contiguous positions

    std::vector<int> scope;       // per node: the loop_begin whose body defines it, or -1 for top level
    std::vector<int> open_loops;  // loop_begin (and stage_begin) nodes whose bodies are being traced, innermost last
    int open_stage = -1;          // the stage_begin whose body is being traced, or -1

    // Append a node and return its index. Rejects operands defined inside a loop that has already closed.
    constexpr int push(const Node& n) {
        const int operands[] = {n.a, n.b, n.c, n.d};
        const bool refers_to_loop = n.op == Op::loop_end;  // its `a` names the loop itself, not a value
        if (open_stage >= 0) check_stage_body(n);
        for (int i = 0; i < 4; ++i) {
            // stage_end reads its body's value and its stage_begin, both scoped to the body it closes
            if (n.op == Op::stage_end && i < 2) continue;
            if (operands[i] >= 0 && !(i == 0 && refers_to_loop) && !visible(operands[i])) {
                if (nodes[static_cast<std::size_t>(scope[static_cast<std::size_t>(operands[i])])].op ==
                    Op::stage_begin) {
                    detail::trace_error("plgpu: a value computed inside a stage() body is used outside it");
                }
                detail::trace_error(
                    "plgpu: a value defined inside a for_range body is used after the loop; "
                    "return it from the body as the loop's carry instead");
            }
        }
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(n);
        nodes.back().lanes = infer_lanes(n);
        // The loop index is only visible inside its own loop.
        scope.push_back(n.op == Op::loop_begin ? id : (open_loops.empty() ? -1 : open_loops.back()));
        return id;
    }

    // A stage body computes one element from scalars: its values differ per thread, so nothing in it may make a tile or
    // need the program's threads in step (barriers in reductions, atomics, loops, stores).
    constexpr void check_stage_body(const Node& n) const {
        bool ok = n.size == 0;
        switch (n.op) {
            case Op::store:
            case Op::atomic_add:
            case Op::loop_begin:
            case Op::carry:
            case Op::require:
            case Op::reduce_sum:
            case Op::reduce_max:
            case Op::reduce_min:
            case Op::reduce_argmax:
            case Op::element:
            case Op::stage_begin:
            case Op::block_bounds:
            case Op::shared:
            case Op::shared_add:
            case Op::shared_load:
                ok = false;
                break;
            default:
                break;
        }
        if (!ok) {
            detail::trace_error(
                "plgpu: a stage() body computes one element from scalars: no tiles, loops, stores, atomics, shared "
                "arrays or reductions inside it");
        }
    }

    // What operand x holds where a masked load's lanes are off. An unmasked operand's value there is just its value:
    // known if it's a literal, or a tile of copies of one.
    constexpr Lanes lanes_of(int x) const {
        if (x < 0) return {};
        const Node& n = nodes[x];
        if (n.lanes.masked) return n.lanes;
        if (n.op == Op::constant) return {false, true, n.type == Type::f32 ? n.imm_f : static_cast<float>(n.imm_i)};
        if (n.op == Op::full) return {false, lanes_of(n.a).known, lanes_of(n.a).v};
        return {};
    }

    // The masked-lane state of a new node, from its operands'.
    constexpr Lanes infer_lanes(const Node& n) const {
        constexpr float kInf = std::numeric_limits<float>::infinity();
        const Lanes a = lanes_of(n.a), b = lanes_of(n.b);
        const Lanes unknown{true, false, 0.0f};
        auto known = [](float v) { return v == v ? Lanes{true, true, v} : Lanes{true, false, 0.0f}; };  // NaN: unknown
        auto is = [](const Lanes& l, float v) { return l.known && l.v == v; };
        // Integer math wraps, so a value outside n's type isn't what the lane holds: 0u - 1u is 4294967295, not -1.
        // The upper ends are what INT_MAX and UINT_MAX round to as float.
        const bool integer = n.type != Type::f32;
        auto fits = [&](double v) {
            return n.type == Type::u32 ? v >= 0.0 && v <= 4294967296.0 : v >= -2147483648.0 && v <= 2147483648.0;
        };
        auto known_number = [&](double v) {
            return !integer || fits(v) ? known(static_cast<float>(v)) : Lanes{true, false, 0.0f};
        };
        switch (n.op) {
            case Op::load:
            case Op::shared_load:
                return n.b < 0 ? Lanes{} : Lanes{true, lanes_of(n.c).known, lanes_of(n.c).v};
            case Op::select: {  // where(mask, x, fill): the mask is assumed to cover the masked lanes
                const Lanes f = lanes_of(n.c);
                if (!b.masked && !f.masked) return {};
                return f.known ? known(f.v) : unknown;
            }
            case Op::scan_sum:  // a running total: masked lanes hold the sum so far, not the fill
                return a.masked ? unknown : Lanes{};
            case Op::sort:  // elements move between positions: fills no longer sit on the masked lanes
            case Op::sort_kv:
            case Op::sort_kv_value:
            case Op::permute:
                return a.masked || b.masked ? unknown : Lanes{};
            case Op::cast:
                if (!a.masked) return {};
                if (!integer || n.type == nodes[n.a].type) return a;
                return a.known && fits(a.v) ? known(static_cast<float>(static_cast<long long>(a.v))) : unknown;
            case Op::neg:
                return !a.masked ? Lanes{} : a.known && (!integer || a.v == 0.0f) ? known(-a.v) : unknown;
            case Op::exp:
                return !a.masked ? Lanes{} : is(a, -kInf) ? known(0.0f) : is(a, 0.0f) ? known(1.0f) : unknown;
            case Op::sqrt:
                return !a.masked ? Lanes{} : is(a, 0.0f) ? known(0.0f) : unknown;
            case Op::tanh:
                return !a.masked ? Lanes{} : is(a, 0.0f) ? known(0.0f) : unknown;
            case Op::abs:
                return !a.masked ? Lanes{} : a.known ? known(a.v < 0.0f ? -a.v : a.v) : unknown;
            case Op::rsqrt:
            case Op::log:
                return !a.masked ? Lanes{} : unknown;
            case Op::add:
            case Op::sub:
            case Op::mul:
            case Op::div:
            case Op::mod:
            case Op::max:
            case Op::min:
            case Op::bit_and:
            case Op::bit_or:
            case Op::bit_xor:
            case Op::shl:
            case Op::shr: {
                if (!a.masked && !b.masked) return {};
                // An accumulator: carry ⊕ x, where x's masked lanes hold the identity of ⊕, leaves the masked lanes
                // holding the carry's own (valid) values: `acc + x * x` in a sweep over a masked row. For max/min, a
                // floor/ceiling fill (|v| >= kFloor, decode's -1e30f) is as good as -inf/+inf.
                auto neutral = [&](const Lanes& l) {
                    if (n.op == Op::max) return l.known && l.v <= -kFloor;
                    if (n.op == Op::min) return l.known && l.v >= kFloor;
                    return is(l, 0.0f);
                };
                const bool accumulates = n.op == Op::add || n.op == Op::sub || n.op == Op::max || n.op == Op::min;
                if (accumulates && nodes[n.a].op == Op::carry && neutral(b)) return nodes[n.a].lanes;
                if (accumulates && n.op != Op::sub && nodes[n.b].op == Op::carry && neutral(a)) return nodes[n.b].lanes;
                // A zero absorbs (assuming the other side is finite, as data is).
                if ((n.op == Op::mul || n.op == Op::bit_and) && ((is(a, 0.0f) && !is(b, kInf) && !is(b, -kInf)) ||
                                                                 (is(b, 0.0f) && !is(a, kInf) && !is(a, -kInf)))) {
                    return known(0.0f);
                }
                if ((n.op == Op::div || n.op == Op::mod || n.op == Op::shl || n.op == Op::shr) && is(a, 0.0f) &&
                    !is(b, 0.0f)) {
                    return known(0.0f);
                }
                // -inf plus or minus anything finite stays -inf (softmax's `x - max(x)`).
                if ((n.op == Op::add || n.op == Op::sub) && is(a, -kInf) && !b.known) return known(-kInf);
                if (n.op == Op::add && is(b, -kInf) && !a.known) return known(-kInf);
                // ...and scaled by an unknown factor, assumed positive (softmax's `scale`). A negative one would give
                // +inf, and exp(+inf) makes the sum inf, so that mistake shows up in the output.
                if ((n.op == Op::mul || n.op == Op::div) && is(a, -kInf) && !b.known) return known(-kInf);
                if (n.op == Op::mul && is(b, -kInf) && !a.known) return known(-kInf);
                if (!a.known || !b.known) return unknown;
                if (integer && !(fits(a.v) && fits(b.v))) return unknown;  // an operand changes when converted
                const double p = a.v, q = b.v;
                const long long x = integer ? static_cast<long long>(p) : 0,
                                y = integer ? static_cast<long long>(q) : 0;
                switch (n.op) {
                    case Op::add:
                        return known_number(p + q);
                    case Op::sub:
                        return known_number(p - q);
                    case Op::mul:
                        return known_number(p * q);
                    case Op::div:
                        return b.v == 0.0f ? unknown : known(integer ? static_cast<float>(x / y) : a.v / b.v);
                    case Op::max:
                        return known(a.v > b.v ? a.v : b.v);
                    case Op::min:
                        return known(a.v < b.v ? a.v : b.v);
                    case Op::mod:
                        return y == 0 ? unknown : known(static_cast<float>(x % y));
                    case Op::bit_and:
                        return known(static_cast<float>(x & y));
                    case Op::bit_or:
                        return known(static_cast<float>(x | y));
                    case Op::bit_xor:
                        return known(static_cast<float>(x ^ y));
                    default:
                        return unknown;  // shifts of known non-zero values: rare in fills
                }
            }
            default:
                return {};  // masks, positions, uniforms, reductions, carries (joined at each yield), 2-D blocks
        }
    }

    constexpr bool visible(int node) const {
        switch (nodes[node].op) {  // spelled inline wherever they're used, so they have no scope
            case Op::constant:
            case Op::param:
            case Op::global_id:
            case Op::program_id:
                return true;
            default:
                break;
        }
        const int s = scope[node];
        if (s < 0) return true;
        for (int open : open_loops) {
            if (open == s) return true;
        }
        return false;
    }
};

// Nodes the kernel itself never needs: require nodes and scalar math nothing emitted uses, such as a require's
// condition. The host evaluates those; emitters skip them, so the shader gets no dead `const bool vN = n <= 4096;`
// lines.
constexpr std::vector<bool> host_only(const Graph& g) {
    const std::size_t count = g.nodes.size();
    std::vector<bool> skip(count, false);
    std::vector<int> kernel_uses(count, 0);  // uses by nodes that are emitted
    for (std::size_t i = count; i-- > 0;) {
        const Node& n = g.nodes[i];
        const bool pure_scalar = n.size == 0 && n.op != Op::carry && n.op != Op::loop_begin && n.op != Op::loop_end &&
                                 n.op != Op::yield && n.op != Op::store && n.op != Op::store_block &&
                                 n.op != Op::load && n.op != Op::reduce_sum && n.op != Op::reduce_max &&
                                 n.op != Op::reduce_min && n.op != Op::reduce_argmax && n.op != Op::element &&
                                 n.op != Op::atomic_add && n.op != Op::stage_begin && n.op != Op::stage_lane &&
                                 n.op != Op::shared && n.op != Op::shared_add && n.op != Op::shared_load;
        // Elementwise tiles nothing uses: the compares a folded range test replaced.
        const bool pure_tile = n.size > 0 && !is_2d(n) && n.op != Op::carry && n.op != Op::load && n.op != Op::store &&
                               n.op != Op::atomic_add && n.op != Op::scan_sum && n.op != Op::shared_load &&
                               n.op != Op::shared_add && n.op != Op::sort && n.op != Op::sort_kv && n.op != Op::permute;
        // Unused literals and uniform reads are skipped too: they're spelled inline, so skipping emits nothing, and a
        // uniform read only by require() mustn't count as used (WebGPU binds only what the shader reads).
        skip[i] = n.op == Op::require || ((pure_scalar || pure_tile) && kernel_uses[i] == 0);
        if (!skip[i]) {
            for (int o : {n.a, n.b, n.c, n.d}) {
                if (o >= 0 && !(n.op == Op::loop_end && o == n.a)) ++kernel_uses[static_cast<std::size_t>(o)];
            }
        }
    }
    return skip;
}

// Which params the shader reads or writes: the arguments the emitted text declares and the runtimes bind.
constexpr std::vector<bool> shader_params(const Graph& g) {
    const std::vector<bool> skip = host_only(g);  // a uniform read only by require() isn't in the shader
    std::vector<bool> used(g.params.size(), false);
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        if (g.nodes[i].param >= 0 && !skip[i]) used[static_cast<std::size_t>(g.nodes[i].param)] = true;
    }
    return used;
}

}  // namespace plgpu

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
// plgpu/msl.hpp: the Metal Shading Language emitter. It turns a traced Graph into one MSL `kernel` function.
//
// Output shape, for readability (debugging a kernel means reading its MSL):
//   - parameters keep the C++ member names and appear in member order, one [[buffer(i)]] slot each;
//   - each computed scalar becomes one explicitly typed line, `const float v3 = v1 * v2;`;
//   - each computed tile becomes a per-thread array plus one loop over this thread's elements,
//     `float v5[4]; for (uint e = 0; e < 4; ++e) v5[e] = v3[e] * v4;`, where element e of thread tid is tile position
//     tid + T*e. Metal's compiler unrolls these constant-trip loops into registers;
//   - parameters, literals, thread indices and arange are written inline instead of getting lines;
//   - reductions call small emitted helpers (plgpu_sum, plgpu_max) that use simdgroup functions plus a
//     threadgroup scratch array.
// Build cost: see emit() below.
// Local variable names from the C++ kernel (`gate`, `up`) can't be kept: reflection can't see inside function
// bodies. So computed values are numbered v0, v1, ... in order.

// plgpu/detail/emit.hpp: what the shader emitters share: operand references, tile splits, the contiguity analysis
// behind vector loads, and the parts of their output that are spelled alike in every language.

// plgpu/detail/text.hpp: a growable char buffer for building shader text during constant evaluation.
//
// Why not std::string: in GCC 16's constant evaluator, every libstdc++ string operation runs its full generic machinery
// (local-buffer initialization loops, capacity checks, traits copies) as interpreted steps, and std::vector<char> is
// worse. Emitting text is nearly the entire compile cost of a kernel, so the buffer is plain arrays and loops.
//
// Usable at runtime too: nothing here is consteval.

#include <cstddef>
#include <string_view>
#include <utility>

namespace plgpu::detail {

class text {
public:
    constexpr text() = default;
    constexpr ~text() { delete[] data_; }
    constexpr text(text&& o) noexcept
        : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)), cap_(std::exchange(o.cap_, 0)) {}
    constexpr text& operator=(text&& o) noexcept {
        std::swap(data_, o.data_);
        std::swap(size_, o.size_);
        std::swap(cap_, o.cap_);
        return *this;
    }
    text(const text&) = delete;
    text& operator=(const text&) = delete;

    constexpr text& operator+=(std::string_view s) {
        reserve(size_ + s.size());
        for (char c : s) data_[size_++] = c;
        return *this;
    }
    constexpr text& operator+=(char c) {
        reserve(size_ + 1);
        data_[size_++] = c;
        return *this;
    }
    constexpr void append_uint(unsigned long long v) {
        char digits[20] = {};
        int n = 0;
        do {
            digits[n++] = static_cast<char>('0' + v % 10);
            v /= 10;
        } while (v != 0);
        reserve(size_ + static_cast<std::size_t>(n));
        while (n > 0) data_[size_++] = digits[--n];
    }
    constexpr void append_int(long long v) {
        if (v < 0) {
            *this += '-';
            append_uint(0ull - static_cast<unsigned long long>(v));  // unsigned negate: no overflow at LLONG_MIN
        } else {
            append_uint(static_cast<unsigned long long>(v));
        }
    }
    constexpr void append_spaces(std::size_t n) {
        reserve(size_ + n);
        for (std::size_t i = 0; i < n; ++i) data_[size_++] = ' ';
    }

    constexpr std::string_view view() const { return {data_, size_}; }
    constexpr void truncate(std::size_t size) {
        if (size < size_) size_ = size;
    }
    constexpr std::size_t size() const { return size_; }

private:
    constexpr void reserve(std::size_t need) {
        if (need <= cap_) return;
        std::size_t cap = cap_ ? cap_ : 256;
        while (cap < need) cap *= 2;
        char* grown = new char[cap];
        for (std::size_t i = 0; i < size_; ++i) grown[i] = data_[i];
        delete[] data_;
        data_ = grown;
        cap_ = cap;
    }

    char* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t cap_ = 0;
};

}  // namespace plgpu::detail

#include <algorithm>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace plgpu::detail {

constexpr bool one_of(std::string_view name, std::initializer_list<std::string_view> names) {
    for (std::string_view n : names) {
        if (name == n) return true;
    }
    return false;
}

// Loop sums to reduce once, after the loop. A scalar carry that each step only adds a tile's sum to (c = c + sum(x),
// read nowhere else in the loop) can keep a per-thread partial instead, in the sum node's variable. Float sums are
// reassociated.
struct DeferredSums {
    std::vector<int> sum;        // carry -> its sum node, or -1
    std::vector<int> loop;       // carry -> its loop_begin, or -1
    std::vector<bool> replaced;  // a deferred sum, or the add and yield it replaces
};
// skip: nodes the shader doesn't have (host_only). None are deferred unless `enabled`.
constexpr DeferredSums defer_sums(const Graph& g, const std::vector<bool>& skip, bool enabled) {
    DeferredSums out{std::vector<int>(g.nodes.size(), -1), std::vector<int>(g.nodes.size(), -1),
                     std::vector<bool>(g.nodes.size(), false)};
    if (!enabled) return out;
    std::vector<int> uses(g.nodes.size(), 0), loop_of(g.nodes.size(), -1), open;
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& n = g.nodes[i];
        if (skip[i]) continue;
        for (int o : {n.a, n.b, n.c, n.d}) {
            if (o >= 0 && !(n.op == Op::loop_end && o == n.a)) ++uses[static_cast<std::size_t>(o)];
        }
        if (n.op == Op::loop_begin) {
            open.push_back(static_cast<int>(i));
        } else if (n.op == Op::loop_end) {
            open.pop_back();
        } else if (!open.empty()) {
            loop_of[i] = open.back();
        }
    }
    for (std::size_t y = 0; y < g.nodes.size(); ++y) {
        const Node& yield = g.nodes[y];
        if (skip[y] || yield.op != Op::yield || loop_of[y] < 0) continue;
        const int c = yield.a, add = yield.b, begin = loop_of[y];
        const Node& carry = g.nodes[static_cast<std::size_t>(c)];
        const Node& sum = g.nodes[static_cast<std::size_t>(add)];
        if (carry.op != Op::carry || carry.size != 0 || sum.op != Op::add || sum.size != 0) continue;
        const int s = sum.a == c ? sum.b : sum.b == c ? sum.a : -1;
        if (s < 0 || g.nodes[static_cast<std::size_t>(s)].op != Op::reduce_sum) continue;
        if (loop_of[static_cast<std::size_t>(s)] != begin) continue;  // a sum from before the loop is added as it is
        if (uses[static_cast<std::size_t>(s)] != 1 || uses[static_cast<std::size_t>(add)] != 1) continue;
        // Inside the loop (nested loops included), the carry is read only by the add and its own yield.
        bool alone = true;
        for (std::size_t j = static_cast<std::size_t>(begin) + 1; j < g.nodes.size(); ++j) {
            const Node& m = g.nodes[j];
            if (m.op == Op::loop_end && m.a == begin) break;
            if (skip[j] || j == y || static_cast<int>(j) == add) continue;
            for (int o : {m.a, m.b, m.c, m.d}) alone = alone && o != c;
        }
        if (!alone) continue;
        out.sum[static_cast<std::size_t>(c)] = s;
        out.loop[static_cast<std::size_t>(c)] = begin;
        out.replaced[static_cast<std::size_t>(s)] = out.replaced[static_cast<std::size_t>(add)] = out.replaced[y] =
            true;
    }
    return out;
}

// Names every emitter gives its own variables: plgpu_*, and v0, v1, ...
constexpr bool is_emitter_name(std::string_view name) {
    if (name.starts_with("plgpu_")) return true;
    if (name.size() < 2 || name[0] != 'v') return false;
    for (char c : name.substr(1)) {
        if (c < '0' || c > '9') return false;
    }
    return true;
}

constexpr std::string_view binary_operator(Op op) {
    switch (op) {
        case Op::add:
            return " + ";
        case Op::sub:
            return " - ";
        case Op::mul:
            return " * ";
        case Op::div:
            return " / ";
        case Op::mod:
            return " % ";
        case Op::lt:
            return " < ";
        case Op::le:
            return " <= ";
        case Op::gt:
            return " > ";
        case Op::ge:
            return " >= ";
        case Op::eq:
            return " == ";
        case Op::ne:
            return " != ";
        case Op::bit_and:
            return " & ";
        case Op::bit_or:
            return " | ";
        case Op::bit_xor:
            return " ^ ";
        case Op::shl:
            return " << ";
        case Op::shr:
            return " >> ";
        default:
            return " ? ";
    }
}

// How a node is spelled when used as an operand. Computed values are named locals; everything else is inline.
struct Ref {
    enum Kind : unsigned char {
        none,
        local,
        param,
        gid,
        program,
        arange,
        int_literal,
        float_literal,
        row_index,
        col_index
    } kind = none;
    int index = 0;  // local: N of vN; param: index into Graph::params; float_literal: index into the literal table;
                    // program: the grid axis; row_index / col_index: elements per thread (E)
    Type type = Type::i32;
    long long imm = 0;  // int_literal
    bool tile = false;  // a local tile array, spelled vN[e]
};

// Reductions and scans by kind and type: kind 0 sum, 1 max, 2 min; type index 0 float, 1 int, 2 unsigned.
constexpr int type_index(Type t) { return t == Type::f32 ? 0 : t == Type::i32 ? 1 : 2; }
inline constexpr std::string_view kReduceNames[3] = {"sum", "max", "min"};

// How a 2-D tile (R x C) is split over a program's threads (or simdgroups): a down x across grid, each member owning a
// rows x cols block, a whole number of `unit` x `unit_c` fragments. Picks the most square block; ok is false if no grid
// divides the tile evenly.
struct TileSplit {
    int down = 0, across = 0, rows = 0, cols = 0;
    bool ok = false;
};
constexpr TileSplit split_tile(int r, int c, int members, int unit = 1, int unit_c = 0) {
    auto skew = [](int a, int b) { return a > b ? a - b : b - a; };
    if (unit_c == 0) unit_c = unit;
    TileSplit best;
    for (int down = 1; down <= members; ++down) {
        if (members % down != 0) continue;
        const int across = members / down;
        if ((r / unit) % down != 0 || (c / unit_c) % across != 0) continue;
        const int rows = r / down, cols = c / across;
        if (!best.ok || skew(rows, cols) < skew(best.rows, best.cols)) best = {down, across, rows, cols, true};
    }
    return best;
}

// The distinct float literals of a kernel, each formatted once. Returns the index of n's.
using FloatTable = std::vector<std::pair<float, std::string>>;
constexpr int intern_float(FloatTable& table, const Node& n, auto&& spell) {
    const auto bits = std::bit_cast<std::uint32_t>(n.imm_f);
    for (std::size_t k = 0; k < table.size(); ++k) {
        if (std::bit_cast<std::uint32_t>(table[k].first) == bits) return static_cast<int>(k);
    }
    table.push_back({n.imm_f, spell(n)});
    return static_cast<int>(table.size()) - 1;
}

// A graph's stage() loops, by their stage_begin, and whether it has shared arrays.
struct StageInfo {
    std::vector<int> end;   // stage_begin -> its stage_end
    std::vector<int> step;  // stage_begin -> elements per step
    bool any_shared = false;
};
constexpr StageInfo scan_stages(const Graph& g) {
    StageInfo s{.end = std::vector<int>(g.nodes.size(), -1), .step = std::vector<int>(g.nodes.size(), 1)};
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& n = g.nodes[i];
        if (n.op == Op::stage_end) s.end[static_cast<std::size_t>(n.b)] = static_cast<int>(i);
        if (n.op == Op::stage_lane) {
            int& step = s.step[static_cast<std::size_t>(n.b)];
            if (step <= n.imm_i) step = static_cast<int>(n.imm_i) + 1;
        }
        s.any_shared = s.any_shared || n.op == Op::shared;
    }
    return s;
}

// Where tile position k lives: element `element` of thread `thread`. Chunks of `vector` positions go to the threads in
// turn (vector = 1: single positions).
struct ElementHome {
    long long thread, element;
};
constexpr ElementHome element_home(long long k, int threads, int vector) {
    const long long chunk = k / vector;
    return {chunk % threads, chunk / threads * vector + k % vector};
}

// The header comment's description of the tile layout, without its newline.
constexpr void put_layout_comment(text& out, int threads, int vector) {
    if (vector > 1) {
        out += "// A tile is a per-thread array in chunks of ";
        out.append_uint(static_cast<unsigned>(vector));
        out += " contiguous positions: chunk c of thread tid starts at (tid + ";
        out.append_uint(static_cast<unsigned>(threads));
        out += " * c) * ";
        out.append_uint(static_cast<unsigned>(vector));
        out += '.';
    } else {
        out += "// A tile is a per-thread array: element e of thread tid is tile position tid + ";
        out.append_uint(static_cast<unsigned>(threads));
        out += " * e.";
    }
}

// A bitonic sort's short passes in registers and simdgroup (warp) shuffles, for MSL and CUDA. With T threads and P
// padded positions, each thread holds R = P / T keys: register e of lane l in simdgroup s is position s * 32R + 32e +
// l. Passes with distance j < 32 pair lanes (a shuffle with a constant mask: a runtime mask was no faster than
// threadgroup memory), 32 <= j < 32R pair registers of one thread, and j >= 32R go through threadgroup memory
// (`shared_pass`, the caller's pass for the runtime plgpu_k and plgpu_j, barrier included).
struct SortNetwork {
    unsigned threads;
    unsigned count, p2;         // positions, and padded to a power of two
    bool kv, desc;              // sort (key, position) pairs; largest first
    bool shuffles, cuda;        // the language has simdgroup (warp) shuffles; they're CUDA's
    std::string_view let, var;  // how it starts a constant and a loop variable: "const uint ", "uint "
};

// Whether position ib's key b sorts before position ia's key a. Keys are order-preserving bits; ties go by position,
// which makes the sort stable. `suffix` ends all four names.
constexpr void put_sorts_before(detail::text& body, const SortNetwork& s, std::string_view b, std::string_view ib,
                                std::string_view a, std::string_view ia, std::string_view suffix = "") {
    auto put = [&](std::string_view name) {
        body += name;
        body += suffix;
    };
    body += '(';
    put(b);
    body += s.desc ? " > " : " < ";
    put(a);
    if (s.kv) {
        body += " || (";
        put(b);
        body += " == ";
        put(a);
        body += " && ";
        put(ib);
        body += " < ";
        put(ia);
        body += ')';
    }
    body += ')';
}

// Whether a sort of p2 padded positions over `threads` threads takes the register form: whole simdgroups, and 1-16
// keys per thread (more would spill).
constexpr bool register_sort_fits(int threads, unsigned p2) {
    if (threads < 32 || (threads & (threads - 1)) != 0) return false;
    const unsigned t = static_cast<unsigned>(threads);
    return p2 >= t && p2 / t <= 16;
}

// The whole network in register form. It starts and ends with the keys (and positions) in `keys` (and `pos`), and
// leaves the final barrier to the caller.
template <class Indent, class Barrier, class SharedPass>
constexpr void emit_register_sort(detail::text& body, int& depth, const SortNetwork& s, std::string_view keys,
                                  std::string_view pos, Indent&& indent, Barrier&& barrier, SharedPass&& shared_pass) {
    const unsigned r = s.p2 / s.threads, span = 32 * r;  // registers per thread; positions per simdgroup
    const std::string_view u = s.cuda ? "u32" : "uint";
    auto num = [&](unsigned v) {
        body.append_uint(v);
        body += 'u';
    };
    auto for_regs = [&] {
        indent();
        if (s.cuda) {
            body += "#pragma unroll\n";
            indent();
        }
        body += "for (";
        body += u;
        body += " e = 0; e < ";
        num(r);
        body += "; ++e) ";
    };
    auto at = [&](std::string_view array) {  // array[position of register e]
        body += array;
        body += "[plgpu_base + 32u * e]";
    };
    auto shuffle = [&](std::string_view x, unsigned j) {
        body += s.cuda ? "__shfl_xor_sync(0xffffffffu, " : "simd_shuffle_xor(";
        body += x;
        body += s.cuda ? ", " : ", ushort(";
        body.append_uint(j);
        body += s.cuda ? ")" : "))";
    };
    // Lanes l and l ^ j: each keeps the earlier of the two keys when it's the lower lane of a block sorted in
    // order, or the upper lane of one sorted the other way; the later one otherwise.
    auto shuffle_pass = [&](unsigned j) {
        for_regs();
        body += "{ const ";
        body += u;
        body += " plgpu_w = ";
        shuffle("plgpu_r[e]", j);
        body += ';';
        if (s.kv) {
            body += " const ";
            body += u;
            body += " plgpu_wi = ";
            shuffle("plgpu_ri[e]", j);
            body += ';';
        }
        body += " if (";
        put_sorts_before(body, s, "plgpu_w", "plgpu_wi", "plgpu_r[e]", "plgpu_ri[e]");
        body += " == (((tid & ";
        num(j);
        body += ") == 0u) == (((plgpu_base + 32u * e) & plgpu_k) == 0u))) { plgpu_r[e] = plgpu_w;";
        if (s.kv) body += " plgpu_ri[e] = plgpu_wi;";
        body += " } }\n";
    };
    auto register_pass = [&](unsigned d) {  // registers e and e + d: positions 32d apart
        for_regs();
        body += "if ((e & ";
        num(d);
        body += ") == 0u) { const ";
        body += u;
        body += " plgpu_a = plgpu_r[e], plgpu_b = plgpu_r[e + ";
        num(d);
        body += "];";
        if (s.kv) {
            body += " const ";
            body += u;
            body += " plgpu_ia = plgpu_ri[e], plgpu_ib = plgpu_ri[e + ";
            num(d);
            body += "];";
        }
        body += " if (";
        put_sorts_before(body, s, "plgpu_b", "plgpu_ib", "plgpu_a", "plgpu_ia");
        body += " == (((plgpu_base + 32u * e) & plgpu_k) == 0u)) { plgpu_r[e] = plgpu_b; plgpu_r[e + ";
        num(d);
        body += "] = plgpu_a;";
        if (s.kv) {
            body += " plgpu_ri[e] = plgpu_ib; plgpu_ri[e + ";
            num(d);
            body += "] = plgpu_ia;";
        }
        body += " } }\n";
    };
    auto passes = [&](unsigned j_hi) {  // j = j_hi, j_hi / 2, ..., 1, all within a simdgroup's positions
        for (unsigned j = j_hi; j >= 1; j /= 2) {
            if (j >= 32) {
                register_pass(j / 32);
            } else {
                shuffle_pass(j);
            }
        }
    };
    auto to_registers = [&] {
        for_regs();
        body += "{ plgpu_r[e] = ";
        at(keys);
        body += ';';
        if (s.kv) {
            body += " plgpu_ri[e] = ";
            at(pos);
            body += ';';
        }
        body += " }\n";
    };
    auto from_registers = [&] {
        for_regs();
        body += "{ ";
        at(keys);
        body += " = plgpu_r[e];";
        if (s.kv) {
            body += ' ';
            at(pos);
            body += " = plgpu_ri[e];";
        }
        body += " }\n";
    };
    indent();
    body += "{  // sort network: ";
    body.append_uint(r);
    body += " keys per thread, passes within 32 positions by shuffles, within ";
    body.append_uint(span);
    body += " in registers\n";
    ++depth;
    indent();
    body += u;
    body += " plgpu_r[";
    num(r);
    body += ']';
    if (s.kv) {
        body += ", plgpu_ri[";
        num(r);
        body += ']';
    }
    body += ";\n";
    indent();
    body += "const ";
    body += u;
    body += " plgpu_base = tid / 32u * ";
    num(span);
    body += " + tid % 32u;  // register e: position plgpu_base + 32e\n";
    to_registers();
    for (unsigned k = 2; k <= s.p2 && k <= span; k *= 2) {
        indent();
        body += "{ const ";
        body += u;
        body += " plgpu_k = ";
        num(k);
        body += ";\n";
        ++depth;
        passes(k / 2);
        --depth;
        indent();
        body += "}\n";
    }
    if (s.p2 > span) {  // longer stages: their passes of span or more through threadgroup memory
        indent();
        body += "for (";
        body += u;
        body += " plgpu_k = ";
        num(2 * span);
        body += "; plgpu_k <= ";
        num(s.p2);
        body += "; plgpu_k <<= 1) {\n";
        ++depth;
        from_registers();
        barrier();
        indent();
        body += "for (";
        body += u;
        body += " plgpu_j = plgpu_k >> 1; plgpu_j >= ";
        num(span);
        body += "; plgpu_j >>= 1) {\n";
        ++depth;
        shared_pass();
        --depth;
        indent();
        body += "}\n";
        to_registers();
        passes(span / 2);
        --depth;
        indent();
        body += "}\n";
    }
    from_registers();
    --depth;
    indent();
    body += "}\n";
    barrier();
}

// A tile sort between its keys (and positions) being written to threadgroup arrays `keys` (and `pos`) and read back:
// padding, then the bitonic network, ending with the sorted arrays before a barrier.
template <class Indent, class Barrier>
constexpr void emit_sort_network(detail::text& body, int& depth, const SortNetwork& s, std::string_view keys,
                                 std::string_view pos, Indent&& indent, Barrier&& barrier) {
    auto put = [&](const auto&... parts) {  // text, or a number as an unsigned literal
        auto one = [&](const auto& x) {
            if constexpr (std::same_as<std::remove_cvref_t<decltype(x)>, unsigned>) {
                body.append_uint(x);
                body += 'u';
            } else {
                body += std::string_view(x);
            }
        };
        (one(parts), ...);
    };
    auto open = [&](const auto&... header) {
        indent();
        put("for (", s.var, header..., ") {\n");
        ++depth;
    };
    auto close_brace = [&] {
        --depth;
        indent();
        body += "}\n";
    };
    if (s.p2 > s.count) {
        open("plgpu_p = ", s.count, " + tid; plgpu_p < ", s.p2, "; plgpu_p += ", s.threads);
        indent();
        put(keys, s.desc ? "[plgpu_p] = 0u;" : "[plgpu_p] = 0xffffffffu;");
        if (s.kv) put(" ", pos, "[plgpu_p] = plgpu_p;");
        body += "  // padding, after every real key\n";
        close_brace();
    }
    barrier();
    // A pass's pairs are disjoint: when each thread has a few, they're spelled out with every load before any store,
    // which let Metal overlap them (1.16x on sort_rows; a loop didn't).
    const unsigned half = s.p2 / 2, t = s.threads;
    const bool spelled = half <= t || (half % t == 0 && half / t <= 8);
    const unsigned pairs = half <= t ? 1 : half / t;
    auto constant = [&](std::string_view name, std::string_view n, const auto&... value) {
        indent();
        put(s.let, name, n, " = ", value..., ";\n");
    };
    auto load_pair = [&](std::string_view n, std::string_view q) {  // pair q: keys a and b, at lo and hi
        constant("plgpu_lo", n, "((", q, " & ~(plgpu_j - 1u)) << 1u) | (", q, " & (plgpu_j - 1u))");
        constant("plgpu_hi", n, "plgpu_lo", n, " + plgpu_j");
        constant("plgpu_a", n, keys, "[plgpu_lo", n, "]");
        constant("plgpu_b", n, keys, "[plgpu_hi", n, "]");
        if (s.kv) {
            constant("plgpu_ia", n, pos, "[plgpu_lo", n, "]");
            constant("plgpu_ib", n, pos, "[plgpu_hi", n, "]");
        }
    };
    auto swap_pair = [&](std::string_view n) {  // when b belongs before a in this half's order
        indent();
        body += "if (";
        put_sorts_before(body, s, "plgpu_b", "plgpu_ib", "plgpu_a", "plgpu_ia", n);
        put(" == ((plgpu_lo", n, " & plgpu_k) == 0u)) { ");
        put(keys, "[plgpu_lo", n, "] = plgpu_b", n, "; ", keys, "[plgpu_hi", n, "] = plgpu_a", n, ";");
        if (s.kv) {
            put(" ", pos, "[plgpu_lo", n, "] = plgpu_ib", n, "; ", pos, "[plgpu_hi", n, "] = plgpu_ia", n, ";");
        }
        body += " }\n";
    };
    auto shared_pass = [&] {  // one pass for the runtime plgpu_k and plgpu_j, then a barrier
        if (spelled) {
            if (half < t) {
                indent();
                put("if (tid < ", half, ") {\n");
                ++depth;
            }
            for (unsigned q = 0; q < pairs; ++q) {
                load_pair(format_uint(q), q == 0 ? std::string("tid") : "(tid + " + format_uint(q * t) + "u)");
            }
            for (unsigned q = 0; q < pairs; ++q) swap_pair(format_uint(q));
            if (half < t) close_brace();
        } else {
            open("plgpu_q = tid; plgpu_q < ", half, "; plgpu_q += ", t);
            load_pair("", "plgpu_q");
            swap_pair("");
            close_brace();
        }
        barrier();
    };
    if (s.shuffles && register_sort_fits(static_cast<int>(t), s.p2)) {
        emit_register_sort(body, depth, s, keys, pos, indent, barrier, shared_pass);
    } else {
        open("plgpu_k = 2u; plgpu_k <= ", s.p2, "; plgpu_k <<= 1u");
        open("plgpu_j = plgpu_k >> 1u; plgpu_j > 0u; plgpu_j >>= 1u");
        shared_pass();
        close_brace();
        close_brace();
    }
}

// Contiguity and divisibility analysis for vector loads. A tile index is *contiguous* if it's uniform + position (built
// from arange with scalar adds), so element k of each chunk is chunk start + k; *divided* if it's a contiguous index
// divided by a constant D, like q4's `i / 2` or a scale index `i / 32`.
// `offset_div` is a power of two known to divide a contiguous index's uniform part (so chunk starts are multiples
// of min(offset_div, V)).
struct Affine {
    int kind = 0;  // 0: neither; 1: contiguous; 2: contiguous / div
    int base = -1;
    long long div = 1;
    long long offset_div = 1;
};
inline constexpr long long kDivCap = 1LL << 30;

// For each scalar node, a power of two known to divide its value. What's known of a uniform: a
// `require(p.n % 16 == 0, ...)`, which the host checks before it dispatches, and with `aligned`, that every int uniform
// is a multiple of the vector width.
constexpr std::vector<long long> analyze_divisors(const Graph& g, bool aligned) {
    std::vector<long long> divisor(g.nodes.size(), 1), uniform(g.params.size(), aligned ? g.vector : 1);
    auto pow2_factor = [](long long v) {
        if (v == 0) return kDivCap;
        long long f = 1;
        while (v % (f * 2) == 0 && f < kDivCap) f *= 2;
        return f;
    };
    const StageInfo stages = scan_stages(g);
    for (const Node& r : g.nodes) {
        if (r.op != Op::require || g.nodes[r.a].op != Op::eq) continue;
        const Node &mod = g.nodes[g.nodes[r.a].a], &zero = g.nodes[g.nodes[r.a].b];
        if (mod.op != Op::mod || zero.op != Op::constant || zero.imm_i != 0) continue;
        const Node &n = g.nodes[mod.a], &by = g.nodes[mod.b];
        if (n.op != Op::param || by.op != Op::constant) continue;
        uniform[n.param] = std::max(uniform[n.param], pow2_factor(by.imm_i));
    }
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& n = g.nodes[i];
        if (n.size != 0) continue;
        switch (n.op) {
            case Op::constant:
                divisor[i] = n.type == Type::f32 ? 1 : pow2_factor(n.imm_i);
                break;
            case Op::param:
                divisor[i] = n.type == Type::f32 ? 1 : uniform[n.param];
                break;
            case Op::loop_begin:
                divisor[i] = std::min(divisor[n.a], pow2_factor(n.imm_i));
                break;
            case Op::add:
            case Op::sub:
                divisor[i] = std::min(divisor[n.a], divisor[n.b]);
                break;
            case Op::mul:
                divisor[i] = std::min(kDivCap, divisor[n.a] * divisor[n.b]);
                break;
            case Op::div:
                if (g.nodes[n.b].op == Op::constant && n.type != Type::f32 && g.nodes[n.b].imm_i > 0 &&
                    divisor[n.a] % g.nodes[n.b].imm_i == 0) {
                    divisor[i] = divisor[n.a] / g.nodes[n.b].imm_i;
                }
                break;
            case Op::stage_index:  // steps run along the second coordinate
                if (n.imm_i == 1) divisor[i] = stages.step[n.a];
                break;
            default:
                break;
        }
    }
    return divisor;
}

constexpr std::vector<Affine> analyze_affine(const Graph& g, bool aligned) {
    std::vector<Affine> affine(g.nodes.size());
    const std::vector<long long> divisor = analyze_divisors(g, aligned);
    auto low = [](long long a, long long b) { return a < b ? a : b; };
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& n = g.nodes[i];
        if (n.size == 0) continue;
        auto scalar = [&](int x) { return x >= 0 && g.nodes[x].size == 0; };
        auto contiguous = [&](int x) { return x >= 0 && affine[x].kind == 1; };
        if (n.op == Op::arange) {
            affine[i] = {.kind = 1, .offset_div = kDivCap};
        } else if (n.op == Op::add && contiguous(n.a) && scalar(n.b)) {
            affine[i] = {.kind = 1, .offset_div = low(affine[n.a].offset_div, divisor[n.b])};
        } else if (n.op == Op::add && scalar(n.a) && contiguous(n.b)) {
            affine[i] = {.kind = 1, .offset_div = low(affine[n.b].offset_div, divisor[n.a])};
        } else if (n.op == Op::sub && contiguous(n.a) && scalar(n.b)) {
            affine[i] = {.kind = 1, .offset_div = low(affine[n.a].offset_div, divisor[n.b])};
        } else if (n.op == Op::div && contiguous(n.a) && g.nodes[n.b].op == Op::constant && n.type != Type::f32 &&
                   g.nodes[n.b].imm_i > 0) {
            affine[i] = {.kind = 2, .base = n.a, .div = g.nodes[n.b].imm_i};
        }
    }
    return affine;
}

// Whether a vector program has loads whose fast path depends on runtime alignment, so an _aligned specialization is
// worth emitting.
constexpr bool wants_aligned_variant(const Graph& g) {
    if (g.vector == 1) return false;
    const std::vector<Affine> affine = analyze_affine(g, false);
    for (const Node& n : g.nodes) {
        if (n.op == Op::load && is_tile(n) && n.b < 0 && affine[n.a].kind == 2) return true;
    }
    return false;
}

}  // namespace plgpu::detail

#include <bit>
#include <cstddef>
#include <cstdint>
#include <meta>
#include <string>
#include <string_view>
#include <vector>

namespace plgpu {

// Backend tag for compile<>().
struct metal {};
// compile<metal_checked, K>: the same kernel with every load/store/store_block bounds-checked against the bound
// buffers' lengths. Load it with metal_runtime's Device::load_checked<K>().
struct metal_checked {};

namespace msl {

using detail::kReduceNames;
using detail::Ref;
using detail::type_index;

constexpr std::string_view type_name(Type t) {
    switch (t) {
        case Type::i32:
            return "int";
        case Type::u32:
            return "uint";
        case Type::f32:
            return "float";
        case Type::b1:
            return "bool";
        case Type::i8:
            return "char";
        case Type::u8:
            return "uchar";
        case Type::bf16:
            return "bfloat";  // MSL 3.1+
        case Type::f16:
            return "half";
    }
    return "?";
}

// A literal as an MSL expression. Negative values are parenthesized so `-` never fuses with an operator before it.
constexpr std::string literal(const Node& n) {
    std::string s;
    switch (n.type) {
        case Type::f32: {
            const auto bits = std::bit_cast<std::uint32_t>(n.imm_f);
            if ((bits & 0x7fffffffu) == 0x7f800000u) {  // +-inf: MSL's INFINITY macro (MSL spec §6.5, math constants)
                return (bits >> 31) ? "(-INFINITY)" : "INFINITY";
            }
            if ((bits & 0x7f800000u) == 0x7f800000u) {  // NaN: spell the exact bits
                return "as_type<float>(" + detail::format_hex(bits) + "u)";
            }
            s = detail::format_float(n.imm_f) + "f";
            break;
        }
        case Type::u32:
            return detail::format_uint(static_cast<std::uint32_t>(n.imm_i)) + "u";
        case Type::i32:
            // -2147483648 isn't an int literal in C++/MSL (it's unary minus applied to an out-of-range literal).
            if (n.imm_i == -2147483648LL) return "(-2147483647 - 1)";
            s = detail::format_int(n.imm_i);
            break;
        case Type::b1:
            return n.imm_i ? "true" : "false";
        case Type::i8:
        case Type::u8:
        case Type::bf16:
        case Type::f16:
            return "?";  // storage types have no literals: lift() only makes int, unsigned and float
    }
    return s.starts_with('-') ? "(" + s + ")" : s;
}

// Names the emitter uses itself; an argument with one of these names is rejected.
constexpr bool is_reserved(std::string_view name) {
    if (detail::is_emitter_name(name) ||
        detail::one_of(name, {"gid", "program", "tid", "sg", "lane", "e", "scratch", "fr", "fc", "kk", "si", "sq", "j",
                              "a_frag", "b_frag"})) {
        return true;
    }
    // MSL keywords and type names that a C++ member name could plausibly collide with (MSL spec §2, §4), and the
    // builtins the emitter calls, which an argument would shadow.
    return detail::one_of(name, {"half",
                                 "bfloat",
                                 "uchar",
                                 "ushort",
                                 "uint",
                                 "ulong",
                                 "kernel",
                                 "vertex",
                                 "fragment",
                                 "device",
                                 "constant",
                                 "thread",
                                 "threadgroup",
                                 "metal",
                                 "float2",
                                 "float3",
                                 "float4",
                                 "coherent",
                                 "max",
                                 "min",
                                 "exp",
                                 "sqrt",
                                 "log",
                                 "tanh",
                                 "abs",
                                 "precise",
                                 "rsqrt",
                                 "as_type",
                                 "simd_sum",
                                 "simd_max",
                                 "simd_min",
                                 "simd_broadcast",
                                 "simd_prefix_exclusive_sum",
                                 "simd_shuffle_xor",
                                 "simdgroup_load",
                                 "simdgroup_store",
                                 "simdgroup_multiply_accumulate",
                                 "threadgroup_barrier"});
}

// MSL's size and alignment for each scalar type plgpu supports (MSL spec §2.1, "Scalar data types": int, uint
// and float are 32-bit; scalars are aligned to their size). A uniform is copied into the command with setBytes,
// and a buffer is read by the shader as an array, so the C++ type must have exactly MSL's layout.
template <class T>
struct scalar_layout;
template <>
struct scalar_layout<float> {
    static constexpr std::size_t size = 4, align = 4;
};
template <>
struct scalar_layout<int> {
    static constexpr std::size_t size = 4, align = 4;
};
template <>
struct scalar_layout<unsigned> {
    static constexpr std::size_t size = 4, align = 4;
};
template <>
struct scalar_layout<std::int8_t> {  // MSL char
    static constexpr std::size_t size = 1, align = 1;
};
template <>
struct scalar_layout<std::uint8_t> {  // MSL uchar
    static constexpr std::size_t size = 1, align = 1;
};
template <>
struct scalar_layout<plgpu::bf16> {  // MSL bfloat (MSL spec §2.1, Metal 3.1)
    static constexpr std::size_t size = 2, align = 2;
};
template <>
struct scalar_layout<plgpu::half> {  // MSL half (MSL spec §2.1)
    static constexpr std::size_t size = 2, align = 2;
};

// static_assert that every argument member's C++ element type has MSL's layout. Trivial for scalars; it's the hook
// for block structs (quantized formats), where C++ and MSL padding rules can differ.
template <class Args>
consteval void check_layouts() {
    template for (constexpr auto m : detail::argument_members<Args>()) {
        using Traits = detail::member_traits<typename[:std::meta::type_of(m):]>;
        if constexpr (Traits::ok) {  // a bad member type is reported by trace<>(), once
            using E = typename Traits::element;
            static_assert(sizeof(E) == scalar_layout<E>::size && alignof(E) == scalar_layout<E>::align,
                          std::string_view(std::define_static_string("plgpu: the C++ layout of argument `" +
                                                                     std::string(std::meta::display_string_of(m)) +
                                                                     "` differs from MSL's")));
        }
    }
}

// By detail::type_index.
constexpr std::string_view kTypeSuffix[3] = {"", "_int", "_uint"};
constexpr std::string_view kTypeNames[3] = {"float", "int", "uint"};
// Each kind's identity per type: what a masked-off or missing lane contributes.
constexpr std::string_view kIdentity[3][3] = {
    {"0.0f", "0", "0u"}, {"-INFINITY", "(-2147483647 - 1)", "0u"}, {"INFINITY", "2147483647", "0xffffffffu"}};

// The MSL text of threadgroup-wide reductions, emitted once per kernel that uses them. `simdgroups` = T / 32.
// Integers go through the float scratch as bits (as_type).
constexpr void emit_reduce_helper(detail::text& out, int kind, int type, int simdgroups) {
    const std::string_view t = kTypeNames[type];
    const bool bits = type != 0;
    out += "static ";
    out += t;
    out += " plgpu_";
    out += kReduceNames[kind];
    out += kTypeSuffix[type];
    out += '(';
    out += t;
    out += " v, threadgroup float* scratch, uint sg, uint lane) {\n  v = simd_";
    out += kReduceNames[kind];
    out += "(v);\n";
    out += bits ? "  if (lane == 0) scratch[sg] = as_type<float>(v);\n" : "  if (lane == 0) scratch[sg] = v;\n";
    out += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n  v = simd_";
    out += kReduceNames[kind];
    out += "(lane < ";
    out.append_uint(static_cast<unsigned>(simdgroups));
    if (bits) {
        out += " ? as_type<";
        out += t;
        out += ">(scratch[lane]) : ";
    } else {
        out += " ? scratch[lane] : ";
    }
    out += kIdentity[kind][type];
    out += ");\n";
    out += "  threadgroup_barrier(mem_flags::mem_threadgroup);  // scratch is free for the next reduction\n";
    out += "  return v;\n}\n";
}

// argmax: each simdgroup's largest value and, among its lanes holding it, the lowest position; then the same over the
// simdgroups' pairs. Returns the position; `v` becomes the value.
constexpr void emit_argmax_helper(detail::text& out, int type, int simdgroups) {
    const std::string_view t = kTypeNames[type];
    const bool bits = type != 0;
    out += "static uint plgpu_argmax";
    out += kTypeSuffix[type];
    out += "(thread ";
    out += t;
    out += "& v, uint i, threadgroup float* scratch, threadgroup uint* scratch_i, uint sg, uint lane) {\n  const ";
    out += t;
    out += " m = simd_max(v);\n  i = simd_min(v == m ? i : 0xffffffffu);\n";
    out += bits ? "  if (lane == 0) { scratch[sg] = as_type<float>(m); scratch_i[sg] = i; }\n"
                : "  if (lane == 0) { scratch[sg] = m; scratch_i[sg] = i; }\n";
    out += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n  const ";
    out += t;
    out += " w = lane < ";
    out.append_uint(static_cast<unsigned>(simdgroups));
    if (bits) {
        out += " ? as_type<";
        out += t;
        out += ">(scratch[lane]) : ";
    } else {
        out += " ? scratch[lane] : ";
    }
    out += kIdentity[1][type];
    out += ";\n  const uint j = lane < ";
    out.append_uint(static_cast<unsigned>(simdgroups));
    out += " ? scratch_i[lane] : 0xffffffffu;\n  v = simd_max(w);\n  i = simd_min(w == v ? j : 0xffffffffu);\n";
    out += "  threadgroup_barrier(mem_flags::mem_threadgroup);  // scratch is free for the next reduction\n";
    out += "  return i;\n}\n";
}

struct EmitOptions {
    bool aligned = false;  // the _aligned specialization: every int uniform is a multiple of the vector width
    bool prelude = true;   // header comment, #includes and helpers (off for a second kernel in the same source)
    bool checked = false;  // bounds checks, reported through the hidden plgpu_fault word
};

// Emit `g` as an MSL kernel named `kernel_name`. `source` is noted in the header comment.
//
// Written for GCC's constant evaluator, where building text is the entire compile cost of a kernel:
//   - output goes into detail::text, a plain char buffer, not std::string;
//   - operands are spelled from a small Ref, not stored as strings;
//   - float literals are formatted once per distinct value.
// Also callable at runtime: nothing here is consteval.
constexpr detail::text emit(const Graph& g, std::string_view kernel_name, std::string_view source,
                            EmitOptions options = {}) {
    for (const Param& p : g.params) {
        if (is_reserved(p.name)) {
            detail::trace_error(
                "plgpu: an argument has a name the MSL emitter reserves "
                "(gid program tid sg lane e scratch fr fc kk si sq j a_frag b_frag plgpu_* v<N>) or is an MSL keyword, type or "
                "builtin");
        }
    }

    const int threads = g.threads;

    // 2-D tile layouts:
    //   staged   - load_block: threadgroup memory, read by dot;
    //   fragment - dot results, and the zeros/carries that are dot accumulators: simdgroup_matrix registers;
    //   rows     - everything else 2-D: per-thread arrays, G = T/R threads per row, thread tid holding flattened
    //              positions tid*E .. tid*E+E-1 (contiguous columns of row tid/G). An R x 1 column vector is one
    //              per-thread value.
    // Conversions, emitted at the producer: fragment -> rows (simdgroup_store into threadgroup scratch, barrier,
    // per-thread reads) and rows -> staged (per-thread writes into a staged array). Anything else is rejected here.
    enum class Layout : unsigned char { none, staged, fragment, rows };
    std::vector<Layout> layout(g.nodes.size(), Layout::none);
    std::vector<int> yielded(g.nodes.size(), -1);  // carry -> the value its loop yields into it
    for (const Node& n : g.nodes) {
        if (n.op == Op::yield) yielded[n.a] = n.b;
    }
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& n = g.nodes[i];
        if (!is_2d(n)) continue;
        layout[i] = n.op == Op::load_block || n.op == Op::stage_end ? Layout::staged
                    : n.op == Op::dot                               ? Layout::fragment
                                                                    : Layout::rows;
    }
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        if (g.nodes[i].op == Op::carry && is_2d(g.nodes[i]) && yielded[i] >= 0 &&
            layout[yielded[i]] == Layout::fragment) {
            layout[i] = Layout::fragment;
        }
    }
    for (std::size_t i = 0; i < g.nodes.size();
         ++i) {  // zeros that initialize a dot accumulator (directly or via a carry)
        const Node& n = g.nodes[i];
        if (n.op == Op::dot && g.nodes[n.c].op == Op::full) layout[n.c] = Layout::fragment;
        if (n.op == Op::carry && layout[i] == Layout::fragment && g.nodes[n.a].op == Op::full)
            layout[n.a] = Layout::fragment;
    }
    // Register-level conversions. If every simdgroup owns exactly one 8-row block of every non-staged 2-D tile (R = 8 *
    // simdgroups), the rows layout uses the dot fragments' own register mapping instead of contiguous columns: element
    // e of lane l sits at row sg*8 + (l/2)%4 + 4*(l/16), column (e/2)*8 + 2*(l%2) + 4*((l/8)%2) + e%2
    // (simdgroup_float8x8's thread_elements() on Apple GPUs). Then fragment -> rows is a register copy, a
    // rows tile feeds a dot's A operand without staging, and row reductions shuffle across lanes xor 1 and xor 8.
    // Otherwise, the conversions above through threadgroup memory.
    const int simdgroups = threads / 32;
    bool in_registers = false;
    {
        bool any_rows = false, fits = threads > 0;
        for (std::size_t i = 0; i < g.nodes.size(); ++i) {
            const Node& n = g.nodes[i];
            if (!is_2d(n) || layout[i] == Layout::staged || n.op == Op::store_block) continue;  // a store isn't a tile
            if (layout[i] == Layout::rows) any_rows = true;
            if (n.size / n.cols != 8 * simdgroups || (n.cols != 1 && n.cols % 8 != 0)) fits = false;
            if (n.op == Op::dot && layout[n.b] == Layout::rows) fits = false;  // B operands stay staged
        }
        in_registers = any_rows && fits;
    }
    // How a fragment tile is split over the simdgroups: rows-only in register mode, else the most square split.
    auto split_of = [&](const Node& n) {
        if (in_registers) return detail::TileSplit{simdgroups, 1, 8, n.cols, true};
        return detail::split_tile(n.size / n.cols, n.cols, simdgroups, 8);
    };
    std::vector<char> to_rows(g.nodes.size(), 0), to_staged(g.nodes.size(), 0);
    bool uses_fragments = false, uses_staging = false;
    int xchg_size = 0;
    int workgroup_bytes = 0;  // threadgroup memory declared, checked against kMaxWorkgroupBytes
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& n = g.nodes[i];
        const int operands[] = {n.a, n.b, n.c, n.d};
        for (int k = 0; k < 4; ++k) {
            const int o = operands[k];
            if (o < 0 || !is_2d(g.nodes[o]) || (n.op == Op::loop_end && k == 0)) continue;
            if (n.op == Op::yield && k == 0) continue;  // the carry itself
            if (n.op == Op::store_block) continue;      // stores take fragments or rows
            const Layout have = layout[o];
            Layout want = Layout::rows;  // elementwise ops, row reductions, ...
            if (n.op == Op::dot) want = k == 2 ? Layout::fragment : Layout::staged;
            if (n.op == Op::carry) want = layout[i];
            if (n.op == Op::yield) want = layout[n.a];
            if (have == want) continue;
            if (have == Layout::fragment && want == Layout::rows) {
                to_rows[o] = 1;
                if (!in_registers) xchg_size = xchg_size > g.nodes[o].size ? xchg_size : g.nodes[o].size;
            } else if (have == Layout::rows && want == Layout::staged) {
                to_staged[o] = 1;
            } else {
                detail::trace_error(
                    "plgpu: unsupported 2-D tile layout conversion (supported: dot result -> elementwise "
                    "math, elementwise result -> dot operand)");
            }
        }
        if (!is_2d(n)) continue;
        const int rows = n.size / n.cols;
        if (layout[i] == Layout::fragment) {
            uses_fragments = true;
            if (!split_of(n).ok) {
                detail::trace_error("plgpu: this 2-D tile can't be split into whole 8x8 fragments over the simdgroups");
            }
        } else if (layout[i] == Layout::staged) {
            uses_staging = true;
        } else if (!in_registers) {
            const int group = rows > 0 && threads % rows == 0 ? threads / rows : 0;
            if (group == 0 || group > 32 || (group & (group - 1)) != 0 || (n.cols != 1 && n.cols % group != 0)) {
                detail::trace_error(
                    "plgpu: a rows-layout 2-D tile needs T/R threads per row to be a power of two <= 32 "
                    "dividing the columns");
            }
        }
    }
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        if (to_staged[i] && !in_registers) uses_staging = true;
    }
    // A dot-accumulator carry read by elementwise math (an epilogue after the loop) holds its final value only after
    // its loop, so its rows copy is made at the loop's end. Inside the loop it would read a stale copy:
    // rejected.
    std::vector<int> carry_loop(g.nodes.size(), -1);  // fragment carry needing rows -> its loop_begin
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& n = g.nodes[i];
        if (n.op != Op::yield || layout[n.a] != Layout::fragment || !to_rows[n.a]) continue;
        const int loop = g.scope[i];
        carry_loop[n.a] = loop;
        for (std::size_t u = static_cast<std::size_t>(loop); u < g.nodes.size(); ++u) {
            const Node& un = g.nodes[u];
            if (un.op == Op::loop_end && un.a == loop) break;
            const bool reads = (un.a == n.a || un.b == n.a || un.c == n.a || un.d == n.a) && un.op != Op::yield &&
                               un.op != Op::dot && un.op != Op::store_block;
            if (reads) {
                detail::trace_error(
                    "plgpu: a dot accumulator carried by for_range can be read by elementwise math only after the "
                    "loop (yield an elementwise result instead)");
            }
        }
    }
    bool uses_sg = uses_fragments;
    bool uses_lane = false;  // register mode: lane positions within the fragments
    // Rows-layout geometry: G threads per row, E elements per thread.
    auto rows_group = [&](const Node& n) { return threads / (n.size / n.cols); };
    auto rows_elems = [&](const Node& n) { return n.cols == 1 ? 1 : n.cols / rows_group(n); };
    // A per-thread array: a 1-D tile, or a rows-layout 2-D tile with more than one column. A column vector is a
    // per-thread scalar (one value for the thread's row), spelled without [e].
    auto arrayed = [&](const Node& n) { return is_tile(n) && !(is_2d(n) && n.cols == 1); };
    std::vector<Ref> rows_ref(g.nodes.size()), staged_ref(g.nodes.size());
    // Threadgroup-memory hazards between staging writes and dot reads: barrier before a staging write if staged tiles
    // may still be read, and before a dot if they were just written.
    bool staged_written = false, staged_read = false;
    // Shared arrays: a barrier between atomic adds and reads, in either order.
    bool shared_added = false, shared_loaded = false;
    const detail::StageInfo stages = detail::scan_stages(g);
    detail::text staged_decls;  // threadgroup arrays, declared at kernel scope

    std::vector<Ref> ref(g.nodes.size());
    detail::FloatTable floats;
    detail::text body;
    int depth = 1;
    int next_local = 0;
    bool uses_gid = false, uses_program = false, uses_tid = false;
    // Reductions by [kind][type] (sum, max, min x float, int, uint), argmax by type, scan scratch sizes and element
    // reads ("picks") by type.
    bool uses_reduce[3][3] = {};
    bool uses_argmax[3] = {};
    int scan_scratch[3] = {};
    bool uses_pick[3] = {};
    std::vector<int> companion(g.nodes.size(), -1);  // reduce_argmax -> the local holding its value
    // A 2-D or 3-D grid makes `program` a uint3 (program.x, .y, .z); a 1-D grid keeps it a plain uint.
    bool grid_3d = false;
    for (const Node& n : g.nodes) grid_3d = grid_3d || (n.op == Op::program_id && n.imm_i > 0);

    auto indent = [&] { body.append_spaces(static_cast<std::size_t>(2 * depth)); };
    auto elements = [&](int size) { return static_cast<unsigned>(size / threads); };
    auto close_brace = [&] {
        --depth;
        indent();
        body += "}\n";
    };
    // Local number `index`: `vN`. (put spells a node, with its plgpu::named name if it has one.)
    auto put_local = [&](int index) {
        body += 'v';
        body.append_uint(static_cast<unsigned>(index));
    };
    // Checked mode: the length of argument `param`'s buffer, and the call that sets its fault bit.
    auto put_length = [&](int param) {
        body += "plgpu_lengths[";
        body.append_uint(static_cast<unsigned>(param));
        body += ']';
    };
    auto put_oob = [&](int param) {
        body += "plgpu_oob(plgpu_fault, 1u << ";
        body.append_uint(static_cast<unsigned>(param));
        body += ')';
    };
    // A threadgroup array of `count` elements, up to its comment; counted against the memory limit.
    auto declare_threadgroup = [&](std::string_view type, int index, int count, int element_bytes) {
        staged_decls += "  threadgroup ";
        staged_decls += type;
        staged_decls += " v";
        staged_decls.append_uint(static_cast<unsigned>(index));
        staged_decls += '[';
        staged_decls.append_uint(static_cast<unsigned>(count));
        staged_decls += "];  // ";
        workgroup_bytes += count * element_bytes;
    };
    // A pointer to a 4-vector over the array element that follows: `*reinterpret_cast<SPACE T4*>(&`.
    auto put_vec4_cast = [&](std::string_view space, std::string_view type) {
        body += "*reinterpret_cast<";
        body += space;
        body += type;
        body += "4*>(&";
    };

    const int vector = g.vector;
    // The tile position of this thread's element `elem` in a tile of `size`.
    auto put_position = [&](int size, std::string_view elem) {
        if (vector == 1) {
            body += "(tid + ";
            body.append_uint(static_cast<unsigned>(threads));
            body += " * ";
            body += elem;
            body += ')';
        } else if (elements(size) == static_cast<unsigned>(vector)) {  // one chunk per thread
            body += "(tid * ";
            body.append_uint(static_cast<unsigned>(vector));
            body += " + ";
            body += elem;
            body += ')';
        } else {  // chunk c = elem / V of thread tid starts at (tid + T*c) * V
            body += "((tid + ";
            body.append_uint(static_cast<unsigned>(threads));
            body += " * ((";
            body += elem;
            body += ") / ";
            body.append_uint(static_cast<unsigned>(vector));
            body += ")) * ";
            body.append_uint(static_cast<unsigned>(vector));
            body += " + (";
            body += elem;
            body += ") % ";
            body.append_uint(static_cast<unsigned>(vector));
            body += ')';
        }
    };
    // Spell node `id`. In a tile context (`tile`), tiles are indexed by the per-thread element `elem` (normally e).
    auto put = [&](int id, bool tile, std::string_view elem = "e") {
        // A dot result read by elementwise math is read through its rows-layout copy.
        const Ref& r = tile && to_rows[id] ? rows_ref[id] : ref[id];
        switch (r.kind) {
            case Ref::local:
                // A plgpu::named value is spelled `name_N`. Only primary locals: the 2-D staged and register copies
                // are spelled `vN` directly elsewhere.
                if (&r == &ref[id] && g.nodes[id].text && g.nodes[id].op != Op::load_block &&
                    g.nodes[id].op != Op::dot && g.nodes[id].op != Op::require) {
                    body += std::string_view(g.nodes[id].text);
                    body += '_';
                } else {
                    body += 'v';
                }
                body.append_uint(static_cast<unsigned>(r.index));
                if (r.tile && tile) {
                    body += '[';
                    body += elem;
                    body += ']';
                }
                break;
            case Ref::param:
                if (options.aligned && r.type != Type::f32 && vector > 1) {  // equal to the uniform here; tells Metal's
                    body += '(';                                             // compiler its low bits are zero
                    body += g.params[r.index].name;
                    body += " & ~";
                    body.append_uint(static_cast<unsigned>(vector - 1));
                    if (r.type == Type::u32) body += 'u';
                    body += ')';
                } else {
                    body += g.params[r.index].name;
                }
                break;
            case Ref::gid:
                body += "gid";
                break;
            case Ref::program:
                body += "program";
                if (grid_3d) body += r.index == 0 ? ".x" : r.index == 1 ? ".y" : ".z";
                break;
            case Ref::arange:  // tile position of this thread's element
                put_position(static_cast<int>(r.imm), elem);
                break;
            case Ref::row_index:     // rows layout: thread tid holds row tid / G
                if (in_registers) {  // register mode: the fragment row of this lane in its simdgroup's 8-row block
                    body += "(sg * 8u + (lane / 2u) % 4u + 4u * (lane / 16u))";
                    break;
                }
                body += "(tid / ";
                body.append_uint(static_cast<unsigned long long>(r.imm));
                body += "u)";
                break;
            case Ref::col_index:     // ... and columns (tid % G) * E + e
                if (in_registers) {  // register mode: fragment column block e/2, then this lane's column pair
                    body += "((";
                    body += elem;
                    body += ") / 2u * 8u + 2u * (lane % 2u) + 4u * ((lane / 8u) % 2u) + (";
                    body += elem;
                    body += ") % 2u)";
                    break;
                }
                body += "((tid % ";
                body.append_uint(static_cast<unsigned long long>(r.imm));
                body += "u) * ";
                body.append_uint(static_cast<unsigned>(r.index));
                body += "u + ";
                body += elem;
                body += ')';
                break;
            case Ref::float_literal:
                body += floats[r.index].second;
                break;
            case Ref::int_literal:
                if (r.type == Type::i32 && r.imm == -2147483648LL) {
                    body += "(-2147483647 - 1)";  // -2147483648 isn't an int literal in C++/MSL
                } else if (r.imm < 0) {
                    body += '(';
                    body.append_int(r.imm);
                    body += ')';
                } else {
                    body.append_uint(static_cast<unsigned long long>(r.imm));
                    if (r.type == Type::u32) body += 'u';
                }
                break;
            case Ref::none:
                break;
        }
    };
    // An operand of a function-call op (max/min), converted to the result type when it differs: metal::max has no
    // mixed-type overloads, unlike the built-in operators.
    auto put_as = [&](int id, Type t, bool tile) {
        if (g.nodes[id].type == t) return put(id, tile);
        body += type_name(t);
        body += '(';
        put(id, tile);
        body += ')';
    };
    auto barrier = [&] {
        indent();
        body += "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        staged_written = staged_read = false;
        shared_added = shared_loaded = false;
    };
    // A statement over this simdgroup's fragments is written once with `fr`/`fc`, then *unrolled* with constant indices
    // (close_fragments): constant indices keep the matrices in registers. Metal doesn't unroll loops over many
    // fragments itself, and then keeps the matrices in memory.
    std::size_t frag_mark = 0;
    int frag_rows = 0, frag_cols = 0;  // 0: that index doesn't appear
    auto open_fragments = [&](int rows, int cols) {
        frag_mark = body.size();
        frag_rows = rows;
        frag_cols = cols;
    };
    auto start_fragment_loops = [&](const Node& n) {
        const detail::TileSplit f = split_of(n);
        open_fragments(f.rows / 8, f.cols / 8);
    };
    auto close_fragments = [&] {
        std::string stmt(body.view().substr(frag_mark));
        body.truncate(frag_mark);
        if (!stmt.empty() && stmt.back() == '\n') stmt.pop_back();
        auto is_ident = [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        };
        bool first = true;
        for (int r = 0; r < (frag_rows ? frag_rows : 1); ++r) {
            for (int c = 0; c < (frag_cols ? frag_cols : 1); ++c) {
                if (!first) body += ' ';
                first = false;
                for (std::size_t q = 0; q < stmt.size();) {
                    const bool word =
                        q + 2 <= stmt.size() && stmt[q] == 'f' && (stmt[q + 1] == 'r' || stmt[q + 1] == 'c') &&
                        (q == 0 || !is_ident(stmt[q - 1])) && (q + 2 == stmt.size() || !is_ident(stmt[q + 2]));
                    if (word) {  // whole-word fr / fc -> its constant
                        body.append_uint(static_cast<unsigned>(stmt[q + 1] == 'r' ? r : c));
                        q += 2;
                    } else {
                        body += stmt[q++];
                    }
                }
            }
        }
        body += '\n';
    };
    // `vD[fr][fc] = vS[fr][fc];` over a fragment tile.
    auto copy_fragments = [&](int to, int from) {
        indent();
        start_fragment_loops(g.nodes[to]);
        put(to, false);
        body += "[fr][fc] = ";
        put(from, false);
        body += "[fr][fc];\n";
        close_fragments();
    };
    // Declare node i as this simdgroup's fragments: `simdgroup_float8x8 vK[FR][FC];`.
    auto declare_fragments = [&](std::size_t i) {
        const Node& n = g.nodes[i];
        const detail::TileSplit f = split_of(n);
        ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type};
        indent();
        body += "simdgroup_float8x8 ";
        put(static_cast<int>(i), false);
        body += '[';
        body.append_uint(static_cast<unsigned>(f.rows / 8));
        body += "][";
        body.append_uint(static_cast<unsigned>(f.cols / 8));
        body += "];\n";
    };
    // The first row (or column) of this simdgroup's block within a fragment tile.
    auto put_sg_offset = [&](const Node& n, bool row) {
        const detail::TileSplit f = split_of(n);
        if (f.across == 1) {  // one simdgroup column (register mode's rows-only split): no sg % 1 noise
            if (row) {
                body += "sg * ";
                body.append_uint(static_cast<unsigned>(f.rows));
            } else {
                body += '0';
            }
            return;
        }
        body += row ? "(sg / " : "(sg % ";
        body.append_uint(static_cast<unsigned>(f.across));
        body += ") * ";
        body.append_uint(static_cast<unsigned>(row ? f.rows : f.cols));
    };

    auto start_loop = [&](unsigned count) {
        body += "for (uint e = 0; e < ";
        body.append_uint(count);
        body += "; ++e) ";
    };
    auto start_loop_over_elements = [&](int size) { start_loop(elements(size)); };
    // Start the definition of node i: `const T vK = ` for a scalar, `T vK[E]; for (...) vK[e] = ` for a tile.
    // The caller appends the right-hand side and ";\n".
    auto define = [&](std::size_t i, bool mutable_scalar = false) {
        const Node& n = g.nodes[i];
        ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type, .tile = arrayed(n)};
        indent();
        if (!arrayed(n) && !mutable_scalar) body += "const ";
        body += type_name(n.type);
        body += ' ';
        put(static_cast<int>(i), false);
        if (arrayed(n)) {
            body += '[';
            body.append_uint(elements(n.size));
            body += "]; ";
            start_loop_over_elements(n.size);
            put(static_cast<int>(i), true);
        }
        body += " = ";
    };

    // A masked block's copy statement, inside the staging loop over chunks `sq` (vec) or elements `si`. Memory row r
    // and column c of each element are tested against the block's bounds; a whole in-bounds chunk is one vector copy,
    // anything else per element with the fill.
    auto emit_masked_copy = [&](const Node& n, int id, int mcols, bool vec) {
        const Node& b = g.nodes[n.d];
        const std::string_view tn = type_name(n.type);
        auto put_int = [&](int x) {
            body += "int(";
            put(x, false);
            body += ')';
        };
        const std::string fill =
            std::string(tn) + "(" + literal(Node{.op = Op::constant, .type = Type::f32, .imm_f = n.imm_f}) + ")";
        const std::string_view f = vec ? "sq * 4" : "si";
        body += "{ const int plgpu_r = ";
        put_int(n.a);
        body += " + int(";
        body += f;
        body += " / ";
        body.append_uint(static_cast<unsigned>(mcols));
        body += "), plgpu_c = ";
        put_int(n.b);
        body += " + int(";
        body += f;
        body += " % ";
        body.append_uint(static_cast<unsigned>(mcols));
        body += "); const bool plgpu_in = plgpu_r >= ";
        put_int(b.a);
        body += " && plgpu_r < ";
        put_int(b.b);
        body += ";\n";
        auto and_col_ok = [&](std::string_view offset) {  // nothing for a block with row bounds only
            if (b.c < 0) return;
            body += " && plgpu_c";
            body += offset;
            body += " >= ";
            put_int(b.c);
            body += " && plgpu_c";
            body += offset;
            body += " < ";
            put_int(b.d);
        };
        auto put_index = [&](std::string_view offset) {
            body += "plgpu_r * ";
            put_int(n.c);
            body += " + plgpu_c";
            body += offset;
        };
        auto put_read = [&](std::string_view offset) {  // the element read, bounds-checked in checked mode
            if (options.checked) {
                body += '(';
                put_index(offset);
                body += " < int(";
                put_length(n.param);
                body += ") ? ";
            }
            body += g.params[n.param].name;
            body += '[';
            put_index(offset);
            body += ']';
            if (options.checked) {
                body += " : (";
                put_oob(n.param);
                body += ", ";
                body += tn;
                body += "(0)))";
            }
        };
        ++depth;
        if (vec) {
            indent();
            body += "if (plgpu_in";
            and_col_ok("");
            and_col_ok(" + 3");
            if (options.checked) {
                body += " && ";
                put_index(" + 3");
                body += " < int(";
                put_length(n.param);
                body += ')';
            }
            body += ") ";
            put_vec4_cast("threadgroup ", tn);
            put_local(ref[id].index);
            body += "[sq * 4]) = ";
            put_vec4_cast("device const packed_", tn);
            body += g.params[n.param].name;
            body += '[';
            put_index("");
            body += "]);\n";
            indent();
            if (b.c < 0 && !options.checked) {  // rows only: a chunk is all in or all out
                body += "else ";
                put_vec4_cast("threadgroup ", tn);
                put_local(ref[id].index);
                body += "[sq * 4]) = ";
                body += tn;
                body += "4(";
                body += fill;
                body += ");\n";
                close_brace();
                return;
            }
            body += "else for (int plgpu_k = 0; plgpu_k < 4; ++plgpu_k) ";
            put_local(ref[id].index);
            body += "[sq * 4 + plgpu_k] = plgpu_in";
            and_col_ok(" + plgpu_k");
            body += " ? ";
            put_read(" + plgpu_k");
            body += " : ";
            body += fill;
            body += ";\n";
        } else {
            indent();
            put_local(ref[id].index);
            body += "[si] = plgpu_in";
            and_col_ok("");
            body += " ? ";
            put_read("");
            body += " : ";
            body += fill;
            body += ";\n";
        }
        close_brace();
    };

    // Checked mode: the buffer index of a block's last element, `(a + rows - 1) * c + b + cols - 1`.
    auto put_block_end = [&](const Node& n, int rows, int cols) {
        body += '(';
        put(n.a, false);
        body += " + ";
        body.append_uint(static_cast<unsigned>(rows - 1));
        body += ") * ";
        put(n.c, false);
        body += " + ";
        put(n.b, false);
        body += " + ";
        body.append_uint(static_cast<unsigned>(cols - 1));
    };

    // Staging copies are emitted lazily so that consecutive load_blocks of equal size share one copy loop: one
    // fused loop with both loads is faster than two loops.
    std::vector<std::size_t> pending_staging;
    auto flush_staging = [&] {
        if (pending_staging.empty()) return;
        if (staged_read) barrier();  // others may still be reading the previous contents
        uses_tid = true;
        for (std::size_t first = 0; first < pending_staging.size();) {
            std::size_t last = first + 1;
            while (last < pending_staging.size() &&
                   g.nodes[pending_staging[last]].size == g.nodes[pending_staging[first]].size) {
                ++last;
            }
            const int size = g.nodes[pending_staging[first]].size;
            // Vectorized, coalesced copies: each thread copies 4-element chunks with one packed_float4 load from device
            // memory, so consecutive threads read consecutive 16 bytes. These copies limit a GEMM's speed.
            bool vec = true;
            for (std::size_t p = first; p < last; ++p) {
                const Type t = g.nodes[pending_staging[p]].type;
                vec = vec && (t == Type::f32 || t == Type::f16);  // half blocks copy as packed_half4
            }
            // When the chunks divide evenly over the threads, the copy is unrolled with constant offsets.
            const int unrolled = vec && (size / 4) % threads == 0 && size / 4 / threads <= 8 ? size / 4 / threads : 0;
            // Checked mode: one uniform test per block of its last element; an out-of-bounds block isn't copied (its
            // staged contents are stale) and sets the argument's fault bit.
            if (options.checked) {
                for (std::size_t p = first; p < last; ++p) {
                    const std::size_t id = pending_staging[p];
                    const Node& n = g.nodes[id];
                    if (n.d >= 0) continue;  // masked blocks check each element they read
                    const bool t = n.imm_i != 0;
                    const int rows = t ? n.cols : n.size / n.cols, cols = t ? n.size / n.cols : n.cols;
                    indent();
                    body += "const bool plgpu_ok";
                    body.append_uint(static_cast<unsigned>(id));
                    body += " = ";
                    put_block_end(n, rows, cols);
                    body += " < ";
                    put_length(n.param);
                    body += ";\n";
                    indent();
                    body += "if (!plgpu_ok";
                    body.append_uint(static_cast<unsigned>(id));
                    body += ") ";
                    put_oob(n.param);
                    body += ";\n";
                }
            }
            const std::size_t copy_mark = body.size();
            indent();
            if (unrolled > 0) {
                body += "for (uint sq = tid; ; ) {  // 4 elements per chunk, unrolled below\n";
            } else if (vec) {
                body += "for (uint sq = tid; sq < ";
                body.append_uint(static_cast<unsigned>(size / 4));
                body += "; sq += ";
                body.append_uint(static_cast<unsigned>(threads));
                body += ") {  // 4 elements per step\n";
            } else {
                body += "for (uint si = tid; si < ";
                body.append_uint(static_cast<unsigned>(size));
                body += "; si += ";
                body.append_uint(static_cast<unsigned>(threads));
                body += ") {\n";
            }
            ++depth;
            for (std::size_t p = first; p < last; ++p) {
                const std::size_t id = pending_staging[p];
                const Node& n = g.nodes[id];
                // Transposed (element (r, c) from memory row c, column r): staged in memory's own order, s[c * R + r],
                // so the copy is the plain one with R columns per memory row. dot transposes it in simdgroup_load:
                // writing down the columns instead would make every store a 4-way bank conflict.
                const bool t = n.imm_i != 0;
                const int mcols = t ? n.size / n.cols : n.cols;  // staged elements per memory row
                indent();
                if (n.d >= 0) {
                    emit_masked_copy(n, static_cast<int>(id), mcols, vec);
                    continue;
                }
                if (options.checked) {
                    body += "if (plgpu_ok";
                    body.append_uint(static_cast<unsigned>(id));
                    body += ") ";
                }
                if (vec) {  // chunk sq: staged elements 4sq .. 4sq+3, one memory row's 4 consecutive columns
                    put_vec4_cast("threadgroup ", type_name(n.type));
                    put(static_cast<int>(id), false);
                    body += "[sq * 4]) = ";
                    put_vec4_cast("device const packed_", type_name(n.type));
                    body += g.params[n.param].name;
                    body += "[(";
                    put(n.a, false);
                    body += " + sq * 4 / ";
                    body.append_uint(static_cast<unsigned>(mcols));
                    body += ") * ";
                    put(n.c, false);
                    body += " + ";
                    put(n.b, false);
                    body += " + sq * 4 % ";
                    body.append_uint(static_cast<unsigned>(mcols));
                    body += "]);\n";
                } else {
                    put(static_cast<int>(id), false);
                    body += "[si] = ";
                    body += g.params[n.param].name;
                    body += "[(";
                    put(n.a, false);
                    body += " + si / ";
                    body.append_uint(static_cast<unsigned>(mcols));
                    body += ") * ";
                    put(n.c, false);
                    body += " + ";
                    put(n.b, false);
                    body += " + si % ";
                    body.append_uint(static_cast<unsigned>(mcols));
                    body += "];\n";
                }
            }
            close_brace();
            if (unrolled > 0) {
                // Rewrite the loop as `unrolled` straight-line blocks: { const uint sq = tid + k*T; <copies> }.
                std::string text(body.view().substr(copy_mark));
                body.truncate(copy_mark);
                const std::size_t open = text.find('\n') + 1;
                const std::size_t close = text.rfind('\n', text.size() - 2) + 1;
                const std::string inner = text.substr(open, close - open);
                for (int k = 0; k < unrolled; ++k) {
                    indent();
                    body += "{ const uint sq = tid";
                    if (k > 0) {
                        body += " + ";
                        body.append_uint(static_cast<unsigned>(k * threads));
                    }
                    body += k == 0 ? ";  // one 4-element chunk per thread per block\n" : ";\n";
                    body += inner;
                    indent();
                    body += "}\n";
                }
            }
            first = last;
        }
        pending_staging.clear();
        staged_written = true;
    };

    const std::vector<detail::Affine> affine = detail::analyze_affine(g, options.aligned);
    // "plgpu_ch * V + k": element k of the current chunk.
    auto chunk_element = [&](std::string_view k) {
        return "plgpu_ch * " + detail::format_int(vector) + " + " + std::string(k);
    };
    auto chunk_start = [&](int k) { return chunk_element(detail::format_int(k)); };
    auto packed_type = [&](Type t, int width) {
        return width == 1 ? std::string(type_name(t))
                          : "packed_" + std::string(type_name(t)) + detail::format_int(width);
    };
    // `bool plgpu_all = ...; if (plgpu_all) {`: whether every mask lane of the current chunk is true. A loop, not V
    // spelled-out terms: each spelled element is a constexpr std::string, and those dominate compile cost.
    auto open_chunk_test = [&](int mask) {
        indent();
        body += "bool plgpu_all = true; for (uint e = 0; e < ";
        body.append_uint(static_cast<unsigned>(vector));
        body += "; ++e) plgpu_all = plgpu_all && ";
        put(mask, true, chunk_element("e"));
        body += ";\n";
        indent();
        body += "if (plgpu_all) {  // the whole chunk is unmasked\n";
        ++depth;
    };
    // Closes a vector fast path with its fallback, one statement per element e of the chunk: put_statement(elem).
    auto else_per_element = [&](std::string_view why, auto&& put_statement) {
        --depth;
        indent();
        body += "} else {  // ";
        body += why;
        body += ": one element at a time\n";
        ++depth;
        indent();
        start_loop(static_cast<unsigned>(vector));
        put_statement(chunk_element("e"));
        close_brace();
    };

    // A tile store at a contiguous index in a vector program, as packed 4-wide stores per chunk. Masked:
    // the chunk's mask lanes all true -> packed stores; else per element. Per-element masked stores in the blocked
    // layout cost 1.2x on a bandwidth-bound row kernel (layer_norm_v4: 886 vs. 737 us). 32-bit types and half.
    auto emit_vector_store = [&](std::size_t i) {
        const Node& n = g.nodes[i];
        const bool word = n.type == Type::f32 || n.type == Type::i32 || n.type == Type::u32 || n.type == Type::f16;
        if (affine[n.a].kind != 1 || !word || vector % 4 != 0) return false;
        const bool masked = n.c >= 0;
        const std::string_view buffer = g.params[n.param].name;
        indent();
        body += "for (uint plgpu_ch = 0; plgpu_ch < ";
        body.append_uint(elements(n.size) / static_cast<unsigned>(vector));
        body += "; ++plgpu_ch) {  // vector stores: contiguous index\n";
        ++depth;
        if (masked) open_chunk_test(n.c);
        for (int j = 0; j < vector / 4; ++j) {
            indent();
            put_vec4_cast("device packed_", type_name(n.type));
            body += buffer;
            body += '[';
            put(n.a, true, chunk_start(4 * j));
            body += "]) = ";
            body += packed_type(n.type, 4);
            body += '(';
            for (int k = 0; k < 4; ++k) {
                if (k > 0) body += ", ";
                put(n.b, true, chunk_start(4 * j + k));
            }
            body += ");\n";
        }
        if (masked) {
            else_per_element("the chunk straddles the mask", [&](const std::string& elem) {
                body += "if (";
                put(n.c, true, elem);
                body += ") ";
                body += buffer;
                body += '[';
                put(n.a, true, elem);
                body += "] = ";
                put(n.b, true, elem);
                body += ";\n";
            });
        }
        close_brace();
        return true;
    };

    // A tile load in a vector program, as vector loads per chunk (returns false if the index isn't contiguous or
    // divided, and the caller emits the per-element form). A masked load (contiguous index only) tests the chunk's mask
    // lanes: all true -> the vector load; else per element. Only the chunk straddling the end of a row diverges, so the
    // branch is nearly uniform.
    auto emit_vector_load = [&](std::size_t i) {
        const Node& n = g.nodes[i];
        const detail::Affine& a = affine[n.a];
        const long long d = a.div;
        const bool masked = n.b >= 0;
        if (a.kind == 0 || (a.kind == 2 && (masked || !(vector % d == 0 || d % vector == 0)))) return false;
        ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type, .tile = true};
        const std::string_view buffer = g.params[n.param].name;
        const unsigned chunks = elements(n.size) / static_cast<unsigned>(vector);
        indent();
        body += type_name(n.type);
        body += ' ';
        put(static_cast<int>(i), false);
        body += '[';
        body.append_uint(elements(n.size));
        body += "];  // vector loads: ";
        body += a.kind == 1 ? "contiguous index" : "contiguous index / ";
        if (a.kind == 2) body.append_uint(static_cast<unsigned long long>(d));
        body += '\n';
        indent();
        body += "for (uint plgpu_ch = 0; plgpu_ch < ";
        body.append_uint(chunks);
        body += "; ++plgpu_ch) {\n";
        ++depth;
        // values: how many distinct buffer elements a chunk of V positions reads; width: per vector load.
        const int values = a.kind == 1 ? vector : (d <= vector ? vector / static_cast<int>(d) : 1);
        const int width = values >= 4 ? 4 : values;
        // Floor division only lines up if the chunk start is a multiple of V: proven statically in the _aligned
        // specialization when the dividend's uniform part is a multiple of V, else checked at runtime (uniformly).
        const bool needs_alignment = a.kind == 2 && affine[a.base].offset_div < vector;
        if (masked) {
            open_chunk_test(n.b);
        }
        if (needs_alignment) {
            indent();
            body += "if (";
            put(a.base, true, chunk_start(0));
            body += " % ";
            body.append_uint(static_cast<unsigned>(vector));
            body += " == 0) {  // uniform: the same in every thread\n";
            ++depth;
        }
        for (int j = 0; j < values / width; ++j) {
            indent();
            body += "const ";
            body += packed_type(n.type, width);
            body += " plgpu_v";
            body.append_uint(static_cast<unsigned>(j));
            body += " = ";
            if (width > 1) {
                body += "*reinterpret_cast<device const ";
                body += packed_type(n.type, width);
                body += "*>(&";
            }
            body += buffer;
            body += '[';
            put(n.a, true, chunk_start(a.kind == 1 ? j * width : j * width * static_cast<int>(d)));
            body += ']';
            if (width > 1) body += ')';
            body += ";\n";
        }
        // Unpack with one loop per vector, not V spelled-out assignments: each spelled element costs a constexpr
        // std::string. Element k of the chunk takes lane (k / d) % width of vector (k / d) / width.
        for (int j = 0; j < values / width; ++j) {
            indent();
            const int fed = a.kind == 1 ? width : width * static_cast<int>(d);  // chunk elements this vector feeds
            const int per = fed < vector ? fed : vector;
            start_loop(static_cast<unsigned>(per));
            put(static_cast<int>(i), true, chunk_start(j * per) + " + e");
            body += " = plgpu_v";
            body.append_uint(static_cast<unsigned>(j));
            if (width > 1) {
                body += a.kind == 1 || d == 1 ? "[e]" : "[e / ";
                if (!(a.kind == 1 || d == 1)) {
                    body.append_uint(static_cast<unsigned long long>(d));
                    body += ']';
                }
            }
            body += ";\n";
        }
        if (needs_alignment) {
            else_per_element("misaligned row start", [&](const std::string& elem) {
                put(static_cast<int>(i), true, elem);
                body += " = ";
                body += buffer;
                body += '[';
                put(n.a, true, elem);
                body += "];\n";
            });
        }
        if (masked) {
            else_per_element("the chunk straddles the mask", [&](const std::string& elem) {
                put(static_cast<int>(i), true, elem);
                body += " = ";
                put(n.b, true, elem);
                body += " ? ";
                body += buffer;
                body += '[';
                put(n.a, true, elem);
                body += "] : ";
                put(n.c, true, elem);
                body += ";\n";
            });
        }
        close_brace();
        return true;
    };

    // A reduction's partial: fold this thread's elements of tile `a` into scalar i. kind: 0 sum, 1 max, 2 min.
    auto accumulate = [&](int i, int a, int kind) {
        indent();
        start_loop_over_elements(g.nodes[a].size);
        put(i, false);
        if (kind != 0) {
            body += kind == 1 ? " = max(" : " = min(";
            put(i, false);
            body += ", ";
            put(a, true);
            body += ");\n";
        } else {
            body += " += ";
            put(a, true);
            body += ";\n";
        }
    };
    // A write to argument n.param at index n.a, up to its statement: one per element of a tile; a scalar, the same in
    // every thread, once per program; only where the mask (n.c) holds. In checked mode an out-of-bounds write is
    // skipped and sets the argument's fault bit.
    auto open_write = [&](const Node& n, bool tile, bool checked) {
        indent();
        if (tile) start_loop_over_elements(n.size);
        if (!tile && threads > 0) {
            body += "if (tid == 0) ";
            uses_tid = true;
        }
        if (n.c >= 0) {
            body += "if (";
            put(n.c, tile);
            body += ") ";
        }
        if (checked) {
            body += "{ if (";
            put(n.a, tile);
            body += " < ";
            put_length(n.param);
            body += ") ";
        }
    };
    auto close_write = [&](const Node& n, bool checked) {
        if (checked) {
            body += "; else ";
            put_oob(n.param);
            body += "; }";
        }
        body += ";\n";
    };

    // Conversions out of node i's layout, right after its definition.
    auto convert = [&](std::size_t i, bool after_loop = false) {
        const Node& n = g.nodes[i];
        if (carry_loop[i] >= 0 && !after_loop) return;  // converted at its loop's end
        if (to_rows[i] && in_registers) {  // fragment -> rows: the same registers, copied out of the matrix type
            rows_ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type, .tile = true};
            indent();
            body += "float v";
            body.append_uint(static_cast<unsigned>(rows_ref[i].index));
            body += '[';
            body.append_uint(elements(n.size));
            body += "];  // this lane's elements of the dot result, from its fragment registers\n";
            indent();
            for (unsigned e = 0; e < elements(n.size); ++e) {
                if (e > 0) body += ' ';
                put_local(rows_ref[i].index);
                body += '[';
                body.append_uint(e);
                body += "] = ";
                put(static_cast<int>(i), false);
                body += "[0][";
                body.append_uint(e / 2);
                body += "].thread_elements()[";
                body.append_uint(e % 2);
                body += "];";
            }
            body += '\n';
        } else if (to_rows[i]) {  // fragment -> rows, through the threadgroup scratch
            uses_tid = true;
            barrier();  // the scratch may still be read by an earlier conversion
            indent();
            start_fragment_loops(n);
            body += "simdgroup_store(";
            put(static_cast<int>(i), false);
            body += "[fr][fc], plgpu_xchg + (";
            put_sg_offset(n, true);
            body += " + 8 * fr) * ";
            body.append_uint(static_cast<unsigned>(n.cols));
            body += " + ";
            put_sg_offset(n, false);
            body += " + 8 * fc, ";
            body.append_uint(static_cast<unsigned>(n.cols));
            body += ");\n";
            close_fragments();
            barrier();
            rows_ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type, .tile = true};
            indent();
            body += "float v";
            body.append_uint(static_cast<unsigned>(rows_ref[i].index));
            body += '[';
            body.append_uint(elements(n.size));
            body += "]; ";
            start_loop_over_elements(n.size);
            put_local(rows_ref[i].index);
            body += "[e] = plgpu_xchg[tid * ";
            body.append_uint(elements(n.size));
            body += " + e];  // this thread's row/columns of the dot result (rows layout)\n";
        }
        if (to_staged[i] &&
            !in_registers) {  // rows -> staged: each thread writes its elements; dot reads them after a barrier
            uses_tid = true;
            staged_ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type};
            declare_threadgroup(type_name(n.type), staged_ref[i].index, n.size, bytes_of(n.type));
            staged_decls += "a rows-layout tile, staged for dot\n";
            if (staged_read) barrier();
            indent();
            start_loop_over_elements(n.size);
            put_local(staged_ref[i].index);
            body += "[tid * ";
            body.append_uint(elements(n.size));
            body += " + e] = ";
            put(static_cast<int>(i), true);
            body += ";\n";
            staged_written = true;
        }
    };
    // A load_block_transposed tile is staged in memory's order, (r, c) at s[c * R + r].
    auto staged_transposed = [&](int id) {
        return !to_staged[id] && (g.nodes[id].op == Op::load_block || g.nodes[id].op == Op::stage_end) &&
               g.nodes[id].imm_i != 0;
    };
    // The rest of a simdgroup_load of the 8x8 fragment at (row, col) of staged tile `id`, after its name: the offset,
    // the row length and, for a transposed tile, the transpose flag. put_row(mul) and put_col(mul) spell the index
    // times `mul` (just the index when mul is 0).
    auto put_fragment_source = [&](int id, auto&& put_row, auto&& put_col) {
        const Node& s = g.nodes[id];
        const bool t = staged_transposed(id);
        const int ld = t ? s.size / s.cols : s.cols;
        body += " + ";
        t ? put_col(ld) : put_row(ld);
        body += " + ";
        t ? put_row(0) : put_col(0);
        body += ", ";
        body.append_uint(static_cast<unsigned>(ld));
        body += t ? ", ulong2(0), true);\n" : ");\n";
    };
    auto times = [&](int mul) {
        if (mul == 0) return;
        body += " * ";
        body.append_uint(static_cast<unsigned>(mul));
    };
    // sg's offset plus 8 * f, times mul: the fragment's row (row = true) or column within the dot's tile.
    auto put_sg_index = [&](const Node& n, bool row, int mul) {
        if (mul != 0) body += '(';
        put_sg_offset(n, row);
        body += row ? " + 8 * fr" : " + 8 * fc";
        if (mul != 0) body += ')';
        times(mul);
    };
    // `simdgroup_float8x8 a_frag<a>, b_frag<b>;`, one declaration when both operands have the same type (a half operand
    // gets half fragments; the accumulators stay float).
    auto declare_operand_fragments = [&](const Node& n, std::string_view a_suffix, std::string_view b_suffix) {
        auto fragment = [&](int id) {
            return g.nodes[id].type == Type::f16 ? "simdgroup_half8x8 " : "simdgroup_float8x8 ";
        };
        const bool same = g.nodes[n.a].type == g.nodes[n.b].type;
        indent();
        body += fragment(n.a);
        body += "a_frag";
        body += a_suffix;
        body += same ? ", " : "; ";
        if (!same) body += fragment(n.b);
        body += "b_frag";
        body += b_suffix;
        body += ";\n";
    };
    // A dot operand: a staged block, or a rows-layout tile's staged copy.
    auto put_staged = [&](int id) {
        if (to_staged[id]) {
            put_local(staged_ref[id].index);
        } else {
            put(id, false);
        }
    };

    // Writes " = simd_sum(v);" or its threadgroup-wide counterpart: combine node i's partials across the program.
    auto combine = [&](int i, int kind) {
        const int ty = type_index(g.nodes[static_cast<std::size_t>(i)].type);
        uses_reduce[kind][ty] = true;
        if (threads == 32) {
            // A one-simdgroup program: the simdgroup *is* the threadgroup, so one SIMD-group function combines all of
            // it in registers. No threadgroup memory, no barrier.
            body += "= simd_";
            body += kReduceNames[kind];
            body += '(';
            put(i, false);
            body += ");\n";
        } else {
            body += "= plgpu_";
            body += kReduceNames[kind];
            body += kTypeSuffix[ty];
            body += '(';
            put(i, false);
            body += ", scratch, sg, lane);\n";
        }
    };

    const std::vector<bool> skip = host_only(g);  // require nodes and what only they use
    const detail::DeferredSums deferred = detail::defer_sums(g, skip, true);
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& n = g.nodes[i];
        if (skip[i] || (deferred.replaced[i] && n.op != Op::reduce_sum)) continue;
        const bool tile = arrayed(n);
        // Anything that emits a line ends the run of fusable staging copies.
        if (n.op != Op::load_block && n.op != Op::constant && n.op != Op::param && n.op != Op::program_id &&
            n.op != Op::global_id && n.op != Op::block_bounds) {
            flush_staging();
        }
        switch (n.op) {
            case Op::constant: {
                if (n.type != Type::f32) {
                    ref[i] = {.kind = Ref::int_literal, .type = n.type, .imm = n.imm_i};
                    break;
                }
                ref[i] = {.kind = Ref::float_literal,
                          .index = detail::intern_float(floats, n, [](const Node& c) { return literal(c); }),
                          .type = Type::f32};
                break;
            }
            case Op::param:
                ref[i] = {.kind = Ref::param, .index = n.param, .type = n.type};
                break;
            case Op::global_id:
                ref[i] = {.kind = Ref::gid, .type = Type::u32};
                uses_gid = true;
                break;
            case Op::program_id:
                ref[i] = {.kind = Ref::program, .index = static_cast<int>(n.imm_i), .type = Type::u32};
                uses_program = true;
                break;
            case Op::arange:
                ref[i] = {.kind = Ref::arange, .type = Type::u32, .imm = n.size};
                uses_tid = true;
                break;
            case Op::full:
                if (layout[i] != Layout::fragment) {
                    ref[i] = ref[n.a];  // a broadcast scalar is spelled as the scalar (1-D tiles and rows layout)
                    break;
                }
                declare_fragments(i);
                indent();
                start_fragment_loops(n);
                put(static_cast<int>(i), false);
                body += "[fr][fc] = make_filled_simdgroup_matrix<float, 8, 8>(";
                put(n.a, false);
                body += ");\n";
                close_fragments();
                break;
            case Op::load_block: {  // staged: copied into threadgroup memory by the whole program (flushed below)
                ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type};
                declare_threadgroup(type_name(n.type), ref[i].index, n.size, bytes_of(n.type));
                staged_decls += "a staged ";
                staged_decls.append_uint(static_cast<unsigned>(n.size / n.cols));
                staged_decls += 'x';
                staged_decls.append_uint(static_cast<unsigned>(n.cols));
                staged_decls += " block (row-major)\n";
                pending_staging.push_back(i);
                break;
            }
            case Op::dot: {
                // acc + a * b on this simdgroup's fragments, 8 columns of K at a time.
                if (staged_written) barrier();  // the staged tiles must be complete before anyone reads them
                staged_read = true;
                const Node& a = g.nodes[n.a];
                const detail::TileSplit f = split_of(n);
                declare_fragments(i);
                copy_fragments(static_cast<int>(i), n.c);
                if (in_registers && to_staged[n.a]) {
                    // Register mode, A is an elementwise tile: its registers already hold the A fragments' elements
                    // (this lane's row, columns 8*kc + ...), so the K loop is unrolled and each step fills a_frag from
                    // them.
                    indent();
                    body += "{\n";
                    ++depth;
                    declare_operand_fragments(n, "", "[" + detail::format_int(f.cols / 8) + "]");
                    for (int kc = 0; kc < a.cols / 8; ++kc) {
                        indent();
                        for (int j = 0; j < 2; ++j) {
                            if (j > 0) body += ' ';
                            body += "a_frag.thread_elements()[";
                            body.append_uint(static_cast<unsigned>(j));
                            body += "] = ";
                            put(n.a, true, detail::format_int(2 * kc + j));
                            body += ';';
                        }
                        body += '\n';
                        indent();
                        open_fragments(0, f.cols / 8);
                        body += "simdgroup_load(b_frag[fc], ";
                        put_staged(n.b);
                        put_fragment_source(
                            n.b, [&](int mul) { body.append_uint(static_cast<unsigned>(mul ? 8 * kc * mul : 8 * kc)); },
                            [&](int mul) { put_sg_index(n, false, mul); });
                        close_fragments();
                        indent();
                        start_fragment_loops(n);
                        body += "simdgroup_multiply_accumulate(";
                        put(static_cast<int>(i), false);
                        body += "[fr][fc], a_frag, b_frag[fc], ";
                        put(static_cast<int>(i), false);
                        body += "[fr][fc]);\n";
                        close_fragments();
                    }
                    close_brace();
                    break;
                }
                // Without the pragma Metal's compiler keeps the loop from 4 iterations on.
                body += "#pragma clang loop unroll(full)\n";
                indent();
                body += "for (uint kk = 0; kk < ";
                body.append_uint(static_cast<unsigned>(a.cols));
                body += "; kk += 8) {\n";
                ++depth;
                declare_operand_fragments(n, "[" + detail::format_int(f.rows / 8) + "]",
                                          "[" + detail::format_int(f.cols / 8) + "]");
                indent();
                open_fragments(f.rows / 8, 0);
                body += "simdgroup_load(a_frag[fr], ";
                put_staged(n.a);
                put_fragment_source(
                    n.a, [&](int mul) { put_sg_index(n, true, mul); },
                    [&](int mul) {
                        body += "kk";
                        times(mul);
                    });
                close_fragments();
                indent();
                open_fragments(0, f.cols / 8);
                body += "simdgroup_load(b_frag[fc], ";
                put_staged(n.b);
                put_fragment_source(
                    n.b,
                    [&](int mul) {
                        body += "kk";
                        times(mul);
                    },
                    [&](int mul) { put_sg_index(n, false, mul); });
                close_fragments();
                indent();
                start_fragment_loops(n);
                body += "simdgroup_multiply_accumulate(";
                put(static_cast<int>(i), false);
                body += "[fr][fc], a_frag[fr], b_frag[fc], ";
                put(static_cast<int>(i), false);
                body += "[fr][fc]);\n";
                close_fragments();
                close_brace();
                break;
            }
            case Op::store_block: {
                const Node& t = g.nodes[n.d];
                // One check of the block's last element. The condition is uniform (scalars only), so the barriers of a
                // rows-layout store stay safe inside it.
                if (options.checked) {
                    indent();
                    body += "if (";
                    put_block_end(n, t.size / t.cols, t.cols);
                    body += " >= ";
                    put_length(n.param);
                    body += ") ";
                    put_oob(n.param);
                    body += "; else {\n";
                    ++depth;
                }
                auto close_check = [&] {
                    if (options.checked) close_brace();
                };
                if (layout[n.d] == Layout::rows &&
                    in_registers) {  // each lane stores its elements at their (row, column)
                    uses_lane = uses_sg = true;
                    indent();
                    start_loop_over_elements(t.size);
                    body += g.params[n.param].name;
                    body += "[(";
                    put(n.a, false);
                    body += " + sg * 8u + (lane / 2u) % 4u + 4u * (lane / 16u)) * ";
                    put(n.c, false);
                    body += " + ";
                    put(n.b, false);
                    body += " + e / 2u * 8u + 2u * (lane % 2u) + 4u * ((lane / 8u) % 2u) + e % 2u] = ";
                    put(n.d, true);
                    body += ";\n";
                    close_check();
                    break;
                }
                if (layout[n.d] == Layout::rows) {  // each thread stores its row's columns
                    uses_tid = true;
                    indent();
                    start_loop_over_elements(t.size);
                    body += g.params[n.param].name;
                    body += "[(";
                    put(n.a, false);
                    body += " + tid / ";
                    body.append_uint(static_cast<unsigned>(rows_group(t)));
                    body += ") * ";
                    put(n.c, false);
                    body += " + ";
                    put(n.b, false);
                    body += " + (tid % ";
                    body.append_uint(static_cast<unsigned>(rows_group(t)));
                    body += ") * ";
                    body.append_uint(static_cast<unsigned>(rows_elems(t)));
                    body += " + e] = ";
                    put(n.d, true);
                    body += ";\n";
                    close_check();
                    break;
                }
                indent();
                start_fragment_loops(t);
                body += "simdgroup_store(";
                put(n.d, false);
                body += "[fr][fc], ";
                body += g.params[n.param].name;
                body += " + (";
                put(n.a, false);
                body += " + ";
                put_sg_offset(t, true);
                body += " + 8 * fr) * ";
                put(n.c, false);
                body += " + ";
                put(n.b, false);
                body += " + ";
                put_sg_offset(t, false);
                body += " + 8 * fc, ";
                put(n.c, false);
                body += ");\n";
                close_fragments();
                close_check();
                break;
            }
            case Op::load:
                if (tile && !is_2d(n) && vector > 1 && !options.checked && emit_vector_load(i)) break;
                define(i);
                if (n.b >= 0) {  // masked: the ternary only evaluates the load where the mask is true
                    put(n.b, tile);
                    body += " ? ";
                }
                if (options.checked) {  // out of bounds reads 0 and sets the argument's fault bit
                    body += '(';
                    put(n.a, tile);
                    body += " < ";
                    put_length(n.param);
                    body += " ? ";
                }
                body += g.params[n.param].name;
                body += '[';
                put(n.a, tile);
                body += ']';
                if (options.checked) {
                    body += " : (";
                    put_oob(n.param);
                    body += ", ";
                    body += type_name(n.type);
                    body += "(0)))";
                }
                if (n.b >= 0) {
                    body += " : ";
                    put(n.c, tile);
                }
                body += ";\n";
                break;
            case Op::store:
                if (tile && vector > 1 && !options.checked && emit_vector_store(i)) break;
                open_write(n, tile, options.checked);
                body += g.params[n.param].name;
                body += '[';
                put(n.a, tile);
                body += "] = ";
                put(n.b, tile);
                close_write(n, options.checked);
                break;
            case Op::neg:
            case Op::exp:
            case Op::rsqrt:
            case Op::sqrt:
            case Op::log:
            case Op::tanh:
            case Op::abs:
                define(i);
                body += n.op == Op::neg     ? "-"
                        : n.op == Op::exp   ? "exp("
                        : n.op == Op::rsqrt ? "rsqrt("
                        : n.op == Op::sqrt  ? "sqrt("
                        : n.op == Op::log   ? "log("
                        : n.op == Op::abs   ? "abs("
                                            : "precise::tanh(";  // the fast one is wrong for large values
                put(n.a, tile);
                body += n.op == Op::neg ? ";\n" : ");\n";
                break;
            case Op::cast:
                define(i);
                body += type_name(n.type);
                body += '(';
                put(n.a, tile);
                body += ");\n";
                break;
            case Op::bit_and:
            case Op::bit_or:
            case Op::bit_xor:
            case Op::shl:
            case Op::shr:
            case Op::add:
            case Op::sub:
            case Op::mul:
            case Op::div:
            case Op::mod:
            case Op::lt:
            case Op::le:
            case Op::gt:
            case Op::ge:
            case Op::eq:
            case Op::ne:
                define(i);
                put(n.a, tile);
                if (n.type == Type::b1 && (n.op == Op::bit_and || n.op == Op::bit_or || n.op == Op::bit_xor)) {
                    body += n.op == Op::bit_and ? " && " : n.op == Op::bit_or ? " || " : " != ";  // masks
                } else {
                    body += detail::binary_operator(n.op);
                }
                put(n.b, tile);
                body += ";\n";
                break;
            case Op::lnot:
                define(i);
                body += '!';
                put(n.a, tile);
                body += ";\n";
                break;
            case Op::max:
            case Op::min:
                define(i);
                body += n.op == Op::max ? "max(" : "min(";
                put_as(n.a, n.type, tile);
                body += ", ";
                put_as(n.b, n.type, tile);
                body += ");\n";
                break;
            case Op::select:
                define(i);
                put(n.a, tile);
                body += " ? ";
                put(n.b, tile);
                body += " : ";
                put(n.c, tile);
                body += ";\n";
                break;
            case Op::row_index:
                ref[i] = {.kind = Ref::row_index, .index = rows_elems(n), .type = Type::u32, .imm = rows_group(n)};
                (in_registers ? uses_lane : uses_tid) = true;
                uses_sg = uses_sg || in_registers;
                break;
            case Op::col_index:
                ref[i] = {.kind = Ref::col_index, .index = rows_elems(n), .type = Type::u32, .imm = rows_group(n)};
                (in_registers ? uses_lane : uses_tid) = true;
                break;
            case Op::row_sum:
            case Op::row_max: {
                // This thread's partial over its columns, then across the G lanes sharing the row (contiguous in the
                // simdgroup): a butterfly of simd_shuffle_xor, after which every lane of the row holds the result.
                const bool is_max = n.op == Op::row_max;
                const Node& a = g.nodes[n.a];
                define(i, /*mutable_scalar=*/true);
                body += is_max ? "-INFINITY;\n" : "0.0f;\n";
                accumulate(static_cast<int>(i), n.a, is_max ? 1 : 0);
                // Register mode: a row's 8 elements of each fragment sit in the 4 lanes differing in lane bits 0 and 3.
                const int shuffle_masks[] = {1, 2, 4, 8, 16};
                for (int s_i = 0; s_i < 5; ++s_i) {
                    const int lanes = shuffle_masks[s_i];
                    if (in_registers ? (lanes != 1 && lanes != 8) : lanes >= rows_group(a)) continue;
                    indent();
                    put(static_cast<int>(i), false);
                    body += is_max ? " = max(" : " += ";
                    if (is_max) {
                        put(static_cast<int>(i), false);
                        body += ", ";
                    }
                    body += "simd_shuffle_xor(";
                    put(static_cast<int>(i), false);
                    body += ", ";
                    body.append_uint(static_cast<unsigned>(lanes));
                    body += is_max ? "u));\n" : "u);\n";
                }
                break;
            }
            case Op::reduce_sum:
            case Op::reduce_max:
            case Op::reduce_min: {
                // This thread's partial over its elements, then the threadgroup-wide combine: for a deferred sum, after
                // the loop. Its steps are summed in a local of their own, then added to the partial declared with the
                // carry: adding the elements straight into the partial would chain every add through the loop.
                const int kind = n.op == Op::reduce_sum ? 0 : n.op == Op::reduce_max ? 1 : 2;
                const Ref partial = ref[i];
                define(i, /*mutable_scalar=*/true);
                body += kIdentity[kind][type_index(n.type)];
                body += ";\n";
                accumulate(static_cast<int>(i), n.a, kind);
                indent();
                if (deferred.replaced[i]) {
                    const Ref step = std::exchange(ref[i], partial);
                    put(static_cast<int>(i), false);
                    body += " += ";
                    ref[i] = step;
                    put(static_cast<int>(i), false);
                    ref[i] = partial;
                    body += ";\n";
                } else {
                    put(static_cast<int>(i), false);
                    body += ' ';
                    combine(static_cast<int>(i), kind);
                }
                break;
            }
            case Op::reduce_argmax: {
                // This thread's best (value, position), first position on ties since positions grow with e; then across
                // the program.
                const Node& a = g.nodes[n.a];
                const int ty = type_index(a.type);
                uses_tid = true;
                companion[i] = next_local++;
                ref[i] = {.kind = Ref::local, .index = next_local++, .type = Type::u32};
                indent();
                body += kTypeNames[ty];
                body += " v";
                body.append_uint(static_cast<unsigned>(companion[i]));
                body += " = ";
                put(n.a, true, "0");
                body += ";  // argmax: the best value so far\n";
                indent();
                body += "uint ";
                put(static_cast<int>(i), false);
                body += " = ";
                put_position(a.size, "0");
                body += ";  // ... and its tile position\n";
                if (elements(a.size) > 1) {
                    indent();
                    body += "for (uint e = 1; e < ";
                    body.append_uint(elements(a.size));
                    body += "; ++e) if (";
                    put(n.a, true);
                    body += " > v";
                    body.append_uint(static_cast<unsigned>(companion[i]));
                    body += ") { v";
                    body.append_uint(static_cast<unsigned>(companion[i]));
                    body += " = ";
                    put(n.a, true);
                    body += "; ";
                    put(static_cast<int>(i), false);
                    body += " = ";
                    put_position(a.size, "e");
                    body += "; }\n";
                }
                const std::string best = "v" + detail::format_int(companion[i]);
                indent();
                if (threads == 32) {
                    body += "{ const ";
                    body += kTypeNames[ty];
                    body += " m = simd_max(";
                    body += best;
                    body += "); ";
                    put(static_cast<int>(i), false);
                    body += " = simd_min(";
                    body += best;
                    body += " == m ? ";
                    put(static_cast<int>(i), false);
                    body += " : 0xffffffffu); ";
                    body += best;
                    body += " = m; }\n";
                } else {
                    uses_argmax[ty] = true;
                    put(static_cast<int>(i), false);
                    body += " = plgpu_argmax";
                    body += kTypeSuffix[ty];
                    body += '(';
                    body += best;
                    body += ", ";
                    put(static_cast<int>(i), false);
                    body += ", scratch, plgpu_scratch_i, sg, lane);\n";
                }
                break;
            }
            case Op::argmax_value:
                define(i);
                put_local(companion[n.a]);
                body += ";\n";
                break;
            case Op::scan_sum: {
                // Each thread scans its chunks (V contiguous positions; 1 in the cyclic layout), then the chunk totals
                // are scanned across the program, row by row (row c = chunk c of every thread, in thread order):
                // simd_prefix_exclusive_sum within a simdgroup, one total per simdgroup through threadgroup memory, and
                // a running sum over the rows.
                const Node& a = g.nodes[n.a];
                const int ty = type_index(n.type);
                const std::string_view t = kTypeNames[ty];
                const unsigned e_count = elements(a.size);
                const unsigned w = vector > 1 ? static_cast<unsigned>(vector) : 1u;
                const unsigned c_count = e_count / w;
                define(i);
                body += kIdentity[0][ty];
                body += ";\n";
                indent();
                body += "{  // cumsum\n";
                ++depth;
                indent();
                body += t;
                body += " plgpu_tot[";
                body.append_uint(c_count);
                body += "];\n";
                indent();
                body += "for (uint plgpu_c = 0; plgpu_c < ";
                body.append_uint(c_count);
                body += "; ++plgpu_c) { ";
                body += t;
                body += " acc = ";
                body += kIdentity[0][ty];
                body += "; for (uint e = plgpu_c * ";
                body.append_uint(w);
                body += "; e < plgpu_c * ";
                body.append_uint(w);
                body += " + ";
                body.append_uint(w);
                body += "; ++e) { acc += ";
                put(n.a, true);
                body += "; ";
                put(static_cast<int>(i), true);
                body += " = acc; } plgpu_tot[plgpu_c] = acc; }\n";
                indent();
                if (threads == 32) {
                    body += t;
                    body += " plgpu_run = ";
                    body += kIdentity[0][ty];
                    body += ";\n";
                    indent();
                    body += "for (uint plgpu_c = 0; plgpu_c < ";
                    body.append_uint(c_count);
                    body += "; ++plgpu_c) { const ";
                    body += t;
                    body +=
                        " x = plgpu_tot[plgpu_c]; plgpu_tot[plgpu_c] = simd_prefix_exclusive_sum(x) + "
                        "plgpu_run; plgpu_run += simd_sum(x); }\n";
                } else {
                    uses_sg = uses_lane = true;
                    const int sgs = threads / 32;
                    const int need = static_cast<int>(c_count) * sgs;
                    if (need > scan_scratch[ty]) scan_scratch[ty] = need;
                    body += "for (uint plgpu_c = 0; plgpu_c < ";
                    body.append_uint(c_count);
                    body += "; ++plgpu_c) { const ";
                    body += t;
                    body += " x = plgpu_tot[plgpu_c]; plgpu_tot[plgpu_c] = simd_prefix_exclusive_sum(x); ";
                    body += "const ";
                    body += t;
                    body += " s = simd_sum(x); if (lane == 0) plgpu_scan";
                    body += kTypeSuffix[ty];
                    body += "[plgpu_c * ";
                    body.append_uint(static_cast<unsigned>(sgs));
                    body += " + sg] = s; }\n";
                    barrier();
                    indent();
                    body += t;
                    body += " plgpu_run = ";
                    body += kIdentity[0][ty];
                    body += ";  // the totals before this thread's simdgroup, row by row\n";
                    indent();
                    body += "for (uint plgpu_c = 0; plgpu_c < ";
                    body.append_uint(c_count);
                    body += "; ++plgpu_c) for (uint plgpu_s = 0; plgpu_s < ";
                    body.append_uint(static_cast<unsigned>(sgs));
                    body += "; ++plgpu_s) { const ";
                    body += t;
                    body += " s = plgpu_scan";
                    body += kTypeSuffix[ty];
                    body += "[plgpu_c * ";
                    body.append_uint(static_cast<unsigned>(sgs));
                    body +=
                        " + plgpu_s]; if (plgpu_s == sg) plgpu_tot[plgpu_c] += plgpu_run; "
                        "plgpu_run += s; }\n";
                    barrier();  // plgpu_scan is free for the next scan
                }
                indent();
                start_loop_over_elements(a.size);
                put(static_cast<int>(i), true);
                body += " += plgpu_tot[e / ";
                body.append_uint(w);
                body += "];\n";
                close_brace();
                break;
            }
            case Op::sort:
            case Op::sort_kv:
            case Op::permute: {
                // Through threadgroup memory. A sort is a bitonic network over the tile padded to a power of two P,
                // keys stored as order-preserving uint bits; sort_kv carries positions (ties, stability) and values
                // along.
                const Node& a = g.nodes[n.a];
                const bool kv = n.op == Op::sort_kv;
                const unsigned count = static_cast<unsigned>(a.size), e_count = elements(a.size);
                const unsigned p2 = std::bit_ceil(count);
                const std::string tag = "plgpu_sort" + detail::format_int(static_cast<long long>(i));
                auto declare = [&](std::string_view type, std::string_view suffix, unsigned size) {
                    staged_decls += "  threadgroup ";
                    staged_decls += type;
                    staged_decls += ' ';
                    staged_decls += tag;
                    staged_decls += suffix;
                    staged_decls += '[';
                    staged_decls.append_uint(size);
                    staged_decls += "];\n";
                    workgroup_bytes += static_cast<int>(size) * 4;
                };
                uses_tid = true;
                ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type, .tile = true};
                indent();
                body += type_name(n.type);
                body += ' ';
                put(static_cast<int>(i), false);
                body += '[';
                body.append_uint(e_count);
                body += "];\n";
                if (kv) {
                    companion[i] = next_local++;
                    indent();
                    body += type_name(g.nodes[n.b].type);
                    body += " v";
                    body.append_uint(static_cast<unsigned>(companion[i]));
                    body += '[';
                    body.append_uint(e_count);
                    body += "];\n";
                }
                if (n.op == Op::permute) {
                    declare(type_name(n.type), "", count);
                    indent();
                    start_loop(e_count);
                    body += tag;
                    body += '[';
                    put_position(a.size, "e");
                    body += "] = ";
                    put(n.a, true);
                    body += ";  // permute: the tile in threadgroup memory\n";
                    barrier();
                    indent();
                    start_loop(e_count);
                    put(static_cast<int>(i), true);
                    body += " = ";
                    body += tag;
                    body += "[min(uint(";
                    put(n.b, true);
                    body += "), ";
                    body.append_uint(count - 1);
                    body += "u)];\n";
                    barrier();  // free for the next use
                    break;
                }
                const int kt = type_index(n.type);  // 0 f32, 1 i32, 2 u32
                const bool desc = n.imm_i != 0;
                // sort_kv sorts (key, position) pairs; values follow through the positions afterwards (8 bytes per
                // element instead of 12: threadgroup memory limits how many programs share a core).
                const bool values_are_positions = kv && g.nodes[n.b].op == Op::arange;
                const std::string k_arr = tag + "_k", p_arr = tag + "_p";
                declare("uint", "_k", p2);
                if (kv) declare("uint", "_p", p2);
                indent();
                start_loop(e_count);
                body += "{ const uint plgpu_p = ";
                put_position(a.size, "e");
                body += "; const uint plgpu_u = ";
                body += kt == 0 ? "as_type<uint>(" : kt == 1 ? "uint(" : "(";
                put(n.a, true);
                body += "); ";
                body += k_arr;
                body += kt == 0   ? "[plgpu_p] = plgpu_u ^ ((plgpu_u >> 31) != 0u ? 0xffffffffu : 0x80000000u);"
                        : kt == 1 ? "[plgpu_p] = plgpu_u ^ 0x80000000u;"
                                  : "[plgpu_p] = plgpu_u;";
                if (kv) {
                    body += ' ';
                    body += p_arr;
                    body += "[plgpu_p] = plgpu_p;";
                }
                body += " }  // sort: keys as order-preserving bits\n";
                detail::emit_sort_network(body, depth,
                                          {.threads = static_cast<unsigned>(threads),
                                           .count = count,
                                           .p2 = p2,
                                           .kv = kv,
                                           .desc = desc,
                                           .shuffles = true,
                                           .cuda = false,
                                           .let = "const uint ",
                                           .var = "uint "},
                                          k_arr, p_arr, indent, barrier);
                const std::string vals = kv ? "v" + detail::format_int(companion[i]) : std::string();
                const std::string src = tag + "_src";
                if (kv && !values_are_positions) {
                    indent();
                    body += "uint " + src + "[";
                    body.append_uint(e_count);
                    body += "];\n";
                }
                indent();
                start_loop(e_count);
                body += "{ const uint plgpu_p = ";
                put_position(a.size, "e");
                body += "; const uint plgpu_u = " + k_arr + "[plgpu_p]; ";
                put(static_cast<int>(i), true);
                body += kt == 0   ? " = as_type<float>(plgpu_u ^ ((plgpu_u >> 31) != 0u ? 0x80000000u : 0xffffffffu));"
                        : kt == 1 ? " = int(plgpu_u ^ 0x80000000u);"
                                  : " = plgpu_u;";
                if (values_are_positions) body += " " + vals + "[e] = " + p_arr + "[plgpu_p];";
                if (kv && !values_are_positions) body += " " + src + "[e] = " + p_arr + "[plgpu_p];";
                body += " }\n";
                if (kv && !values_are_positions) {  // each value to its original position, then gathered
                    barrier();
                    indent();
                    start_loop(e_count);
                    body += k_arr + "[";
                    put_position(a.size, "e");
                    body += "] = as_type<uint>(";
                    put(n.b, true);
                    body += ");  // the values, by original position\n";
                    barrier();
                    indent();
                    start_loop(e_count);
                    body += vals + "[e] = as_type<";
                    body += type_name(g.nodes[n.b].type);
                    body += ">(" + k_arr + "[" + src + "[e]]);\n";
                }
                barrier();  // free for the next use
                break;
            }
            case Op::sort_kv_value:
                ref[i] = {.kind = Ref::local, .index = companion[n.a], .type = n.type, .tile = true};
                break;
            case Op::element: {
                // Element k lives in one thread: thread k % T, element k / T (cyclic); in the blocked layout, chunk
                // k / V is thread (k / V) % T's chunk (k / V) / T.
                const auto [owner, e] = detail::element_home(n.imm_i, threads, vector);
                const int ty = type_index(n.type);
                if (threads == 32) {
                    define(i);
                    body += "simd_broadcast(";
                    put(n.a, true, detail::format_int(e));
                    body += ", ushort(";
                    body.append_uint(static_cast<unsigned long long>(owner));
                    body += "));\n";
                    break;
                }
                uses_pick[ty] = true;
                uses_tid = true;
                indent();
                body += "if (tid == ";
                body.append_uint(static_cast<unsigned long long>(owner));
                body += ") plgpu_pick";
                body += kTypeSuffix[ty];
                body += " = ";
                put(n.a, true, detail::format_int(e));
                body += ";  // the thread holding element ";
                body.append_int(n.imm_i);
                body += '\n';
                barrier();
                define(i);
                body += "plgpu_pick";
                body += kTypeSuffix[ty];
                body += ";\n";
                barrier();  // free for the next read
                break;
            }
            case Op::atomic_add: {
                // A relaxed atomic add per element; a scalar one once per program.
                open_write(n, tile, options.checked);
                body += "atomic_fetch_add_explicit(&";
                body += g.params[n.param].name;
                body += '[';
                put(n.a, tile);
                body += "], ";
                put(n.b, tile);
                body += ", memory_order_relaxed)";
                close_write(n, options.checked);
                break;
            }
            case Op::block_bounds:
                break;  // read by its load_block's staging copy
            case Op::stage_begin: {
                // One loop over the block's elements; the body's scalars are emitted inside it and stage_end writes
                // element si. Transposed: the grid is C x R, staged in memory order, like a transposed load_block.
                const std::size_t end = static_cast<std::size_t>(stages.end[i]);
                const Node& e = g.nodes[end];
                ref[end] = {.kind = Ref::local, .index = next_local++, .type = e.type};
                declare_threadgroup(type_name(e.type), ref[end].index, e.size, bytes_of(e.type));
                staged_decls +=
                    e.imm_i ? "a computed block, staged in its transpose's order\n" : "a computed block (row-major)\n";
                if (staged_read) barrier();
                uses_tid = true;
                const int step = stages.step[i];  // elements si .. si + step - 1 per step
                indent();
                body += "for (uint si = tid";
                if (step > 1) {
                    body += " * ";
                    body.append_uint(static_cast<unsigned>(step));
                }
                body += "; si < ";
                body.append_uint(static_cast<unsigned>(e.size));
                body += "; si += ";
                body.append_uint(static_cast<unsigned>(threads * step));
                body += step > 1 ? ") {  // several contiguous elements of a computed block per step\n"
                                 : ") {  // one element of a computed block per step\n";
                ++depth;
                break;
            }
            case Op::stage_index: {
                const Node& e = g.nodes[static_cast<std::size_t>(stages.end[static_cast<std::size_t>(n.a)])];
                const int width = e.imm_i ? e.size / e.cols : e.cols;  // the grid's columns
                define(i);
                body += n.imm_i == 0 ? "si / " : "si % ";
                body.append_uint(static_cast<unsigned>(width));
                body += "u;\n";
                break;
            }
            case Op::stage_lane:  // element si + imm_i of the step
                indent();
                put(stages.end[static_cast<std::size_t>(n.b)], false);
                body += "[si + ";
                body.append_uint(static_cast<unsigned>(n.imm_i));
                body += "] = ";
                put_as(n.a, g.nodes[static_cast<std::size_t>(stages.end[static_cast<std::size_t>(n.b)])].type, false);
                body += ";\n";
                break;
            case Op::stage_end:
                indent();
                put(static_cast<int>(i), false);
                body += "[si] = ";
                put_as(n.a, n.type, false);
                body += ";\n";
                close_brace();
                staged_written = true;
                break;
            case Op::shared:
                // Zeroed by the program, then a barrier before any add.
                ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type};
                declare_threadgroup(n.type == Type::i32 ? "atomic_int" : "atomic_uint", ref[i].index,
                                    static_cast<int>(n.imm_i), 4);
                staged_decls += "a shared array\n";
                uses_tid = true;
                indent();
                body += "for (uint si = tid; si < ";
                body.append_uint(static_cast<unsigned long long>(n.imm_i));
                body += "; si += ";
                body.append_uint(static_cast<unsigned>(threads));
                body += ") atomic_store_explicit(&";
                put(static_cast<int>(i), false);
                body +=
                    n.type == Type::i32 ? "[si], 0, memory_order_relaxed);\n" : "[si], 0u, memory_order_relaxed);\n";
                barrier();
                break;
            case Op::shared_add:
                if (shared_loaded) barrier();
                open_write(n, tile, /*checked=*/false);
                body += "atomic_fetch_add_explicit(&";
                put(n.d, false);
                body += '[';
                put(n.a, tile);
                body += "], ";
                put(n.b, tile);
                body += ", memory_order_relaxed)";
                close_write(n, /*checked=*/false);
                shared_added = true;
                break;
            case Op::shared_load:
                if (shared_added) barrier();
                define(i);
                if (n.b >= 0) {
                    put(n.b, tile);
                    body += " ? ";
                }
                body += "atomic_load_explicit(&";
                put(n.d, false);
                body += '[';
                put(n.a, tile);
                body += "], memory_order_relaxed)";
                if (n.b >= 0) {
                    body += " : ";
                    put(n.c, tile);
                }
                body += ";\n";
                shared_loaded = true;
                break;
            case Op::carry:
                if (layout[i] == Layout::fragment) {
                    declare_fragments(i);
                    copy_fragments(static_cast<int>(i), n.a);
                    break;
                }
                define(i, /*mutable_scalar=*/true);
                put(n.a, tile);
                body += ";\n";
                if (const int s = deferred.sum[i]; s >= 0) {  // this thread's partial of the deferred sums
                    define(static_cast<std::size_t>(s), /*mutable_scalar=*/true);
                    body += kIdentity[0][type_index(n.type)];
                    body += ";\n";
                }
                break;
            case Op::loop_begin:
                ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type};
                indent();
                body += "for (";
                body += type_name(n.type);
                body += ' ';
                put(static_cast<int>(i), false);
                body += " = ";
                put(n.a, false);
                body += "; ";
                put(static_cast<int>(i), false);
                body += " < ";
                put(n.b, false);
                body += "; ";
                put(static_cast<int>(i), false);
                body += " += ";
                body.append_uint(static_cast<unsigned long long>(n.imm_i));
                body += ") {\n";
                ++depth;
                // The previous iteration's dot may still be reading staged tiles when this one starts staging.
                if (uses_staging) staged_read = true;
                if (stages.any_shared) shared_added = shared_loaded = true;  // the previous iteration's adds and reads
                break;
            case Op::yield:
                if (layout[n.a] == Layout::fragment) {
                    copy_fragments(n.a, n.b);
                    break;
                }
                indent();
                if (arrayed(g.nodes[n.a])) start_loop_over_elements(g.nodes[n.a].size);
                put(n.a, arrayed(g.nodes[n.a]));
                body += " = ";
                put(n.b, arrayed(g.nodes[n.a]));
                body += ";\n";
                break;
            case Op::require:
                break;  // host-only; skipped above
            case Op::loop_end:
                close_brace();
                // The deferred sums: c += combined partial.
                for (std::size_t c = 0; c < g.nodes.size(); ++c) {
                    if (deferred.loop[c] != n.a) continue;
                    indent();
                    put(static_cast<int>(c), false);
                    body += " +";
                    combine(deferred.sum[c], 0);
                }
                if (uses_staging) staged_read = true;
                if (stages.any_shared) shared_added = shared_loaded = true;
                for (std::size_t c = 0; c < g.nodes.size(); ++c) {
                    if (carry_loop[c] == n.a) convert(c, /*after_loop=*/true);
                }
                break;
        }
        convert(i);
    }

    flush_staging();

    // Header, helpers and signature: one parameter per argument member, each continuation aligned under the first.
    bool any_reduce = false, any_argmax = false;
    for (int ty = 0; ty < 3; ++ty) {
        any_argmax = any_argmax || uses_argmax[ty];
        for (int kind = 0; kind < 3; ++kind) any_reduce = any_reduce || uses_reduce[kind][ty];
    }
    any_reduce = any_reduce || any_argmax;
    detail::text out;
    if (!options.prelude) {
        out += "\n// The _aligned specialization: dispatched when every int uniform is a multiple of ";
        out.append_uint(static_cast<unsigned>(vector));
        out += ".\n";
    }
    if (options.prelude) {
        out += "// Generated by plgpu from ";
        out += source;
        out += ". Edit the C++ kernel, not this file.\n";
        if (threads > 0) {
            out += "// Program kernel: one threadgroup of ";
            out.append_uint(static_cast<unsigned>(threads));
            out += " threads per program.\n";
            detail::put_layout_comment(out, threads, vector);
            out += '\n';
        }
        out += "#include <metal_stdlib>\n";
        if (uses_fragments) out += "#include <metal_simdgroup_matrix>\n";
        out += "using namespace metal;\n\n";
        if (options.checked) {
            out +=
                "// Checked mode: an out-of-bounds access sets its argument's bit; the host reports it.\n"
                "static uint plgpu_oob(device atomic_uint* fault, uint bit) {\n"
                "  atomic_fetch_or_explicit(fault, bit, memory_order_relaxed);\n"
                "  return 0;\n}\n\n";
        }
        if (any_reduce && threads > 32) {
            out +=
                "// Threadgroup-wide reductions: every thread passes its partial value and gets the combined result.\n"
                "// simd_sum/simd_max combine a simdgroup's 32 threads in registers; one value per simdgroup then goes\n"
                "// through threadgroup memory and is combined again (MSL spec §6.9.2, SIMD-group functions).\n";
            for (int ty = 0; ty < 3; ++ty) {
                for (int kind = 0; kind < 3; ++kind) {
                    if (uses_reduce[kind][ty]) emit_reduce_helper(out, kind, ty, threads / 32);
                }
                if (uses_argmax[ty]) emit_argmax_helper(out, ty, threads / 32);
            }
            out += '\n';
        }
    }  // prelude
    out += "kernel void ";
    out += kernel_name;
    out += '(';
    const std::size_t indent_width = kernel_name.size() + 13;  // 13 = "kernel void (" without the name
    bool first = true;
    auto next_param = [&] {
        if (!first) {
            out += ",\n";
            out.append_spaces(indent_width);
        }
        first = false;
    };
    for (const Param& p : g.params) {
        next_param();
        switch (p.kind) {
            case ParamKind::in:
                out += "device const ";
                break;
            case ParamKind::out:
                out += p.atomic ? "device atomic_" : "device ";  // atomic_add's target
                break;
            case ParamKind::uniform:
                out += "constant ";
                break;
        }
        out += type_name(p.type);
        out += p.kind == ParamKind::uniform ? "& " : "* ";
        out += p.name;
        out += " [[buffer(";
        out.append_uint(static_cast<unsigned>(p.slot));
        out += ")]]";
    }
    if (options.checked) {  // slots 29-30, kept free by load_checked's static_assert
        next_param();
        out += "constant uint* plgpu_lengths [[buffer(29)]]";
        next_param();
        out += "device atomic_uint* plgpu_fault [[buffer(30)]]";
    }
    if (uses_gid) {
        next_param();
        out += "uint gid [[thread_position_in_grid]]";
    }
    if (uses_program) {
        next_param();
        out += grid_3d ? "uint3 program [[threadgroup_position_in_grid]]"
                       : "uint program [[threadgroup_position_in_grid]]";
    }
    if (uses_tid) {
        next_param();
        out += "uint tid [[thread_index_in_threadgroup]]";
    }
    const bool tg_reduce = any_reduce && threads > 32;  // one simdgroup: simd_sum alone
    if (tg_reduce || uses_sg) {
        next_param();
        out += "uint sg [[simdgroup_index_in_threadgroup]]";
    }
    if (tg_reduce || uses_lane) {
        next_param();
        out += "uint lane [[thread_index_in_simdgroup]]";
    }
    out += ") {\n";
    workgroup_bytes +=
        (tg_reduce ? threads / 32 * 4 : 0) + (any_argmax && threads > 32 ? threads / 32 * 4 : 0) + xchg_size * 4;
    for (int ty = 0; ty < 3; ++ty) workgroup_bytes += scan_scratch[ty] * 4 + (uses_pick[ty] ? 4 : 0);
    if (workgroup_bytes > kMaxWorkgroupBytes) {
        detail::trace_error(
            "plgpu: this kernel declares more than 32 KB of threadgroup memory (staged blocks, layout conversions, sorts, "
            "reduction scratch), the most Apple GPUs allow: use smaller blocks");
    }
    if (tg_reduce) {
        out += "  threadgroup float scratch[";
        out.append_uint(static_cast<unsigned>(threads / 32));
        out += "];  // one partial result per simdgroup, for reductions\n";
    }
    if (any_argmax && threads > 32) {
        out += "  threadgroup uint plgpu_scratch_i[";
        out.append_uint(static_cast<unsigned>(threads / 32));
        out += "];  // argmax: each simdgroup's position\n";
    }
    for (int ty = 0; ty < 3; ++ty) {
        if (scan_scratch[ty] > 0) {
            out += "  threadgroup ";
            out += kTypeNames[ty];
            out += " plgpu_scan";
            out += kTypeSuffix[ty];
            out += '[';
            out.append_uint(static_cast<unsigned>(scan_scratch[ty]));
            out += "];  // cumsum: one total per simdgroup per row\n";
        }
        if (uses_pick[ty]) {
            out += "  threadgroup ";
            out += kTypeNames[ty];
            out += " plgpu_pick";
            out += kTypeSuffix[ty];
            out += ";  // tile[k]: the element, from the thread holding it\n";
        }
    }
    if (xchg_size > 0) {
        out += "  threadgroup float plgpu_xchg[";
        out.append_uint(static_cast<unsigned>(xchg_size));
        out += "];  // layout conversions: dot results to rows layout\n";
    }
    out += staged_decls.view();
    out += body.view();
    out += "}\n";
    return out;
}

}  // namespace msl
}  // namespace plgpu
// plgpu/wgsl.hpp: the WGSL emitter. The same traced Graph as the MSL emitter, lowered for WebGPU. The same lowering
// is also spelled as OpenCL C 1.2 and CUDA C++ (Dialect).
//
// Where WGSL differs from MSL, and what this emitter does about it:
//   - No implicit conversions between i32, u32 and f32: each operand whose type differs from its operation's type
//     is wrapped, `u32(inter)`. Shift amounts are always u32.
//   - Storage arrays hold only 32-bit scalars: int8_t / uint8_t / bf16 buffers are `array<u32>`, and a load
//     extracts the element from its word. In WGSL, 8-bit values live as i32 and bf16 values as f32.
//   - No non-uniform dispatch, and at most 65535 workgroups per grid dimension: 1-D grids are folded into
//     (x, y), and a hidden uniform `plgpu_count` (binding 31) stops the threads or programs past the end.
//   - Reductions: a workgroup-memory tree, plus a second module that uses the optional subgroups feature.
//   - `dot`: no cooperative matrix type in core WebGPU, so a dot accumulator is a per-thread register block, with
//     scalar FMAs over the staged tiles.
//   - WGSL can't reinterpret array<f32> as vec4, so f32 tiles stay cyclic in vector programs; only kernels that load
//     narrow types use the blocked layout. Tile results don't depend on layout.
// Same readability rules as MSL: user names kept, one line per computed value.


#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace plgpu {

// Backend tags for compile<>(): core WGSL, and the variant that enables the optional subgroups feature for its
// reductions (the WebGPU runtime picks it when the device has subgroups at least 32 wide).
struct wgsl {};
struct wgsl_subgroups {};
// OpenCL C 1.2: WGSL's lowering, spelled for OpenCL by the same emitter.
struct opencl {};
// CUDA C++: the same lowering spelled for CUDA. NVRTC or nvcc compiles it.
struct cuda {};

namespace wgsl_emit {

using detail::kReduceNames;
using detail::Ref;
using detail::type_index;

// Which language emit_modules writes: WGSL, or one of its C-family spellings.
enum class Dialect { wgsl, opencl, cuda };

// The binding of the hidden `plgpu_count` uniform. Metal's buffer slots stop at 30, so it can't collide.
inline constexpr int kCountBinding = 31;

// Whether a kernel's WGSL declares the hidden plgpu_count uniform (the runtime must then bind it). The emitter and
// webgpu_runtime both call this one function, so the declaration and the binding can't disagree.
constexpr bool needs_count(const Graph& g) {
    bool uses_gid = false, uses_program = false, grid_3d = false;
    for (const Node& n : g.nodes) {
        uses_gid = uses_gid || n.op == Op::global_id;
        uses_program = uses_program || n.op == Op::program_id;
        grid_3d = grid_3d || (n.op == Op::program_id && n.imm_i > 0);
    }
    return uses_gid || (uses_program && !grid_3d);
}

// The WGSL type a value of plgpu type t lives in.
constexpr std::string_view value_type(Type t) {
    switch (t) {
        case Type::i32:
        case Type::i8:
        case Type::u8:
            return "i32";
        case Type::u32:
            return "u32";
        case Type::f32:
        case Type::bf16:
        case Type::f16:  // OpenCL and CUDA only: half values live as f32 between loads and stores
            return "f32";
        case Type::b1:
            return "bool";
    }
    return "?";
}

constexpr bool is_narrow(Type t) { return t == Type::i8 || t == Type::u8 || t == Type::bf16; }

// The element type of a storage array holding plgpu type t.
constexpr std::string_view storage_type(Type t) { return is_narrow(t) ? "u32" : value_type(t); }

// By detail::type_index, and reduction kind. plgpu_float: see put_float_helper.
constexpr std::string_view kTypeSuffix[3] = {"", "_i32", "_u32"};
constexpr std::string_view kTypeNames[3] = {"f32", "i32", "u32"};
constexpr std::string_view kSubgroupOps[3] = {"subgroupAdd", "subgroupMax", "subgroupMin"};
constexpr std::string_view kIdentity[3][3] = {{"0.0f", "0i", "0u"},
                                              {"plgpu_float(0xff800000u)", "(-2147483647i - 1i)", "0u"},
                                              {"plgpu_float(0x7f800000u)", "2147483647i", "4294967295u"}};
// OpenCL C spellings: no `i` suffix; as_float reinterprets bits (OpenCL C 1.2 §6.2.4.2).
constexpr std::string_view kIdentityCl[3][3] = {{"0.0f", "0", "0u"},
                                                {"as_float(0xff800000u)", "(-2147483647 - 1)", "0u"},
                                                {"as_float(0x7f800000u)", "2147483647", "4294967295u"}};
constexpr std::string_view kAsNames[3] = {"as_float", "as_int", "as_uint"};

constexpr std::string literal(const Node& n, bool cl = false) {
    switch (n.type) {
        case Type::f32: {
            const auto bits = std::bit_cast<std::uint32_t>(n.imm_f);
            if ((bits & 0x7f800000u) == 0x7f800000u) {  // inf or NaN: WGSL has no literal for them
                return std::string(cl ? "as_float(" : "plgpu_float(") + detail::format_hex(bits) + "u)";
            }
            const std::string s = detail::format_float(n.imm_f) + "f";
            return s.starts_with('-') ? "(" + s + ")" : s;
        }
        case Type::u32:
            return detail::format_uint(static_cast<std::uint32_t>(n.imm_i)) + "u";
        case Type::b1:
            return n.imm_i ? "true" : "false";
        default: {
            if (n.imm_i == -2147483648LL) return "(-2147483647 - 1)";
            const std::string s = detail::format_int(n.imm_i);
            return s.starts_with('-') ? "(" + s + ")" : s;
        }
    }
}

// An infinity or NaN is written plgpu_float(<its bits>). WGSL rejects a constant expression that isn't finite, bitcast
// included, and a call to a function isn't one. Adds that function to a module that calls it.
constexpr void put_float_helper(detail::text& out) {
    if (out.view().find("plgpu_float(") == std::string_view::npos) return;
    out +=
        "\n// Infinities go through a function: WGSL allows no constant that isn't finite.\n"
        "fn plgpu_float(bits: u32) -> f32 { return bitcast<f32>(bits); }\n";
}

constexpr bool is_reserved(std::string_view name) {
    if (detail::is_emitter_name(name) || detail::one_of(name, {"gid", "program", "tid", "e", "f", "kk", "si", "s"})) {
        return true;
    }
    // WGSL keywords, predeclared types and reserved words a C++ member name could collide with (WGSL spec §15.2).
    return detail::one_of(name, {"fn",       "let",       "var",      "loop",   "array",   "ptr",       "vec2",
                                 "vec3",     "vec4",      "mat2x2",   "f32",    "f16",     "i32",       "u32",
                                 "storage",  "uniform",   "half",     "select", "bitcast", "discard",   "fallthrough",
                                 "requires", "workgroup", "override", "enable", "alias",   "diagnostic"});
}

// More names only WGSL can't spell: its reserved words (WGSL spec §15.2) and the builtins the emitter calls, which an
// argument would shadow in the whole module. C++ keywords are left out, since no member can have one as its name.
constexpr bool is_reserved_wgsl(std::string_view name) {
    // clang-format off
    return detail::one_of(name, {
        "Self", "abstract", "active", "async", "attribute", "await", "become", "cast", "common", "compile",
        "coherent", "const_assert", "crate", "debugger", "demote", "demote_to_helper", "external", "extends",
        "filter", "final", "finally", "from", "fxgroup", "get", "groupshared", "highp", "impl", "implements",
        "import", "instanceof", "interface", "layout", "lowp", "macro", "macro_rules", "match", "mediump", "meta",
        "mod", "module", "move", "mut", "noinline", "nointerpolation", "non_coherent", "noncoherent", "noperspective",
        "null", "of", "package", "packoffset", "pass", "patch", "pixelfragment", "precise", "precision", "premerge",
        "priv", "pub", "readonly", "ref", "regardless", "resource", "restrict", "self", "set", "shared", "smooth",
        "snorm", "std", "subroutine", "super", "target", "trait", "type", "unless", "unorm", "unsafe", "unsized",
        "use", "varying", "where", "writeonly", "read", "read_write", "max", "min", "exp", "sqrt", "inverseSqrt",
        "log", "tanh", "abs",
        "dot", "workgroupBarrier", "atomicAdd", "atomicLoad", "atomicStore", "atomicCompareExchangeWeak",
        "subgroupAdd", "subgroupMax", "subgroupMin", "subgroupExclusiveAdd", "subgroupShuffleXor"});
    // clang-format on
}

// OpenCL C names an argument member could take that would break the emitted source: address-space and access
// qualifiers, scalar and vector type names, and the builtins the emitter calls (OpenCL C 1.2 §6.1, §6.5, §6.12).
constexpr bool is_reserved_cl(std::string_view name) {
    // clang-format off
    return detail::one_of(name, {
        "global", "local", "constant", "private", "kernel", "read_only", "write_only", "read_write", "restrict",
        "uchar", "ushort", "uint", "ulong", "size_t", "float4", "uint3", "barrier", "max", "min", "exp", "sqrt",
        "rsqrt", "log", "tanh", "fabs", "dot", "as_float", "as_int", "as_uint", "atomic_add", "atomic_cmpxchg", "get_group_id",
        "get_num_groups", "get_local_id", "get_global_id", "native_exp", "vload_half", "vstore_half_rte", "image2d_t"});
    // clang-format on
}

// CUDA C++ names an argument member could take that would break the emitted source: C++ keywords, CUDA's built-in
// variables and vector types, and the functions the emitter and its prelude use.
constexpr bool is_reserved_cu(std::string_view name) {
    // clang-format off
    return detail::one_of(name, {
        "auto", "bool", "case", "char", "class", "const", "default", "delete", "double", "do", "else", "enum",
        "extern", "float", "for", "friend", "goto", "if", "inline", "int", "long", "namespace", "new", "operator",
        "private", "protected", "public", "register", "return", "short", "signed", "sizeof", "static", "struct",
        "switch", "template", "this", "throw", "try", "typedef", "typename", "union", "unsigned", "using", "virtual",
        "void", "volatile", "while", "threadIdx", "blockIdx", "blockDim", "gridDim", "warpSize", "float4", "uint2",
        "uint3", "uint4", "make_float4", "make_uint3", "make_uint4", "max", "min", "expf", "sqrtf", "rsqrtf", "logf", "tanhf",
        "fabsf",
        "atomicAdd", "as_float", "as_int", "as_uint", "dot", "__syncthreads", "__shfl_xor_sync"});
    // clang-format on
}

// Whether a vector program (program<T, V>) uses the blocked layout in WGSL: only when it loads narrow storage types
// (bf16, int8, uint8), which live in u32 words and gain from loading a whole word per chunk. f32-only vector programs
// keep the cyclic layout: WGSL can't reinterpret array<f32> as vec4, and cyclic scalar loads are already coalesced.
constexpr bool vector_layout(const Graph& g) {
    if (g.vector <= 1) return false;
    bool narrow = false;
    for (const Node& n : g.nodes) {
        if (n.op == Op::load_block || n.op == Op::stage_end || n.op == Op::shared) {
            return false;  // the _aligned entry point shares the module's declarations
        }
        narrow = narrow || (n.op == Op::load && is_tile(n) && is_narrow(n.type));
    }
    return narrow;
}

// Values of type index ty travel through the f32 scratch as bits: x as stored there, and x read back. cl: the C-family
// spelling.
constexpr void put_to_bits(detail::text& out, int ty, std::string_view x, bool cl) {
    if (ty != 0) out += cl ? "as_float(" : "bitcast<f32>(";
    out += x;
    if (ty != 0) out += ')';
}
constexpr void put_from_bits(detail::text& out, int ty, std::string_view x, bool cl) {
    if (ty != 0) {
        out += cl ? kAsNames[ty] : ty == 1 ? "bitcast<i32>" : "bitcast<u32>";
        out += '(';
    }
    out += x;
    if (ty != 0) out += ')';
}
// The combining step of a reduction tree, after `    if (tid < s && tid + s < T`.
constexpr void put_tree_step(detail::text& out, int kind, int ty, bool cl) {
    if (kind == 0 && ty == 0) {
        out += "u) { plgpu_scratch[tid] += plgpu_scratch[tid + s]; }\n";
        return;
    }
    out += "u) { plgpu_scratch[tid] = ";
    if (ty != 0) out += cl ? "as_float(" : "bitcast<f32>(";
    out += kind == 0 ? "" : kind == 1 ? "max(" : "min(";
    put_from_bits(out, ty, "plgpu_scratch[tid]", cl);
    out += kind == 0 ? " + " : ", ";
    put_from_bits(out, ty, "plgpu_scratch[tid + s]", cl);
    if (kind != 0) out += ')';
    if (ty != 0) out += ')';
    out += "; }\n";
}
// A row's value from the G partials its threads hold in plgpu_scratch: their sum, or nested max() calls.
constexpr void put_row_combine(detail::text& out, bool is_max, int rows_g) {
    const std::string g = detail::format_int(rows_g);
    for (int k = 0; k < rows_g; ++k) {
        if (is_max && k + 1 < rows_g) out += "max(";
        if (!is_max && k > 0) out += " + ";
        out += "plgpu_scratch[(tid / " + g + "u) * " + g + "u + " + detail::format_int(k) + "u]";
        if (is_max && k + 1 < rows_g) out += ", ";
    }
    for (int k = 1; is_max && k < rows_g; ++k) out += ')';
}

// How many subgroups a workgroup of `threads` has. Rounded up: subgroups can be wider than 32 lanes, so the last (or
// only) one may be partly filled.
constexpr void put_subgroup_count(detail::text& out, int threads) {
    out += '(';
    out.append_uint(static_cast<unsigned>(threads));
    out += "u + plgpu_sgsize - 1u) / plgpu_sgsize";
}
// Workgroup-wide reductions. Every thread gets the result. Int values go through the f32 scratch as bits.
constexpr void emit_reduce_helper(detail::text& out, int kind, int ty, int threads, int p2, bool sub) {
    const std::string_view T = kTypeNames[ty];
    auto head = [&](std::string_view how) {
        out += "\n// Workgroup-wide ";
        out += kReduceNames[kind];
        out += how;
        out += "\nfn plgpu_";
        out += kReduceNames[kind];
        out += kTypeSuffix[ty];
        out += "(v: ";
        out += T;
        out += ", tid: u32) -> ";
        out += T;
    };
    if (sub && threads <= 32) {  // one subgroup is the whole workgroup (the runtime requires subgroups >= 32 wide)
        head(": the workgroup is one subgroup.");
        out += " { return ";
        out += kSubgroupOps[kind];
        out += "(v); }\n";
        return;
    }
    if (sub) {  // per subgroup in registers, then one value per subgroup through workgroup memory
        head(": a subgroup reduction, then the subgroups' results through workgroup memory.");
        // Second stage: every subgroup reduces the per-subgroup results again, one read per lane.
        out += " {\n  let s = ";
        out += kSubgroupOps[kind];
        out += "(v);\n  if (plgpu_lane == 0u) { plgpu_scratch[tid / plgpu_sgsize] = ";
        put_to_bits(out, ty, "s", false);
        out += "; }\n  workgroupBarrier();\n  let r = ";
        out += kSubgroupOps[kind];
        out += "(select(";
        out += kIdentity[kind][ty];
        out += ", ";
        put_from_bits(out, ty, "plgpu_scratch[plgpu_lane]", false);
        out += ", plgpu_lane < ";
        put_subgroup_count(out, threads);
        out += "));\n";
        out += "  workgroupBarrier();  // scratch is free for the next reduction\n  return r;\n}\n";
        return;
    }
    head(": a tree over workgroup memory; every thread gets the result.");
    out += " {\n  plgpu_scratch[tid] = ";
    put_to_bits(out, ty, "v", false);
    out += ";\n  workgroupBarrier();\n  for (var s = ";
    out.append_uint(static_cast<unsigned>(p2 / 2));
    out += "u; s > 0u; s >>= 1u) {\n    if (tid < s && tid + s < ";
    out.append_uint(static_cast<unsigned>(threads));
    put_tree_step(out, kind, ty, false);
    out += "    workgroupBarrier();\n  }\n  let r = ";
    put_from_bits(out, ty, "plgpu_scratch[0]", false);
    out += ";\n  workgroupBarrier();  // scratch is free for the next reduction\n  return r;\n}\n";
}

// argmax across the workgroup: a tree over (value, position) pairs; on equal values the lower position wins, so the
// result is the first maximum. Returns the position; the value is left in plgpu_argmax_best<suffix>. shortcut: the
// tree also serves the subgroups module; a subgroup version would save barriers if a WGSL argmax ever shows up in a
// profile.
constexpr void emit_argmax_helper(detail::text& out, int ty, int threads, int p2) {
    const std::string_view T = kTypeNames[ty];
    out += "\n// Workgroup-wide argmax: a tree over (value, position); ties keep the lower position.\nfn plgpu_argmax";
    out += kTypeSuffix[ty];
    out += "(v: ";
    out += T;
    out += ", i: u32, tid: u32) -> u32 {\n  plgpu_scratch[tid] = ";
    put_to_bits(out, ty, "v", false);
    out += ";\n  plgpu_scratch_i[tid] = i;\n  workgroupBarrier();\n  for (var s = ";
    out.append_uint(static_cast<unsigned>(p2 / 2));
    out += "u; s > 0u; s >>= 1u) {\n    if (tid < s && tid + s < ";
    out.append_uint(static_cast<unsigned>(threads));
    out += "u) {\n      let a = ";
    put_from_bits(out, ty, "plgpu_scratch[tid]", false);
    out += ";\n      let b = ";
    put_from_bits(out, ty, "plgpu_scratch[tid + s]", false);
    out +=
        ";\n      if (b > a || (b == a && plgpu_scratch_i[tid + s] < plgpu_scratch_i[tid])) {\n"
        "        plgpu_scratch[tid] = plgpu_scratch[tid + s];\n"
        "        plgpu_scratch_i[tid] = plgpu_scratch_i[tid + s];\n      }\n    }\n"
        "    workgroupBarrier();\n  }\n  plgpu_argmax_best";
    out += kTypeSuffix[ty];
    out += " = ";
    put_from_bits(out, ty, "plgpu_scratch[0]", false);
    out += ";\n  let r = plgpu_scratch_i[0];\n  workgroupBarrier();  // scratch is free for the next reduction\n";
    out += "  return r;\n}\n";
}

// cumsum across the workgroup: given each thread's chunk totals tot[c] (row c of the workgroup's chunks, in thread
// order), returns the sum of everything before each chunk: earlier rows, then earlier threads in its row. Plain: a
// Hillis-Steele scan of each row over workgroup memory. Subgroups: an exclusive subgroup scan, plus one total per
// subgroup per row through workgroup memory.
constexpr void emit_scan_helper(detail::text& out, int ty, int c, int threads, bool sub) {
    const std::string_view T = kTypeNames[ty];
    std::string arr = "array<" + std::string(T) + ", " + detail::format_int(c) + ">";
    std::string name = "plgpu_scan" + std::string(kTypeSuffix[ty]) + "_" + detail::format_int(c);
    std::string mem = "plgpu_scan_wg" + std::string(kTypeSuffix[ty]) + "_" + detail::format_int(c);
    out += "\n// cumsum: the sum before each of this thread's chunks (row by row, then thread by thread).\nfn ";
    out += name;
    out += "(tot: ";
    out += arr;
    out += ", tid: u32) -> ";
    out += arr;
    out += " {\n  var r: ";
    out += arr;
    out += ";\n  var run: ";
    out += T;
    out += " = ";
    out += kIdentity[0][ty];
    out += ";\n";
    if (sub) {
        out += "  let ns = ";
        put_subgroup_count(out, threads);
        out += ";\n  let me = tid / plgpu_sgsize;\n  for (var k = 0u; k < ";
        out.append_uint(static_cast<unsigned>(c));
        out +=
            "u; k++) {\n    r[k] = subgroupExclusiveAdd(tot[k]);\n    let s = subgroupAdd(tot[k]);\n"
            "    if (plgpu_lane == 0u) { ";
        out += mem;
        out += "[k * ns + me] = s; }\n  }\n  workgroupBarrier();\n  for (var k = 0u; k < ";
        out.append_uint(static_cast<unsigned>(c));
        out += "u; k++) {\n    for (var q = 0u; q < ns; q++) {\n      if (q == me) { r[k] += run; }\n      run += ";
        out += mem;
        out += "[k * ns + q];\n    }\n  }\n  workgroupBarrier();  // free for the next scan\n  return r;\n}\n";
        return;
    }
    out += "  for (var k = 0u; k < ";
    out.append_uint(static_cast<unsigned>(c));
    out += "u; k++) {\n    var x = tot[k];\n    ";
    out += mem;
    out += "[tid] = x;\n    workgroupBarrier();\n    for (var s = 1u; s < ";
    out.append_uint(static_cast<unsigned>(threads));
    out += "u; s <<= 1u) {\n      if (tid >= s) { x += ";
    out += mem;
    out += "[tid - s]; }\n      workgroupBarrier();\n      ";
    out += mem;
    out += "[tid] = x;\n      workgroupBarrier();\n    }\n    r[k] = run + x - tot[k];\n    run += ";
    out += mem;
    out += "[";
    out.append_uint(static_cast<unsigned>(threads - 1));
    out += "u];\n    workgroupBarrier();  // free for the next row\n  }\n  return r;\n}\n";
}

// OpenCL C versions of the three helpers above: the same trees, with the local arrays passed in, since OpenCL C 1.2
// §6.5.2 allows __local variables only at kernel function scope. No subgroups in OpenCL 1.2. With `cu`, the CUDA
// spelling: plain pointers to __shared__ arrays, __syncthreads().
constexpr std::string_view barrier_c(bool cu) { return cu ? "__syncthreads();" : "barrier(CLK_LOCAL_MEM_FENCE);"; }
constexpr std::string_view local_param(bool cu) { return cu ? "" : "__local "; }
constexpr void emit_reduce_helper_cl(detail::text& out, int kind, int ty, int threads, int p2, bool cu = false) {
    const std::string_view T = kTypeNames[ty];
    // In programs of <= 32 threads, OpenCL folds all partials in every thread after one barrier instead of the
    // tree's 7. Same values, same order in every thread: the result stays uniform.
    const bool flat = !cu && threads <= 32;
    out += "\n// Workgroup-wide ";
    out += kReduceNames[kind];
    out += flat ? ": every thread folds all partials in order, so all get the same result.\n"
                : ": a tree over local memory; every thread gets the result.\n";
    if (cu) out += "__device__ ";
    out += T;
    out += " plgpu_";
    out += kReduceNames[kind];
    out += kTypeSuffix[ty];
    out += '(';
    out += T;
    out += " v, u32 tid, ";
    out += local_param(cu);
    out += "f32* plgpu_scratch) {\n  plgpu_scratch[tid] = ";
    put_to_bits(out, ty, "v", true);
    out += ";\n  ";
    out += barrier_c(cu);
    if (flat) {
        out += "\n  ";
        out += T;
        out += " r = ";  // from the identity over all T: Apple's compiler makes slower code for 1..T
        out += kIdentityCl[kind][ty];
        out += ";\n  for (u32 i = 0u; i < ";
        out.append_uint(static_cast<unsigned>(threads));
        out += "u; ++i) { r = ";
        out += kind == 0 ? "" : kind == 1 ? "max(" : "min(";
        out += 'r';
        out += kind == 0 ? " + " : ", ";
        put_from_bits(out, ty, "plgpu_scratch[i]", true);
        if (kind != 0) out += ')';
        out += "; }\n  ";
        out += barrier_c(cu);
        out += "  // scratch is free for the next reduction\n  return r;\n}\n";
        return;
    }
    out += "\n  for (u32 s = ";
    out.append_uint(static_cast<unsigned>(p2 / 2));
    out += "u; s > 0u; s >>= 1u) {\n    if (tid < s && tid + s < ";
    out.append_uint(static_cast<unsigned>(threads));
    put_tree_step(out, kind, ty, true);
    out += "    ";
    out += barrier_c(cu);
    out += "\n  }\n  const ";
    out += T;
    out += " r = ";
    put_from_bits(out, ty, "plgpu_scratch[0]", true);
    out += ";\n  ";
    out += barrier_c(cu);
    out += "  // scratch is free for the next reduction\n  return r;\n}\n";
}

// CUDA: a warp butterfly (__shfl_xor_sync, CUDA C++ Programming Guide, "Warp Shuffle Functions"), then one value per
// warp through shared memory, reduced again by every warp so every thread gets the result. Warps are 32 threads on
// every NVIDIA GPU. Programs that aren't whole warps keep the tree.
constexpr void emit_reduce_helper_cu(detail::text& out, int kind, int ty, int threads, int p2) {
    if (threads % 32 != 0) {
        emit_reduce_helper_cl(out, kind, ty, threads, p2, true);
        return;
    }
    const std::string_view T = kTypeNames[ty];
    auto combine = [&](std::string_view acc, std::string_view other) {
        out += acc;
        out += kind == 0 ? " += " : " = ";
        if (kind == 1) out += "max(";
        if (kind == 2) out += "min(";
        if (kind != 0) {
            out += acc;
            out += ", ";
        }
        out += other;
        if (kind != 0) out += ')';
        out += ';';
    };
    out += "\n// Block-wide ";
    out += kReduceNames[kind];
    out += threads == 32 ? ": the block is one warp, a butterfly over shuffles.\n"
                         : ": a butterfly over shuffles in each warp, then the warps' results through shared memory.\n";
    out += "__device__ ";
    out += T;
    out += " plgpu_";
    out += kReduceNames[kind];
    out += kTypeSuffix[ty];
    out += '(';
    out += T;
    out += " v, u32 tid, f32* plgpu_scratch) {\n";
    out += "  for (int o = 16; o > 0; o >>= 1) { ";
    combine("v", "__shfl_xor_sync(0xffffffffu, v, o)");
    out += " }\n";
    if (threads == 32) {
        out += "  return v;\n}\n";
        return;
    }
    out += "  if ((tid & 31u) == 0u) { plgpu_scratch[tid >> 5] = ";
    put_to_bits(out, ty, "v", true);
    out += "; }\n  __syncthreads();\n  ";
    out += T;
    out += " r = (tid & 31u) < ";
    out.append_uint(static_cast<unsigned>(threads / 32));
    out += "u ? ";
    put_from_bits(out, ty, "plgpu_scratch[tid & 31u]", true);
    out += " : ";
    out += kIdentityCl[kind][ty];
    out += ";\n  for (int o = 16; o > 0; o >>= 1) { ";
    combine("r", "__shfl_xor_sync(0xffffffffu, r, o)");
    out += " }\n  __syncthreads();  // scratch is free for the next reduction\n  return r;\n}\n";
}

constexpr void emit_argmax_helper_cl(detail::text& out, int ty, int threads, int p2, bool cu = false) {
    const std::string_view T = kTypeNames[ty];
    out += "\n// Workgroup-wide argmax: a tree over (value, position); ties keep the lower position.\n";
    if (cu) out += "__device__ ";
    out += "u32 plgpu_argmax";
    out += kTypeSuffix[ty];
    out += '(';
    out += T;
    out += " v, u32 i, u32 tid, ";
    out += local_param(cu);
    out += "f32* plgpu_scratch, ";
    out += local_param(cu);
    out += "u32* plgpu_scratch_i, ";
    out += T;
    out += "* plgpu_argmax_best) {\n  plgpu_scratch[tid] = ";
    put_to_bits(out, ty, "v", true);
    out += ";\n  plgpu_scratch_i[tid] = i;\n  ";
    out += barrier_c(cu);
    out += "\n  for (u32 s = ";
    out.append_uint(static_cast<unsigned>(p2 / 2));
    out += "u; s > 0u; s >>= 1u) {\n    if (tid < s && tid + s < ";
    out.append_uint(static_cast<unsigned>(threads));
    out += "u) {\n      const ";
    out += T;
    out += " a = ";
    put_from_bits(out, ty, "plgpu_scratch[tid]", true);
    out += ";\n      const ";
    out += T;
    out += " b = ";
    put_from_bits(out, ty, "plgpu_scratch[tid + s]", true);
    out +=
        ";\n      if (b > a || (b == a && plgpu_scratch_i[tid + s] < plgpu_scratch_i[tid])) {\n"
        "        plgpu_scratch[tid] = plgpu_scratch[tid + s];\n"
        "        plgpu_scratch_i[tid] = plgpu_scratch_i[tid + s];\n      }\n    }\n    ";
    out += barrier_c(cu);
    out += "\n  }\n  *plgpu_argmax_best = ";
    put_from_bits(out, ty, "plgpu_scratch[0]", true);
    out += ";\n  const u32 r = plgpu_scratch_i[0];\n  ";
    out += barrier_c(cu);
    out += "  // scratch is free for the next reduction\n";
    out += "  return r;\n}\n";
}

constexpr void emit_scan_helper_cl(detail::text& out, int ty, int c, int threads, bool cu = false) {
    const std::string_view T = kTypeNames[ty];
    std::string name = "plgpu_scan" + std::string(kTypeSuffix[ty]) + "_" + detail::format_int(c);
    std::string mem = "plgpu_scan_wg" + std::string(kTypeSuffix[ty]) + "_" + detail::format_int(c);
    out += "\n// cumsum: the sum before each of this thread's chunks (row by row, then thread by thread).\n";
    out += cu ? "__device__ void " : "void ";
    out += name;
    out += "(const ";
    out += T;
    out += "* tot, ";
    out += T;
    out += "* r, u32 tid, ";
    out += local_param(cu);
    out += T;
    out += "* ";
    out += mem;
    out += ") {\n  ";
    out += T;
    out += " run = ";
    out += kIdentityCl[0][ty];
    out += ";\n  for (u32 k = 0u; k < ";
    out.append_uint(static_cast<unsigned>(c));
    out += "u; k++) {\n    ";
    out += T;
    out += " x = tot[k];\n    ";
    out += mem;
    out += "[tid] = x;\n    ";
    out += barrier_c(cu);
    out += "\n    for (u32 s = 1u; s < ";
    out.append_uint(static_cast<unsigned>(threads));
    out += "u; s <<= 1u) {\n      if (tid >= s) { x += ";
    out += mem;
    out += "[tid - s]; }\n      ";
    out += barrier_c(cu);
    out += "\n      ";
    out += mem;
    out += "[tid] = x;\n      ";
    out += barrier_c(cu);
    out += "\n    }\n    r[k] = run + x - tot[k];\n    run += ";
    out += mem;
    out += "[";
    out.append_uint(static_cast<unsigned>(threads - 1));
    out += "u];\n    ";
    out += barrier_c(cu);
    out += "  // free for the next row\n  }\n}\n";
}

// Reject argument names and buffer types the dialect can't spell.
constexpr void check_supported(const Graph& g, Dialect dialect) {
    for (const Param& p : g.params) {
        if (is_reserved(p.name)) {
            detail::trace_error(
                "plgpu: an argument has a name the WGSL emitter reserves "
                "(gid program tid e f kk si s plgpu_* v<N>) or is a WGSL keyword/type");
        }
        if (dialect == Dialect::wgsl && is_reserved_wgsl(p.name)) {
            detail::trace_error(
                "plgpu: an argument has the name of a WGSL reserved word or builtin (filter, target, pass, max, ...): "
                "rename it");
        }
        if (dialect == Dialect::cuda && is_reserved_cu(p.name)) {
            detail::trace_error(
                "plgpu: an argument has the name of a C++ keyword or a CUDA built-in (threadIdx, float4, max, ...): "
                "rename it");
        }
        if (dialect == Dialect::opencl && is_reserved_cl(p.name)) {
            detail::trace_error(
                "plgpu: an argument has the name of an OpenCL C qualifier, type or builtin (local, uint, max, ...): "
                "rename it");
        }
        if (dialect == Dialect::wgsl && p.type == Type::f16) {
            detail::trace_error(
                "plgpu: plgpu::half buffers need the Metal, OpenCL or CUDA backend (WGSL support isn't written)");
        }
    }
    // Staging copies index the buffer directly: 8-bit and bf16 values live in u32 words.
    for (const Node& n : g.nodes) {
        if (n.op == Op::load_block && is_narrow(g.params[static_cast<std::size_t>(n.param)].type)) {
            detail::trace_error(
                "plgpu: the WGSL, OpenCL and CUDA backends can't load_block an 8-bit or bf16 buffer: unpack it in a "
                "stage() body");
        }
    }
}

// A staged block's layout. vec_rows: row-major, 4 elements per vec4. vec_memory: a transposed block in memory order
// (staged column c's R values contiguous, at c * (R/4 + 1) vec4s: the extra vec4 spreads the columns a simdgroup reads
// over the banks). tensor: halves for CUDA's tensor cores, in memory order (a transposed block's transpose) and in
// strips 8 wide: element (r, c) of R rows is at (c / 8 * R + r) * 8 + c % 8. A multiply reads an 8x8 piece, which is
// then 128 contiguous bytes: one word from each of shared memory's 32 banks, so no two lanes wait for the same bank.
enum class Staged : unsigned char { scalar, vec_rows, vec_memory, tensor };

// How a kernel's 2-D tiles map onto its threads: decided from the graph before anything is written.
struct Layout {
    int threads = 0;
    bool rows_mode = false;           // elementwise math on 2-D tiles: see plan_layout
    int rows_g = 0;                   // G: threads per row, in rows mode
    bool uses_staging = false;        // any block staged through workgroup memory
    bool vec_staging = false;         // outside rows mode: every staged block is a vec4 array
    bool tensor = false;              // CUDA: every dot runs on the tensor cores, see plan_layout
    bool tensor_rows = false;         // the same in rows mode: each result moves to rows through shared memory
    std::vector<Staged> staged = {};  // per node

    // A 2-D tile's register block per thread (the WGSL lowering of the fragment layout).
    // Tensor cores: a warp's block instead, whose 16x8 fragments are spread over its lanes 4 values each.
    constexpr detail::TileSplit split(const Node& n) const {
        if (tensor) return detail::split_tile(n.size / n.cols, n.cols, threads / 32, 16, 8);
        if (rows_mode) return detail::TileSplit{n.size / n.cols, rows_g, 1, n.cols / rows_g, true};
        return detail::split_tile(n.size / n.cols, n.cols, threads);
    }
};

constexpr Layout plan_layout(const Graph& g, Dialect dialect, const detail::StageInfo& stages) {
    const bool cl = dialect != Dialect::wgsl;  // a C-family spelling, which can stage half blocks as vec4s too
    const int threads = g.threads;
    Layout l{.threads = threads};
    for (const Node& n : g.nodes) l.uses_staging = l.uses_staging || n.op == Op::load_block || n.op == Op::stage_end;
    // Rows mode: a kernel with elementwise math on 2-D tiles. Every non-staged 2-D tile, dot results included, then
    // uses one register split: TM = R threads down, TN = G = T/R across, each thread owning 1 row and E = C/G
    // contiguous columns. That is the rows layout (thread tid: row tid / G, columns (tid % G) * E + e), so dot results
    // feed elementwise math with no conversion. Column vectors (C = 1) are one scalar per thread.
    int rows_r = 0;
    for (const Node& n : g.nodes) {
        const bool rows_op =
            n.op == Op::row_index || n.op == Op::col_index || n.op == Op::row_sum || n.op == Op::row_max;
        const bool elementwise_2d = is_2d(n) && n.op != Op::load_block && n.op != Op::stage_end && n.op != Op::dot &&
                                    n.op != Op::full && n.op != Op::carry && n.op != Op::store_block;
        l.rows_mode = l.rows_mode || rows_op || elementwise_2d;
    }
    if (l.rows_mode) {
        for (const Node& n : g.nodes) {
            if (!is_2d(n) || n.op == Op::load_block || n.op == Op::stage_end || n.op == Op::store_block) continue;
            const int r = n.size / n.cols;
            if (rows_r == 0) rows_r = r;
            const int group = r > 0 && threads % r == 0 ? threads / r : 0;
            if (r != rows_r || group == 0 || group > 32 || (group & (group - 1)) != 0 ||
                (n.cols != 1 && n.cols % group != 0)) {
                detail::trace_error(
                    "plgpu: WGSL elementwise math on 2-D tiles (rows layout) needs every 2-D tile "
                    "to have the same rows R, with T/R threads per row a power of two <= 32 dividing the "
                    "columns");
            }
        }
    }
    if (l.rows_mode) l.rows_g = threads / rows_r;
    // A block of halves as the buffer has them, with no bounds: what the tensor cores' staging can copy.
    auto half_block = [&](const Node& n) {
        return n.op == Op::load_block && n.type == Type::f16 && g.params[n.param].type == Type::f16 && n.d < 0;
    };
    // Tensor cores: a warp multiplies a 16x8 by an 8x8 block of halves in one instruction (PTX ISA, "mma.sync"),
    // several times the FP32 units' rate. Both operands are read along k, so A must be a plain block and B a transposed
    // one, whole buffers of halves; B may also be computed, 8 halves along k per step. All or nothing per kernel, as
    // the tiles then have the instruction's register layout.
    if (dialect == Dialect::cuda && !l.rows_mode && l.uses_staging && threads % 32 == 0) {
        auto fits = [&](const Node& n) {
            if (n.op == Op::stage_end) return n.imm_i != 0 && n.type == Type::f16 && stages.step[n.b] == 8;
            if (n.op == Op::load_block) return half_block(n);
            if (n.op == Op::dot) {
                const Node &a = g.nodes[n.a], &b = g.nodes[n.b];
                if (a.op != Op::load_block || (b.op != Op::load_block && b.op != Op::stage_end) || a.imm_i != 0 ||
                    b.imm_i == 0 || a.cols % 8 != 0) {
                    return false;
                }
            }
            if (!is_2d(n) || n.op == Op::store_block) return true;
            const int r = n.size / n.cols;
            return r % 16 == 0 && n.cols % 8 == 0 && detail::split_tile(r, n.cols, threads / 32, 16, 8).ok;
        };
        l.tensor = std::ranges::all_of(g.nodes, fits);
    }
    // In rows mode A may also be a rows tile of halves, and B a plain block (a lane then packs its two k values from
    // two rows). The fragments are dealt to the warps, so any split of the tile works.
    if (dialect == Dialect::cuda && l.rows_mode && threads % 32 == 0) {
        bool any = false;
        l.tensor_rows = std::ranges::all_of(g.nodes, [&](const Node& n) {
            if (n.op == Op::dot) {
                const Node &a = g.nodes[n.a], &b = g.nodes[n.b];
                any = true;
                const bool rows_tile = a.op != Op::load_block && a.op != Op::stage_end && a.type == Type::f16;
                return (rows_tile || (half_block(a) && a.imm_i == 0)) && half_block(b) && a.cols % 8 == 0 &&
                       n.size / n.cols % 16 == 0 && n.cols % 8 == 0;
            }
            return std::ranges::none_of(std::array{n.a, n.b, n.c, n.d},
                                        [&](int o) { return o >= 0 && g.nodes[o].op == Op::load_block; });
        });
        l.tensor_rows = l.tensor_rows && any;
    }
    // Vector staging. Outside rows mode a staged block's only reader is dot, so staged blocks can be vec4<f32> arrays:
    // each thread stages whole vec4s, and dot loads a thread's A rows (4 k values each) and B columns as vec4s, kk
    // unrolled by 4. Metal's compiler doesn't merge scalar workgroup loads. All or nothing per kernel, so a staged
    // block never needs two layouts.
    l.vec_staging = !l.rows_mode && !l.tensor && l.uses_staging;
    // A block a vec4 copy can stage: f32, or half in the C-family spellings, converted as it's read.
    auto vec_block = [&](const Node& n) {
        return (n.type == Type::f32 || (cl && n.type == Type::f16)) && g.params[n.param].type == n.type && n.d < 0;
    };
    for (const Node& n : g.nodes) {
        if (n.op == Op::load_block) {
            // shortcut: a masked block turns vector staging off for the whole kernel; give it a masked vec4 copy if a
            // WGSL kernel with one needs the speed.
            l.vec_staging = l.vec_staging && vec_block(n) && n.cols % 4 == 0;
        } else if (n.op == Op::dot) {
            const detail::TileSplit sp = l.split(n);
            const Node& a = g.nodes[n.a];
            l.vec_staging = l.vec_staging && a.op == Op::load_block && g.nodes[n.b].op == Op::load_block &&
                            a.cols % 4 == 0 && sp.ok && sp.cols % 4 == 0;
        }
    }
    l.staged.assign(g.nodes.size(), Staged::scalar);
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        if (g.nodes[i].op == Op::load_block && l.vec_staging) l.staged[i] = Staged::vec_rows;
        if (g.nodes[i].op == Op::load_block && (l.tensor || l.tensor_rows)) l.staged[i] = Staged::tensor;
        if (g.nodes[i].op == Op::stage_end && l.tensor) l.staged[i] = Staged::tensor;
    }
    // Rows mode: per block, when every reader is a dot that can use it. q . kᵀ (B in memory order, A row-major) becomes
    // dot(a4, b4) along k; p . v (B row-major, 4k columns per thread) loads B's columns as vec4s.
    if (l.rows_mode && !l.tensor_rows) {
        for (std::size_t i = 0; i < g.nodes.size(); ++i) {
            const Node& n = g.nodes[i];
            if (n.op != Op::load_block || !vec_block(n)) {
                continue;  // masked blocks stage one element at a time
            }
            if (n.imm_i != 0 && (n.size / n.cols) % 4 == 0) l.staged[i] = Staged::vec_memory;
            if (n.imm_i == 0 && n.cols % 4 == 0) l.staged[i] = Staged::vec_rows;
        }
        for (const Node& u : g.nodes) {
            for (int o : {u.a, u.b, u.c, u.d}) {
                if (o >= 0 && !(u.op == Op::dot && (o == u.a || o == u.b)))
                    l.staged[static_cast<std::size_t>(o)] = Staged::scalar;
            }
        }
        for (bool changed = true; changed;) {
            changed = false;
            for (const Node& u : g.nodes) {
                if (u.op != Op::dot) continue;
                const Staged ka = l.staged[static_cast<std::size_t>(u.a)], kb = l.staged[static_cast<std::size_t>(u.b)];
                const bool ok = (kb == Staged::vec_memory && ka == Staged::vec_rows) ||
                                (kb == Staged::vec_rows && ka != Staged::vec_memory && l.split(u).cols % 4 == 0);
                if (ok || (ka == Staged::scalar && kb == Staged::scalar)) continue;
                l.staged[static_cast<std::size_t>(u.a)] = l.staged[static_cast<std::size_t>(u.b)] = Staged::scalar;
                changed = true;
            }
        }
    }
    return l;
}

// Both WGSL modules for a kernel: `plain` uses only core WGSL; `subgroups` (when `differ`) enables the subgroups
// feature for its reductions. The body is emitted once and the two modules differ only in their prelude and entry-point
// signature, so the second costs a copy, not a second emission.
struct Modules {
    detail::text plain, subgroups;
    bool differ = false;
};

// aligned: the `<name>_aligned` entry point, chosen at dispatch when every int uniform is a multiple of the vector
// width: narrow loads then fetch whole words per chunk.
// dialect: OpenCL C or CUDA C++ spellings of the same lowering, in `plain`.
constexpr Modules emit_modules(const Graph& g, std::string_view kernel_name, std::string_view source,
                               bool aligned = false, Dialect dialect = Dialect::wgsl) {
    const bool cl = dialect != Dialect::wgsl;  // a C-family spelling: OpenCL C or CUDA C++
    const bool cu = dialect == Dialect::cuda;
    check_supported(g, dialect);
    const int threads = g.threads;
    const detail::StageInfo stages = detail::scan_stages(g);
    const Layout plan = plan_layout(g, dialect, stages);
    const bool rows_mode = plan.rows_mode, vec_staging = plan.vec_staging, uses_staging = plan.uses_staging;
    const int rows_g = plan.rows_g;
    const std::vector<Staged>& staged = plan.staged;
    const int workgroup = threads > 0 ? threads : 256;
    // Blocked layout: element e of thread tid is position (tid + T*(e/V))*V + e%V, as in MSL.
    const bool blocked = vector_layout(g);
    const int vec = blocked ? g.vector : 1;
    const std::vector<detail::Affine> affine =
        blocked ? detail::analyze_affine(g, aligned)
                : std::vector<detail::Affine>{};  // elementwise kernels: 256 threads per workgroup

    bool grid_3d = false;
    for (const Node& n : g.nodes) grid_3d = grid_3d || (n.op == Op::program_id && n.imm_i > 0);

    std::vector<Ref> ref(g.nodes.size());
    detail::FloatTable floats;
    detail::text body, module_vars;
    int workgroup_bytes = 0;  // workgroup memory declared, checked against kMaxWorkgroupBytes
    int depth = 1;
    int next_local = 0;
    bool uses_gid = false, uses_program = false, uses_tid = false;
    // Reductions by [kind][type], argmax by type, scans by (type, rows per thread), element reads by type.
    bool uses_reduce[3][3] = {};
    bool uses_argmax[3] = {};
    std::vector<std::pair<int, int>> scans;  // (type, C): one helper each
    bool uses_pick[3] = {};
    std::vector<int> companion(g.nodes.size(), -1);  // reduce_argmax -> the local holding its value
    bool staged_written = false, staged_read = false;
    // Shared arrays: a barrier between atomic adds and reads, in either order.
    bool shared_added = false, shared_loaded = false;

    bool uses_scratch = false;     // rows-mode row reductions combine through plgpu_scratch
    bool uses_pair = false;        // CUDA: two halves packed into a word
    int stage_values[8] = {};      // CUDA: the values of the open stage()'s step
    bool uses_round_half = false;  // a cast to half: OpenCL C needs the plgpu_round_half helper
    bool uses_row_sum = false, uses_row_max = false;
    auto indent = [&] { body.append_spaces(static_cast<std::size_t>(2 * depth)); };
    auto elements = [&](int size) { return static_cast<unsigned>(size / threads); };
    // A per-thread array: a 1-D tile or a rows tile; a column vector is one scalar per thread (its row's value).
    auto arrayed = [&](const Node& n) { return is_tile(n) && !(is_2d(n) && n.cols == 1); };
    auto wtype = [&](int id) { return value_type(g.nodes[id].type); };

    auto close_brace = [&] {
        --depth;
        indent();
        body += "}\n";
    };
    // The tile position of element e. \x01 / \x02: the element's chunk and its offset in it, substituted when unrolled.
    auto put_position = [&] {
        if (vec > 1) {
            body += "((tid + ";
            body.append_uint(static_cast<unsigned>(threads));
            body += "u * \x01u) * ";
            body.append_uint(static_cast<unsigned>(vec));
            body += "u + \x02u)";
        } else {
            body += "(tid + ";
            body.append_uint(static_cast<unsigned>(threads));
            body += "u * e)";
        }
    };
    // In an _aligned module an integer uniform n is spelled `(n & ~3)`: equal to n there, and it tells the compiler
    // that its low bits are zero (as MSL's _aligned spelling).
    bool mask_uniforms = aligned && vec > 1;
    // Spell node id; in a tile context, tiles are indexed by e.
    auto put = [&](int id, bool tile) {
        const Ref& r = ref[id];
        switch (r.kind) {
            case Ref::local:
                if (g.nodes[id].text && g.nodes[id].op != Op::load_block && g.nodes[id].op != Op::dot) {
                    body += std::string_view(g.nodes[id].text);  // plgpu::named
                    body += '_';
                } else {
                    body += 'v';
                }
                body.append_uint(static_cast<unsigned>(r.index));
                if (r.tile && tile) body += "[e]";
                break;
            case Ref::param:
                if (mask_uniforms && r.type != Type::f32) {
                    body += '(';
                    body += g.params[r.index].name;
                    body += " & ~";
                    body.append_uint(static_cast<unsigned>(vec - 1));
                    if (r.type == Type::u32) body += 'u';
                    body += ')';
                    break;
                }
                body += g.params[r.index].name;
                break;
            case Ref::gid:
                body += "gid";
                break;
            case Ref::program:
                body += "program";
                if (grid_3d) body += r.index == 0 ? ".x" : r.index == 1 ? ".y" : ".z";
                break;
            case Ref::arange:
                put_position();
                break;
            case Ref::row_index:  // rows layout: thread tid holds row tid / G
                body += "(tid / ";
                body.append_uint(static_cast<unsigned>(rows_g));
                body += "u)";
                break;
            case Ref::col_index:  // ... and columns (tid % G) * E + e; "1u * e)" lets the element unroller substitute e
                body += "((tid % ";
                body.append_uint(static_cast<unsigned>(rows_g));
                body += "u) * ";
                body.append_uint(static_cast<unsigned>(r.imm));
                body += "u + 1u * e)";
                break;
            case Ref::float_literal:
                body += floats[r.index].second;
                break;
            case Ref::int_literal: {
                Node c{.op = Op::constant, .type = r.type, .imm_i = r.imm};
                body += literal(c, cl);
                break;
            }
            case Ref::none:
                break;
        }
    };
    // Spell node id converted to WGSL type t (WGSL has no implicit conversions).
    auto put_as = [&](int id, std::string_view t, bool tile) {
        if (wtype(id) == t) return put(id, tile);
        if (const Ref& r = ref[id]; !cl && t == "u32" && r.kind == Ref::int_literal && r.imm < 0) {
            body.append_uint(static_cast<std::uint32_t>(r.imm));  // u32(-1) is an error: -1 isn't a u32 constant
            body += 'u';
            return;
        }
        body += t;
        body += '(';
        put(id, tile);
        body += ')';
    };
    auto barrier = [&] {
        indent();
        body += cu ? "__syncthreads();\n" : cl ? "barrier(CLK_LOCAL_MEM_FENCE);\n" : "workgroupBarrier();\n";
        staged_written = staged_read = false;
        shared_added = shared_loaded = false;
    };
    // Per-element statements are written once with `e` (or `f` for register blocks) and then *unrolled*: the
    // statement is copied once per element with a constant index. naga's MSL output for a loop over a
    // per-thread array keeps the array in memory (6.2 ms for RMSNorm); with constant indices it's registers (1.3 ms).
    // open_elements(size) starts the statement; close_elements() replaces it with its unrolled copies.
    std::size_t unroll_mark = 0;
    unsigned unroll_count = 0, unroll_first = 0;
    char unroll_var = 'e';
    auto open_unrolled = [&](unsigned count, char var, unsigned first = 0) {  // copies for k = first .. first+count-1
        unroll_mark = body.size();
        unroll_count = count;
        unroll_var = var;
        unroll_first = first;
    };
    auto open_elements = [&](int size) { open_unrolled(elements(size), 'e'); };
    // The statement is scanned once into literal pieces and substitution points, then each copy appends the pieces.
    // Why: comparing std::strings at every character of every copy was most of the WGSL emitter's constexpr cost, and
    // pushed q4 decode GEMVs at R = 4 rows past -fconstexpr-ops-limit.
    struct Piece {
        std::size_t end;  // the literal text runs from the previous piece's resume point to here
        char sub;         // then: '[' "[k]", 'u' "u * ku)", '\x01' k / V, '\x02' k % V, or 0 (the end)
        std::size_t resume;
    };
    std::vector<Piece> pieces;
    auto close_elements = [&] {
        const detail::text stmt = [&] {
            detail::text t;
            t += body.view().substr(unroll_mark);
            return t;
        }();
        body.truncate(unroll_mark);
        const std::string_view v = stmt.view();
        const char x = unroll_var;
        pieces.clear();
        for (std::size_t p = 0; p < v.size();) {
            const std::size_t left = v.size() - p;
            if (v[p] == '[' && left >= 3 && v[p + 1] == x && v[p + 2] == ']') {  // [e] -> [k]
                pieces.push_back({p, '[', p + 3});
                p += 3;
            } else if (v[p] == 'u' && left >= 6 && v[p + 1] == ' ' && v[p + 2] == '*' && v[p + 3] == ' ' &&
                       v[p + 4] == x && v[p + 5] == ')') {  // arange's "Tu * e)" -> "Tu * ku)"
                pieces.push_back({p, 'u', p + 6});
                p += 6;
            } else if (v[p] == '\x01' || v[p] == '\x02') {  // blocked arange: chunk k / V, offset k % V
                pieces.push_back({p, v[p], p + 1});
                ++p;
            } else {
                ++p;
            }
        }
        pieces.push_back({v.size(), 0, v.size()});
        const unsigned vu = static_cast<unsigned>(vec > 0 ? vec : 1);
        for (unsigned k = unroll_first; k < unroll_first + unroll_count; ++k) {
            if (k > unroll_first) body += ' ';
            std::size_t from = 0;
            for (const Piece& s : pieces) {
                body += v.substr(from, s.end - from);
                from = s.resume;
                switch (s.sub) {
                    case '[':
                        body += '[';
                        body.append_uint(k);
                        body += ']';
                        break;
                    case 'u':
                        body += "u * ";
                        body.append_uint(k);
                        body += "u)";
                        break;
                    case '\x01':
                        body.append_uint(k / vu);
                        break;
                    case '\x02':
                        body.append_uint(k % vu);
                        break;
                    default:
                        break;
                }
            }
        }
    };
    // `var vK: array<T, N>;` (WGSL) or `T vK[N];` (OpenCL C).
    auto declare_array = [&](int id, std::string_view type, unsigned count) {
        if (cl) {
            body += type;
            body += ' ';
            put(id, false);
            body += '[';
            body.append_uint(count);
            body += "];";
        } else {
            body += "var ";
            put(id, false);
            body += ": array<";
            body += type;
            body += ", ";
            body.append_uint(count);
            body += ">;";
        }
    };
    // A scalar definition up to its value: `let vK: T = ` / `var vK: T = ` (WGSL), `const T vK = ` / `T vK = ` (OpenCL
    // C).
    auto declare_scalar = [&](int id, std::string_view type, bool mut) {
        if (cl) {
            if (!mut) body += "const ";
            body += type;
            body += ' ';
            put(id, false);
        } else {
            body += mut ? "var " : "let ";
            put(id, false);
            body += ": ";
            body += type;
        }
        body += " = ";
    };
    // A one-statement local up to its value: `let x = ` (WGSL), `const T x = ` (C). With `index`, the name is numbered.
    auto let = [&](std::string_view type, std::string_view name, int index = -1) {
        if (cl) {
            body += "const ";
            body += type;
            body += ' ';
        } else {
            body += "let ";
        }
        body += name;
        if (index >= 0) body.append_uint(static_cast<unsigned>(index));
        body += " = ";
    };
    // Append text and numbers in order; line() as an indented line of its own.
    auto add = [&](auto... parts) {
        auto one = [&](auto part) {
            if constexpr (std::is_integral_v<decltype(part)>) {
                body.append_uint(static_cast<unsigned>(part));
            } else {
                body += part;
            }
        };
        (one(parts), ...);
    };
    auto line = [&](auto... parts) {
        indent();
        add(parts...);
        body += '\n';
    };
    // Component c of a vec4 value: `[c]` (WGSL), `.x` .. `.w` (OpenCL C vectors take no subscripts, §6.1.7).
    auto put_component = [&](int c) {
        if (cl) {
            body += '.';
            body += "xyzw"[c];
        } else {
            body += '[';
            body.append_uint(static_cast<unsigned>(c));
            body += ']';
        }
    };
    // A workgroup array: `var<workgroup> vK: array<T, N>;` at module scope (WGSL), or `__local T vK[N];` declared at
    // the top of the kernel (OpenCL C 1.2 §6.5.2: __local variables only at kernel function scope).
    auto declare_workgroup = [&](int index, std::string_view wgsl_type, std::string_view cl_type, unsigned count) {
        if (cl) {
            module_vars += cu ? "__shared__ " : "__local ";
            module_vars += cl_type;
            module_vars += " v";
            module_vars.append_uint(static_cast<unsigned>(index));
            module_vars += '[';
            module_vars.append_uint(count);
            module_vars += "];";
        } else {
            module_vars += "var<workgroup> v";
            module_vars.append_uint(static_cast<unsigned>(index));
            module_vars += ": array<";
            module_vars += wgsl_type;
            module_vars += ", ";
            module_vars.append_uint(count);
            module_vars += ">;";
        }
    };
    // Start defining node i: `let vK: T = ` for a scalar; `var vK: array<T, E>; for (...) { vK[e] = ` for a tile.
    // close_define() ends it.
    auto define = [&](std::size_t i, bool mutable_scalar = false) {
        const Node& n = g.nodes[i];
        ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type, .tile = arrayed(n)};
        indent();
        if (arrayed(n)) {
            declare_array(static_cast<int>(i), value_type(n.type), elements(n.size));
            body += ' ';
            open_elements(n.size);
            put(static_cast<int>(i), true);
            body += " = ";
        } else {
            declare_scalar(static_cast<int>(i), value_type(n.type), mutable_scalar);
        }
    };
    // `x & c` is a constant per element, (e % V) & c, when x is a contiguous tile (element e holds offset +
    // position(e)) whose offset is a multiple of m = min(V, offset_div) and c < m: the blocked position (tid + T * (e /
    // V)) * V + e % V has the same low bits as e % V. naga doesn't fold it (the q4 GEMV's nibble parity).
    // Returns c, or -1.
    auto constant_residue = [&](int x, int k) -> long long {
        if (affine.empty() || affine[static_cast<std::size_t>(x)].kind != 1 || g.nodes[k].op != Op::constant) return -1;
        const long long c = g.nodes[k].imm_i, div = affine[static_cast<std::size_t>(x)].offset_div;
        const long long m = div < vec ? div : vec;
        return c >= 0 && c < m && (m & (m - 1)) == 0 ? c : -1;
    };
    auto close_define = [&](const Node& n) {
        body += ';';
        if (arrayed(n)) close_elements();
        body += '\n';
    };

    // A buffer element read as its value type, around the index: `buf[i]`, or a half converted to float (OpenCL
    // `vload_half(i, buf)`, CUDA `__half2float(buf[i])`).
    auto open_read = [&](int param) {
        const Param& p = g.params[static_cast<std::size_t>(param)];
        if (p.type == Type::f16 && !cu) {
            body += "vload_half(";
            return;
        }
        if (p.type == Type::f16) body += "__half2float(";
        body += p.name;
        body += '[';
    };
    auto close_read = [&](int param) {
        const Param& p = g.params[static_cast<std::size_t>(param)];
        if (p.type == Type::f16 && !cu) {
            body += ", ";
            body += p.name;
            body += ')';
            return;
        }
        body += ']';
        if (p.type == Type::f16) body += ')';
    };
    // A store of a value to buf[index]: `buf[i] = v;`, or a half rounded to nearest even (OpenCL
    // `vstore_half_rte(v, i, buf);`, CUDA `buf[i] = __float2half_rn(v);`). put_index and put_value append the two.
    auto put_store = [&](int param, auto&& put_index, auto&& put_value) {
        const Param& p = g.params[static_cast<std::size_t>(param)];
        if (p.type == Type::f16 && !cu) {
            body += "vstore_half_rte(";
            put_value();
            body += ", ";
            put_index();
            body += ", ";
            body += p.name;
            body += ");";
            return;
        }
        body += p.name;
        body += '[';
        put_index();
        body += p.type == Type::f16 ? "] = __float2half_rn(" : "] = ";
        put_value();
        body += p.type == Type::f16 ? ");" : ";";
    };

    // CUDA: what each scalar is known to be a multiple of. It decides whether a block's copies are 16-byte aligned (its
    // column and its row stride are multiples of 8) and whether narrow loads fall in one word (put_load).
    const std::vector<long long> divisors = cu ? detail::analyze_divisors(g, aligned) : std::vector<long long>();
    // CUDA: a narrow scalar load at x + c, x a multiple of a word's elements, reads word c / per_word past x's word:
    // spelled as that word and a constant shift, the compiler can load the word once for all of its elements.
    struct NarrowAt {
        int base = -1, c = 0, per_word = 0;
    };
    auto narrow_at = [&](const Node& n) {
        const int per_word = n.type == Type::u8 || n.type == Type::i8 ? 4 : n.type == Type::bf16 ? 2 : 0;
        if (!cu || n.op != Op::load || n.size != 0 || per_word == 0) return NarrowAt{};
        const Node& at = g.nodes[n.a];
        const bool offset = at.op == Op::add && g.nodes[at.b].op == Op::constant && g.nodes[at.b].imm_i >= 0;
        const int base = offset ? at.a : n.a;
        if (divisors[base] % per_word != 0) return NarrowAt{};
        return NarrowAt{base, offset ? static_cast<int>(g.nodes[at.b].imm_i) : 0, per_word};
    };
    // ...and unmasked ones in one stage() step from 2 or 4k consecutive words at one base read them together, as a
    // uint2 or uint4s: one 8- or 16-byte load instead of several 4-byte ones. word_group[i]: the group's first load, or
    // -1.
    std::vector<int> word_group(g.nodes.size(), -1), group_words(g.nodes.size(), 0);
    for (std::size_t s = 0; cu && s < g.nodes.size(); ++s) {
        if (g.nodes[s].op != Op::stage_begin) continue;
        const std::size_t end = static_cast<std::size_t>(stages.end[s]);
        for (std::size_t i = s + 1; i < end; ++i) {
            const NarrowAt at = narrow_at(g.nodes[i]);
            if (at.base < 0 || g.nodes[i].b >= 0 || word_group[i] >= 0) continue;
            auto same = [&](std::size_t j) {
                return narrow_at(g.nodes[j]).base == at.base && g.nodes[j].param == g.nodes[i].param &&
                       g.nodes[j].b < 0;
            };
            int words = 0;
            for (std::size_t j = i; j < end; ++j) {
                if (same(j)) words = std::max(words, narrow_at(g.nodes[j]).c / at.per_word + 1);
            }
            const int width = words == 2 ? 2 : 4;
            if ((words != 2 && words % 4 != 0) || divisors[at.base] % (at.per_word * width) != 0) continue;
            for (std::size_t j = i; j < end; ++j) {
                if (same(j)) word_group[j] = static_cast<int>(i), group_words[j] = words;
            }
        }
    }
    // The element at index `idx` of a storage buffer, as its WGSL value type (narrow types are unpacked).
    auto put_load = [&](const Node& n, bool tile) {
        const std::string_view buf = g.params[n.param].name;
        auto idx = [&] { put_as(n.a, "u32", tile); };
        if (const NarrowAt at = narrow_at(n); at.base >= 0) {
            const int q = at.c / at.per_word, e = at.c % at.per_word;
            body += n.type == Type::u8 ? "i32((" : n.type == Type::i8 ? "(as_int(" : "as_float((";
            if (const int first = word_group[static_cast<std::size_t>(&n - g.nodes.data())]; first >= 0) {
                add("plgpu_w", first, "_", q / 4, ".",
                    std::string_view("xyzw").substr(static_cast<std::size_t>(q % 4), 1));
            } else {
                add(buf, "[");
                put_as(at.base, "u32", false);
                add(" / ", at.per_word, "u + ", q, "u]");
            }
            // i8, bf16: the element at the top of the word; then i8's sign extension, bf16's low half cleared
            add(n.type == Type::u8 ? " >> " : " << ",
                n.type == Type::u8 ? e * 8 : (at.per_word - 1 - e) * (32 / at.per_word),
                n.type == Type::u8   ? "u) & 0xffu)"
                : n.type == Type::i8 ? "u) >> 24u)"
                                     : "u) & 0xffff0000u)");
            return;
        }
        switch (n.type) {
            case Type::u8:
                body += "i32((";
                body += buf;
                body += '[';
                idx();
                body += " / 4u] >> ((";
                idx();
                body += " % 4u) * 8u)) & 0xffu)";
                break;
            case Type::i8:  // shift the byte to the top, then arithmetic-shift it back down: sign extension
                body += (cl ? "(as_int(" : "(bitcast<i32>(");
                body += buf;
                body += '[';
                idx();
                body += " / 4u] << ((3u - ";
                idx();
                body += " % 4u) * 8u)) >> 24u)";
                break;
            case Type::f16:  // a half converts to float exactly
                open_read(n.param);
                put(n.a, tile);
                close_read(n.param);
                break;
            case Type::bf16:  // a bf16 is the top half of an f32
                body += (cl ? "as_float(((" : "bitcast<f32>(((");
                body += buf;
                body += '[';
                idx();
                body += " / 2u] >> ((";
                idx();
                body += " % 2u) * 16u)) & 0xffffu) << 16u)";
                break;
            default:
                body += buf;
                body += '[';
                put(n.a, tile);
                body += ']';
                break;
        }
    };

    // CUDA: four consecutive 32-bit elements of `buf` in one 16-byte load, `const <type> plgpu_v = *(const
    // <type>*)&buf[` up to the index. Each thread's chunk is several values long, so one scalar load of a warp would
    // touch a cache line per 4 threads. The index must be a multiple of the width.
    auto open_wide_load = [&](std::string_view type, std::string_view buf) {
        body += "const ";
        body += type;
        body += " plgpu_v = *(const ";
        body += type;
        body += "*)&";
        body += buf;
        body += '[';
    };
    // Append node id as spelled for one constant element k.
    auto put_at = [&](int id, unsigned k) {
        open_unrolled(1, 'e', k);
        put(id, true);
        close_elements();
    };
    // CUDA: the same for stores, 4 floats or 8 halves at a time. Returns false if that isn't possible: the caller
    // stores per element.
    auto emit_wide_store = [&](const Node& n) {
        const Type type = g.params[n.param].type;
        const int width = type == Type::f32 ? 4 : type == Type::f16 ? 8 : 0;
        if (!cu || n.c >= 0 || width == 0 || vec % width != 0) return false;
        const detail::Affine& a = affine[n.a];
        if (a.kind != 1 || a.offset_div % width != 0) return false;
        uses_pair = uses_pair || type == Type::f16;
        for (unsigned e = 0; e < elements(n.size); e += static_cast<unsigned>(width)) {
            indent();
            add(type == Type::f32 ? "*(float4*)&" : "*(uint4*)&", g.params[n.param].name, "[");
            put_at(n.a, e);
            body += type == Type::f32 ? "] = make_float4(" : "] = make_uint4(";
            for (unsigned q = 0; q < 4; ++q) {
                if (q > 0) body += ", ";
                if (type == Type::f32) {
                    put_at(n.b, e + q);
                    continue;
                }
                for (unsigned h = 0; h < 2; ++h) {
                    body += h == 0 ? "plgpu_pair(__float2half_rn(" : ", __float2half_rn(";
                    put_at(n.b, e + 2 * q + h);
                    body += ')';
                }
                body += ')';
            }
            body += ");\n";
        }
        return true;
    };
    // A blocked-layout tile load as whole u32 words per chunk of V positions: narrow types (bf16, int8, uint8, several
    // per word), or any type whose index is constant across the chunk (q4/q8 scales: one value). Returns false if the
    // index isn't contiguous (or contiguous / d) with alignment proven; the caller loads per element.
    auto emit_packed_load = [&](std::size_t i) {
        const Node& n = g.nodes[i];
        if (vec <= 1 || n.b >= 0 || n.type == Type::f16) return false;  // half: per element
        const detail::Affine& a = affine[n.a];
        if (a.kind == 0) return false;
        if (cu && n.type == Type::f32 && a.kind == 1 && vec % 4 == 0 && a.offset_div % 4 == 0) {
            ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type, .tile = true};
            indent();
            declare_array(static_cast<int>(i), "f32", elements(n.size));
            body += "  // 4 values per load\n";
            for (unsigned e = 0; e < elements(n.size); e += 4) {
                indent();
                body += "{ ";
                open_wide_load("float4", g.params[n.param].name);
                put_at(n.a, e);
                body += "];";
                for (unsigned q = 0; q < 4; ++q) {
                    body += ' ';
                    put(static_cast<int>(i), false);
                    body += '[';
                    body.append_uint(e + q);
                    body += "] = plgpu_v";
                    put_component(static_cast<int>(q));
                    body += ';';
                }
                body += " }\n";
            }
            return true;
        }
        if (!is_narrow(n.type) && !(a.kind == 2 && a.div >= vec)) return false;  // 32-bit: only one-value chunks gain
        const long long d = a.kind == 1 ? 1 : a.div;
        const int per_word = n.type == Type::bf16 ? 2 : is_narrow(n.type) ? 4 : 1;
        // The chunk's first position P is a multiple of m; the storage index of its first value is P / d.
        const long long base_div = a.kind == 1 ? a.offset_div : affine[a.base].offset_div;
        const long long m = base_div < vec ? base_div : vec;
        long long values = 0;
        if (d <= vec && vec % d == 0 && m % (d * per_word) == 0 && (vec / d) % per_word == 0) {
            values = vec / d;  // V / d distinct values, a whole number of aligned words
        } else if (d >= vec && d % vec == 0 && m % vec == 0) {
            values = 1;  // the whole chunk reads one value
        } else {
            return false;
        }
        ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type, .tile = true};
        const std::string_view buf = g.params[n.param].name;
        indent();
        declare_array(static_cast<int>(i), value_type(n.type), elements(n.size));
        body += values == 1 ? "  // one value per chunk of " : "  // whole words per chunk of ";
        body.append_uint(static_cast<unsigned>(vec));
        body += '\n';
        const unsigned chunks = elements(n.size) / static_cast<unsigned>(vec);
        const unsigned words = values == 1 ? 1 : static_cast<unsigned>(values / per_word);
        const bool wide = cu && (words == 2 || words == 4) && m % (d * per_word * words) == 0;
        for (unsigned c = 0; c < chunks; ++c) {
            indent();
            body += cl ? "{ const u32 plgpu_i = u32(" : "{ let plgpu_i = u32(";
            put_at(n.a, c * static_cast<unsigned>(vec));
            body += "); ";
            if (wide) {
                open_wide_load(words == 2 ? "uint2" : "uint4", buf);
                body += per_word == 2 ? "plgpu_i / 2u]; " : "plgpu_i / 4u]; ";
            }
            for (unsigned w = 0; w < words && !wide; ++w) {
                if (cl) {
                    body += "const ";
                    body += storage_type(n.type);
                    body += " plgpu_w";
                } else {
                    body += "let plgpu_w";
                }
                body.append_uint(w);
                body += " = ";
                body += buf;
                body += per_word == 1 ? "[plgpu_i" : per_word == 2 ? "[plgpu_i / 2u" : "[plgpu_i / 4u";
                if (w > 0) {
                    body += " + ";
                    body.append_uint(w);
                    body += 'u';
                }
                body += "]; ";
            }
            for (int e = 0; e < vec; ++e) {
                const long long v = values == 1 ? 0 : (a.kind == 1 ? e : e / d);
                put(static_cast<int>(i), false);
                body += '[';
                body.append_uint(c * static_cast<unsigned>(vec) + static_cast<unsigned>(e));
                body += "] = ";
                // The value's place in its word: a constant, or (one value per chunk) from the index itself.
                auto sub = [&] {
                    if (values == 1) {
                        body += per_word == 2 ? "(plgpu_i % 2u)" : "(plgpu_i % 4u)";
                    } else {
                        body.append_uint(static_cast<unsigned>(v % per_word));
                        body += 'u';
                    }
                };
                auto word = [&] {
                    if (wide) {
                        body += "plgpu_v";
                        put_component(static_cast<int>(v / per_word));
                        return;
                    }
                    body += "plgpu_w";
                    body.append_uint(values == 1 ? 0u : static_cast<unsigned>(v / per_word));
                };
                switch (n.type) {
                    case Type::u8:
                        body += "i32((";
                        word();
                        body += " >> (";
                        sub();
                        body += " * 8u)) & 0xffu)";
                        break;
                    case Type::i8:
                        body += (cl ? "(as_int(" : "(bitcast<i32>(");
                        word();
                        body += " << ((3u - ";
                        sub();
                        body += ") * 8u)) >> 24u)";
                        break;
                    case Type::bf16:
                        body += (cl ? "as_float(((" : "bitcast<f32>(((");
                        word();
                        body += " >> (";
                        sub();
                        body += " * 16u)) & 0xffffu) << 16u)";
                        break;
                    default:
                        word();
                        break;  // one 32-bit value per chunk
                }
                body += "; ";
            }
            body += "}\n";
        }
        return true;
    };

    // A read of a shared array's element. OpenCL: a plain read of the volatile array, after the barrier.
    auto put_shared_load = [&](const Node& n, bool tile) {
        if (!cl) body += "atomicLoad(&";
        put(n.d, false);
        body += '[';
        put_as(n.a, "u32", tile);
        body += cl ? "]" : "])";
    };
    // A masked load of node i: `if (mask) { v = <read>; } else { v = fill; }`, so a masked-off address is never read.
    auto put_masked = [&](std::size_t i, auto&& put_read) {
        const Node& n = g.nodes[i];
        const bool tile = arrayed(n);
        const int id = static_cast<int>(i);
        ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type, .tile = tile};
        indent();
        if (tile) {
            declare_array(id, value_type(n.type), elements(n.size));
            body += ' ';
            open_elements(n.size);
        } else if (cl) {
            body += value_type(n.type);
            body += ' ';
            put(id, false);
            body += "; ";
        } else {
            body += "var ";
            put(id, false);
            body += ": ";
            body += value_type(n.type);
            body += "; ";
        }
        body += "if (";
        put(n.b, tile);
        body += ") { ";
        put(id, tile);
        body += " = ";
        put_read();
        body += "; } else { ";
        put(id, tile);
        body += " = ";
        put_as(n.c, value_type(n.type), tile);
        body += "; }";
        if (tile) close_elements();
        body += '\n';
    };

    // A write at index n.a, around its statement: one per element of a tile; a scalar, the same in every thread, once
    // per program; only where the mask (n.c) holds.
    auto write_elements = [&](const Node& n, bool tile, auto&& put_statement) {
        indent();
        if (tile) open_elements(n.size);
        const bool one_thread = !tile && threads > 0, guarded = one_thread || n.c >= 0;
        if (one_thread) uses_tid = true;
        if (guarded) {
            body += "if (";
            if (one_thread) body += "tid == 0u";
            if (one_thread && n.c >= 0) body += " && ";
            if (n.c >= 0) put(n.c, tile);
            body += ") { ";
        }
        put_statement();
        if (guarded) body += " }";
        if (tile) close_elements();
        body += '\n';
    };
    // A reduction's partial: fold this thread's elements of tile `a` into scalar i. kind: 0 sum, 1 max, 2 min.
    auto accumulate = [&](int i, int a, int kind) {
        indent();
        open_elements(g.nodes[a].size);
        put(i, false);
        if (kind != 0) {
            body += kind == 1 ? " = max(" : " = min(";
            put(i, false);
            body += ", ";
            put(a, true);
            body += ");";
        } else {
            body += " += ";
            put(a, true);
            body += ';';
        }
        close_elements();
        body += '\n';
    };

    auto declare_block = [&](std::size_t i) {
        const Node& n = g.nodes[i];
        if (!plan.split(n).ok)
            detail::trace_error("plgpu: this 2-D tile can't be split evenly over the program's threads (WGSL)");
        // Rows mode: the block is also a rows tile, read by elementwise code as vK[e] (the same element mapping).
        ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type, .tile = rows_mode};
        indent();
        declare_array(static_cast<int>(i), "f32", elements(n.size));
        body += '\n';
    };
    auto open_block = [&](const Node& n) { open_unrolled(elements(n.size), 'f'); };
    // `vD[f] = vS[f];` over a register block.
    auto copy_block = [&](int to, int from) {
        indent();
        open_block(g.nodes[to]);
        put(to, false);
        body += "[f] = ";
        put(from, false);
        body += "[f];";
        close_elements();
        body += '\n';
    };
    auto put_block_origin = [&](const Node& n, bool row) {
        const detail::TileSplit s = plan.split(n);
        body += row ? "(tid / " : plan.tensor ? "(tid / 32u % " : "(tid % ";
        body.append_uint(static_cast<unsigned>(row && plan.tensor ? 32 * s.across : s.across));
        body += "u) * ";
        body.append_uint(static_cast<unsigned>(row ? s.rows : s.cols));
        body += 'u';
    };

    // Four elements of block n's buffer as one vec4, then `;\n`: from index plgpu_i<block>, consecutive or (strided)
    // one memory row, n.c, apart.
    auto put_vec4_read = [&](const Node& n, int block, bool strided) {
        body += cu ? "make_float4(" : cl ? "(float4)(" : "vec4<f32>(";
        for (int e = 0; e < 4; ++e) {
            if (e > 0) body += ", ";
            open_read(n.param);
            body += "plgpu_i";
            body.append_uint(static_cast<unsigned>(block));
            if (e > 0) body += " + ";
            if (e > 0 && !(strided && e == 1)) {
                body.append_uint(static_cast<unsigned>(e));
                body += strided ? "u * " : "u";
            }
            if (e > 0 && strided) put_as(n.c, "u32", false);
            close_read(n.param);
        }
        body += ");\n";
    };

    auto whole = [&](const Node& n) { return divisors[n.b] % 8 == 0 && divisors[n.c] % 8 == 0; };
    std::vector<std::size_t> pending_staging;
    auto flush_staging = [&] {
        if (pending_staging.empty()) return;
        if (staged_read) barrier();
        uses_tid = true;
        for (std::size_t first = 0; first < pending_staging.size();) {
            std::size_t last = first + 1;
            // One loop per run of blocks with the same number of staged elements (vec4s count as one).
            auto count = [&](std::size_t id) {
                return g.nodes[id].size / (staged[id] == Staged::scalar ? 1 : staged[id] == Staged::tensor ? 8 : 4);
            };
            while (last < pending_staging.size() && count(pending_staging[last]) == count(pending_staging[first])) {
                ++last;
            }
            for (std::size_t p = first; p < last; ++p) {
                const Node& n = g.nodes[pending_staging[p]];
                if (staged[pending_staging[p]] != Staged::tensor || whole(n)) continue;
                indent();
                let("bool", "plgpu_whole", ref[pending_staging[p]].index);
                body += "plgpu_whole(&";
                body += g.params[static_cast<std::size_t>(n.param)].name;
                body += '[';
                put_as(n.b, "u32", false);
                body += "], ";
                put_as(n.c, "u32", false);
                body += ");\n";
            }
            indent();
            body += cl ? "for (u32 si = tid; si < " : "for (var si = tid; si < ";
            body.append_uint(static_cast<unsigned>(count(pending_staging[first])));
            body += "u; si += ";
            body.append_uint(static_cast<unsigned>(threads));
            body += "u) {\n";
            ++depth;
            for (std::size_t p = first; p < last; ++p) {
                const std::size_t id = pending_staging[p];
                const Node& n = g.nodes[id];
                if (staged[id] == Staged::tensor) {
                    // Step si copies 8 halves along k: memory row a + si / (K/8), columns b + 8 (si % (K/8)) .. + 7.
                    const int k = n.imm_i != 0 ? n.size / n.cols : n.cols;
                    indent();
                    body += "plgpu_copy8(&";
                    put(static_cast<int>(id), false);
                    add("[(si % ", k / 8, "u * ", n.size / k, "u + si / ", k / 8, "u) * 8u], &",
                        g.params[static_cast<std::size_t>(n.param)].name, "[(");
                    put_as(n.a, "u32", false);
                    add(" + si / ", k / 8, "u) * ");
                    put_as(n.c, "u32", false);
                    body += " + ";
                    put_as(n.b, "u32", false);
                    add(" + si % ", k / 8, "u * 8u], ");
                    if (whole(n)) {
                        body += "true);\n";
                    } else {
                        add("plgpu_whole", ref[id].index, ");\n");
                    }
                    continue;
                }
                if (staged[id] == Staged::vec_memory) {
                    // Vector si: memory row a + si / (R/4), columns b + 4 (si % (R/4)) .. + 3; padded row stride.
                    const unsigned q = static_cast<unsigned>(n.size / n.cols / 4);
                    indent();
                    let("u32", "plgpu_i", static_cast<int>(p - first));
                    body += '(';
                    put_as(n.a, "u32", false);
                    body += " + si / ";
                    body.append_uint(q);
                    body += "u) * ";
                    put_as(n.c, "u32", false);
                    body += " + ";
                    put_as(n.b, "u32", false);
                    body += " + si % ";
                    body.append_uint(q);
                    body += "u * 4u;\n";
                    indent();
                    put(static_cast<int>(id), false);
                    body += "[si / ";
                    body.append_uint(q);
                    body += "u * ";
                    body.append_uint(q + 1);
                    body += "u + si % ";
                    body.append_uint(q);
                    body += "u] = ";
                    put_vec4_read(n, static_cast<int>(p - first), /*strided=*/false);
                    continue;
                }
                if (staged[id] == Staged::vec_rows) {
                    // Vector si holds elements 4 si .. 4 si + 3 of one row. Plain: 4 consecutive addresses.
                    // Transposed (element (r, c) from memory row c): 4 memory rows, ld apart.
                    const bool t = n.imm_i != 0;
                    indent();
                    let("u32", "plgpu_i", static_cast<int>(p - first));
                    body += '(';
                    put_as(n.a, "u32", false);
                    body += t ? " + si * 4u % " : " + si * 4u / ";
                    body.append_uint(static_cast<unsigned>(n.cols));
                    body += "u) * ";
                    put_as(n.c, "u32", false);
                    body += " + ";
                    put_as(n.b, "u32", false);
                    body += t ? " + si * 4u / " : " + si * 4u % ";
                    body.append_uint(static_cast<unsigned>(n.cols));
                    body += "u;\n";
                    indent();
                    put(static_cast<int>(id), false);
                    body += "[si] = ";
                    put_vec4_read(n, static_cast<int>(p - first), t);
                    continue;
                }
                if (n.d >= 0) {
                    // Masked: memory coordinates as signed ints, checked against the bounds [row_lo, row_hi) x [col_lo,
                    // col_hi); outside them the element is the fill. An if, not a select, so an out-of-bounds address
                    // is never read.
                    const Node& bb = g.nodes[static_cast<std::size_t>(n.d)];
                    const bool t = n.imm_i != 0;
                    Node fill{};
                    fill.type = Type::f32;
                    fill.imm_f = n.imm_f;
                    indent();
                    body += cl ? "{ const i32 plgpu_r = " : "{ let plgpu_r = ";
                    put_as(n.a, "i32", false);
                    body += t ? " + i32(si % " : " + i32(si / ";
                    body.append_uint(static_cast<unsigned>(n.cols));
                    body += cl ? "u); const i32 plgpu_c = " : "u); let plgpu_c = ";
                    put_as(n.b, "i32", false);
                    body += t ? " + i32(si / " : " + i32(si % ";
                    body.append_uint(static_cast<unsigned>(n.cols));
                    body += "u);\n";
                    indent();
                    body += "  if (plgpu_r >= ";
                    put_as(bb.a, "i32", false);
                    body += " && plgpu_r < ";
                    put_as(bb.b, "i32", false);
                    if (bb.c >= 0) {  // a block may bound its rows only
                        body += " && plgpu_c >= ";
                        put_as(bb.c, "i32", false);
                        body += " && plgpu_c < ";
                        put_as(bb.d, "i32", false);
                    }
                    body += ") { ";
                    put(static_cast<int>(id), false);
                    body += "[si] = ";
                    open_read(n.param);
                    body += "u32(plgpu_r) * ";
                    put_as(n.c, "u32", false);
                    body += " + u32(plgpu_c)";
                    close_read(n.param);
                    body += "; } else { ";
                    put(static_cast<int>(id), false);
                    body += "[si] = ";
                    body += literal(fill, cl);
                    body += "; } }\n";
                    continue;
                }
                indent();
                put(static_cast<int>(id), false);
                body += "[si] = ";
                open_read(n.param);
                const bool t = n.imm_i != 0;  // transposed: element (r, c) comes from row c, column r
                body += "(";
                put_as(n.a, "u32", false);
                body += t ? " + si % " : " + si / ";
                body.append_uint(static_cast<unsigned>(n.cols));
                body += "u) * ";
                put_as(n.c, "u32", false);
                body += " + ";
                put_as(n.b, "u32", false);
                body += t ? " + si / " : " + si % ";
                body.append_uint(static_cast<unsigned>(n.cols));
                body += 'u';
                close_read(n.param);
                body += ";\n";
            }
            close_brace();
            first = last;
        }
        pending_staging.clear();
        staged_written = true;
    };

    const std::vector<bool> skip = host_only(g);  // require nodes and what only they use

    // OpenCL has no subgroups, so every reduction is a round trip through local memory with barriers; CUDA's shuffles
    // are cheaper, but not free.
    const detail::DeferredSums deferred = detail::defer_sums(g, skip, cl);

    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& n = g.nodes[i];
        if (skip[i] || (deferred.replaced[i] && n.op != Op::reduce_sum)) continue;
        const bool tile = arrayed(n);
        if (n.op != Op::load_block && n.op != Op::constant && n.op != Op::param && n.op != Op::program_id &&
            n.op != Op::global_id && n.op != Op::block_bounds) {
            flush_staging();
        }
        switch (n.op) {
            case Op::constant: {
                if (n.type != Type::f32) {
                    ref[i] = {.kind = Ref::int_literal, .type = n.type, .imm = n.imm_i};
                    break;
                }
                ref[i] = {.kind = Ref::float_literal,
                          .index = detail::intern_float(floats, n, [&](const Node& c) { return literal(c, cl); }),
                          .type = Type::f32};
                break;
            }
            case Op::param:
                ref[i] = {.kind = Ref::param, .index = n.param, .type = n.type};
                break;
            case Op::global_id:
                ref[i] = {.kind = Ref::gid, .type = Type::u32};
                uses_gid = true;
                break;
            case Op::program_id:
                ref[i] = {.kind = Ref::program, .index = static_cast<int>(n.imm_i), .type = Type::u32};
                uses_program = true;
                break;
            case Op::arange:
                ref[i] = {.kind = Ref::arange, .type = Type::u32};
                uses_tid = true;
                break;
            case Op::full:
                if (!is_2d(n) || n.cols == 1) {  // a broadcast scalar (1-D tiles, column vectors)
                    ref[i] = ref[n.a];
                    break;
                }
                declare_block(i);
                indent();
                open_block(n);
                put(static_cast<int>(i), false);
                body += "[f] = ";
                put_as(n.a, "f32", false);
                body += ';';
                close_elements();
                body += '\n';
                break;
            case Op::load:
                if (n.b >= 0) {  // masked: only load where the mask is true
                    put_masked(i, [&] { put_load(n, tile); });
                    break;
                }
                if (tile && !is_2d(n) && emit_packed_load(i)) break;
                if (word_group[i] == static_cast<int>(i)) {  // the group's words, before its first load
                    const NarrowAt at = narrow_at(n);
                    const int words = group_words[i];
                    for (int v = 0; v * 4 < words; ++v) {
                        const std::string_view type = words == 2 ? "uint2" : "uint4";
                        indent();
                        add("const ", type, " plgpu_w", i, "_", v, " = *(const ", type, "*)&", g.params[n.param].name,
                            "[");
                        put_as(at.base, "u32", false);
                        add(" / ", at.per_word, "u + ", v * 4, "u];\n");
                    }
                }
                define(i);
                put_load(n, tile);
                close_define(n);
                break;
            case Op::store: {
                if (is_narrow(g.params[n.param].type)) {
                    detail::trace_error("plgpu: the WGSL backend can't store to 8- or 16-bit buffers");
                }
                if (tile && emit_wide_store(n)) break;
                write_elements(n, tile, [&] {
                    put_store(
                        n.param, [&] { put(n.a, tile); },
                        [&] { put_as(n.b, value_type(g.params[n.param].type), tile); });
                });
                break;
            }
            case Op::neg:
            case Op::exp:
            case Op::rsqrt:
            case Op::sqrt:
            case Op::log:
            case Op::tanh:
            case Op::abs:
                define(i);
                body += n.op == Op::neg ? "-"
                        // OpenCL: native_exp, as Metal's fast math does (1.8x on decode_values)
                        : n.op == Op::exp   ? (cu   ? "expf("
                                               : cl ? "native_exp("
                                                    : "exp(")
                        : n.op == Op::rsqrt ? (cu   ? "rsqrtf("
                                               : cl ? "rsqrt("
                                                    : "inverseSqrt(")
                        : n.op == Op::sqrt  ? (cu ? "sqrtf(" : "sqrt(")
                        : n.op == Op::log   ? (cu ? "logf(" : "log(")
                        : n.op == Op::tanh  ? (cu   ? "tanhf("
                                               : cl ? "tanh("
                                                    // Metal's own, which naga and Chrome may call, is wrong past 40; 20
                                                    // already gives 1
                                                    : "tanh(clamp(")
                                            : (cu   ? "fabsf("
                                               : cl ? "fabs("
                                                    : "abs(");
                put_as(n.a, value_type(n.type), tile);
                if (n.op == Op::tanh && !cl) body += ", -20.0f, 20.0f)";
                if (n.op != Op::neg) body += ')';
                close_define(n);
                break;
            case Op::cast:
                define(i);
                // To half: the value stays f32, rounded to the nearest half as MSL's conversion does.
                if (n.type == Type::f16 && g.nodes[static_cast<std::size_t>(n.a)].type != Type::f16) {
                    if (!cl) {
                        detail::trace_error(
                            "plgpu: plgpu::half values need the Metal, OpenCL or CUDA backend (WGSL support isn't "
                            "written)");
                    }
                    uses_round_half = true;
                    body += cu ? "__half2float(__float2half_rn(" : "plgpu_round_half(";
                    put_as(n.a, "f32", tile);
                    body += cu ? "))" : ")";
                } else {
                    put_as(n.a, value_type(n.type), tile);
                }
                close_define(n);
                break;
            case Op::shl:
            case Op::shr:
                define(i);
                put_as(n.a, value_type(n.type), tile);
                body += detail::binary_operator(n.op);
                put_as(n.b, "u32", tile);  // WGSL shift amounts are u32
                close_define(n);
                break;
            case Op::lt:
            case Op::le:
            case Op::gt:
            case Op::ge:
            case Op::eq:
            case Op::ne: {
                // Compare in the operands' common type (C++'s usual arithmetic conversions).
                const std::string_view t = value_type(detail::promote(g.nodes[n.a].type, g.nodes[n.b].type));
                define(i);
                put_as(n.a, t, tile);
                body += detail::binary_operator(n.op);
                put_as(n.b, t, tile);
                close_define(n);
                break;
            }
            case Op::bit_and:
            case Op::bit_or:
            case Op::bit_xor:
                if (n.type == Type::b1) {  // two masks
                    define(i);
                    put(n.a, tile);
                    body += n.op == Op::bit_and ? " && " : n.op == Op::bit_or ? " || " : " != ";
                    put(n.b, tile);
                    close_define(n);
                    break;
                }
                if (n.op == Op::bit_and && arrayed(n)) {  // an index's known low bits, per element
                    long long c = constant_residue(n.a, n.b);
                    if (c < 0) c = constant_residue(n.b, n.a);
                    if (c >= 0) {
                        define(i);
                        body += value_type(n.type);
                        body += "(\x02u & ";
                        body.append_uint(static_cast<unsigned>(c));
                        body += "u)";
                        close_define(n);
                        break;
                    }
                }
                [[fallthrough]];
            case Op::add:
            case Op::sub:
            case Op::mul:
            case Op::div:
            case Op::mod:
                define(i);
                put_as(n.a, value_type(n.type), tile);
                body += detail::binary_operator(n.op);
                put_as(n.b, value_type(n.type), tile);
                close_define(n);
                break;
            case Op::max:
            case Op::min:
                define(i);
                body += n.op == Op::max ? "max(" : "min(";
                put_as(n.a, value_type(n.type), tile);
                body += ", ";
                put_as(n.b, value_type(n.type), tile);
                body += ')';
                close_define(n);
                break;
            case Op::select:
                define(i);
                if (cl) {  // OpenCL's select() wants an integer condition (§6.12.6): a conditional expression instead
                    body += '(';
                    put(n.a, tile);
                    body += " ? ";
                    put_as(n.b, value_type(n.type), tile);
                    body += " : ";
                    put_as(n.c, value_type(n.type), tile);
                    body += ')';
                    close_define(n);
                    break;
                }
                body += "select(";
                put_as(n.c, value_type(n.type), tile);
                body += ", ";
                put_as(n.b, value_type(n.type), tile);
                body += ", ";
                put(n.a, tile);
                body += ')';
                close_define(n);
                break;
            case Op::reduce_sum:
            case Op::reduce_max:
            case Op::reduce_min: {
                const int kind = n.op == Op::reduce_sum ? 0 : n.op == Op::reduce_max ? 1 : 2;
                const int ty = type_index(n.type);
                if (deferred.replaced[i]) {
                    // This step's sum in its own local, then one add to the partial declared with the carry: adding
                    // the elements straight into the partial chains every add through the loop.
                    const Ref partial = ref[i];
                    define(i, /*mutable_scalar=*/true);
                    body += kIdentityCl[kind][ty];
                    body += ";\n";
                    accumulate(static_cast<int>(i), n.a, kind);
                    const Ref step = ref[i];
                    indent();
                    ref[i] = partial;
                    put(static_cast<int>(i), false);
                    body += " += ";
                    ref[i] = step;
                    put(static_cast<int>(i), false);
                    body += ";\n";
                    ref[i] = partial;
                    break;
                }
                uses_reduce[kind][ty] = true;
                uses_tid = true;
                define(i, /*mutable_scalar=*/true);
                body += cl ? kIdentityCl[kind][ty] : kIdentity[kind][ty];
                body += ";\n";
                accumulate(static_cast<int>(i), n.a, kind);
                indent();
                put(static_cast<int>(i), false);
                body += " = plgpu_";
                body += kReduceNames[kind];
                body += kTypeSuffix[ty];
                body += '(';
                put(static_cast<int>(i), false);
                body += cl ? ", tid, plgpu_scratch);\n" : ", tid);\n";
                break;
            }
            case Op::reduce_argmax: {
                // This thread's best (value, position), the first on ties since positions grow with the element; then
                // the helper combines across the workgroup and leaves the value in a private variable.
                const Node& a = g.nodes[n.a];
                const int ty = type_index(a.type);
                uses_argmax[ty] = true;
                uses_tid = true;
                companion[i] = next_local++;
                ref[i] = {.kind = Ref::local, .index = next_local++, .type = Type::u32};
                const std::string best = "v" + detail::format_int(companion[i]);
                indent();
                open_unrolled(1, 'e', 0);
                if (cl) {
                    body += kTypeNames[ty];
                    body += ' ';
                    body += best;
                    body += " = ";
                    put(n.a, true);
                    body += "; u32 ";
                    put(static_cast<int>(i), false);
                    body += " = ";
                } else {
                    body += "var ";
                    body += best;
                    body += ": ";
                    body += kTypeNames[ty];
                    body += " = ";
                    put(n.a, true);
                    body += "; var ";
                    put(static_cast<int>(i), false);
                    body += ": u32 = ";
                }
                put_position();
                body += ';';
                close_elements();
                body += '\n';
                if (elements(a.size) > 1) {
                    indent();
                    open_unrolled(elements(a.size) - 1, 'e', 1);
                    body += "if (";
                    put(n.a, true);
                    body += " > ";
                    body += best;
                    body += ") { ";
                    body += best;
                    body += " = ";
                    put(n.a, true);
                    body += "; ";
                    put(static_cast<int>(i), false);
                    body += " = ";
                    put_position();
                    body += "; }";
                    close_elements();
                    body += '\n';
                }
                indent();
                put(static_cast<int>(i), false);
                body += " = plgpu_argmax";
                body += kTypeSuffix[ty];
                body += '(';
                body += best;
                body += ", ";
                put(static_cast<int>(i), false);
                body += ", tid";
                if (cl) {
                    body += ", plgpu_scratch, plgpu_scratch_i, &plgpu_argmax_best";
                    body += kTypeSuffix[ty];
                }
                body += "); ";
                body += best;
                body += " = plgpu_argmax_best";
                body += kTypeSuffix[ty];
                body += ";\n";
                break;
            }
            case Op::argmax_value:
                define(i);
                body += 'v';
                body.append_uint(static_cast<unsigned>(companion[n.a]));
                close_define(n);
                break;
            case Op::scan_sum: {
                // Each thread scans its chunks (V contiguous positions in the blocked layout, else single elements),
                // then a helper scans the chunk totals across the workgroup, row by row.
                const Node& a = g.nodes[n.a];
                const int ty = type_index(n.type);
                const unsigned e_count = elements(a.size);
                const unsigned w = static_cast<unsigned>(vec);
                const int c_count = static_cast<int>(e_count / w);
                bool known = false;
                for (const auto& [t2, c2] : scans) known = known || (t2 == ty && c2 == c_count);
                if (!known) scans.push_back({ty, c_count});
                uses_tid = true;
                ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type, .tile = true};
                indent();
                declare_array(static_cast<int>(i), kTypeNames[ty], e_count);
                body += '\n';
                indent();
                body += "{  // cumsum\n";
                ++depth;
                indent();
                if (cl) {
                    body += kTypeNames[ty];
                    body += " plgpu_tot[";
                    body.append_uint(static_cast<unsigned>(c_count));
                    body += "];\n";
                    indent();
                    body += kTypeNames[ty];
                    body += " plgpu_acc;\n";
                } else {
                    body += "var plgpu_tot: array<";
                    body += kTypeNames[ty];
                    body += ", ";
                    body.append_uint(static_cast<unsigned>(c_count));
                    body += ">;\n";
                    indent();
                    body += "var plgpu_acc: ";
                    body += kTypeNames[ty];
                    body += ";\n";
                }
                for (unsigned k = 0; k < e_count; ++k) {
                    indent();
                    open_unrolled(1, 'e', k);
                    body += k % w == 0 ? "plgpu_acc = " : "plgpu_acc += ";
                    put(n.a, true);
                    body += "; ";
                    put(static_cast<int>(i), true);
                    body += " = plgpu_acc;";
                    if (k % w == w - 1) body += " plgpu_tot[\x01u] = plgpu_acc;";
                    close_elements();
                    body += '\n';
                }
                indent();
                if (cl) {  // C functions can't return arrays: the offsets come back through a pointer
                    body += kTypeNames[ty];
                    body += " plgpu_off[";
                    body.append_uint(static_cast<unsigned>(c_count));
                    body += "]; plgpu_scan";
                    body += kTypeSuffix[ty];
                    body += '_';
                    body.append_uint(static_cast<unsigned>(c_count));
                    body += "(plgpu_tot, plgpu_off, tid, plgpu_scan_wg";
                    body += kTypeSuffix[ty];
                    body += '_';
                    body.append_uint(static_cast<unsigned>(c_count));
                    body += ");\n";
                } else {
                    body += "let plgpu_off = plgpu_scan";
                    body += kTypeSuffix[ty];
                    body += '_';
                    body.append_uint(static_cast<unsigned>(c_count));
                    body += "(plgpu_tot, tid);\n";
                }
                indent();
                open_elements(a.size);
                put(static_cast<int>(i), true);
                body += " += plgpu_off[\x01u];";
                close_elements();
                body += '\n';
                close_brace();
                break;
            }
            case Op::sort:
            case Op::sort_kv:
            case Op::permute: {
                // Through workgroup memory, as in the MSL emitter. A sort is a bitonic network over the tile padded to
                // a power of two P, keys stored as order-preserving u32 bits; sort_kv carries positions (ties,
                // stability) and values along. Element statements are unrolled.
                const Node& a = g.nodes[n.a];
                const bool kv = n.op == Op::sort_kv;
                const unsigned count = static_cast<unsigned>(a.size), e_count = elements(a.size);
                const unsigned p2 = std::bit_ceil(count);
                uses_tid = true;
                auto array_name = [&](int index) { return "v" + detail::format_int(index); };
                auto workgroup = [&](std::string_view type, unsigned size, std::string_view what) {
                    const int index = next_local++;
                    declare_workgroup(index, type, type, size);
                    module_vars += "  // ";
                    module_vars += what;
                    module_vars += '\n';
                    workgroup_bytes += static_cast<int>(size) * 4;
                    return array_name(index);
                };
                auto pick = [&](std::string_view cond, std::string_view t, std::string_view f) {  // cond ? t : f
                    if (cl) {
                        body += '(';
                        body += cond;
                        body += " ? ";
                        body += t;
                        body += " : ";
                        body += f;
                        body += ')';
                    } else {
                        body += "select(";
                        body += f;
                        body += ", ";
                        body += t;
                        body += ", ";
                        body += cond;
                        body += ')';
                    }
                };
                ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type, .tile = true};
                indent();
                declare_array(static_cast<int>(i), kTypeNames[type_index(n.type)], e_count);
                body += '\n';
                if (kv) {
                    companion[i] = next_local++;
                    indent();
                    const Ref keep = ref[i];
                    ref[i].index = companion[i];
                    declare_array(static_cast<int>(i), kTypeNames[type_index(g.nodes[n.b].type)], e_count);
                    ref[i] = keep;
                    body += '\n';
                }
                const std::string nm = detail::format_uint(count - 1) + "u";
                if (n.op == Op::permute) {
                    const std::string arr = workgroup(kTypeNames[type_index(n.type)], count, "permute: the tile");
                    indent();
                    open_elements(a.size);
                    body += arr;
                    body += '[';
                    put_position();
                    body += "] = ";
                    put(n.a, true);
                    body += ';';
                    close_elements();
                    body += '\n';
                    barrier();
                    indent();
                    open_elements(a.size);
                    put(static_cast<int>(i), true);
                    body += " = ";
                    body += arr;
                    body += "[min(u32(";
                    put(n.b, true);
                    body += "), ";
                    body += nm;
                    body += ")];";
                    close_elements();
                    body += '\n';
                    barrier();  // free for the next use
                    break;
                }
                const int kt = type_index(n.type);  // 0 f32, 1 i32, 2 u32
                const bool desc = n.imm_i != 0;
                // sort_kv sorts (key, position) pairs; values follow through the positions afterwards (8 bytes per
                // element instead of 12, as in the MSL emitter).
                const bool values_are_positions = kv && g.nodes[n.b].op == Op::arange;
                const std::string keys = workgroup("u32", p2, "sort: keys as order-preserving bits");
                const std::string pos = kv ? workgroup("u32", p2, "sort: original positions (ties, values)") : "";
                indent();
                open_elements(a.size);
                body += "{ ";
                let("u32", "plgpu_p");
                put_position();
                body += "; ";
                let("u32", "plgpu_u");
                body += kt == 0 ? (cl ? "as_uint(" : "bitcast<u32>(") : kt == 1 ? "u32(" : "(";
                put(n.a, true);
                body += "); ";
                body += keys;
                body += "[plgpu_p] = ";
                if (kt == 0) {
                    body += "plgpu_u ^ ";
                    pick("(plgpu_u >> 31u) != 0u", "0xffffffffu", "0x80000000u");
                } else {
                    body += kt == 1 ? "plgpu_u ^ 0x80000000u" : "plgpu_u";
                }
                body += ';';
                if (kv) body += " " + pos + "[plgpu_p] = plgpu_p;";
                body += " }";
                close_elements();
                body += '\n';
                detail::emit_sort_network(body, depth,
                                          {.threads = static_cast<unsigned>(threads),
                                           .count = count,
                                           .p2 = p2,
                                           .kv = kv,
                                           .desc = desc,
                                           .shuffles = cu,
                                           .cuda = cu,
                                           .let = cl ? "const u32 " : "let ",
                                           .var = cl ? "u32 " : "var "},
                                          keys, pos, indent, barrier);
                const std::string vals = kv ? "v" + detail::format_int(companion[i]) : std::string();
                const std::string src = "plgpu_src" + detail::format_int(static_cast<long long>(i));
                const bool gather = kv && !values_are_positions;
                const std::string_view vt = kv ? kTypeNames[type_index(g.nodes[n.b].type)] : "";
                if (gather) {
                    indent();
                    body += cl ? "u32 " + src + "[" + detail::format_uint(e_count) + "];\n"
                               : "var " + src + ": array<u32, " + detail::format_uint(e_count) + ">;\n";
                }
                indent();
                open_elements(a.size);
                body += "{ ";
                let("u32", "plgpu_p");
                put_position();
                body += "; ";
                let("u32", "plgpu_u");
                body += keys;
                body += "[plgpu_p]; ";
                put(static_cast<int>(i), true);
                body += " = ";
                if (kt == 0) {
                    body += cl ? "as_float(plgpu_u ^ " : "bitcast<f32>(plgpu_u ^ ";
                    pick("(plgpu_u >> 31u) != 0u", "0x80000000u", "0xffffffffu");
                    body += ')';
                } else {
                    body += kt == 1 ? "i32(plgpu_u ^ 0x80000000u)" : "plgpu_u";
                }
                body += ';';
                if (values_are_positions) body += " " + vals + "[e] = " + pos + "[plgpu_p];";
                if (gather) body += " " + src + "[e] = " + pos + "[plgpu_p];";
                body += " }";
                close_elements();
                body += '\n';
                if (gather) {  // each value to its original position, then gathered
                    barrier();
                    indent();
                    open_elements(a.size);
                    body += keys + "[";
                    put_position();
                    body += "] = ";
                    body += !cl ? "bitcast<u32>(" : vt == "f32" ? "as_uint(" : "u32(";
                    put(n.b, true);
                    body += ");";
                    close_elements();
                    body += "  // the values, by original position\n";
                    barrier();
                    indent();
                    open_elements(a.size);
                    body += vals + "[e] = ";
                    if (!cl) {
                        body += "bitcast<";
                        body += vt;
                        body += ">(";
                    } else {
                        body += vt == "f32" ? "as_float(" : vt == "i32" ? "i32(" : "(";
                    }
                    body += keys + "[" + src + "[e]]);";
                    close_elements();
                    body += '\n';
                }
                barrier();  // free for the next use
                break;
            }
            case Op::sort_kv_value:
                ref[i] = {.kind = Ref::local, .index = companion[n.a], .type = n.type, .tile = true};
                break;
            case Op::element: {
                // Element k is in one thread (cyclic: thread k % T, element k / T; blocked: chunk k / V is thread
                // (k / V) % T's chunk (k / V) / T); it publishes it through workgroup memory.
                const auto [owner, e] = detail::element_home(n.imm_i, threads, vec);
                const int ty = type_index(n.type);
                uses_pick[ty] = true;
                uses_tid = true;
                indent();
                body += "if (tid == ";
                body.append_uint(static_cast<unsigned long long>(owner));
                body += "u) { plgpu_pick";
                body += kTypeSuffix[ty];
                body += " = ";
                put_at(n.a, static_cast<unsigned>(e));
                body += "; }  // the thread holding element ";
                body.append_int(n.imm_i);
                body += '\n';
                barrier();
                define(i);
                body += "plgpu_pick";
                body += kTypeSuffix[ty];
                close_define(n);
                barrier();  // free for the next read
                break;
            }
            case Op::atomic_add: {
                // AtomicAdd per element; float has no WGSL atomics, so it's a compare-exchange loop on the bits. A
                // scalar index adds once per program.
                const Type bt = g.params[n.param].type;
                const std::string_view buf = g.params[n.param].name;
                write_elements(n, tile, [&] {
                    if (cu && bt == Type::f32) {  // CUDA has float atomicAdd (Programming Guide, "atomicAdd()")
                        body += "atomicAdd(&";
                        body += buf;
                        body += '[';
                        put_as(n.a, "u32", tile);
                        body += "], ";
                        put_as(n.b, "f32", tile);
                        body += ");";
                    } else if (cl && bt == Type::f32) {  // OpenCL C 1.2 §6.12.11: atomic_cmpxchg returns the old value
                        body += "{ u32 plgpu_old; do { plgpu_old = ";
                        body += buf;
                        body += '[';
                        put_as(n.a, "u32", tile);
                        body += "]; } while (atomic_cmpxchg(&";
                        body += buf;
                        body += '[';
                        put_as(n.a, "u32", tile);
                        body += "], plgpu_old, as_uint(as_float(plgpu_old) + ";
                        put_as(n.b, "f32", tile);
                        body += ")) != plgpu_old); }";
                    } else if (bt == Type::f32) {
                        body += "loop { let plgpu_old = atomicLoad(&";
                        body += buf;
                        body += '[';
                        put_as(n.a, "u32", tile);
                        body += "]); if (atomicCompareExchangeWeak(&";
                        body += buf;
                        body += '[';
                        put_as(n.a, "u32", tile);
                        body += "], plgpu_old, bitcast<u32>(bitcast<f32>(plgpu_old) + ";
                        put_as(n.b, "f32", tile);
                        body += ")).exchanged) { break; } }";
                    } else {
                        body += cl && !cu ? "atomic_add(&" : "atomicAdd(&";
                        body += buf;
                        body += '[';
                        put_as(n.a, "u32", tile);
                        body += "], ";
                        put_as(n.b, value_type(bt), tile);
                        body += ");";
                    }
                });
                break;
            }
            case Op::lnot:
                define(i);
                body += '!';
                put(n.a, tile);
                close_define(n);
                break;
            case Op::block_bounds:
                break;  // read by its load_block's staging copy
            case Op::stage_begin: {
                // One loop over the grid's elements; the body is emitted inside it and stage_end writes element si.
                // Staged row-major in tile order (as scalar staged blocks are): a transposed stage's grid is C x R, so
                // its element si goes to tile row si % R, column si / R.
                const std::size_t end = static_cast<std::size_t>(stages.end[i]);
                const Node& e = g.nodes[end];
                ref[end] = {.kind = Ref::local, .index = next_local++, .type = e.type};
                const bool strips = staged[end] == Staged::tensor;
                declare_workgroup(ref[end].index, value_type(e.type),
                                  strips ? std::string_view("__align__(16) __half") : value_type(e.type),
                                  static_cast<unsigned>(e.size));
                module_vars += strips ? "  // a computed block (its transpose in strips 8 wide)\n"
                                      : "  // a computed block (row-major)\n";
                workgroup_bytes += e.size * (strips ? 2 : 4);
                if (staged_read) barrier();
                uses_tid = true;
                const int step = stages.step[i];  // elements si .. si + step - 1 per step
                indent();
                body += cl ? "for (u32 si = tid" : "for (var si = tid";
                if (step > 1) {
                    body += " * ";
                    body.append_uint(static_cast<unsigned>(step));
                    body += 'u';
                }
                body += "; si < ";
                body.append_uint(static_cast<unsigned>(e.size));
                body += "u; si += ";
                body.append_uint(static_cast<unsigned>(threads * step));
                body += step > 1 ? "u) {  // several contiguous elements of a computed block per step\n"
                                 : "u) {  // one element of a computed block per step\n";
                ++depth;
                break;
            }
            case Op::stage_index: {
                const Node& e = g.nodes[static_cast<std::size_t>(stages.end[static_cast<std::size_t>(n.a)])];
                const int width = e.imm_i ? e.size / e.cols : e.cols;  // the grid's columns
                define(i);
                body += n.imm_i == 0 ? "si / " : "si % ";
                body.append_uint(static_cast<unsigned>(width));
                body += 'u';
                close_define(n);
                break;
            }
            case Op::stage_lane:  // element si + imm_i of the step
            case Op::stage_end: {
                const bool lane = n.op == Op::stage_lane;
                const int end = lane ? stages.end[static_cast<std::size_t>(n.b)] : static_cast<int>(i);
                const Node& e = g.nodes[static_cast<std::size_t>(end)];
                const int rows = e.size / e.cols;
                if (staged[static_cast<std::size_t>(end)] == Staged::tensor) {  // the step's 8 halves in one write
                    stage_values[lane ? n.imm_i : 0] = n.a;
                    if (lane) break;
                    uses_pair = true;
                    indent();
                    body += "*(uint4*)&";
                    put(end, false);
                    add("[(si % ", rows, "u / 8u * ", e.cols, "u + si / ", rows, "u) * 8u] = make_uint4(");
                    for (int w = 0; w < 8; ++w) {
                        // a cast's operand itself: the cast's value has been converted back to float
                        const Node& v = g.nodes[stage_values[w]];
                        body += w % 2 == 0 ? "plgpu_pair(__float2half_rn(" : "__float2half_rn(";
                        put_as(v.op == Op::cast && g.nodes[v.a].type == Type::f32 ? v.a : stage_values[w], "f32",
                               false);
                        body += w % 2 == 0 ? "), " : w < 7 ? ")), " : "))";
                    }
                    body += ");\n";
                    close_brace();
                    staged_written = true;
                    break;
                }
                std::string_view at = "si";
                if (lane) {
                    constexpr std::string_view kLanes[] = {"si",        "(si + 1u)", "(si + 2u)", "(si + 3u)",
                                                           "(si + 4u)", "(si + 5u)", "(si + 6u)", "(si + 7u)"};
                    at = kLanes[n.imm_i];
                }
                indent();
                put(end, false);
                if (e.imm_i) {
                    body += '[';
                    body += at;
                    body += " % ";
                    body.append_uint(static_cast<unsigned>(rows));
                    body += "u * ";
                    body.append_uint(static_cast<unsigned>(e.cols));
                    body += "u + ";
                    body += at;
                    body += " / ";
                    body.append_uint(static_cast<unsigned>(rows));
                    body += "u] = ";
                } else {
                    body += '[';
                    body += at;
                    body += "] = ";
                }
                put_as(n.a, value_type(e.type), false);
                body += ";\n";
                if (lane) break;
                close_brace();
                staged_written = true;
                break;
            }
            case Op::shared: {
                // Zeroed by the program, then a barrier before any add.
                ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type};
                declare_workgroup(ref[i].index, n.type == Type::i32 ? "atomic<i32>" : "atomic<u32>",
                                  cu ? (n.type == Type::i32 ? "i32" : "u32")
                                     : (n.type == Type::i32 ? "volatile i32" : "volatile u32"),
                                  static_cast<unsigned>(n.imm_i));
                module_vars += "  // a shared array\n";
                workgroup_bytes += static_cast<int>(n.imm_i) * 4;
                uses_tid = true;
                indent();
                body += cl ? "for (u32 si = tid; si < " : "for (var si = tid; si < ";
                body.append_uint(static_cast<unsigned long long>(n.imm_i));
                body += "u; si += ";
                body.append_uint(static_cast<unsigned>(threads));
                if (cl) {
                    body += "u) { ";
                    put(static_cast<int>(i), false);
                    body += n.type == Type::i32 ? "[si] = 0; }\n" : "[si] = 0u; }\n";
                } else {
                    body += "u) { atomicStore(&";
                    put(static_cast<int>(i), false);
                    body += n.type == Type::i32 ? "[si], 0); }\n" : "[si], 0u); }\n";
                }
                barrier();
                break;
            }
            case Op::shared_add: {
                if (shared_loaded) barrier();
                write_elements(n, tile, [&] {
                    body += cl && !cu ? "atomic_add(&" : "atomicAdd(&";
                    put(n.d, false);
                    body += '[';
                    put_as(n.a, "u32", tile);
                    body += "], ";
                    put_as(n.b, value_type(n.type), tile);
                    body += ");";
                });
                shared_added = true;
                break;
            }
            case Op::shared_load:
                if (shared_added) barrier();
                if (n.b >= 0) {  // masked: only read where the mask is true
                    put_masked(i, [&] { put_shared_load(n, tile); });
                } else {
                    define(i);
                    put_shared_load(n, tile);
                    close_define(n);
                }
                shared_loaded = true;
                break;
            case Op::row_index:
                ref[i] = {.kind = Ref::row_index, .type = Type::u32};
                uses_tid = true;
                break;
            case Op::col_index:
                ref[i] = {.kind = Ref::col_index, .type = Type::u32, .imm = n.cols / rows_g};
                uses_tid = true;
                break;
            case Op::row_sum:
            case Op::row_max: {
                // This thread's partial over its E columns, then (G > 1) across the G threads of its row through
                // workgroup memory: every thread writes its partial, and after a barrier combines its row's G entries.
                const bool is_max = n.op == Op::row_max;
                define(i, /*mutable_scalar=*/true);
                body += is_max ? (cl ? "as_float(0xff800000u);\n" : "plgpu_float(0xff800000u);\n") : "0.0f;\n";
                accumulate(static_cast<int>(i), n.a, is_max ? 1 : 0);
                if (rows_g >
                    1) {  // combine the row's G partials: a helper, so the body is the same with or without subgroups
                    uses_scratch = uses_tid = true;
                    (is_max ? uses_row_max : uses_row_sum) = true;
                    indent();
                    put(static_cast<int>(i), false);
                    body += is_max ? " = plgpu_row_max(" : " = plgpu_row_sum(";
                    put(static_cast<int>(i), false);
                    body += cl ? ", tid, plgpu_scratch);\n" : ", tid);\n";
                }
                break;
            }
            case Op::load_block: {
                ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type};
                const Staged layout = staged[i];
                const unsigned q = static_cast<unsigned>(n.size / n.cols / 4);  // vec_memory: vec4s per column
                workgroup_bytes += layout == Staged::tensor     ? n.size * 2
                                   : layout == Staged::scalar   ? n.size * 4
                                   : layout == Staged::vec_rows ? n.size * 4
                                                                : n.cols * static_cast<int>(q + 1) * 16;
                const bool scalar = layout == Staged::scalar || layout == Staged::tensor;
                declare_workgroup(ref[i].index, scalar ? value_type(n.type) : std::string_view("vec4<f32>"),
                                  layout == Staged::tensor ? std::string_view("__align__(16) __half")
                                  : scalar                 ? value_type(n.type)
                                                           : std::string_view("float4"),
                                  scalar                       ? static_cast<unsigned>(n.size)
                                  : layout == Staged::vec_rows ? static_cast<unsigned>(n.size / 4)
                                                               : static_cast<unsigned>(n.cols) * (q + 1));
                module_vars += "  // a staged ";
                module_vars.append_uint(static_cast<unsigned>(n.size / n.cols));
                module_vars += 'x';
                module_vars.append_uint(static_cast<unsigned>(n.cols));
                module_vars += layout == Staged::scalar   ? " block (row-major)\n"
                               : layout == Staged::tensor ? (n.imm_i != 0 ? " block (its transpose in strips 8 wide)\n"
                                                                          : " block (in strips 8 wide)\n")
                               : layout == Staged::vec_rows ? " block (row-major, 4 elements per vec4)\n"
                                                            : " block in memory order (column c at c * ";
                if (layout == Staged::vec_memory) {
                    module_vars.append_uint(q + 1);
                    module_vars += " vec4s, padded)\n";
                }
                pending_staging.push_back(i);
                break;
            }
            case Op::dot: {
                // A rows tile used as an operand (rows mode, e.g. flash attention's p in p . v) is written to a
                // workgroup array first, row-major: each thread its E elements of row tid / G.
                int operand_local[2] = {-1, -1};
                for (int k = 0; k < 2; ++k) {
                    const int o = k == 0 ? n.a : n.b;
                    const Node& on = g.nodes[o];
                    if (on.op == Op::load_block || on.op == Op::stage_end) continue;
                    if (!rows_mode)
                        detail::trace_error("plgpu: a WGSL dot operand must be a load_block (or a rows tile)");
                    operand_local[k] = next_local++;
                    declare_workgroup(operand_local[k], "f32", plan.tensor_rows ? "__align__(16) __half" : "f32",
                                      static_cast<unsigned>(on.size));
                    module_vars += "  // a rows tile, staged for dot\n";
                    workgroup_bytes += on.size * (plan.tensor_rows ? 2 : 4);
                    if (staged_read) barrier();
                    uses_tid = true;
                    indent();
                    open_elements(on.size);
                    body += 'v';
                    body.append_uint(static_cast<unsigned>(operand_local[k]));
                    if (plan.tensor_rows) {  // strips 8 wide, like a staged block
                        const int cells = on.cols / rows_g;
                        add("[(((tid % ", rows_g, "u) * ", cells, "u + 1u * e) / 8u * ", on.size / on.cols,
                            "u + tid / ", rows_g, "u) * 8u + ((tid % ", rows_g, "u) * ", cells, "u + 1u * e) % 8u] = ");
                    } else {
                        body += "[((tid / ";
                        body.append_uint(static_cast<unsigned>(rows_g));
                        body += "u) * ";
                        body.append_uint(static_cast<unsigned>(on.cols));
                        body += "u + (tid % ";
                        body.append_uint(static_cast<unsigned>(rows_g));
                        body += "u) * ";
                        body.append_uint(static_cast<unsigned>(on.cols / rows_g));
                        body += "u + 1u * e)] = ";
                    }
                    if (plan.tensor_rows) body += "__float2half_rn(";
                    put(o, true);
                    body += plan.tensor_rows ? ");" : ";";
                    close_elements();
                    body += '\n';
                    staged_written = true;
                }
                auto put_operand = [&](int k) {
                    if (operand_local[k] >= 0) {
                        body += 'v';
                        body.append_uint(static_cast<unsigned>(operand_local[k]));
                    } else {
                        put(k == 0 ? n.a : n.b, false);
                    }
                };
                if (staged_written || (plan.tensor_rows && staged_read)) barrier();
                staged_read = true;
                const Node& a = g.nodes[n.a];
                if (plan.tensor_rows) {
                    // Fragments of 16 rows x 8 columns, numbered along the rows, go to the warps in turn. Each lane
                    // writes its 4 values to a shared array; after a barrier every thread reads its rows tile from it.
                    const int result = next_local++, across = n.cols / 8, cells = n.cols / rows_g;
                    const bool b_rows = g.nodes[n.b].imm_i == 0;  // B row-major: k runs down the block
                    declare_workgroup(result, "f32", "f32", static_cast<unsigned>(n.size));
                    module_vars += "  // a dot's result, row-major\n";
                    workgroup_bytes += n.size * 4;
                    uses_tid = true;
                    line("for (u32 plgpu_f = tid / 32u; plgpu_f < ", n.size / 128, "u; plgpu_f += ", threads / 32,
                         "u) {");
                    ++depth;
                    line("const u32 plgpu_r = plgpu_f / ", across, "u * 16u + tid % 32u / 4u, plgpu_c = plgpu_f % ",
                         across, "u * 8u;");
                    line("f32 plgpu_x[4] = {0.0f, 0.0f, 0.0f, 0.0f};");
                    line("#pragma unroll");
                    line("for (u32 kk = 0u; kk < ", a.cols, "u; kk += 8u) {");
                    ++depth;
                    line("const u32 plgpu_k = tid % 4u * 2u;");
                    indent();
                    body += "plgpu_mma(plgpu_x";
                    for (int half = 0; half < 2; ++half) {
                        body += ", *(const u32*)&";
                        put_operand(0);
                        add("[kk * ", a.size / a.cols, half == 0 ? "u + plgpu_r * 8u" : "u + (plgpu_r + 8u) * 8u",
                            " + plgpu_k]");
                    }
                    if (b_rows) {
                        body += ", plgpu_pair(";
                        for (int half = 0; half < 2; ++half) {
                            if (half == 1) body += ", ";
                            put_operand(1);
                            add("[plgpu_c * ", a.cols, "u + (kk + plgpu_k", half == 0 ? "" : " + 1u",
                                ") * 8u + tid % 32u / 4u]");
                        }
                        body += "));\n";
                        uses_pair = true;
                    } else {
                        body += ", *(const u32*)&";
                        put_operand(1);
                        add("[kk * ", n.cols, "u + (plgpu_c + tid % 32u / 4u) * 8u + plgpu_k]);\n");
                    }
                    close_brace();
                    for (int e = 0; e < 4; ++e) {
                        line("v", result, e < 2 ? "[plgpu_r * " : "[(plgpu_r + 8u) * ", n.cols,
                             "u + plgpu_c + tid % 4u * 2u + ", e % 2, "u] = plgpu_x[", e, "];");
                    }
                    close_brace();
                    barrier();
                    staged_read = true;
                    declare_block(i);
                    indent();
                    open_block(n);
                    put(static_cast<int>(i), false);
                    body += "[f] = ";
                    put(n.c, false);
                    add("[f] + v", result, "[((tid / ", rows_g, "u) * ", n.cols, "u + (tid % ", rows_g, "u) * ", cells,
                        "u + 1u * f)];");
                    close_elements();
                    body += '\n';
                    break;
                }
                const detail::TileSplit s = plan.split(n);
                declare_block(i);
                copy_block(static_cast<int>(i), n.c);
                if (plan.tensor) {
                    // Each lane loads two halves (its 2 k values) of each of its rows of A, 8 apart, and columns of B,
                    // then one instruction per 16x8 fragment adds to the lane's 4 values of it.
                    auto put_pairs = [&](bool row, int count) {
                        for (int q = 0; q < count; ++q) {
                            indent();
                            let("u32", row ? "plgpu_a" : "plgpu_b", q);
                            body += "*(const u32*)&";
                            put_operand(row ? 0 : 1);
                            body += "[(";
                            put_block_origin(n, row);
                            add(" + ", 8 * q, "u + tid % 32u / 4u) * 8u + kk * ", row ? a.size / a.cols : n.cols,
                                "u + tid % 4u * 2u];\n");
                        }
                    };
                    line("#pragma unroll");
                    line("for (u32 kk = 0u; kk < ", a.cols, "u; kk += 8u) {");
                    ++depth;
                    put_pairs(true, s.rows / 8);
                    put_pairs(false, s.cols / 8);
                    for (int f = 0; f < s.rows * s.cols / 128; ++f) {
                        const int fr = f / (s.cols / 8), fc = f % (s.cols / 8);
                        indent();
                        body += "plgpu_mma(&";
                        put(static_cast<int>(i), false);
                        add("[", 4 * f, "], plgpu_a", 2 * fr, ", plgpu_a", 2 * fr + 1, ", plgpu_b", fc, ");\n");
                    }
                    close_brace();
                    break;
                }
                indent();
                body += cl ? "for (u32 kk = 0u; kk < " : "for (var kk = 0u; kk < ";
                body.append_uint(static_cast<unsigned>(a.cols));
                const Staged ka = staged[static_cast<std::size_t>(n.a)], kb = staged[static_cast<std::size_t>(n.b)];
                const bool memory_dot = rows_mode && kb == Staged::vec_memory;  // q . kᵀ: dot(a4, b4) along k
                const bool column_dot = rows_mode && kb == Staged::vec_rows;    // p . v: B's columns as vec4s
                // Rows-mode loops are partly unrolled: naga gives every loop a hidden iteration limit, and Metal's
                // compiler doesn't unroll past it. One pass of the column loop loads about 40 values at most: more
                // is slower again.
                const int step = vec_staging || memory_dot ? 4 : 1;
                int unroll = memory_dot ? 8 : column_dot ? 40 / (s.cols + 1) : 1;
                unroll = unroll >= 8 ? 8 : unroll >= 4 ? 4 : unroll >= 2 ? 2 : 1;
                while (a.cols / step % unroll != 0) unroll /= 2;
                if (step * unroll == 1) {
                    body += "u; kk++) {\n";
                } else {
                    body += "u; kk += ";
                    body.append_uint(static_cast<unsigned>(step * unroll));
                    body += "u) {\n";
                }
                ++depth;
                if (memory_dot) {
                    // Per score column fc, the thread's A row and B column, 4 k values per dot().
                    const unsigned q = static_cast<unsigned>(a.cols / 4);
                    for (int c = 0; c < unroll * s.cols; ++c) {
                        const int fc = c % s.cols;
                        auto put_k = [&] {
                            body += "u + kk / 4u";
                            if (c < s.cols) return;
                            body += " + ";
                            body.append_uint(static_cast<unsigned>(c / s.cols));
                            body += 'u';
                        };
                        indent();
                        put(static_cast<int>(i), false);
                        body += '[';
                        body.append_uint(static_cast<unsigned>(fc));
                        body += "] += dot(";
                        put_operand(0);
                        body += '[';
                        put_block_origin(n, true);
                        body += " * ";
                        body.append_uint(q);
                        put_k();
                        body += "], ";
                        put_operand(1);
                        body += "[(";
                        put_block_origin(n, false);
                        body += " + ";
                        body.append_uint(static_cast<unsigned>(fc));
                        body += "u) * ";
                        body.append_uint(q + 1);
                        put_k();
                        body += "]);\n";
                    }
                    close_brace();
                    break;
                }
                if (column_dot) {
                    // A's element (row, kk) (a scalar array, or a component of a vec4 one) times the thread's E columns
                    // of B's row kk, loaded as E / 4 vec4s.
                    for (int c = 0; c < unroll; ++c) {
                        auto put_k = [&] {
                            if (c == 0) {
                                body += "kk";
                                return;
                            }
                            body += "(kk + ";
                            body.append_uint(static_cast<unsigned>(c));
                            body += "u)";
                        };
                        if (unroll > 1) {
                            indent();
                            body += "{\n";
                            ++depth;
                        }
                        indent();
                        if (cl) {  // a vec4 array's element (row, kk) through its scalar view: C has no runtime vector
                                   // index
                            body += "const f32 plgpu_a0 = ";
                            if (ka == Staged::vec_rows) body += cu ? "((const f32*)" : "((__local const f32*)";
                            put_operand(0);
                            if (ka == Staged::vec_rows) body += ')';
                            body += '[';
                            put_block_origin(n, true);
                            body += " * ";
                            body.append_uint(static_cast<unsigned>(a.cols));
                            body += "u + ";
                            put_k();
                            body += "];\n";
                        } else {
                            body += "let plgpu_a0 = ";
                            put_operand(0);
                            body += "[";
                            if (ka == Staged::vec_rows) body += '(';
                            put_block_origin(n, true);
                            body += " * ";
                            body.append_uint(static_cast<unsigned>(a.cols));
                            body += "u + ";
                            put_k();
                            if (ka == Staged::vec_rows) {
                                body += ") / 4u][";
                                put_k();
                                body += " % 4u";
                            }
                            body += "];\n";
                        }
                        for (int qd = 0; qd < s.cols / 4; ++qd) {
                            indent();
                            let("float4", "plgpu_b", qd);
                            put_operand(1);
                            body += "[(";
                            put_k();
                            body += " * ";
                            body.append_uint(static_cast<unsigned>(n.cols));
                            body += "u + ";
                            put_block_origin(n, false);
                            body += " + ";
                            body.append_uint(static_cast<unsigned>(4 * qd));
                            body += "u) / 4u];\n";
                        }
                        indent();
                        for (int fc = 0; fc < s.cols; ++fc) {
                            if (fc > 0) body += ' ';
                            put(static_cast<int>(i), false);
                            body += '[';
                            body.append_uint(static_cast<unsigned>(fc));
                            body += "] += plgpu_a0 * plgpu_b";
                            body.append_uint(static_cast<unsigned>(fc / 4));
                            put_component(fc % 4);
                            body += ';';
                        }
                        body += '\n';
                        if (unroll > 1) close_brace();
                    }
                    close_brace();
                    break;
                }
                if (vec_staging) {
                    // Vector staging: plgpu_a<fr> = row fr's k values kk .. kk + 3; plgpu_b<t>_<q> = columns 4q ..
                    // 4q + 3 of B's row kk + t. The FMAs keep each element's k order.
                    const int quads = s.cols / 4;
                    auto put_b = [&](int t, int q) {
                        body += "plgpu_b";
                        body.append_uint(static_cast<unsigned>(t));
                        body += '_';
                        body.append_uint(static_cast<unsigned>(q));
                    };
                    for (int fr = 0; fr < s.rows; ++fr) {
                        indent();
                        let("float4", "plgpu_a", fr);
                        put_operand(0);
                        body += "[((";
                        put_block_origin(n, true);
                        body += " + ";
                        body.append_uint(static_cast<unsigned>(fr));
                        body += "u) * ";
                        body.append_uint(static_cast<unsigned>(a.cols));
                        body += "u + kk) / 4u];\n";
                    }
                    for (int t = 0; t < 4; ++t) {
                        for (int q = 0; q < quads; ++q) {
                            indent();
                            body += cl ? "const float4 " : "let ";
                            put_b(t, q);
                            body += " = ";
                            put_operand(1);
                            body += "[((kk + ";
                            body.append_uint(static_cast<unsigned>(t));
                            body += "u) * ";
                            body.append_uint(static_cast<unsigned>(n.cols));
                            body += "u + ";
                            put_block_origin(n, false);
                            body += " + ";
                            body.append_uint(static_cast<unsigned>(4 * q));
                            body += "u) / 4u];\n";
                        }
                    }
                    for (int t = 0; t < 4; ++t) {
                        for (int fr = 0; fr < s.rows; ++fr) {
                            indent();
                            for (int fc = 0; fc < s.cols; ++fc) {
                                if (fc > 0) body += ' ';
                                put(static_cast<int>(i), false);
                                body += '[';
                                body.append_uint(static_cast<unsigned>(fr * s.cols + fc));
                                body += "] += plgpu_a";
                                body.append_uint(static_cast<unsigned>(fr));
                                put_component(t);
                                body += " * ";
                                put_b(t, fc / 4);
                                put_component(fc % 4);
                                body += ';';
                            }
                            body += '\n';
                        }
                    }
                    close_brace();
                    break;
                }
                // Register blocking, unrolled: load this thread's RB values of a's column kk and CB values of b's row
                // kk, then RB x CB FMAs into the accumulator (constant indices, so it stays in registers).
                for (int fr = 0; fr < s.rows; ++fr) {
                    indent();
                    let("f32", "plgpu_a", fr);
                    put_operand(0);
                    body += "[(";
                    put_block_origin(n, true);
                    body += " + ";
                    body.append_uint(static_cast<unsigned>(fr));
                    body += "u) * ";
                    body.append_uint(static_cast<unsigned>(a.cols));
                    body += "u + kk];\n";
                }
                for (int fc = 0; fc < s.cols; ++fc) {
                    indent();
                    let("f32", "plgpu_b", fc);
                    put_operand(1);
                    body += "[kk * ";
                    body.append_uint(static_cast<unsigned>(n.cols));
                    body += "u + ";
                    put_block_origin(n, false);
                    body += " + ";
                    body.append_uint(static_cast<unsigned>(fc));
                    body += "u];\n";
                }
                for (int fr = 0; fr < s.rows; ++fr) {
                    indent();
                    for (int fc = 0; fc < s.cols; ++fc) {
                        if (fc > 0) body += ' ';
                        put(static_cast<int>(i), false);
                        body += '[';
                        body.append_uint(static_cast<unsigned>(fr * s.cols + fc));
                        body += "] += plgpu_a";
                        body.append_uint(static_cast<unsigned>(fr));
                        body += " * plgpu_b";
                        body.append_uint(static_cast<unsigned>(fc));
                        body += ';';
                    }
                    body += '\n';
                }
                close_brace();
                break;
            }
            case Op::store_block: {
                const Node& t = g.nodes[n.d];
                const detail::TileSplit s = plan.split(t);
                // Tensor cores: a line per fragment, the lane's 4 values: rows l / 4 and l / 4 + 8, columns 2 (l % 4)
                // and + 1.
                const int lines = plan.tensor ? s.rows * s.cols / 128 : s.rows, values = plan.tensor ? 4 : s.cols;
                for (int fr = 0; fr < lines; ++fr) {
                    indent();
                    for (int fc = 0; fc < values; ++fc) {
                        const int across = s.cols / 8;  // fragments
                        const int row = plan.tensor ? fr / across * 16 + fc / 2 * 8 : fr;
                        const int col = plan.tensor ? fr % across * 8 + fc % 2 : fc;
                        if (fc > 0) body += ' ';
                        put_store(
                            n.param,
                            [&] {
                                body += '(';
                                put_as(n.a, "u32", false);
                                body += " + ";
                                put_block_origin(t, true);
                                body += " + ";
                                body.append_uint(static_cast<unsigned>(row));
                                body += plan.tensor ? "u + tid % 32u / 4u) * " : "u) * ";
                                put_as(n.c, "u32", false);
                                body += " + ";
                                put_as(n.b, "u32", false);
                                body += " + ";
                                put_block_origin(t, false);
                                body += " + ";
                                body.append_uint(static_cast<unsigned>(col));
                                body += plan.tensor ? "u + tid % 4u * 2u" : "u";
                            },
                            [&] {
                                put(n.d, false);
                                body += '[';
                                body.append_uint(static_cast<unsigned>(fr * values + fc));
                                body += ']';
                            });
                    }
                    body += '\n';
                }
                break;
            }
            case Op::carry:
                if (is_2d(n) && n.cols > 1) {
                    declare_block(i);
                    copy_block(static_cast<int>(i), n.a);
                    break;
                }
                define(i, /*mutable_scalar=*/true);
                put_as(n.a, value_type(n.type), tile);
                close_define(n);
                if (const int s = deferred.sum[i]; s >= 0) {  // this thread's partial of the deferred sums
                    const Type ty = g.nodes[static_cast<std::size_t>(s)].type;
                    ref[static_cast<std::size_t>(s)] = {.kind = Ref::local, .index = next_local++, .type = ty};
                    indent();
                    declare_scalar(s, value_type(ty), /*mut=*/true);
                    body += kIdentityCl[0][type_index(ty)];
                    body += ";\n";
                }
                break;
            case Op::loop_begin:
                ref[i] = {.kind = Ref::local, .index = next_local++, .type = n.type};
                indent();
                body += "for (";
                declare_scalar(static_cast<int>(i), value_type(n.type), /*mut=*/true);
                put_as(n.a, value_type(n.type), false);
                body += "; ";
                put(static_cast<int>(i), false);
                body += " < ";
                // Apple's OpenCL compiler crashes on `s += i` in a loop to `n & ~3`, so there the bound is plain n.
                mask_uniforms = aligned && vec > 1 && !(cl && !cu);
                put_as(n.b, value_type(n.type), false);
                mask_uniforms = aligned && vec > 1;
                body += "; ";
                put(static_cast<int>(i), false);
                body += " += ";
                body.append_uint(static_cast<unsigned long long>(n.imm_i));
                if (n.type == Type::u32) body += 'u';
                body += ") {\n";
                ++depth;
                if (uses_staging) staged_read = true;
                if (stages.any_shared) shared_added = shared_loaded = true;  // the previous iteration's adds and reads
                break;
            case Op::yield:
                if (is_2d(g.nodes[n.a]) && g.nodes[n.a].cols > 1) {
                    copy_block(n.a, n.b);
                    break;
                }
                indent();
                if (arrayed(g.nodes[n.a])) open_elements(g.nodes[n.a].size);
                put(n.a, arrayed(g.nodes[n.a]));
                body += " = ";
                put(n.b, arrayed(g.nodes[n.a]));
                body += ';';
                if (arrayed(g.nodes[n.a])) close_elements();
                body += '\n';
                break;
            case Op::require:
                break;  // host-only; skipped above
            case Op::loop_end:
                close_brace();
                // The deferred sums: c += reduce(partial), only if the loop ran (a masked tail loop often doesn't, and
                // then the reduction would be pure cost). The bounds are uniform, so the barriers inside are safe.
                for (std::size_t c = 0, opened = 0; c <= g.nodes.size(); ++c) {
                    if (c == g.nodes.size()) {
                        if (opened) close_brace();
                        break;
                    }
                    if (deferred.loop[c] != n.a) continue;
                    if (!opened) {
                        const Node& begin = g.nodes[static_cast<std::size_t>(n.a)];
                        indent();
                        body += "if (";
                        mask_uniforms = false;
                        put_as(begin.a, value_type(begin.type), false);
                        body += " < ";
                        put_as(begin.b, value_type(begin.type), false);
                        mask_uniforms = aligned && vec > 1;
                        body += ") {\n";
                        ++depth;
                        opened = 1;
                    }
                    const int s = deferred.sum[c], ty = type_index(g.nodes[static_cast<std::size_t>(s)].type);
                    uses_reduce[0][ty] = true;
                    uses_tid = true;
                    indent();
                    put(static_cast<int>(c), false);
                    body += " += plgpu_";
                    body += kReduceNames[0];
                    body += kTypeSuffix[ty];
                    body += '(';
                    put(s, false);
                    body += ", tid, plgpu_scratch);\n";
                }
                if (uses_staging) staged_read = true;
                if (stages.any_shared) shared_added = shared_loaded = true;
                break;
        }
    }
    flush_staging();

    bool any_reduce = !scans.empty(), any_argmax = false, any_pick = false;
    for (int k = 0; k < 3; ++k) {
        any_argmax = any_argmax || uses_argmax[k];
        any_pick = any_pick || uses_pick[k];
        for (int t = 0; t < 3; ++t) any_reduce = any_reduce || uses_reduce[k][t];
    }
    const bool reduces = any_reduce || any_argmax || uses_row_sum || uses_row_max;
    // Workgroup memory of the helpers: scan totals (the larger of the two variants' arrays), argmax positions, element
    // picks.
    for (const auto& [ty, c] : scans) workgroup_bytes += 4 * std::max(threads, c * threads / 32);
    if (any_argmax) workgroup_bytes += 4 * threads;
    for (int k = 0; k < 3; ++k) workgroup_bytes += uses_pick[k] ? 4 : 0;
    auto assemble = [&](bool sub) {
        detail::text out;
        // The subgroups variant has no `enable subgroups;` directive: naga in wgpu-native v29 rejects it ("not yet
        // implemented", gfx-rs/wgpu#5555) but accepts the subgroup builtins when the device has the native feature.
        out += "// Generated by plgpu from ";
        out += source;
        out += ". Edit the C++ kernel, not this file.\n// WGSL for WebGPU.";
        if (sub) out += " Subgroups variant: needs the subgroups feature.";
        if (threads > 0) {
            out += " Program kernel: one workgroup of ";
            out.append_uint(static_cast<unsigned>(threads));
            out += " threads per program.\n";
            detail::put_layout_comment(out, threads, vec);
        }
        out += "\n\n";
        for (const Param& p : g.params) {
            out += "@group(0) @binding(";
            out.append_uint(static_cast<unsigned>(p.slot));
            out += ") var";
            switch (p.kind) {
                case ParamKind::in:
                    out += "<storage, read> ";
                    break;
                case ParamKind::out:
                    out += "<storage, read_write> ";
                    break;
                case ParamKind::uniform:
                    out += "<uniform> ";
                    break;
            }
            out += p.name;
            out += ": ";
            if (p.kind == ParamKind::uniform) {
                out += value_type(p.type);
            } else if (p.atomic) {  // WGSL has no float atomics, so f32 cells are u32 bits
                out += p.type == Type::i32 ? "array<atomic<i32>>" : "array<atomic<u32>>";
            } else {
                out += "array<";
                out += storage_type(p.type);
                out += '>';
            }
            out += ';';
            if (p.atomic && p.type == Type::f32) out += "  // f32 bits, added by compare-exchange";
            if (p.kind != ParamKind::uniform && is_narrow(p.type)) {
                out += p.type == Type::bf16 ? "  // bf16, two per word" : "  // bytes, four per word";
            }
            out += '\n';
        }
        // 1-D grids are folded into (x, y) to stay under 65535 workgroups per dimension, so they need a stop count.
        if (needs_count(g)) {
            out += "@group(0) @binding(";
            out.append_uint(static_cast<unsigned>(kCountBinding));
            out += uses_gid ? ") var<uniform> plgpu_count: u32;  // threads dispatched (the grid is rounded up)\n"
                            : ") var<uniform> plgpu_count: u32;  // programs dispatched (the grid is rounded up)\n";
        }
        const bool scratch = any_reduce || any_argmax || uses_scratch;
        workgroup_bytes += scratch && !sub ? threads * 4 : 0;  // counted once: assemble runs twice
        if (workgroup_bytes > kMaxWorkgroupBytes) {
            detail::trace_error(
                "plgpu: this kernel declares more than 32 KB of WGSL workgroup memory (staged blocks, sorts, rows tiles "
                "staged for dot, reduction scratch), the most this GPU reports: use smaller blocks");
        }
        if (scratch) {
            out += "var<workgroup> plgpu_scratch: array<f32, ";
            out.append_uint(static_cast<unsigned>(threads));
            out += ">;\n";
        }
        if (any_argmax) {
            out += "var<workgroup> plgpu_scratch_i: array<u32, ";
            out.append_uint(static_cast<unsigned>(threads));
            out += ">;  // argmax: positions\n";
        }
        for (int k = 0; k < 3; ++k) {
            if (uses_pick[k]) {
                out += "var<workgroup> plgpu_pick";
                out += kTypeSuffix[k];
                out += ": ";
                out += kTypeNames[k];
                out += ";  // tile[k]: the element, from the thread holding it\n";
            }
            if (uses_argmax[k]) {
                out += "var<private> plgpu_argmax_best";
                out += kTypeSuffix[k];
                out += ": ";
                out += kTypeNames[k];
                out += ";  // argmax: the value at the position returned\n";
            }
        }
        for (const auto& [ty, c] : scans) {
            out += "var<workgroup> plgpu_scan_wg";
            out += kTypeSuffix[ty];
            out += '_';
            out.append_uint(static_cast<unsigned>(c));
            out += ": array<";
            out += kTypeNames[ty];
            out += ", ";
            out.append_uint(static_cast<unsigned>(sub ? std::max(1, c * threads / 32) : threads));
            out += sub ? ">;  // cumsum: one total per subgroup per row\n" : ">;  // cumsum: one scan row\n";
        }
        out += module_vars.view();
        if (sub && reduces) {
            out +=
                "var<private> plgpu_lane: u32;    // subgroup_invocation_id, set at entry\n"
                "var<private> plgpu_sgsize: u32;  // subgroup_size, set at entry\n";
        }
        if (any_reduce || any_argmax) {
            const int p2 = static_cast<int>(std::bit_ceil(static_cast<unsigned>(threads)));
            for (int kind = 0; kind < 3; ++kind) {
                for (int ty = 0; ty < 3; ++ty) {
                    if (!uses_reduce[kind][ty]) continue;
                    emit_reduce_helper(out, kind, ty, threads, p2, sub);
                }
            }
            for (int ty = 0; ty < 3; ++ty) {
                if (uses_argmax[ty]) emit_argmax_helper(out, ty, threads, p2);
            }
            for (const auto& [ty, c] : scans) emit_scan_helper(out, ty, c, threads, sub);
        }
        // Rows-mode row reductions: combine the G partials of a row, held by G consecutive threads.
        for (int which = 0; which < 2; ++which) {
            const bool is_max = which == 1;
            if (is_max ? !uses_row_max : !uses_row_sum) continue;
            out += "\nfn ";
            out += is_max ? "plgpu_row_max" : "plgpu_row_sum";
            out += "(v: f32, tid: u32) -> f32 {\n";
            if (sub) {  // a butterfly across the G lanes of the row (G <= 32 <= the subgroup size)
                out += "  var r = v;\n";
                for (int lanes = 1; lanes < rows_g; lanes *= 2) {
                    out += is_max ? "  r = max(r, subgroupShuffleXor(r, " : "  r += subgroupShuffleXor(r, ";
                    out.append_uint(static_cast<unsigned>(lanes));
                    out += is_max ? "u));\n" : "u);\n";
                }
                out += "  return r;\n}\n";
                continue;
            }
            out += "  plgpu_scratch[tid] = v;\n  workgroupBarrier();\n  let r = ";
            put_row_combine(out, is_max, rows_g);
            out += ";\n  workgroupBarrier();  // scratch is free for the next reduction\n  return r;\n}\n";
        }
        out += "\n@compute @workgroup_size(";
        out.append_uint(static_cast<unsigned>(workgroup));
        out += ")\nfn ";
        out += kernel_name;
        out += "(@builtin(workgroup_id) plgpu_wg: vec3<u32>, @builtin(num_workgroups) plgpu_nwg: vec3<u32>,\n";
        out.append_spaces(kernel_name.size() + 4);
        out += "@builtin(local_invocation_index) plgpu_lid: u32";
        if (sub && reduces) {
            out += ",\n";
            out.append_spaces(kernel_name.size() + 4);
            out += "@builtin(subgroup_invocation_id) plgpu_sg_lane: u32, @builtin(subgroup_size) plgpu_sg_size: u32";
        }
        out += ") {\n";
        if (sub && reduces) out += "  plgpu_lane = plgpu_sg_lane;\n  plgpu_sgsize = plgpu_sg_size;\n";
        if (uses_gid) {
            out += "  let gid = (plgpu_wg.y * plgpu_nwg.x + plgpu_wg.x) * ";
            out.append_uint(static_cast<unsigned>(workgroup));
            out += "u + plgpu_lid;\n  if (gid >= plgpu_count) { return; }\n";
        }
        if (uses_program) {
            if (grid_3d) {
                out += "  let program = plgpu_wg;\n";
            } else {
                out +=
                    "  let program = plgpu_wg.y * plgpu_nwg.x + plgpu_wg.x;\n"
                    "  if (program >= plgpu_count) { return; }  // uniform across the workgroup\n";
            }
        }
        if (uses_tid) out += "  let tid = plgpu_lid;\n";
        out += body.view();
        out += "}\n";
        put_float_helper(out);
        return out;
    };
    // OpenCL C: kernel arguments in member order (the runtime sets argument i to member i), the local arrays at the top
    // of the kernel, helpers that take them as pointers. No subgroups in OpenCL 1.2.
    auto assemble_cl = [&] {
        detail::text out;
        out += "// Generated by plgpu from ";
        out += source;
        out += ". Edit the C++ kernel, not this file.\n";
        out += cu ? "// CUDA C++." : "// OpenCL C 1.2.";
        if (threads > 0) {
            out += cu ? " Program kernel: one block of " : " Program kernel: one work-group of ";
            out.append_uint(static_cast<unsigned>(threads));
            out += " threads per program.\n";
            detail::put_layout_comment(out, threads, vec);
        }
        bool any_half = false;
        for (const Param& p : g.params) any_half = any_half || p.type == Type::f16;
        if (cu && any_half) out += "\n#include <cuda_fp16.h>  // __half buffers";
        if (cu) {
            out +=
                "\n// The emitter is shared with WGSL and OpenCL: their scalar type names (u32(x) is a C++ cast)\n"
                "// and OpenCL's bit reinterpretations (over CUDA's, CUDA Math API \"Type Casting Intrinsics\") and float4 dot.\n"
                "typedef int i32;\ntypedef unsigned int u32;\ntypedef float f32;\n"
                "__device__ __forceinline__ f32 as_float(u32 x) { return __uint_as_float(x); }\n"
                "__device__ __forceinline__ f32 as_float(i32 x) { return __int_as_float(x); }\n"
                "__device__ __forceinline__ i32 as_int(f32 x) { return __float_as_int(x); }\n"
                "__device__ __forceinline__ i32 as_int(u32 x) { return i32(x); }\n"
                "__device__ __forceinline__ u32 as_uint(f32 x) { return __float_as_uint(x); }\n"
                "__device__ __forceinline__ u32 as_uint(i32 x) { return u32(x); }\n"
                "__device__ __forceinline__ f32 dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + "
                "a.w * b.w; }\n";
            if (plan.tensor || plan.tensor_rows) {
                out +=
                    "#if __CUDA_ARCH__ < 750\n"
                    "#error \"plgpu: this kernel uses tensor cores (mma.sync m16n8k8), which need compute capability 7.5\"\n"
                    "#endif\n"
                    "// c += a b on the warp's tensor cores, a 16x8 and b 8x8 halves, c 16x8. Lane l has k values 2 (l % 4) and "
                    "+ 1\n"
                    "// of a's rows l / 4 and l / 4 + 8 and of b's column l / 4, and columns 2 (l % 4) and + 1 of c's two rows\n"
                    "// (PTX ISA, \"mma.sync\").\n"
                    "__device__ __forceinline__ void plgpu_mma(f32* c, u32 a0, u32 a1, u32 b) {\n"
                    "  asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, "
                    "{%0, %1, %2, %3};\"\n"
                    "               : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3]) : \"r\"(a0), \"r\"(a1), "
                    "\"r\"(b));\n"
                    "}\n"
                    "// 8 halves into shared memory, as one 16-byte load if the block's addresses allow it (plgpu_whole).\n"
                    "__device__ __forceinline__ bool plgpu_whole(const __half* first, u32 row) {\n"
                    "  return ((unsigned long long)first | (2u * row)) % 16u == 0u;\n"
                    "}\n"
                    "__device__ __forceinline__ void plgpu_copy8(__half* to, const __half* from, bool whole) {\n"
                    "  if (whole) {\n"
                    "    *(uint4*)to = *(const uint4*)from;\n"
                    "  } else {\n"
                    "    for (u32 e = 0u; e < 8u; ++e) { to[e] = from[e]; }\n"
                    "  }\n"
                    "}\n";
            }
            if (uses_pair) {
                out +=
                    "__device__ __forceinline__ u32 plgpu_pair(const __half& lo, const __half& hi) {\n"
                    "  return u32(*(const unsigned short*)&lo) | (u32(*(const unsigned short*)&hi) << 16u);\n"
                    "}\n";
            }
        } else {
            out +=
                "\n// The emitter is shared with WGSL: WGSL's scalar type names, and u32(x) for conversions.\n"
                "typedef int i32;\ntypedef uint u32;\ntypedef float f32;\n"
                "#define i32(x) ((int)(x))\n#define u32(x) ((uint)(x))\n#define f32(x) ((float)(x))\n";
        }
        if (uses_round_half && !cu) {  // OpenCL C 1.2 §6.12.7: no half variables, so round through a 16-bit store
            out +=
                "f32 plgpu_round_half(f32 x) { ushort h; vstore_half_rte(x, 0, (half*)&h); return vload_half(0, "
                "(const half*)&h); }\n";
        }
        for (const Param& p : g.params) {  // what a plain C declaration can't say
            if (p.kind == ParamKind::uniform) continue;
            if (p.atomic && p.type == Type::f32 && !cu) {
                out += "// ";
                out += p.name;
                out += ": f32 bits, added by compare-exchange\n";
            } else if (is_narrow(p.type)) {
                out += "// ";
                out += p.name;
                out += p.type == Type::bf16 ? ": bf16, two per word\n" : ": bytes, four per word\n";
            }
        }
        const bool scratch = any_reduce || any_argmax || uses_scratch;
        workgroup_bytes += scratch ? threads * 4 : 0;
        if (workgroup_bytes > kMaxWorkgroupBytes) {
            detail::trace_error(
                cu ? "plgpu: this kernel declares more than 32 KB of CUDA shared memory (staged blocks, sorts, rows tiles "
                     "staged for dot, reduction scratch), plgpu's portable limit: use smaller blocks"
                   : "plgpu: this kernel declares more than 32 KB of OpenCL local memory (staged blocks, sorts, rows tiles "
                     "staged for dot, reduction scratch), the most this GPU reports: use smaller blocks");
        }
        const int p2 = static_cast<int>(std::bit_ceil(static_cast<unsigned>(threads)));
        for (int kind = 0; kind < 3; ++kind) {
            for (int ty = 0; ty < 3; ++ty) {
                if (!uses_reduce[kind][ty]) continue;
                if (cu) {
                    emit_reduce_helper_cu(out, kind, ty, threads, p2);
                } else {
                    emit_reduce_helper_cl(out, kind, ty, threads, p2);
                }
            }
        }
        for (int ty = 0; ty < 3; ++ty) {
            if (uses_argmax[ty]) emit_argmax_helper_cl(out, ty, threads, p2, cu);
        }
        for (const auto& [ty, c] : scans) emit_scan_helper_cl(out, ty, c, threads, cu);
        for (int which = 0; which < 2; ++which) {  // rows-mode row reductions
            const bool is_max = which == 1;
            if (is_max ? !uses_row_max : !uses_row_sum) continue;
            out += cu ? "\n__device__ " : "\n";
            out += is_max ? "f32 plgpu_row_max" : "f32 plgpu_row_sum";
            out += "(f32 v, u32 tid, ";
            out += local_param(cu);
            out += "f32* plgpu_scratch) {\n  plgpu_scratch[tid] = v;\n  ";
            out += barrier_c(cu);
            out += "\n  const f32 r = ";
            put_row_combine(out, is_max, rows_g);
            out += ";\n  ";
            out += barrier_c(cu);
            out += "  // scratch is free for the next reduction\n  return r;\n}\n";
        }
        if (cu) {
            out += "\nextern \"C\" __global__ void __launch_bounds__(";
            out.append_uint(static_cast<unsigned>(workgroup));
            out += ")\n";
        } else {
            out += "\n__kernel __attribute__((reqd_work_group_size(";
            out.append_uint(static_cast<unsigned>(workgroup));
            out += ", 1, 1)))\nvoid ";
        }
        out += kernel_name;
        out += '(';
        bool first = true;
        auto next_param = [&] {
            if (!first) {
                out += ",\n";
                out.append_spaces(kernel_name.size() + (cu ? 1 : 6));
            }
            first = false;
        };
        // Only the arguments the kernel reads or writes, as in WGSL's automatic layout: the runtimes bind the same ones
        // (plgpu::used_params), so an unused buffer needs no binding.
        const std::vector<bool> used = shader_params(g);
        for (std::size_t pi = 0; pi < g.params.size(); ++pi) {
            const Param& p = g.params[pi];
            if (!used[pi]) continue;
            next_param();
            if (p.kind == ParamKind::uniform) {
                out += "const ";
                out += value_type(p.type);
            } else if (p.atomic && cu) {  // atomicAdd takes plain pointers, f32 included
                out += storage_type(p.type);
                out += '*';
            } else if (p.atomic) {  // atomic_add / atomic_cmpxchg take volatile pointers (OpenCL C 1.2 §6.12.11)
                out += p.type == Type::i32 ? "volatile __global i32*" : "volatile __global u32*";
            } else {
                if (!cu) out += "__global ";
                if (p.kind == ParamKind::in) out += "const ";
                out += p.type != Type::f16 ? storage_type(p.type) : cu ? "__half" : "half";
                out += '*';
            }
            out += ' ';
            out += p.name;
        }
        if (needs_count(g)) {  // no non-uniform work-groups in OpenCL 1.2: the global size is rounded up
            next_param();
            out += "const u32 plgpu_count";
        }
        out += ") {\n";
        // No 65535-groups limit in OpenCL, nor in CUDA (gridDim.x allows 2^31 - 1 blocks), so no folded grid: the
        // builtins directly.
        const std::string_view shared = cu ? "  __shared__ " : "  __local ";
        if (uses_gid) {
            if (cu) {
                out += "  const u32 gid = u32(blockIdx.x) * ";
                out.append_uint(static_cast<unsigned>(workgroup));
                out += "u + u32(threadIdx.x);\n";
            } else {
                out += "  const u32 gid = u32(get_global_id(0));\n";
            }
        }
        if (uses_program) {
            if (cu) {
                out += grid_3d ? "  const uint3 program = make_uint3(blockIdx.x, blockIdx.y, blockIdx.z);\n"
                               : "  const u32 program = u32(blockIdx.x);\n";
            } else {
                out += grid_3d ? "  const uint3 program = (uint3)(u32(get_group_id(0)), u32(get_group_id(1)), "
                                 "u32(get_group_id(2)));\n"
                               : "  const u32 program = u32(get_group_id(0));\n";
            }
        }
        if (uses_tid) out += cu ? "  const u32 tid = u32(threadIdx.x);\n" : "  const u32 tid = u32(get_local_id(0));\n";
        if (scratch) {
            out += shared;
            out += "f32 plgpu_scratch[";
            out.append_uint(static_cast<unsigned>(threads));
            out += "];\n";
        }
        if (any_argmax) {
            out += shared;
            out += "u32 plgpu_scratch_i[";
            out.append_uint(static_cast<unsigned>(threads));
            out += "];  // argmax: positions\n";
        }
        for (int k = 0; k < 3; ++k) {
            if (uses_pick[k]) {
                out += shared;
                out += kTypeNames[k];
                out += " plgpu_pick";
                out += kTypeSuffix[k];
                out += ";  // tile[k]: the element, from the thread holding it\n";
            }
            if (uses_argmax[k]) {
                out += "  ";
                out += kTypeNames[k];
                out += " plgpu_argmax_best";
                out += kTypeSuffix[k];
                out += ";  // argmax: the value at the position returned\n";
            }
        }
        for (const auto& [ty, c] : scans) {
            out += shared;
            out += kTypeNames[ty];
            out += " plgpu_scan_wg";
            out += kTypeSuffix[ty];
            out += '_';
            out.append_uint(static_cast<unsigned>(c));
            out += '[';
            out.append_uint(static_cast<unsigned>(threads));
            out += "];  // cumsum: one scan row\n";
        }
        const std::string_view vars = module_vars.view();
        for (std::size_t at = 0; at < vars.size();) {  // module-scope in WGSL, kernel-scope here
            std::size_t end = vars.find('\n', at);
            if (end == std::string_view::npos) end = vars.size();
            out += "  ";
            out += vars.substr(at, end - at);
            out += '\n';
            at = end + 1;
        }
        if (uses_gid) out += "  if (gid >= plgpu_count) { return; }\n";
        if (uses_program && !grid_3d) {
            out += cu ? "  if (program >= plgpu_count) { return; }  // uniform across the block\n"
                      : "  if (program >= plgpu_count) { return; }  // uniform across the work-group\n";
        }
        out += body.view();
        out += "}\n";
        return out;
    };
    Modules m;
    if (cl) {
        m.plain = assemble_cl();
        return m;
    }
    m.plain = assemble(false);
    m.differ = reduces;
    if (reduces) m.subgroups = assemble(true);
    return m;
}

constexpr detail::text emit(const Graph& g, std::string_view kernel_name, std::string_view source) {
    return emit_modules(g, kernel_name, source).plain;
}

}  // namespace wgsl_emit
}  // namespace plgpu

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

// A template argument spelled for an identifier: an enumerator's or a function's name, an integer in decimal, true or
// false. Arguments of any other type are all spelled "x".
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
