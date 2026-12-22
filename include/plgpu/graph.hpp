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
#pragma once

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
