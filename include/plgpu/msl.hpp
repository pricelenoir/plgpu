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
#pragma once

#include <plgpu/detail/emit.hpp>
#include <plgpu/detail/format.hpp>
#include <plgpu/detail/text.hpp>
#include <plgpu/graph.hpp>
#include <plgpu/trace.hpp>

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
