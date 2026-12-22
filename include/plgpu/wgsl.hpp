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
#pragma once

#include <plgpu/detail/emit.hpp>
#include <plgpu/detail/format.hpp>
#include <plgpu/detail/text.hpp>
#include <plgpu/graph.hpp>
#include <plgpu/trace.hpp>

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
    // are cheaper, but not free. A scalar carry that each step only adds a tile's sum to (c
    // = c + sum(x), read nowhere else in the loop) keeps a per-thread partial instead, in the sum node's variable, and
    // is reduced once after the loop. Float sums are reassociated.
    std::vector<int> deferred_sum(g.nodes.size(), -1);   // carry -> its sum node
    std::vector<int> deferred_loop(g.nodes.size(), -1);  // carry -> its loop_begin
    std::vector<bool> deferred(g.nodes.size(), false);   // a deferred sum, or the add and yield it replaces
    if (cl) {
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
            if (loop_of[static_cast<std::size_t>(s)] != begin)
                continue;  // a sum from before the loop is added as it is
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
            deferred_sum[static_cast<std::size_t>(c)] = s;
            deferred_loop[static_cast<std::size_t>(c)] = begin;
            deferred[static_cast<std::size_t>(s)] = deferred[static_cast<std::size_t>(add)] = deferred[y] = true;
        }
    }

    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& n = g.nodes[i];
        if (skip[i] || (deferred[i] && n.op != Op::reduce_sum)) continue;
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
                if (deferred[i]) {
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
                if (const int s = deferred_sum[i]; s >= 0) {  // this thread's partial of the deferred sums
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
                    if (deferred_loop[c] != n.a) continue;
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
                    const int s = deferred_sum[c], ty = type_index(g.nodes[static_cast<std::size_t>(s)].type);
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
