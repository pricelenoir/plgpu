// plgpu/detail/emit.hpp: what the shader emitters share: operand references, tile splits, the contiguity analysis
// behind vector loads, and the parts of their output that are spelled alike in every language.
#pragma once

#include <plgpu/detail/text.hpp>
#include <plgpu/graph.hpp>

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
