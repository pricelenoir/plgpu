// From a planned dispatch to a kernel.
//
// Everything rests on one function, lowering::compute: the value of node x at coordinates, one per axis. The programs
// below only decide which coordinates are the program's and which one is spread over its threads.
#pragma once

#include <plgpu/model/plan.hpp>
#include <plgpu/model/support.hpp>
#include <plgpu/plgpu.hpp>
#include <plgpu/tensor.hpp>

#include <array>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace plgpu::model {
using plgpu::value;

// The planned step of model M, cut to Layers layers, for Rows tokens at a time (1, or kRows: many) on Backend.
template <class M, int Layers, int Rows, class B>
struct Step {
    using Backend = B;
    static constexpr Tuning config = kTuning<B>;
    static constexpr StaticGraph g = kGraph<M, Layers, Rows>;
    static_assert(!g.error, std::string_view(g.error ? g.error : ""));  // a mistake in M::logits
    static constexpr StaticPlan p = make_plan<M, Layers, Rows>();
    static constexpr const Node& at(int x) { return g.nodes[unsigned(x)]; }
    static constexpr bool is_matrix(int x) { return g.matrix[unsigned(x)]; }
    static constexpr const Dispatch& dispatch(int d) { return p.dispatches[unsigned(d)]; }
    static constexpr int body(int d, int i) { return p.body[unsigned(dispatch(d).first_node + i)]; }
    static constexpr int read(int d, int i) { return p.reads[unsigned(dispatch(d).first_read + i)]; }
    // Columns of the matrix a stored value is in.
    static constexpr int columns(int x) {
        if (p.buffer[unsigned(x)] >= 0) return p.buffers[unsigned(p.buffer[unsigned(x)])].d[1];
        int n = 1;
        for (int i = 1; i < at(x).s.rank; ++i) n *= at(x).s.d[i];
        return n;
    }
    // The precision a value is stored in, KV caches aside.
    static constexpr Precision precision(int x) { return p.narrow[unsigned(x)] ? config.precision : Precision::f32; }
    static constexpr int root(int d, int i = 0) { return p.roots[unsigned(dispatch(d).first_root + i)]; }
};

constexpr bool has_axis(const Shape& s, int size) {
    for (int i = 0; i < s.rank; ++i)
        if (s.d[i] == size) return true;
    return false;
}

// What a dispatch does, from its body.
struct Work {
    int matrices = 0, matrix[4] = {};  // the sums with weights, in order
    int attend = -1;                   // the sum over or with the cache's rows
    bool softmax = false;              // ... over them, with reductions in its first operand
    bool reduces = false, embeds = false, needs_pos = false, needs_capacity = false, last = false;
    bool many = false;  // rows, not one
    int rows = -1;      // the node whose elements it computes: the root, or what an append adds
};
template <class S>
constexpr Work work_of(int d) {
    Work w;
    w.rows = S::root(d);
    if (S::at(w.rows).kind == Kind::append) w.rows = S::at(w.rows).in[1], w.needs_pos = w.needs_capacity = true;
    w.many = S::at(w.rows).s.d[0] == kRows;
    for (int i = 0; i < S::dispatch(d).nodes; ++i) {
        const int x = S::body(d, i);
        const Node& n = S::at(x);
        if (n.kind == Kind::einsum) {
            if (S::is_matrix(n.in[1]))
                w.matrix[w.matrices++] = x;
            else
                w.attend = x, w.softmax = w.reduces;
        }
        if (n.kind == Kind::reduce) w.reduces = true;
        if (n.kind == Kind::position) w.needs_pos = true;
        if (n.kind == Kind::gather) w.embeds = S::is_matrix(n.in[0]), w.needs_pos = true;
        if (n.kind == Kind::last) w.last = true;
        if (has_axis(n.s, kPositions) && n.kind != Kind::position && !w.many) w.needs_capacity = true;
    }
    if (w.attend >= 0) w.needs_pos = true, w.needs_capacity = !w.many;
    return w;
}

enum class Role { unused, matrix, cache, tokens, plain };
template <class S>
constexpr Role role_of(int d, int i) {
    const int r = S::read(d, i);
    const Node& n = S::at(r);
    if (S::is_matrix(r)) return Role::matrix;
    for (int b = 0; b < S::dispatch(d).nodes; ++b) {
        const Node& user = S::at(S::body(d, b));
        if (user.kind == Kind::append && user.in[0] == r) return Role::unused;
        if (user.kind == Kind::gather && user.in[1] == r) return Role::tokens;
    }
    // Steps of many tokens read a cache's rows as rows, from a matrix.
    return n.kind == Kind::append && S::p.buffer[unsigned(r)] < 0 ? Role::cache : Role::plain;
}

// The max over the last axis, the cache's positions, that a dispatch takes of stored value x: x's kernel, which
// computes it in blocks of positions, stores each block's max too, so that nothing has to read x again to find it. -1:
// none.
template <class S>
constexpr int max_of(int x) {
    const Shape& s = S::at(x).s;
    if (s.d[s.rank - 1] != kPositions) return -1;
    for (int b : S::p.body)
        if (S::at(b).kind == Kind::reduce && S::at(b).op == Op::reduce_max && S::at(b).in[0] == x) return b;
    return -1;
}

// Whether a matmul reads its weights dequantized into a scratch buffer.
template <class S>
constexpr bool unpacked(const Work& w) {
    return w.many && w.matrices > 0 && S::config.gemm_weights != WeightLayout::stored;
}
consteval std::meta::info in_of(Precision p) {
    return p == Precision::f16 ? ^^plgpu::in<plgpu::half> : ^^plgpu::in<float>;
}
consteval std::meta::info out_of(Precision p) {
    return p == Precision::f16 ? ^^plgpu::out<plgpu::half> : ^^plgpu::out<float>;
}

// y, then x0, x1, ... for what it reads, then the matrices as one (w, scales; or wf, dequantized), then what it needs
// of: pos, the position of row 0; capacity, the KV caches' positions; last, the last token's row; count, the tokens;
// width, a matmul's inner size: known here, but shader compilers unroll a loop with a constant end, and run out of
// registers.
// An append of many rows also writes them as rows.
template <class S, Format F, int D>
struct Arguments {
    struct args;
    consteval {
        namespace meta = std::meta;
        std::vector<meta::info> m;
        auto add = [&](meta::info type, std::string name) {
            m.push_back(meta::data_member_spec(type, {.name = name}));
        };
        const Work w = work_of<S>(D);
        const bool append = S::at(S::root(D)).kind == Kind::append;
        add(out_of(append ? S::config.kv_cache : S::precision(S::root(D))), "y");
        if (max_of<S>(S::root(D)) >= 0) add(^^plgpu::out<float>, "block_max");
        if (append && w.many) add(out_of(S::precision(S::root(D))), "rows");
        int next = 0;
        bool matrix = false;
        for (int i = 0; i < S::dispatch(D).reads; ++i) {
            const Role role = role_of<S>(D, i);
            matrix = matrix || role == Role::matrix;
            if (role == Role::matrix || role == Role::unused) continue;
            add(role == Role::cache    ? in_of(S::config.kv_cache)
                : role == Role::tokens ? ^^plgpu::in<int>
                                       : in_of(S::precision(S::read(D, i))),
                std::string("x") + char('0' + next++));
        }
        for (int i = 0; i < S::dispatch(D).reads; ++i)
            if (max_of<S>(S::read(D, i)) >= 0) add(^^plgpu::in<float>, "maxima");
        if (unpacked<S>(w))
            add(in_of(S::config.precision), "wf");
        else if (matrix)
            add(^^plgpu::in<storage_t<F>>, "w"), add(^^plgpu::in<scale_t>, "scales");
        if (w.needs_pos) add(^^plgpu::uniform<int>, "pos");
        if (w.needs_capacity) add(^^plgpu::uniform<int>, "capacity");
        if (w.last) add(^^plgpu::uniform<int>, "last");
        if (w.embeds && w.many) add(^^plgpu::uniform<int>, "count");
        if (w.many && w.matrices > 0) add(^^plgpu::uniform<int>, "width");
        meta::define_aggregate(^^args, m);
    }
};

// A coordinate: offset + v, v in [0, extent). Without v, just the offset.
struct Coord {
    std::optional<value> v{};
    int offset = 0, extent = 1;
    constexpr bool same(const Coord& o) const {
        return offset == o.offset && v.has_value() == o.v.has_value() &&
               (!v || plgpu::detail::access::id(*v) == plgpu::detail::access::id(*o.v));
    }
};
using Coords = std::array<Coord, 4>;

template <class S, int D, class Context, class Args>
struct lowering {
    Context& t;
    const Args& p;
    struct Known {
        int node;
        Coords at;
        value v;
    };
    std::vector<Known> known{};                  // values in scope
    std::vector<std::pair<int, value>> fixed{};  // sums and reductions already done, for the row at hand

    static constexpr bool is_read(int x) {
        for (int i = 0; i < S::dispatch(D).reads; ++i)
            if (S::read(D, i) == x) return true;
        return false;
    }
    constexpr value plain(const Coord& c, const value& like) const {
        if (!c.v) return plgpu::detail::lift(*plgpu::detail::access::graph_of(like), c.offset);
        return c.offset ? *c.v + c.offset : *c.v;
    }
    // Which row of positions of x `at` is in.
    constexpr value line(int x, const Coords& at) const {
        const Node& n = S::at(x);
        std::optional<value> sum;
        int offset = 0, stride = 1;
        for (int i = n.s.rank - 2; i >= 0; stride *= n.s.d[i--]) {
            const Coord& c = at[unsigned(i)];
            offset += c.offset * stride;
            if (!c.v) continue;
            const value v = stride == 1 ? *c.v : *c.v * stride;
            sum = sum ? *sum + v : v;
        }
        return offset ? *sum + offset : *sum;
    }
    // Where element `at` of x is in its buffer. KV caches keep a dimension's positions together: [heads, dims,
    // position]. An axis over the cache's positions has room for `capacity` of them.
    constexpr value index(int x, const Coords& at, bool cache) const {
        const Node& n = S::at(x);
        std::optional<value> sum;
        int offset = S::p.offset[unsigned(x)];
        auto add = [&](const Coord& c, int stride) {
            offset += c.offset * stride;
            if (!c.v) return;
            const value v = stride == 1 ? *c.v : *c.v * stride;
            sum = sum ? *sum + v : v;
        };
        if constexpr (requires { p.capacity; }) {
            if (cache) {
                int stride = 1;
                for (int i = n.s.rank - 1; i > 0; stride *= n.s.d[i--]) add(at[unsigned(i)], stride);
                if (offset) sum = sum ? *sum + offset : *sum;
                const value line = *sum * p.capacity;
                return at[0].v ? line + (at[0].offset ? *at[0].v + at[0].offset : *at[0].v) : line + at[0].offset;
            }
            if (n.s.d[n.s.rank - 1] == kPositions) {
                const Coord& last = at[unsigned(n.s.rank - 1)];
                return line(x, at) * p.capacity + (last.offset ? *last.v + last.offset : *last.v);
            }
        }
        int stride = S::p.stride[unsigned(x)];
        for (int i = n.s.rank - 1; i > 0; stride *= n.s.d[i--]) add(at[unsigned(i)], stride);
        add(at[0], n.s.rank > 1 ? S::columns(x) : 1);
        if (!sum) return plgpu::detail::lift(*plgpu::detail::access::graph_of(t.program_id()), offset);
        return offset ? *sum + offset : *sum;
    }
    constexpr value load(int x, const Coords& at) {
        int member = 1 + requires { p.rows; } + requires { p.block_max; };
        for (int i = 0; S::read(D, i) != x; ++i) {
            const Role r = role_of<S>(D, i);
            member += r != Role::matrix && r != Role::unused;
        }
        std::optional<value> v;
        int m = 0;
        template for (constexpr auto a : plgpu::detail::argument_members<Args>()) {
            using A = typename[:std::meta::type_of(a):];
            if constexpr (std::same_as<A, plgpu::in<float>> || std::same_as<A, plgpu::in<plgpu::half>>) {
                if (m == member) {
                    v = t.load(p.[:a:], index(x, at, S::at(x).kind == Kind::append&& S::p.buffer[unsigned(x)] < 0));
                    if constexpr (std::same_as<A, plgpu::in<plgpu::half>>) v = plgpu::cast<float>(*v);
                }
            }
            ++m;
        }
        return *v;
    }

    // Coordinates of an operand whose shape broadcasts to n's.
    static constexpr Coords broadcast_to(const Node& n, const Coords& at, const Node& operand) {
        Coords r;
        for (int i = n.s.rank - 1, j = operand.s.rank - 1; j >= 0; --i, --j)
            if (operand.s.d[j] != 1) r[unsigned(j)] = at[unsigned(i)];
        return r;
    }
    // The same element in a reshaped tensor's operand.
    static constexpr Coords reshaped(const Node& n, Coords at, const Node& operand) {
        Coords r;
        Shape a = n.s;
        int i = a.rank - 1;
        for (int j = operand.s.rank - 1; j >= 0; --j) {
            const int size = operand.s.d[j];
            if (size == 1) continue;
            while (a.d[i] == 1) --i;
            Coord& c = at[unsigned(i)];
            if (a.d[i] == size) {
                r[unsigned(j)] = c, --i;
            } else if (a.d[i] > size && size > 0) {  // part of an axis
                const value v = c.offset ? *c.v + c.offset : *c.v;
                r[unsigned(j)] = {v % size, 0, size};
                c = {v / size, 0, a.d[i] / size};
                a.d[i] /= size;
            } else {  // several axes
                Coord sum = c;
                int stride = a.d[i];
                for (--i; stride < size; stride *= a.d[i--]) {
                    const Coord& more = at[unsigned(i)];
                    sum.offset += more.offset * stride;
                    if (more.v) sum.v = sum.v ? *more.v * stride + *sum.v : *more.v * stride;
                    sum.extent = size;
                }
                r[unsigned(j)] = sum;
            }
        }
        return r;
    }

    constexpr value compute(int x, Coords at) {
        const Node& n = S::at(x);
        for (int i = 0; i < 4; ++i)
            if (i >= n.s.rank || n.s.d[i] == 1) at[unsigned(i)] = {};
        for (const auto& [node, v] : fixed)
            if (node == x) return v;
        for (const Known& k : known) {
            if (k.node != x) continue;
            bool same = true;
            for (unsigned i = 0; i < 4; ++i) same = same && k.at[i].same(at[i]);
            if (same) return k.v;
        }
        const value v = fresh(x, n, at);
        known.push_back({x, at, v});
        return v;
    }
    constexpr value fresh(int x, const Node& n, const Coords& at) {
        if (is_read(x)) return load(x, at);
        auto operand = [&](int k) { return compute(n.in[k], broadcast_to(n, at, S::at(n.in[k]))); };
        const unsigned last = unsigned(n.s.rank - 1);
        switch (n.kind) {
            case Kind::literal:
                return plgpu::detail::lift(*plgpu::detail::access::graph_of(t.program_id()), n.imm);
            case Kind::position:
                if (n.s.d[0] == kPositions) return *at[0].v;
                if constexpr (requires { p.pos; }) return at[0].v ? p.pos + plain(at[0], *at[0].v) : value(p.pos);
                break;
            case Kind::unary:
                return plgpu::detail::unary(n.op, operand(0), false);
            case Kind::binary: {
                const value a = operand(0), b = operand(1);
                return plgpu::detail::binary(n.op, a, b);
            }
            case Kind::where: {
                const value m = operand(0), a = operand(1), b = operand(2);
                return plgpu::where(m, a, b);
            }
            case Kind::reshape:
                return compute(n.in[0], reshaped(n, at, S::at(n.in[0])));
            case Kind::slice: {
                Coords c = at;
                c[last].offset += n.param;
                return compute(n.in[0], c);
            }
            case Kind::concat: {
                const int size = S::at(n.in[0]).s.d[last];
                const Coord& c = at[last];
                Coords in = at;
                if (c.offset + c.extent <= size) return compute(n.in[0], in);
                if (c.offset >= size) {
                    in[last].offset -= size;
                    return compute(n.in[1], in);
                }
                if (n.s.d[last] != 2 * size) plgpu::detail::trace_error("plgpu: concat takes two equal halves for now");
                const value i = c.offset ? *c.v + c.offset : *c.v;
                in[last] = {i % size, 0, size};
                const value a = compute(n.in[0], in), b = compute(n.in[1], in);
                return plgpu::where(i < size, a, b);
            }
            case Kind::gather:
                if constexpr (requires { p.pos; }) {
                    Coords row, c = at;
                    row[0] = at[0];
                    c[0] = {compute(n.in[1], row), 0, 1 << 30};
                    return compute(n.in[0], c);
                }
                break;
            case Kind::last:
                if constexpr (requires { p.last; }) {
                    Coords c = at;
                    c[0] = {value(p.last), 0, 1 << 30};
                    return compute(n.in[0], c);
                }
                break;
            default:
                break;
        }
        plgpu::detail::trace_error("plgpu: internal error in a plan: a sum was used before it was computed");
        return t.program_id();
    }
    // The row of a value of many rows that the root's row needs: in a kernel for the last token's row, that one.
    constexpr Coord token_row(const Coord& row) const {
        if constexpr (requires { p.last; })
            return {value(p.last), 0, 1 << 30};
        else
            return row;
    }
    // Coordinates of row i of x's elements, all axes but the last.
    static constexpr Coords row(const Node& n, const value& i) {
        Coords r;
        int left = 0;
        for (int a = 0; a + 1 < n.s.rank; ++a) left += n.s.d[a] != 1;
        value rest = i;
        for (int a = n.s.rank - 2; a >= 0; --a) {
            if (n.s.d[a] == 1) continue;
            r[unsigned(a)] = {--left ? rest % n.s.d[a] : rest, 0, n.s.d[a] > 0 ? n.s.d[a] : 1 << 30};
            if (left) rest = rest / n.s.d[a];
        }
        return r;
    }
    // Store the root's element whose row coordinates are `at`: v, or what the root's math makes of `at`.
    constexpr void store(const Coords& at) {
        const int root = S::root(D);
        const bool append = S::at(root).kind == Kind::append;
        const value v = compute(work_of<S>(D).rows, at);
        put(p.y, index(root, appended(at), append), v);
        if constexpr (requires { p.rows; }) put(p.rows, index(root, appended(at), false), v);
    }
    template <class T>
    constexpr void put(const plgpu::out<T>& y, const value& i, const value& v) {
        if constexpr (std::same_as<T, plgpu::half>)
            t.store(y, i, plgpu::cast<plgpu::half>(v));
        else
            t.store(y, i, v);
    }
    constexpr Coords appended(Coords at) const {
        if constexpr (requires { p.pos; }) {
            if (S::at(S::root(D)).kind == Kind::append)
                at[0] = {at[0].v ? p.pos + plain(at[0], *at[0].v) : value(p.pos), 0, 1 << 30};
        }
        return at;
    }
};

// How many reductions must have finished before node x of dispatch d can be computed for an element.
template <class S>
constexpr int depth(int d, int x) {
    bool inside = false;
    for (int i = 0; i < S::dispatch(d).nodes; ++i) inside = inside || S::body(d, i) == x;
    if (!inside) return 0;
    int r = 0;
    for (int o : S::at(x).in)
        if (o >= 0) r = std::max(r, depth<S>(d, o));
    return r + (S::at(x).kind == Kind::reduce);
}
constexpr value combine(Op op, const value& a, const value& b) {
    return op == Op::reduce_sum ? a + b : plgpu::max(a, b);
}
constexpr value finish(Op op, const value& tile) { return op == Op::reduce_sum ? plgpu::sum(tile) : plgpu::max(tile); }

// ---- The programs. Args: Arguments<S, F, D>::args.
template <class S, Format F, int D>
using args_t = typename Arguments<S, F, D>::args;

// How many of a matrix's columns a one-simdgroup program takes at a time: whole blocks of quantized weights.
constexpr int column_step(int width) {
    int step = kGemvDecodeBlock;
    while (width % step != 0) step /= 2;
    return step;
}
template <class S>
constexpr int step_of(int d) {
    const Work w = work_of<S>(d);
    return column_step(w.embeds ? S::at(S::root(d)).s.d[1] : S::at(S::at(w.matrix[0]).in[1]).s.d[1]);
}

// Rows of a matrix: one row, by the token's id.
template <class S, Format F, int D, int Step>
constexpr void planned_embed(plgpu::program<32, Step / 32>& t, const args_t<S, F, D>& p) {
    constexpr int kWidth = S::at(S::root(D)).s.d[1];
    auto at = t.program_id() * Step + t.template arange<Step>();
    t.store(p.y, at, dequant<F>(t, p, t.load(p.x0, p.pos) * kWidth + at, nullptr));
}

struct element_context {  // what compute() needs of a program, for one thread per element
    plgpu::ctx& t;
    constexpr value program_id() { return t.global_id(); }
    constexpr value load(const auto& buffer, const value& i) { return t.load(buffer, i); }
    constexpr void store(const auto& buffer, const value& i, const value& v) { t.store(buffer, i, v); }
};
// Elementwise math: one thread per element.
template <class S, Format F, int D>
constexpr void planned_elements(plgpu::ctx& t, const args_t<S, F, D>& p) {
    constexpr Work w = work_of<S>(D);
    constexpr const Node& n = S::at(w.rows);
    constexpr int kLast = n.s.d[n.s.rank - 1];
    element_context c{t};
    lowering<S, D, element_context, args_t<S, F, D>> l{c, p};
    auto i = t.global_id();
    Coords at = l.row(n, i / kLast);
    at[unsigned(n.s.rank - 1)] = {i % kLast, 0, kLast};
    l.store(at);
}

// Rows with reductions: one program per row, one sweep per depth.
constexpr int row_tile(int n) {
    int tile = 32;
    while (tile < 1024 && n % (2 * tile) == 0) tile *= 2;
    return tile;
}
template <class S, Format F, int D, int Threads, int V>
constexpr void planned_rows(plgpu::program<Threads, V>& t, const args_t<S, F, D>& p) {
    constexpr Work w = work_of<S>(D);
    constexpr const Node& n = S::at(w.rows);
    constexpr int kLast = n.s.d[n.s.rank - 1], kTile = row_tile(kLast);
    lowering<S, D, plgpu::program<Threads, V>, args_t<S, F, D>> l{t, p};
    const Coords row = l.row(n, t.program_id());
    auto coords = [&](const value& i, const Shape& s) {
        Coords at = row;
        at[unsigned(s.rank - 1)] = {i, 0, kLast};
        if (s.d[0] == kRows) at[0] = l.token_row(at[0]);
        return at;
    };
    const int sweeps = depth<S>(D, w.rows);
    for (int s = 0; s <= sweeps; ++s) {
        std::vector<int> reductions;
        for (int i = 0; i < S::dispatch(D).nodes; ++i) {
            const int x = S::body(D, i);
            if (S::at(x).kind == Kind::reduce && depth<S>(D, x) == s + 1) reductions.push_back(x);
        }
        auto tile = [&](const value& i) {
            std::vector<value> parts;
            for (int r : reductions) parts.push_back(l.compute(S::at(r).in[0], coords(i, S::at(r).s)));
            if (s == sweeps) l.store(coords(i, n.s));
            return parts;
        };
        std::vector<value> totals;
        if constexpr (kTile == kLast) {
            totals = tile(t.template arange<kTile>());
        } else {
            using loop = plgpu::detail::loop_parts;
            for (int r : reductions)
                totals.push_back(
                    loop::carry(t, t.template full<float, kTile>(S::at(r).op == Op::reduce_sum ? 0.0f : -1e38f)));
            const auto scope = l.known.size();
            const value zero = plgpu::detail::lift(*plgpu::detail::access::graph_of(t.program_id()), 0);
            const value end = plgpu::detail::lift(*plgpu::detail::access::graph_of(t.program_id()), kLast);
            const value from = loop::begin(t, zero, end, kTile);
            const std::vector<value> parts = tile(from + t.template arange<kTile>());
            for (std::size_t r = 0; r < parts.size(); ++r)
                loop::yield(t, totals[r], combine(S::at(reductions[r]).op, totals[r], parts[r]));
            loop::end(t, from);
            l.known.erase(l.known.begin() + std::ptrdiff_t(scope), l.known.end());
        }
        for (std::size_t r = 0; r < reductions.size(); ++r)
            l.fixed.push_back({reductions[r], finish(S::at(reductions[r]).op, totals[r])});
    }
}

// One row times matrices: one simdgroup computes a few outputs, and the math after the sums. Matrices whose sums meet
// in one result have their rows interleaved, so that a program has whole results.
template <class S, Format F, int D, int kStep>
constexpr void planned_products(plgpu::program<32, kStep / 32>& t, const args_t<S, F, D>& p) {
    constexpr Work w = work_of<S>(D);
    constexpr int kRows = kDecodeRows<F>;
    constexpr int kTogether = S::dispatch(D).roots == 1 ? w.matrices : 1;
    constexpr int kWidth = S::at(S::at(w.matrix[0]).in[1]).s.d[1];
    constexpr int kOutputs = [] {
        int n = 0;
        for (int i = 0; i < w.matrices; ++i) n += S::at(S::at(w.matrix[i]).in[1]).s.d[0];
        return n;
    }();
    static_assert(kRows % kTogether == 0);
    // The last program's rows past the matrix are zeros, and the result has room for them.
    static_assert(kOutputs % kRows == 0 || w.rows == w.matrix[0]);
    lowering<S, D, plgpu::program<32, kStep / 32>, args_t<S, F, D>> l{t, p};
    auto row0 = t.program_id() * kRows;
    auto sums = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return t.for_range(0, kWidth, kStep, std::tuple{((void)I, 0.0f)...}, [&](auto from, auto... c) {
            auto k = from + t.template arange<kStep>();
            const auto scope = l.known.size();
            Coords at;
            at[1] = {k, 0, kWidth};
            const value x = l.compute(S::at(w.matrix[0]).in[0], at);
            l.known.erase(l.known.begin() + std::ptrdiff_t(scope), l.known.end());
            return std::tuple{c + plgpu::sum(dequant<F>(t, p, (row0 + int(I)) * kWidth + k, nullptr) * x)...};
        });
    }(std::make_index_sequence<std::size_t(kRows)>{});
    const auto sum = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return std::array<value, std::size_t(kRows)>{std::get<I>(sums)...};
    }(std::make_index_sequence<std::size_t(kRows)>{});
    if constexpr (S::dispatch(D).roots > 1) {  // a stack: the sums are the results
        for (int i = 0; i < kRows; ++i) t.store(p.y, row0 + i, sum[unsigned(i)]);
    } else {
        for (int i = 0; i < kRows / kTogether; ++i) {
            l.fixed.clear(), l.known.clear();
            for (int m = 0; m < kTogether; ++m) l.fixed.push_back({w.matrix[m], sum[unsigned(i * kTogether + m)]});
            Coords at;
            at[1] = {t.program_id() * (kRows / kTogether), i, kOutputs / kTogether};
            l.store(at);
        }
    }
}

// The labels of a sum with a cache [l, g, d]: a[.. g r d] or a[.. g r l]. r, the queries that share keys, may be
// missing.
struct Attend {
    int g_size = 1, r_size = 1, d_size = 1;
    int a_g = -1, a_r = -1, a_last = -1, b_g = -1, out_g = -1, out_r = -1;  // axes
};
template <class S>
constexpr Attend attend_of(int x) {
    const Node& n = S::at(x);
    const Node &a = S::at(n.in[0]), &b = S::at(n.in[1]);
    Attend r;
    r.a_last = a.s.rank - 1, r.d_size = b.s.d[b.s.rank - 1];
    for (int i = 1; i + 1 < a.s.rank; ++i) {  // axis 0: the tokens
        const char c = n.label(0, i);
        if (a.s.d[i] == 1) continue;
        int in_b = -1, in_out = -1;
        for (int j = 0; j < b.s.rank; ++j)
            if (n.label(1, j) == c) in_b = j;
        for (int j = 0; j < n.s.rank; ++j)
            if (n.label(2, j) == c) in_out = j;
        if (in_b >= 0)
            r.g_size = a.s.d[i], r.a_g = i, r.b_g = in_b, r.out_g = in_out;
        else
            r.r_size = a.s.d[i], r.a_r = i, r.out_r = in_out;
    }
    return r;
}
// Queries one program serves: two that share their keys, if there are any, so that it reads those once.
constexpr int queries(const Attend& a) { return a.r_size % 2 == 0 ? 2 : 1; }

template <class S>
constexpr bool only_earlier_keys(int mask) {
    const Node& m = S::at(mask);
    if (m.op == Op::bit_and) return only_earlier_keys<S>(m.in[0]) || only_earlier_keys<S>(m.in[1]);
    return m.op == Op::le && S::at(m.in[0]).kind == Kind::position && S::at(m.in[0]).s.d[0] == kPositions;
}
// Whether scores x of keys after their query are a number whose exp is 0: a causal mask.
template <class S>
constexpr bool masks_later_keys(int x) {
    const Node& n = S::at(x);
    if (n.kind != Kind::where || S::at(n.in[2]).kind != Kind::literal || S::at(n.in[2]).imm > -1e30f) return false;
    return only_earlier_keys<S>(n.in[0]);
}

template <class S, int D>
struct heads {
    static constexpr Work w = work_of<S>(D);
    static constexpr Attend a = attend_of<S>(w.attend);
    static constexpr int kQueries = queries(a), kPerKey = a.r_size / kQueries;
    Coord g, r;  // r: the first query
    constexpr heads(const value& i) : g{kPerKey > 1 ? i / kPerKey : i, 0, a.g_size}, r{} {
        if (kPerKey > 1) r = {i % kPerKey * kQueries, 0, a.r_size};
    }
    static constexpr void put(Coords& at, int axis, const Coord& c, int more = 0) {
        if (axis < 0) return;
        at[unsigned(axis)] = c;
        at[unsigned(axis)].offset += more;
    }
    constexpr Coords a_at(int q, const Coord& last) const {
        Coords at;
        put(at, a.a_g, g), put(at, a.a_r, r, q), put(at, a.a_last, last);
        return at;
    }
    constexpr Coords b_at(const Coord& l, const Coord& d) const {
        Coords at;
        put(at, 0, l), put(at, a.b_g, g), put(at, 2, d);
        return at;
    }
    constexpr Coords out_at(int q, const Coord& last) const {
        Coords at;
        put(at, a.out_g, g), put(at, a.out_r, r, q), put(at, S::at(w.attend).s.rank - 1, last);
        return at;
    }
};

// Queries times the cache's rows: one simdgroup per (block of rows, pair of queries).
template <class S, Format F, int D>
constexpr void planned_scores(plgpu::program<32, kScoreKeys<S::config.kv_cache> / 32>& t, const args_t<S, F, D>& p) {
    using H = heads<S, D>;
    constexpr int kKeys = kScoreKeys<S::config.kv_cache>, kDims = H::a.d_size, kUnroll = 8, kGroup = 2,
                  kQ = H::kQueries;
    static_assert(kDims % kUnroll == 0);
    lowering<S, D, plgpu::program<32, kKeys / 32>, args_t<S, F, D>> l{t, p};
    const H h(t.program_id(1));
    const Coord keys{t.program_id(0) * kKeys + t.template arange<kKeys>(), 0, 1 << 30};
    const Node& n = S::at(H::w.attend);
    auto sums = [&]<std::size_t... Q>(std::index_sequence<Q...>) {
        return t.for_range(0, kDims, kUnroll, std::tuple{((void)Q, t.template zeros<float, kKeys>())...},
                           [&](auto d0, auto... c) {
                               std::array<value, sizeof...(Q)> s{c...};
                               const auto scope = l.known.size();
                               // Products are added in pairs first: half as many additions that wait for the one
                               // before. Twice the unrolling runs out of registers in OpenCL.
                               for (int u = 0; u < kUnroll; u += kGroup) {
                                   std::vector<value> part;
                                   for (int i = 0; i < kGroup; ++i) {
                                       const Coord d{d0, u + i, kDims - kUnroll + 1};
                                       const value k = l.compute(n.in[1], h.b_at(keys, d));
                                       for (int q = 0; q < kQ; ++q) {
                                           const value product = l.compute(n.in[0], h.a_at(q, d)) * k;
                                           if (i == 0)
                                               part.push_back(product);
                                           else
                                               part[unsigned(q)] = part[unsigned(q)] + product;
                                       }
                                   }
                                   for (int q = 0; q < kQ; ++q) s[unsigned(q)] = s[unsigned(q)] + part[unsigned(q)];
                               }
                               l.known.erase(l.known.begin() + std::ptrdiff_t(scope), l.known.end());
                               return std::tuple{s[Q]...};
                           });
    }(std::make_index_sequence<std::size_t(kQ)>{});
    [&]<std::size_t... Q>(std::index_sequence<Q...>) {
        ((l.fixed.clear(), l.known.clear(), l.fixed.push_back({H::w.attend, std::get<Q>(sums)}),
          l.store(h.out_at(int(Q), keys))),
         ...);
        if constexpr (requires { p.block_max; }) {
            const auto blocks = p.capacity / kKeys;
            ((l.fixed.clear(), l.known.clear(), l.fixed.push_back({H::w.attend, std::get<Q>(sums)}),
              t.store(p.block_max, l.line(S::root(D), h.out_at(int(Q), keys)) * blocks + t.program_id(0),
                      plgpu::max(l.compute(H::w.rows, h.out_at(int(Q), keys))))),
             ...);
        }
    }(std::make_index_sequence<std::size_t(kQ)>{});
}

// A softmax over the cache's rows and the sum it weighs: one simdgroup per (4 dimensions, pair of queries). The last
// division of the softmax, by a number per row, moves out of the sum.
// Whole tiles without masks: the stored scores past the last position must give weight 0 (see quiet_past_end).
template <class S, Format F, int D>
constexpr void planned_values(plgpu::program<32, 4>& t, const args_t<S, F, D>& p) {
    using H = heads<S, D>;
    constexpr int kTile = kValueTile, kDims = kValueDims, kQ = H::kQueries;
    constexpr const Node& n = S::at(H::w.attend);
    constexpr const Node& weights = S::at(n.in[0]);
    static_assert(weights.kind == Kind::binary && weights.op == Op::div && S::at(weights.in[1]).kind == Kind::reduce &&
                  S::at(weights.in[1]).op == Op::reduce_sum && S::at(weights.in[1]).in[0] == weights.in[0]);
    constexpr int kShare = weights.in[0], kDepth = depth<S>(D, kShare);  // e of e / sum(e)
    using L = lowering<S, D, plgpu::program<32, 4>, args_t<S, F, D>>;
    const H h(t.program_id(1));
    const value end = p.pos + 1;
    std::vector<L> l;
    for (int q = 0; q < kQ; ++q) l.push_back(L{t, p});
    auto clear = [&] {
        for (L& x : l) x.known.clear();
    };
    using loop = plgpu::detail::loop_parts;
    const value zero = plgpu::detail::lift(*plgpu::detail::access::graph_of(end), 0);
    for (int s = 0; s < kDepth; ++s) {
        std::vector<int> reductions;
        for (int i = 0; i < S::dispatch(D).nodes; ++i) {
            const int x = S::body(D, i);
            if (S::at(x).kind == Kind::reduce && x != weights.in[1] && depth<S>(D, x) == s + 1) reductions.push_back(x);
        }
        std::vector<value> totals;
        if constexpr (requires { p.maxima; }) {  // the rows' maxima, from their blocks'
            if (reductions.size() == 1 && max_of<S>(S::at(reductions[0]).in[0]) == reductions[0]) {
                constexpr int kKeys = kScoreKeys<S::config.kv_cache>;
                const auto blocks = p.capacity / kKeys, used = (end + kKeys - 1) / kKeys;
                for (int q = 0; q < kQ; ++q) totals.push_back(loop::carry(t, t.template full<float, kTile>(-1e30f)));
                const value from = loop::begin(t, zero, used, kTile);
                const value b = from + t.template arange<kTile>();
                std::vector<value> next;
                for (int q = 0; q < kQ; ++q)
                    next.push_back(plgpu::max(
                        totals[std::size_t(q)],
                        t.load(p.maxima, l[0].line(S::at(reductions[0]).in[0], h.a_at(q, {b, 0, 1 << 30})) * blocks + b,
                               b < used, -1e30f)));
                for (std::size_t i = 0; i < next.size(); ++i) loop::yield(t, totals[i], next[i]);
                loop::end(t, from);
                for (int q = 0; q < kQ; ++q)
                    l[unsigned(q)].fixed.push_back({reductions[0], plgpu::max(totals[std::size_t(q)])});
                continue;
            }
        }
        for (int q = 0; q < kQ; ++q)
            for (int r : reductions)
                totals.push_back(
                    loop::carry(t, t.template full<float, kTile>(S::at(r).op == Op::reduce_sum ? 0.0f : -1e30f)));
        const value from = loop::begin(t, zero, end, kTile);
        const Coord j{from + t.template arange<kTile>(), 0, 1 << 30};
        std::size_t c = 0;
        std::vector<value> next;
        for (int q = 0; q < kQ; ++q)
            for (int r : reductions)
                next.push_back(combine(S::at(r).op, totals[c++], l[unsigned(q)].compute(S::at(r).in[0], h.a_at(q, j))));
        for (std::size_t i = 0; i < next.size(); ++i) loop::yield(t, totals[i], next[i]);
        loop::end(t, from);
        clear();
        c = 0;
        for (int q = 0; q < kQ; ++q)
            for (int r : reductions) l[unsigned(q)].fixed.push_back({r, finish(S::at(r).op, totals[c++])});
    }
    constexpr int kCarries = kQ + kQ * kDims;
    const value d0 = t.program_id(0) * kDims;
    auto sums = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return t.for_range(0, end, kTile, std::tuple{((void)I, 0.0f)...}, [&](auto from, auto... c) {
            const Coord j{from + t.template arange<kTile>(), 0, 1 << 30};
            std::vector<value> e, v;
            for (int q = 0; q < kQ; ++q) e.push_back(l[unsigned(q)].compute(kShare, h.a_at(q, j)));
            for (int d = 0; d < kDims; ++d) v.push_back(l[0].compute(n.in[1], h.b_at(j, {d0, d, H::a.d_size})));
            clear();
            auto part = [&](int i) {
                return i < kQ ? plgpu::sum(e[unsigned(i)])
                              : plgpu::sum(e[unsigned((i - kQ) / kDims)] * v[unsigned((i - kQ) % kDims)]);
            };
            return std::tuple{c + part(int(I))...};
        });
    }(std::make_index_sequence<std::size_t(kCarries)>{});
    const auto sum = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return std::array<value, std::size_t(kCarries)>{std::get<I>(sums)...};
    }(std::make_index_sequence<std::size_t(kCarries)>{});
    for (int q = 0; q < kQ; ++q) {
        const value inverse = 1.0f / sum[unsigned(q)];
        for (int d = 0; d < kDims; ++d) {
            l[0].fixed.clear(), l[0].known.clear();
            l[0].fixed.push_back({H::w.attend, sum[unsigned(kQ + q * kDims + d)] * inverse});
            l[0].store(h.out_at(q, {d0, d, H::a.d_size}));
        }
    }
}
// The stored scores past the last position give weight 0.
template <class S, int D>
constexpr bool quiet_past_end() {
    const Work w = work_of<S>(D);
    for (int i = 0; i < S::dispatch(D).reads; ++i) {
        const Node& n = S::at(S::read(D, i));
        if (!has_axis(n.s, kPositions) || n.kind == Kind::append) continue;
        if (!masks_later_keys<S>(S::read(D, i))) return false;
    }
    return S::at(S::at(S::at(w.attend).in[0]).in[0]).op == Op::exp;
}

// ---- Many rows.
// Rows of a matrix, by the tokens' ids: a simdgroup per (step of columns, row). Rows past the last token repeat it.
template <class S, Format F, int D, int Step>
constexpr void planned_embed_rows(plgpu::program<32, Step / 32>& t, const args_t<S, F, D>& p) {
    constexpr int kWidth = S::at(S::root(D)).s.d[1];
    static_assert(S::precision(S::root(D)) == Precision::f32);
    auto column = t.program_id(0) * Step + t.template arange<Step>();
    auto row = t.program_id(1);
    auto token = t.load(p.x0, plgpu::min(p.pos + row, p.count - 1));
    t.store(p.y, row * kWidth + column, dequant<F>(t, p, token * kWidth + column, nullptr));
}

// Where an operand that is a stored value, seen through views, is: its rows from a coordinate on, its last axis at
// column + i.
struct Placed {
    int node;
    Coords at;
};
template <class L, class S>
constexpr Placed place(int x, Coords at) {
    while (S::at(x).kind == Kind::reshape || S::at(x).kind == Kind::slice) {
        const Node& n = S::at(x);
        if (n.kind == Kind::slice)
            at[unsigned(n.s.rank - 1)].offset += n.param;
        else
            at = L::reshaped(n, at, S::at(n.in[0]));
        x = n.in[0];
    }
    return {x, at};
}
template <class S>
constexpr int stored_behind(int x) {
    while (S::at(x).kind == Kind::reshape || S::at(x).kind == Kind::slice) x = S::at(x).in[0];
    return x;
}
// The argument that is read x.
template <class S, int D>
consteval int argument_of(int x) {
    int member = requires { requires S::at(S::root(D)).kind == Kind::append; } ? 2 : 1;
    for (int i = 0; S::read(D, i) != x; ++i) {
        const Role r = role_of<S>(D, i);
        member += r != Role::matrix && r != Role::unused;
    }
    return member;
}
template <class S, int D, int X, class Args>
constexpr const auto& argument(const Args& p) {
    return p.[:plgpu::detail::argument_members<Args>()[argument_of<S, D>(X)]:];
}

// Which row of the stored matrix a program's column j reads: matrices that make one result, or alternating ones, have
// their rows interleaved.
struct Products {
    int together, width, outputs;  // matrices per result; of one result: columns read, columns written
};
template <class S>
constexpr Products products_of(int d) {
    const Work w = work_of<S>(d);
    Products r{S::dispatch(d).roots == 1 ? w.matrices : 1, S::at(S::at(w.matrix[0]).in[1]).s.d[1], 0};
    for (int i = 0; i < w.matrices; ++i) r.outputs += S::at(S::at(w.matrix[i]).in[1]).s.d[0];
    r.outputs /= r.together;
    return r;
}

// Rows times matrices: blocks of BM rows and BN results. The math after the sums runs on the block.
template <class S, Format F, int D, int Threads>
constexpr void planned_matmul(plgpu::program<Threads>& t, const args_t<S, F, D>& p) {
    using L = lowering<S, D, plgpu::program<Threads>, args_t<S, F, D>>;
    constexpr Work w = work_of<S>(D);
    constexpr Products m = products_of<S>(D);
    constexpr int BM = 64, BN = S::config.gemm_columns, BK = S::config.gemm_k_step, kM = m.together,
                  kWidth = m.width;  // scalars: GCC 16 crashes on m.width in the lambdas
    constexpr Precision kP = S::config.precision;
    constexpr WeightLayout kLayout = S::config.gemm_weights;
    static_assert(m.width % BK == 0 && m.outputs % BN == 0);
    L l{t, p};
    auto row0 = t.program_id(0) * BM;
    auto block = t.program_id(1);
    auto col0 = block * BN;
    constexpr int a = stored_behind<S>(S::at(w.matrix[0]).in[0]);
    static_assert(S::p.stride[unsigned(a)] == 1 && S::p.offset[unsigned(a)] == 0 && S::columns(a) == m.width);
    auto weights = [&](auto k0, int which) {
        if constexpr (kLayout == WeightLayout::panels) {
            return t.template load_block<BK, BN>(p.wf, (block * kM + which) * kWidth + k0, 0, BN);
        } else if constexpr (kLayout == WeightLayout::rows) {
            return t.template load_block_transposed<BK, BN>(p.wf, col0, which ? k0 + which * kWidth : k0, kM * kWidth);
        } else {
            return t.template stage_transposed<BK, BN, 8>([&](auto j, auto kk) {
                auto v = dequant8<F>(t, p, ((col0 + j) * kM + which) * kWidth + k0 + kk);
                for (auto& x : v) x = to_precision<kP>(x);
                return v;
            });
        }
    };
    const auto sums = [&]<std::size_t... I>(std::index_sequence<I...>) {
        auto r = t.for_range(0, p.width, BK, std::tuple{((void)I, t.template zeros<float, BM, BN>())...},
                             [&](auto k0, auto... c) {
                                 auto x = t.template load_block<BM, BK>(argument<S, D, a>(p), row0, k0, kWidth);
                                 auto y = std::tuple{weights(k0, int(I))...};
                                 return std::tuple{plgpu::dot(x, std::get<I>(y), c)...};
                             });
        return std::array<value, sizeof...(I)>{std::get<I>(r)...};
    }(std::make_index_sequence<std::size_t(kM)>{});
    value result = sums[0];
    // Index tiles that nothing reads would still move the sums to another layout.
    if constexpr (S::dispatch(D).roots == 1 && w.rows != w.matrix[0]) {
        for (int i = 0; i < kM; ++i) l.fixed.push_back({w.matrix[i], sums[unsigned(i)]});
        Coords at;
        at[0] = {row0 + t.template row_index<BM, BN>(), 0, 1 << 30};
        at[1] = {col0 + t.template col_index<BM, BN>(), 0, m.outputs};
        result = l.compute(w.rows, at);
    }
    t.store_block(p.y, row0, col0, S::columns(S::root(D)), to_precision<S::precision(S::root(D))>(result));
}

// planned_matmul's weights as panels: panel q holds rows (q / together * BN + j) * together + q % together of the
// matrix, transposed, in one run of memory.
template <Format F, Precision P, int Columns, int Together>
constexpr void planned_panels(plgpu::program<256, 8>& t, const DequantPanelsArgs<F, P>& p) {
    t.require(p.count % kDequantWeightsBlock == 0, "count % 2048 == 0 (whole programs)");
    auto o = t.program_id() * kDequantWeightsBlock + t.arange<kDequantWeightsBlock>();
    auto line = o / Columns;
    auto panel = line / p.k;
    auto row = (panel / Together * Columns + o % Columns) * Together + panel % Together;
    t.store(p.wf, o, plgpu::cast<precision_t<P>>(dequant<F>(t, p, row * p.k + line % p.k, nullptr)));
}
template <class S, Format F, int D>
consteval auto unpack_kernel() {
    constexpr Tuning C = S::config;
    if constexpr (C.gemm_weights == WeightLayout::panels && products_of<S>(D).together > 1) {
        return planned_panels<F, C.precision, C.gemm_columns, products_of<S>(D).together>;
    } else {
        return dequant_for<F, C>();
    }
}

// A softmax over the cache's rows and the sum it weighs, for many queries: one pass, with the largest score so far and
// the sums relative to it carried along. Keys after the last query are never read: the scores must mask them.
template <class S, Format F, int D, int BQ, int BK, int Out, int Threads>
constexpr void planned_attention(plgpu::program<Threads>& t, const args_t<S, F, D>& p) {
    using L = lowering<S, D, plgpu::program<Threads>, args_t<S, F, D>>;
    constexpr Work w = work_of<S>(D);
    constexpr Attend a = attend_of<S>(w.attend);
    constexpr int HD = a.d_size;
    constexpr const Node& n = S::at(w.attend);
    constexpr const Node& weights = S::at(n.in[0]);
    constexpr int kShare = weights.in[0];
    constexpr const Node& share = S::at(kShare);
    constexpr const Node& above = S::at(share.in[0]);
    constexpr int kScore = above.in[0], kMax = above.in[1];
    static_assert(weights.op == Op::div && S::at(weights.in[1]).op == Op::reduce_sum &&
                      S::at(weights.in[1]).in[0] == kShare && share.op == Op::exp && above.op == Op::sub &&
                      S::at(kMax).op == Op::reduce_max && S::at(kMax).in[0] == kScore,
                  "attention's weights must be a softmax");
    constexpr int kDot = [] {
        for (int i = 0; i < S::dispatch(D).nodes; ++i)
            if (S::at(S::body(D, i)).kind == Kind::einsum) return S::body(D, i);
        return -1;
    }();
    static_assert(kDot != w.attend && masks_later_keys<S>(kScore));
    L l{t, p};
    auto row0 = t.program_id(0) * BQ;
    constexpr int kParts = HD / Out;  // programs per head: each computes Out of its result's columns
    auto head = kParts > 1 ? t.program_id(1) / kParts : t.program_id(1);
    auto part = t.program_id(1) % kParts * Out;
    Coord g{a.r_size > 1 ? head / a.r_size : head, 0, a.g_size}, r{};
    if (a.r_size > 1) r = {head % a.r_size, 0, a.r_size};
    auto coords = [&](const Coord& row, const Coord& last) {
        Coords at;
        at[0] = row, at[unsigned(a.a_last)] = last;
        if (a.a_g >= 0) at[unsigned(a.a_g)] = g;
        if (a.a_r >= 0) at[unsigned(a.a_r)] = r;
        return at;
    };
    // The first column of what a program reads.
    auto column = [&](int x, Coords at) {
        const Placed q = place<L, S>(x, at);
        Coords c = q.at;
        c[0] = {};
        return l.index(q.node, c, false);
    };
    Coords first;
    if (a.b_g >= 0) first[unsigned(a.b_g)] = g;
    constexpr int kQ = stored_behind<S>(S::at(kDot).in[0]), kK = S::at(kDot).in[1], kV = n.in[1];
    auto q = t.template load_block<BQ, HD>(argument<S, D, kQ>(p), row0, column(S::at(kDot).in[0], coords({}, {})),
                                           S::columns(kQ));
    auto k_col = column(kK, first), v_col = kParts > 1 ? column(kV, first) + part : column(kV, first);
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    const auto q0 = p.pos + row0;
    auto init =
        std::tuple{t.template full<BQ, 1>(kNegInf), t.template full<BQ, 1>(0.0f), t.template zeros<float, BQ, Out>()};
    auto [m, total, o] = t.for_range(0, q0 + BQ, BK, init, [&](auto k0, auto m, auto total, auto o) {
        auto kt = t.template load_block_transposed<HD, BK>(argument<S, D, kK>(p), k0, k_col, S::columns(kK));
        auto v = t.template load_block<BK, Out>(argument<S, D, kV>(p), k0, v_col, S::columns(kV));
        const Coords at = coords({row0 + t.template row_index<BQ, BK>(), 0, 1 << 30},
                                 {k0 + t.template col_index<BQ, BK>(), 0, 1 << 30});
        l.fixed.clear(), l.known.clear();
        l.fixed.push_back({kDot, plgpu::dot(q, kt, t.template zeros<float, BQ, BK>())});
        const value m_new = plgpu::max(m, plgpu::row_max(l.compute(kScore, at)));
        l.fixed.push_back({kMax, m_new});
        const value e = l.compute(kShare, at);
        const value fade = plgpu::exp(m - m_new);
        return std::tuple{m_new, total * fade + plgpu::row_sum(e),
                          o * fade + plgpu::dot(to_precision<S::config.flash_probabilities>(e), v,
                                                t.template zeros<float, BQ, Out>())};
    });
    l.fixed.clear(), l.known.clear();
    l.fixed.push_back({w.attend, o / total});
    const value d = t.template col_index<BQ, Out>();
    const Coords at = coords({row0 + t.template row_index<BQ, Out>(), 0, 1 << 30}, {kParts > 1 ? part + d : d, 0, HD});
    const value y_col = column(S::root(D), coords({}, {}));
    t.store_block(p.y, row0, kParts > 1 ? y_col + part : y_col, S::columns(S::root(D)),
                  to_precision<S::precision(S::root(D))>(l.compute(w.rows, at)));
}

// Whether Backend can run kernel K, for one that depends on block sizes: its shared memory must fit the GPU's. The
// kernel's text is made once, for this and for the runtime.
template <class Backend, auto K>
consteval bool fits() {
    using plgpu::wgsl_emit::Dialect;
    if constexpr (std::same_as<Backend, metal>)
        return !plgpu::detail::kMslSource<K, false>.error;
    else if constexpr (std::same_as<Backend, wgsl>)
        return !plgpu::detail::kWgslSources<K>.error;
    else if constexpr (std::same_as<Backend, opencl>)
        return !plgpu::detail::kWgslPart<K, false, Dialect::opencl>.error;
    else
        return !plgpu::detail::kWgslPart<K, false, Dialect::cuda>.error;
}

// The attention blocks: the backend's tuned ones if they fit, else the next smaller ones that do. If none does, the
// first, whose error the build then shows.
struct Blocks {
    int queries, keys, columns, threads;  // columns: of a head's result, per program
};
template <class S, Format F, int D, int Try = 0>
consteval Blocks attention_blocks() {
    constexpr Tuning C = S::config;
    // More columns than this don't fit a thread's registers: computing the scores again for the rest is faster.
    constexpr int kColumns = std::min(128, attend_of<S>(work_of<S>(D).attend).d_size);
    constexpr int divide[][2] = {{1, 1}, {1, 2}, {2, 1}, {2, 2}, {2, 4}, {4, 4}};  // queries, keys
    if constexpr (Try == std::size(divide)) {
        return {C.flash_queries, C.flash_keys, kColumns, C.flash_threads};
    } else {
        constexpr int q = C.flash_queries / divide[Try][0], k = C.flash_keys / divide[Try][1],
                      threads = std::min(C.flash_threads, q * k);
        if constexpr (fits<typename S::Backend, &planned_attention<S, F, D, q, k, kColumns, threads>>())
            return {q, k, kColumns, threads};
        else
            return attention_blocks<S, F, D, Try + 1>();
    }
}

template <class S, Format F, int D>
consteval auto choose() {
    constexpr Work w = work_of<S>(D);
    constexpr const Shape& s = S::at(w.rows).s;
    if constexpr (w.embeds && w.many)
        return &planned_embed_rows<S, F, D, step_of<S>(D)>;
    else if constexpr (w.embeds)
        return &planned_embed<S, F, D, step_of<S>(D)>;
    else if constexpr (w.many && w.matrices > 0)
        return &planned_matmul<S, F, D, S::config.gemm_threads>;
    else if constexpr (w.many && w.attend >= 0) {
        constexpr Blocks b = attention_blocks<S, F, D>();
        return &planned_attention<S, F, D, b.queries, b.keys, b.columns, b.threads>;
    } else if constexpr (w.matrices > 0)
        return &planned_products<S, F, D, step_of<S>(D)>;
    else if constexpr (w.attend >= 0 && !w.softmax)
        return &planned_scores<S, F, D>;
    else if constexpr (w.attend >= 0) {
        static_assert(quiet_past_end<S, D>());
        return &planned_values<S, F, D>;
    } else if constexpr (!w.reduces)
        return &planned_elements<S, F, D>;
    else if constexpr (s.d[s.rank - 1] <= 256)
        return &planned_rows < S, F, D, 32, row_tile(s.d[s.rank - 1]) >= 128 ? row_tile(s.d[s.rank - 1]) / 32 : 1 > ;
    else
        return &planned_rows<S, F, D, std::min(256, row_tile(s.d[s.rank - 1])), 1>;
}
template <class S, Format F, int D>
inline constexpr auto kPlanned = choose<S, F, D>();

struct Grid {
    std::size_t x = 1, y = 1;
};
template <class S, Format F, int D>
constexpr Grid grid(int pos, int rows = 1) {
    constexpr Work w = work_of<S>(D);
    constexpr const Shape& s = S::at(w.rows).s;
    std::size_t elements = 1;
    for (int i = 0; i < s.rank; ++i) elements *= std::size_t(s.d[i] > 0 ? s.d[i] : rows);
    if constexpr (w.embeds && w.many)
        return {std::size_t(s.d[1] / step_of<S>(D)), std::size_t(rows)};
    else if constexpr (w.embeds)
        return {elements / std::size_t(step_of<S>(D))};
    else if constexpr (w.many && w.matrices > 0)
        return {std::size_t(rows / 64), std::size_t(products_of<S>(D).outputs / S::config.gemm_columns)};
    else if constexpr (w.many && w.attend >= 0) {
        constexpr Attend a = attend_of<S>(w.attend);
        constexpr Blocks b = attention_blocks<S, F, D>();
        return {std::size_t(rows / b.queries), std::size_t(a.g_size * a.r_size * (a.d_size / b.columns))};
    } else if constexpr (w.matrices > 0) {
        std::size_t n = 0;
        for (int i = 0; i < w.matrices; ++i) n += std::size_t(S::at(S::at(w.matrix[i]).in[1]).s.d[0]);
        return {(n + std::size_t(kDecodeRows<F>) - 1) / std::size_t(kDecodeRows<F>)};
    } else if constexpr (w.attend >= 0) {
        using H = heads<S, D>;
        const std::size_t pairs = std::size_t(H::a.g_size * H::kPerKey);
        return {std::size_t(w.softmax ? H::a.d_size / kValueDims : score_blocks<S::config.kv_cache>(pos)), pairs};
    } else if constexpr (!w.reduces)
        return {elements};
    else
        return {elements / std::size_t(s.d[s.rank - 1])};
}
}  // namespace plgpu::model
