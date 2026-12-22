// plgpu/tensor.hpp: kernels from plain math. Optional: plgpu.hpp doesn't include it.
//
//   constexpr auto rms_norm(plgpu::tensor<2> x, plgpu::tensor<1> g, plgpu::scalar eps) {
//       return x * rsqrt(mean(x * x) + eps) * g;
//   }
//   auto kernel = device.load<plgpu::plan<rms_norm>>();
//   device.dispatch(*kernel, {.out = y, .x = x, .g = g, .eps = 1e-6f, .n = n}, plgpu::plan_count<rms_norm>(rows, n));
//
// The function says what to compute; plan<> decides how, and is an ordinary kernel for everything else in plgpu. Its
// arguments are the function's parameters by name, `out` for the result, and `n`, the length of a row.
//
//   - tensor<2>: a [rows, n] buffer. tensor<2, 1024> promises rows of at most 1024, so a row can stay in registers;
//   - tensor<1>: an [n] buffer, the same for every row;
//   - scalar: one float;
//   - sum, mean, max, min: over a row. One number per row, usable with the row's elements again;
//   - matmul(x, w): x [m, k] times w [n, k] transposed, a weight matrix as models store it. At most one per function;
//   - + - * /, comparisons, & | !, where, exp, log, sqrt, rsqrt, tanh, abs, max(a, b), min(a, b): element by element.
//
// The result is [rows, n], or [rows] if the function returns a reduction.
//
// The plan. A value that depends on a reduction isn't known until the whole row has been read, so the function is cut
// into sweeps over the row: RMSNorm takes two, the sum of squares and then the output. Without reductions there's one
// thread per element. With them there's one program per row:
//   - rows of any length: each sweep is a loop over tiles of 1024 elements. A value two sweeps need is computed twice,
//     which costs less than writing it to memory and reading it back;
//   - rows with a promised limit: the row is one tile, loaded once, and every sweep works on it in registers.
//
// With a matmul, a program computes one block of the [m, n] result and applies the rest of the function to it before
// storing it. The matrices can have any size; multiples of 64 rows and columns run fastest. The arguments end with m, n
// and k, and the grid comes from plan_groups:
//
//   constexpr auto project(plgpu::tensor<2> x, plgpu::tensor<2> w, plgpu::tensor<1> bias) {
//       return matmul(x, w) + bias;
//   }
//   device.dispatch(*kernel, {.out = y, .x = x, .w = w, .bias = b, .m = m, .n = n, .k = k},
//                   plgpu::plan_groups<project>(device, m, n));
#pragma once

#include <plgpu/plgpu.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <meta>
#include <optional>
#include <tuple>
#include <type_traits>
#include <vector>

namespace plgpu {

namespace detail {

// One operation of the function, on whole tensors.
struct MathNode {
    enum class Kind { vector, scalar, literal, length, unary, binary, where, reduce, matmul };
    Kind kind;
    Op op = Op::add;             // unary, binary, reduce
    int a = -1, b = -1, c = -1;  // operands; where: a ? b : c
    int param = -1;              // vector, scalar: the function's parameter
    int rank = 0;                // vector
    float imm = 0.0f;            // literal
    bool per_element = false;    // one value per element, else one per row
    bool is_mask = false;
    int sweep = 0;  // per element: the sweep that can compute it. Per row: how many sweeps must have finished
};
struct MathGraph {
    std::vector<MathNode> nodes;
};

struct math;

}  // namespace detail

// A value of the function: a node of its graph. Directly in plgpu, so that exp(x) finds plgpu::exp by itself.
class math_value {
public:
    constexpr math_value(detail::MathGraph* g, int id) : g_(g), id_(id) {}

    // Deleted with a hint, as plgpu::value's are.
    explicit operator bool() const = delete (
        "plgpu: a tensor has no value while the program compiles, so C++ `if` can't branch on it; use where(mask, a, b)");
    operator float() const = delete (
        "plgpu: a tensor isn't a number while the program compiles, so C++ functions can't take it; the functions for "
        "tensors are exp, log, sqrt, rsqrt, tanh, abs, max, min, where, sum, mean and matmul, without std::");

private:
    friend struct detail::math;
    detail::MathGraph* g_;
    int id_;
};

namespace detail {

template <class T>
concept math_traced = std::derived_from<T, math_value>;
template <class T>
concept math_operand = math_traced<T> || std::is_arithmetic_v<T>;

struct math {
    using Kind = MathNode::Kind;
    static constexpr int id(const math_value& v) { return v.id_; }

    static constexpr math_value make(MathGraph& g, MathNode n) {
        for (int x : {n.a, n.b, n.c}) {
            if (x < 0) continue;
            const MathNode& operand = g.nodes[std::size_t(x)];
            n.per_element = n.per_element || operand.per_element;
            n.sweep = std::max(n.sweep, operand.sweep);
        }
        if (n.kind == Kind::reduce) {
            n.per_element = false;
            ++n.sweep;
        }
        g.nodes.push_back(n);
        return {&g, int(g.nodes.size()) - 1};
    }
    template <math_operand A>
    static constexpr int lift(MathGraph& g, const A& a) {
        if constexpr (math_traced<A>) {
            return a.id_;
        } else {
            return make(g, {.kind = Kind::literal, .imm = float(a)}).id_;
        }
    }
    static constexpr const MathNode& node(const math_value& v) { return v.g_->nodes[std::size_t(v.id_)]; }

    template <class A, class B>
    static constexpr MathGraph& graph(const A& a, const B& b) {
        if constexpr (math_traced<A>) {
            return *a.g_;
        } else {
            return *b.g_;
        }
    }
    template <math_operand A, math_operand B>
    static constexpr math_value binary(Op op, const A& a, const B& b) {
        MathGraph& g = graph(a, b);
        const int x = lift(g, a), y = lift(g, b);
        const bool masks = is_bitwise(op);
        if (g.nodes[std::size_t(x)].is_mask != masks || g.nodes[std::size_t(y)].is_mask != masks) {
            trace_error(
                "plgpu: arithmetic and comparisons take numbers, & and | "
                "take comparisons; use where() between them");
        }
        return make(g, {.kind = Kind::binary, .op = op, .a = x, .b = y, .is_mask = masks || is_comparison(op)});
    }
    static constexpr math_value unary(Op op, const math_value& a) {
        if (node(a).is_mask != (op == Op::lnot)) {
            trace_error("plgpu: ! takes a comparison, the other functions take numbers");
        }
        return make(*a.g_, {.kind = Kind::unary, .op = op, .a = a.id_, .is_mask = op == Op::lnot});
    }
    static constexpr math_value reduce(Op op, const math_value& a) {
        if (node(a).is_mask)
            trace_error(
                "plgpu: sum, mean, max and min take numbers; use where(mask, "
                "1, 0) to count");
        if (!node(a).per_element) {
            trace_error(
                "plgpu: sum, mean, max and min take one value per element; "
                "this is already one number per row");
        }
        return make(*a.g_, {.kind = Kind::reduce, .op = op, .a = a.id_});
    }
    static constexpr math_value matmul(const math_value& a, const math_value& b) {
        for (const MathNode& n : a.g_->nodes) {
            if (n.kind == Kind::matmul) trace_error("plgpu: a plan<> function has at most one matmul; use two kernels");
        }
        if (node(a).kind != Kind::vector || node(a).rank != 2 || node(b).kind != Kind::vector || node(b).rank != 2) {
            trace_error(
                "plgpu: matmul(x, w) takes two tensor<2> parameters, not "
                "computed values");
        }
        return make(*a.g_, {.kind = Kind::matmul, .a = a.id_, .b = b.id_});
    }
    static constexpr math_value length(const math_value& like) { return make(*like.g_, {.kind = Kind::length}); }
    template <math_operand A, math_operand B>
    static constexpr math_value where(const math_value& mask, const A& a, const B& b) {
        MathGraph& g = *mask.g_;
        const int x = lift(g, a), y = lift(g, b);
        if (!node(mask).is_mask || g.nodes[std::size_t(x)].is_mask || g.nodes[std::size_t(y)].is_mask) {
            trace_error("plgpu: where(mask, a, b) takes a comparison and two numbers");
        }
        return make(g, {.kind = Kind::where, .a = mask.id_, .b = x, .c = y});
    }
};

}  // namespace detail

template <int Rank, int MaxRow = 0>
class tensor : public math_value {
    static_assert(Rank == 1 || Rank == 2, "plgpu: a tensor has 1 dimension [n] or 2 dimensions [rows, n]");
    static_assert(MaxRow >= 0 && MaxRow <= 1024, "plgpu: a row's limit is at most 1024; leave it out for longer rows");
    using math_value::math_value;
};
class scalar : public math_value {
    using math_value::math_value;
};

#define PLGPU_MATH_OPERATOR(symbol, name)                          \
    template <detail::math_operand A, detail::math_operand B>      \
        requires(detail::math_traced<A> || detail::math_traced<B>) \
    constexpr math_value operator symbol(const A& a, const B& b) { \
        return detail::math::binary(Op::name, a, b);               \
    }
PLGPU_MATH_OPERATOR(+, add)
PLGPU_MATH_OPERATOR(-, sub)
PLGPU_MATH_OPERATOR(*, mul)
PLGPU_MATH_OPERATOR(/, div)
PLGPU_MATH_OPERATOR(<, lt)
PLGPU_MATH_OPERATOR(<=, le)
PLGPU_MATH_OPERATOR(>, gt)
PLGPU_MATH_OPERATOR(>=, ge)
PLGPU_MATH_OPERATOR(==, eq)
PLGPU_MATH_OPERATOR(!=, ne)
PLGPU_MATH_OPERATOR(&, bit_and)
PLGPU_MATH_OPERATOR(|, bit_or)
#undef PLGPU_MATH_OPERATOR

constexpr math_value operator-(const math_value& a) { return detail::math::unary(Op::neg, a); }
constexpr math_value operator!(const math_value& a) { return detail::math::unary(Op::lnot, a); }
constexpr math_value exp(const math_value& a) { return detail::math::unary(Op::exp, a); }
constexpr math_value sqrt(const math_value& a) { return detail::math::unary(Op::sqrt, a); }
constexpr math_value rsqrt(const math_value& a) { return detail::math::unary(Op::rsqrt, a); }
constexpr math_value log(const math_value& a) { return detail::math::unary(Op::log, a); }
constexpr math_value tanh(const math_value& a) { return detail::math::unary(Op::tanh, a); }
constexpr math_value abs(const math_value& a) { return detail::math::unary(Op::abs, a); }

template <detail::math_operand A, detail::math_operand B>
    requires(detail::math_traced<A> || detail::math_traced<B>)
constexpr math_value max(const A& a, const B& b) {
    return detail::math::binary(Op::max, a, b);
}
template <detail::math_operand A, detail::math_operand B>
    requires(detail::math_traced<A> || detail::math_traced<B>)
constexpr math_value min(const A& a, const B& b) {
    return detail::math::binary(Op::min, a, b);
}
template <detail::math_operand A, detail::math_operand B>
constexpr math_value where(const math_value& mask, const A& a, const B& b) {
    return detail::math::where(mask, a, b);
}

// Over a row: one number per row.
constexpr math_value sum(const math_value& a) { return detail::math::reduce(Op::reduce_sum, a); }
constexpr math_value max(const math_value& a) { return detail::math::reduce(Op::reduce_max, a); }
constexpr math_value min(const math_value& a) { return detail::math::reduce(Op::reduce_min, a); }
constexpr math_value mean(const math_value& a) { return sum(a) / detail::math::length(a); }

// x [m, k] times the transpose of w [n, k]: [m, n].
constexpr math_value matmul(const math_value& x, const math_value& w) { return detail::math::matmul(x, w); }

namespace detail {

template <class T>
struct math_parameter {
    static constexpr int rank = -1;  // not one
};
template <int Rank, int MaxRow>
struct math_parameter<tensor<Rank, MaxRow>> {
    static constexpr int rank = Rank, max_row = MaxRow;
};
template <>
struct math_parameter<scalar> {
    static constexpr int rank = 0, max_row = 0;
};

template <class Fn>
struct math_function {
    static_assert(false,
                  "plgpu: plan<f> takes a function of plgpu::tensor and "
                  "plgpu::scalar parameters, by value");
};
template <class R, class... P>
struct math_function<R (*)(P...)> {
    static_assert(((math_parameter<P>::rank >= 0) && ...),
                  "plgpu: the parameters of a plan<> function are "
                  "plgpu::tensor<1>, tensor<2> or scalar, by value");
    static_assert(math_traced<R>, "plgpu: a plan<> function returns one tensor (`auto`)");
    static_assert(((math_parameter<P>::rank == 2) || ...), "plgpu: a plan<> function needs a tensor<2> parameter");

    // The tightest promise about the length of a row; 0: none.
    static constexpr int max_row = [] {
        int least = 0;
        for (int m : {math_parameter<P>::max_row...}) {
            if (m > 0 && (least == 0 || m < least)) least = m;
        }
        return least;
    }();

    // Run f on nodes for its parameters. Returns the result's node.
    static constexpr int trace(MathGraph& g, R (*f)(P...)) {
        int index = 0;
        auto parameter = [&]<class T>(std::type_identity<T>) {
            constexpr int kRank = math_parameter<T>::rank;
            const auto kind = kRank == 0 ? MathNode::Kind::scalar : MathNode::Kind::vector;
            return T(
                &g, math::id(math::make(g, {.kind = kind, .param = index++, .rank = kRank, .per_element = kRank > 0})));
        };
        std::tuple<P...> parameters{parameter(std::type_identity<P>{})...};  // braces: in order
        return math::id(std::apply(f, parameters));
    }
};

template <auto F>
constexpr int trace_math(MathGraph& g) {
    const int root = math_function<decltype(F)>::trace(g, F);
    if (g.nodes[std::size_t(root)].is_mask) {
        trace_error("plgpu: a plan<> function returns numbers; use where(mask, 1, 0)");
    }
    return root;
}

// What the choice of a plan needs to know about F.
struct MathShape {
    int sweeps = 0;  // before the last one; 0: no reductions
    bool matmul = false;
};
template <auto F>
consteval MathShape math_shape() {
    MathGraph g;
    try {
        const int root = trace_math<F>(g);
        return {g.nodes[std::size_t(root)].sweep,
                std::ranges::any_of(g.nodes, [](const MathNode& n) { return n.kind == MathNode::Kind::matmul; })};
    } catch (const trace_failure&) {  // reported by compile<>()
        return {};
    }
}

template <auto F>
struct plan_arguments {
    struct args;
    consteval {
        namespace meta = std::meta;
        std::vector<meta::info> members{meta::data_member_spec(^^plgpu::out<float>, {
                                                                                        .name = "out"})};
        for (meta::info p : meta::parameters_of(meta::reflect_function(*F))) {
            const meta::info type = meta::dealias(meta::remove_cv(meta::type_of(p)));
            members.push_back(meta::data_member_spec(type == ^^scalar ? ^^uniform<float> : ^^in<float>,
                                                     {
                                                         .name = meta::identifier_of(p)}));
        }
        for (const char* size : {"m", "n", "k"}) {
            if (*size != 'n' && !math_shape<F>().matmul) continue;
            members.push_back(meta::data_member_spec(^^uniform<int>, {
                                                                         .name = size}));
        }
        meta::define_aggregate(^^args, members);
    }
};

// Computes the function's nodes with a kernel context t, for one row or one element.
template <class Context, class Args>
struct planner {
    using Kind = MathNode::Kind;
    Context& t;
    const Args& p;
    const MathGraph& g;
    value base;                                // the index of the row's first element, or of this thread's element
    std::vector<std::optional<value>> done{};  // per node: its value, while it's in scope

    constexpr const MathNode& node(int x) const { return g.nodes[std::size_t(x)]; }

    // f(the argument of parameter node n): an in<float> or uniform<float>.
    template <class F>
    constexpr value argument(const MathNode& n, F f) {
        std::optional<value> out;
        int member = -1;  // `out` is the first one
        template for (constexpr auto m : argument_members<Args>()) {
            using M = typename[:std::meta::type_of(m):];
            if (member++ != n.param) continue;
            if constexpr (std::same_as<M, uniform<float>> || std::same_as<M, in<float>>) out = f(p.[:m:]);
        }
        return *out;
    }

    // The value of a parameter node: a tensor's elements at `index` (0 where ok is false), or a scalar.
    constexpr value read(const MathNode& n, const value& index, const value* ok) {
        return argument(n, [&]<class A>(const A& a) -> value {
            if constexpr (std::same_as<A, uniform<float>>) {
                return a;
            } else {
                return ok ? t.load(a, index, *ok, 0.0f) : t.load(a, index);
            }
        });
    }

    // Node x at positions `at` of the row; ok: the ones inside it.
    constexpr value compute(int x, const value& at, const value* ok) {
        if (auto& known = done[std::size_t(x)]) return *known;
        const MathNode& n = node(x);
        const value v = [&]() -> value {
            switch (n.kind) {
                case Kind::vector:
                    return read(n, n.rank == 2 ? base + at : at, ok);
                case Kind::scalar:
                    return read(n, at, ok);
                case Kind::literal:
                    return lift(*access::graph_of(base), n.imm);
                case Kind::length:
                    return cast<float>(value(p.n));
                case Kind::unary: {
                    const value a = compute(n.a, at, ok);
                    return n.op == Op::lnot ? !a : unary(n.op, a, false);
                }
                case Kind::binary: {
                    const value a = compute(n.a, at, ok), b = compute(n.b, at, ok);
                    return binary(n.op, a, b);
                }
                case Kind::where: {
                    const value m = compute(n.a, at, ok), a = compute(n.b, at, ok), b = compute(n.c, at, ok);
                    return plgpu::where(m, a, b);
                }
                case Kind::reduce:
                case Kind::matmul:
                    break;
            }
            trace_error("plgpu: internal error in plan<>: a reduction or matmul was used before it was computed");
            return base;
        }();
        done[std::size_t(x)] = v;
        return v;
    }
};

struct loop_parts {
    static constexpr value carry(context_base& t, const value& start) { return t.make_carry(start); }
    static constexpr value begin(context_base& t, const value& lo, const value& hi, int step) {
        return t.begin_loop(lo, hi, step);
    }
    static constexpr void yield(context_base& t, const value& carry, const value& next) { t.yield_to(carry, next); }
    static constexpr void end(context_base& t, const value& index) { t.end_loop(index); }
};

// Marks the nodes that computing x needs, reductions' operands left out unless `through`.
constexpr void reach(const MathGraph& g, int x, bool through, std::vector<bool>& seen) {
    if (x < 0 || seen[std::size_t(x)]) return;
    seen[std::size_t(x)] = true;
    const MathNode& n = g.nodes[std::size_t(x)];
    if ((n.kind == MathNode::Kind::reduce || n.kind == MathNode::Kind::matmul) && !through) return;
    for (int operand : {n.a, n.b, n.c}) reach(g, operand, through, seen);
}

constexpr float identity(Op reduction) {
    constexpr float kInfinity = std::numeric_limits<float>::infinity();
    return reduction == Op::reduce_sum ? 0.0f : reduction == Op::reduce_max ? -kInfinity : kInfinity;
}
constexpr value combine(Op reduction, const value& a, const value& b) {
    return binary(reduction == Op::reduce_sum ? Op::add : reduction == Op::reduce_max ? Op::max : Op::min, a, b);
}

// The plan without reductions: one thread per element.
template <auto F>
constexpr void elementwise(ctx& t, const typename plan_arguments<F>::args& p) {
    MathGraph g;
    const int root = trace_math<F>(g);
    if (!g.nodes[std::size_t(root)].per_element) {
        trace_error("plgpu: a plan<> function's result must depend on a tensor's elements");
    }
    const value i = t.global_id();
    planner<ctx, typename plan_arguments<F>::args> plan{t, p, g, i, {}};
    plan.done.resize(g.nodes.size());
    for (std::size_t x = 0; x < g.nodes.size(); ++x) {
        const MathNode& n = g.nodes[x];
        if (n.kind == MathNode::Kind::vector) plan.done[x] = plan.read(n, n.rank == 2 ? i : i % p.n, nullptr);
    }
    t.store(p.out, i, plan.compute(root, i, nullptr));
}

// The plan with reductions: one program per row, whose tiles are `Tile` elements long. OneTile: rows fit in one.
template <auto F, int Threads, int Tile, bool OneTile>
constexpr void rowwise(program<Threads>& t, const typename plan_arguments<F>::args& p) {
    using Args = typename plan_arguments<F>::args;
    MathGraph g;
    const int root = trace_math<F>(g);
    const MathNode result = g.nodes[std::size_t(root)];
    planner<program<Threads>, Args> plan{t, p, g, t.program_id() * p.n, {}};
    plan.done.resize(g.nodes.size());
    if (OneTile)
        t.require(p.n <= math_function<decltype(F)>::max_row, "rows are at most as long as tensor<2, limit> says");

    std::vector<bool> needed(g.nodes.size());
    reach(g, root, true, needed);
    // The nodes each sweep computes for every element, and the reductions it ends with.
    auto sweep = [&](int s) {
        const bool last = s == result.sweep;  // of a result per element: this sweep stores it
        std::vector<int> reductions;
        std::vector<bool> used(g.nodes.size());
        for (std::size_t x = 0; x < g.nodes.size(); ++x) {
            if (!needed[x] || g.nodes[x].kind != MathNode::Kind::reduce || g.nodes[x].sweep != s + 1) continue;
            reductions.push_back(int(x));
            reach(g, g.nodes[x].a, false, used);
        }
        if (last) reach(g, root, false, used);
        const value zero = lift(*access::graph_of(plan.base), 0);
        // Numbers that are the same for the whole row: once, before the loop.
        for (std::size_t x = 0; x < g.nodes.size(); ++x) {
            if (used[x] && !g.nodes[x].per_element) plan.compute(int(x), zero, nullptr);
        }
        auto tile = [&](const value& at) {  // the tile at positions `at`: what each reduction adds up
            const value ok = at < p.n;
            std::vector<value> out;
            for (int r : reductions) {
                const Op op = g.nodes[std::size_t(r)].op;
                const value v = plan.compute(g.nodes[std::size_t(r)].a, at, &ok);
                // Positions past the row's end must not count.
                const Lanes lanes = access::graph_of(v)->nodes[std::size_t(access::id(v))].lanes;
                const bool neutral = lanes.masked && lanes.known && lanes.v == identity(op);
                out.push_back(neutral ? v : plgpu::where(ok, v, identity(op)));
            }
            if (last) t.store(p.out, plan.base + at, plan.compute(root, at, &ok), ok);
            return out;
        };
        std::vector<value> totals;
        if constexpr (OneTile) {
            totals = tile(t.template arange<Tile>());
        } else {
            for (int r : reductions) {
                const float start = identity(g.nodes[std::size_t(r)].op);
                totals.push_back(loop_parts::carry(t, t.template full<float, Tile>(start)));
            }
            const value offset = loop_parts::begin(t, zero, p.n, Tile);
            const std::vector<value> parts = tile(offset + t.template arange<Tile>());
            for (std::size_t r = 0; r < parts.size(); ++r) {
                loop_parts::yield(t, totals[r], combine(g.nodes[std::size_t(reductions[r])].op, totals[r], parts[r]));
            }
            loop_parts::end(t, offset);
            // What the loop's body computed is out of scope after it.
            for (std::size_t x = 0; x < g.nodes.size(); ++x) {
                if (g.nodes[x].per_element) plan.done[x].reset();
            }
        }
        for (std::size_t r = 0; r < reductions.size(); ++r) {
            const auto x = std::size_t(reductions[r]);
            const Op op = g.nodes[x].op;
            plan.done[x] = op == Op::reduce_sum   ? plgpu::sum(totals[r])
                           : op == Op::reduce_max ? plgpu::max(totals[r])
                                                  : plgpu::min(totals[r]);
        }
    };
    const int sweeps = result.sweep + (result.per_element ? 1 : 0);
    for (int s = 0; s < sweeps; ++s) sweep(s);
    if (!result.per_element) {
        t.store(p.out, t.program_id(), plan.compute(root, lift(*access::graph_of(plan.base), 0), nullptr));
    }
}

// The plan with a matmul: one program per BM x BN block of the result, which walks k in steps of BK. AnySize: a block
// may reach past the matrices, where it reads zeros and stores nothing. Testing every element for that is slow, and few
// blocks need it, so the kernel has two versions of each loop, one with the tests and one without; all threads of a
// program take the same one, and the other runs zero times.
template <auto F, int BM, int BN, int BK, int Threads, bool AnySize>
constexpr void blockwise(program<Threads>& t, const typename plan_arguments<F>::args& p) {
    using Kind = MathNode::Kind;
    MathGraph g;
    const int root = trace_math<F>(g);
    int product = -1;
    std::vector<bool> used(g.nodes.size());  // by the function's elementwise part, on elements of the result
    reach(g, root, false, used);
    for (std::size_t x = 0; x < g.nodes.size(); ++x) {
        if (g.nodes[x].kind == Kind::reduce) {
            trace_error("plgpu: a plan<> function can't have both a matmul and a sum, mean, max or min");
        }
        if (g.nodes[x].kind == Kind::matmul) product = int(x);
    }
    if (!used[std::size_t(product)]) trace_error("plgpu: a plan<> function's result doesn't use its matmul");
    const MathNode matmul = g.nodes[std::size_t(product)];
    if (used[std::size_t(matmul.a)] || used[std::size_t(matmul.b)]) {
        trace_error("plgpu: a matmul's operands can't also be used element by element");
    }
    if constexpr (!AnySize) {
        t.require(p.m % BM == 0, "m is a multiple of the block's rows");
        t.require(p.n % BN == 0, "n is a multiple of the block's columns");
        t.require(p.k % BK == 0, "k is a multiple of the block's k step");
    }
    const value row0 = t.program_id(0) * BM, col0 = t.program_id(1) * BN;
    planner<program<Threads>, typename plan_arguments<F>::args> plan{t, p, g, row0, {}};

    // One step of the product: `total` plus the blocks of x and w at k0.
    auto step = [&]<bool Tested>(const value& k0, const value& total) {
        auto block = [&]<bool OfW>(int x) {
            return plan.argument(g.nodes[std::size_t(x)], [&]<class A>(const A& a) -> value {
                if constexpr (std::same_as<A, uniform<float>>) {
                    return row0;  // not reached: matmul() takes tensors only
                } else if constexpr (OfW && Tested) {
                    return t.template load_block_transposed<BK, BN>(a, col0, k0, p.k, bounds{0, p.n}, bounds{0, p.k},
                                                                    0);
                } else if constexpr (OfW) {
                    return t.template load_block_transposed<BK, BN>(a, col0, k0, p.k);
                } else if constexpr (Tested) {
                    return t.template load_block<BM, BK>(a, row0, k0, p.k, bounds{0, p.m}, bounds{0, p.k}, 0);
                } else {
                    return t.template load_block<BM, BK>(a, row0, k0, p.k);
                }
            });
        };
        const value a = block.template operator()<false>(matmul.a), b = block.template operator()<true>(matmul.b);
        return dot(a, b, total);
    };
    const value zeros = t.template zeros<float, BM, BN>();
    const value whole = (row0 + BM <= p.m) & (col0 + BN <= p.n);
    const value plain_k = AnySize ? plgpu::where(whole, p.k / BK * BK, 0) : value(p.k);  // the steps without tests
    value total =
        t.for_range(0, plain_k, BK, zeros, [&](auto k0, auto sum) { return step.template operator()<false>(k0, sum); });
    if constexpr (AnySize) {
        total = t.for_range(plain_k, p.k, BK, total,
                            [&](auto k0, auto sum) { return step.template operator()<true>(k0, sum); });
    }

    // The rest of the function on the block. An element past the matrix reads the last one's operands: it isn't stored.
    // After the loops, so that they don't hold the elements' positions in registers.
    const value row = row0 + t.template row_index<BM, BN>(), column = col0 + t.template col_index<BM, BN>();
    plan.done.resize(g.nodes.size());
    plan.done[std::size_t(product)] = total;
    for (std::size_t x = 0; x < g.nodes.size(); ++x) {
        const MathNode& n = g.nodes[x];
        if (!used[x] || n.kind != Kind::vector) continue;
        const value j = AnySize ? min(column, cast<unsigned>(value(p.n)) - 1u) : column;
        if (n.rank == 1) {
            plan.done[x] = plan.read(n, j, nullptr);
        } else {
            const value i = AnySize ? min(row, cast<unsigned>(value(p.m)) - 1u) : row;
            plan.done[x] = plan.read(n, i * p.n + j, nullptr);
        }
    }
    const value result = plan.compute(root, row0, nullptr);
    if constexpr (AnySize) {
        t.for_range(0, plgpu::where(whole, 1, 0), 1, [&](auto) { t.store_block(p.out, row0, col0, p.n, result); });
        t.for_range(0, plgpu::where(whole, 0, 1), 1,
                    [&](auto) { t.store(p.out, row * p.n + column, result, (row < p.m) & (column < p.n)); });
    } else {
        t.store_block(p.out, row0, col0, p.n, result);
    }
}

template <auto F>
consteval auto choose_plan() {
    constexpr int kMax = math_function<decltype(F)>::max_row;
    if constexpr (math_shape<F>().matmul) {
        return &blockwise<F, 64, 64, 16, 256, true>;
    } else if constexpr (math_shape<F>().sweeps == 0) {
        return &elementwise<F>;
    } else if constexpr (kMax == 0) {
        return &rowwise<F, 256, 1024, false>;
    } else {
        return &rowwise<F, 256, (kMax + 255) / 256 * 256, true>;
    }
}

}  // namespace detail

// The kernel for F, a function of tensors.
template <auto F>
inline constexpr auto plan = detail::choose_plan<F>();

// The kernel for an F with a matmul, with other block sizes: the variants a tuner compares. The result is computed in
// BM x BN blocks, k in steps of BK, and m, n and k must be multiples of them: without edges to handle it's faster. BM =
// Threads / 4 is fastest on Metal: each thread then does the function's other math on the part of the product it
// already holds in registers.
template <auto F, int BM, int BN, int BK, int Threads>
inline constexpr auto matmul_plan = &detail::blockwise<F, BM, BN, BK, Threads, false>;

// The count to dispatch plan<F> with.
template <auto F>
constexpr std::size_t plan_count(std::size_t rows, std::size_t n) {
    static_assert(!detail::math_shape<F>().matmul, "plgpu: a function with a matmul is dispatched with plan_groups");
    return detail::math_shape<F>().sweeps == 0 ? rows * n : rows;
}

// The grid to dispatch plan<F> with, for an F with a matmul whose result is [m, n].
template <auto F, int BM = 64, int BN = 64, class Device>
constexpr auto plan_groups(const Device&, std::size_t m, std::size_t n) {
    static_assert(detail::math_shape<F>().matmul, "plgpu: a function without a matmul is dispatched with plan_count");
    return typename Device::Groups{(m + BM - 1) / BM, (n + BN - 1) / BN, 1};
}

}  // namespace plgpu
