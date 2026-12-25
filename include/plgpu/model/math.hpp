// A model's forward pass as math on whole tensors, and the graph it makes. The graph is built and planned in constant
// evaluation: nothing here runs when the program does.
#pragma once

#include <plgpu/graph.hpp>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string_view>
#include <utility>

namespace plgpu::model {

// A growable array for constant evaluation, where each call inside std::vector's operator[] counts against the
// compiler's limit on operations. Indexed with int. Moves only.
template <class T>
class list {
public:
    constexpr list() = default;
    constexpr list(int n, T v) { assign(n, v); }
    constexpr list(list&& o) noexcept
        : p_(std::exchange(o.p_, nullptr)), n_(std::exchange(o.n_, 0)), room_(std::exchange(o.room_, 0)) {}
    constexpr list& operator=(list&& o) noexcept {
        std::swap(p_, o.p_), std::swap(n_, o.n_), std::swap(room_, o.room_);
        return *this;
    }
    constexpr ~list() { delete[] p_; }
    constexpr void assign(int n, T v) {
        delete[] p_;
        p_ = new T[unsigned(n)], n_ = room_ = n;
        for (int i = 0; i < n; ++i) p_[i] = v;
    }
    constexpr void push_back(T v) {
        if (n_ == room_) grow(room_ ? 2 * room_ : 8);
        p_[n_++] = std::move(v);
    }
    constexpr void append(const list& o) {
        for (int i = 0; i < o.n_; ++i) push_back(o.p_[i]);
    }
    constexpr T& operator[](int i) { return p_[i]; }
    constexpr const T& operator[](int i) const { return p_[i]; }
    constexpr int size() const { return n_; }
    constexpr T& back() { return p_[n_ - 1]; }
    constexpr bool operator==(const list& o) const {
        if (n_ != o.n_) return false;
        for (int i = 0; i < n_; ++i)
            if (p_[i] != o.p_[i]) return false;
        return true;
    }
    constexpr const T* begin() const { return p_; }
    constexpr const T* end() const { return p_ + n_; }

private:
    T* p_ = nullptr;
    int n_ = 0, room_ = 0;
    constexpr void grow(int room) {
        T* q = new T[unsigned(room)];
        for (int i = 0; i < n_; ++i) q[i] = std::move(p_[i]);
        delete[] p_;
        p_ = q, room_ = room;
    }
};

// Sizes known only when the program runs: this step's tokens, if it isn't a step of one, and the positions in the KV
// caches (this step's included).
inline constexpr int kRows = -1, kPositions = -2;

struct Shape {
    int rank = 0;
    int d[4] = {1, 1, 1, 1};
    constexpr Shape() = default;
    constexpr Shape(std::initializer_list<int> s) {
        if (s.size() > 4) plgpu::detail::trace_error("plgpu: tensors have at most 4 axes");
        for (int x : s) d[rank++] = x;
    }
    constexpr int last() const { return d[rank - 1]; }
    constexpr bool operator==(const Shape&) const = default;
};

namespace detail {
// A mistake in a model's math: what is wrong and the shapes at hand. make_graph() catches it, and the build shows it as
// its first error line; with -DPLGPU_TRACE_LOCATION, the compiler shows the line of the math instead.
struct math_error {
    char text[400] = {};
    int n = 0;
    constexpr void put(std::string_view s) {
        for (char c : s)
            if (n + 1 < int(std::size(text))) text[n++] = c;
    }
    constexpr void put(int x) {
        if (x >= 10) put(x / 10);
        const char digit = char('0' + x % 10);
        put(std::string_view(&digit, 1));
    }
    constexpr void put(const Shape& s) {
        put("[");
        for (int i = 0; i < s.rank; ++i) {
            if (i) put(", ");
            if (s.d[i] == kRows)
                put("rows");
            else if (s.d[i] == kPositions)
                put("positions");
            else
                put(s.d[i]);
        }
        put("]");
    }
};
template <class... Shapes>
constexpr void fail(std::string_view what, const Shapes&... shapes) {
    math_error e;
    e.put("plgpu: "), e.put(what);
    if constexpr (sizeof...(shapes) > 0) {
        e.put(". Here: ");
        int i = 0;
        ((e.put(i++ ? " and " : ""), e.put(shapes)), ...);
    }
#ifdef PLGPU_TRACE_LOCATION
    plgpu::detail::trace_error("");
#else
    throw e;
#endif
}
}  // namespace detail

enum class Kind : std::uint8_t {
    input,
    weight,
    state,  // leaves in memory
    literal,
    position,  // leaves without memory; position: the index along axis 0
    unary,
    binary,
    where,  // element by element, operands broadcast as in NumPy
    reshape,
    slice,
    concat,  // on the last axis (slice, concat); reshape never reorders
    reduce,  // over the last axis, which becomes 1
    einsum,  // two operands, summed over the labels the result lacks
    append,  // a state with this step's rows added: [kPositions, ...]
    gather,  // rows of a table
    last,    // the last token's row
};
struct Node {
    Kind kind;
    Op op = Op::add;
    int in[3] = {-1, -1, -1};
    Shape s;
    float imm = 0;
    int param = -1;            // leaves: which one. slice: the first index
    std::uint32_t eq[3] = {};  // einsum: the axes' labels, one per byte, the first one lowest
    constexpr char label(int part, int i) const { return char(eq[part] >> 8 * i & 255); }
    constexpr bool operator==(const Node&) const = default;
};

struct Leaf {  // a leaf's name in the checkpoint; layer >= 0 stands for the # in it
    char name[56] = {};
    int layer = -1;
    bool transposed = false;  // stored [k, n] there, for a matrix [n, k]
    constexpr std::string_view view() const { return name; }
};

struct Graph {
    list<Leaf> leaves;  // by Node::param
    list<Node> n;
    list<int> table{1024, -1};  // open addressing: equal nodes are one node
    list<int> roots;            // appends, then the result

    static constexpr std::uint32_t hash(const Node& x) {
        std::uint32_t h = std::uint32_t(x.kind) * 31 + std::uint32_t(x.op);
        for (int i : x.in) h = h * 16777619u ^ std::uint32_t(i);
        h = h * 16777619u ^ std::uint32_t(x.param);
        h = h * 16777619u ^ std::uint32_t(x.s.d[x.s.rank ? x.s.rank - 1 : 0]);
        h = h * 16777619u ^ __builtin_bit_cast(std::uint32_t, x.imm);
        return h ^ h >> 15;
    }
    constexpr void place(int i) {
        int at = int(hash(n[i]) % unsigned(table.size()));
        while (table[at] >= 0) at = (at + 1) % table.size();
        table[at] = i;
    }
    constexpr int add(const Node& x) {
        int at = int(hash(x) % unsigned(table.size()));
        for (; table[at] >= 0; at = (at + 1) % table.size()) {
            if (n[table[at]] == x) return table[at];
        }
        n.push_back(x);
        table[at] = n.size() - 1;
        if (n.size() * 2 > table.size()) {
            table.assign(table.size() * 4, -1);
            for (int i = 0; i < n.size(); ++i) place(i);
        }
        return n.size() - 1;
    }
    constexpr int leaf(Kind kind, const Shape& s, std::string_view name, int layer, bool transposed = false) {
        Leaf l{.layer = layer, .transposed = transposed};
        if (name.size() >= std::size(l.name)) detail::fail("a weight's name is over 55 letters");
        std::ranges::copy(name, l.name);
        leaves.push_back(l);
        return add({.kind = kind, .s = s, .param = leaves.size() - 1});
    }
};

struct tensor {
    Graph* g;
    int id;
    constexpr const Shape& shape() const { return g->n[id].s; }
    constexpr int size(int axis) const { return shape().d[axis]; }  // rows: axis 0 of what a step computes
    constexpr int last() const { return shape().last(); }
};

namespace detail {
constexpr Shape broadcast(const Shape& a, const Shape& b) {
    Shape r;
    r.rank = std::max(a.rank, b.rank);
    for (int i = 0; i < r.rank; ++i) {
        const int x = i < r.rank - a.rank ? 1 : a.d[i - (r.rank - a.rank)];
        const int y = i < r.rank - b.rank ? 1 : b.d[i - (r.rank - b.rank)];
        if (x != y && x != 1 && y != 1) {
            fail("elementwise math: sizes differ on an axis where neither is 1", a, b);
        }
        r.d[i] = x == 1 ? y : x;
    }
    return r;
}
constexpr tensor lift(Graph* g, float v) { return {g, g->add({.kind = Kind::literal, .imm = v})}; }
constexpr tensor unary(Op op, tensor a) {
    return {a.g, a.g->add({.kind = Kind::unary, .op = op, .in = {a.id, -1, -1}, .s = a.shape()})};
}
constexpr tensor binary(Op op, tensor a, tensor b) {
    return {a.g,
            a.g->add({.kind = Kind::binary, .op = op, .in = {a.id, b.id, -1}, .s = broadcast(a.shape(), b.shape())})};
}
constexpr tensor reduce(Op op, tensor a) {
    if (a.shape().rank == 0) fail("a sum or a max needs an axis");
    Shape s = a.shape();
    s.d[s.rank - 1] = 1;
    return {a.g, a.g->add({.kind = Kind::reduce, .op = op, .in = {a.id, -1, -1}, .s = s})};
}
}  // namespace detail

#define PLGPU_TENSOR_OP(sym, name)                                                                                 \
    constexpr tensor operator sym(tensor a, tensor b) { return detail::binary(Op::name, a, b); }                   \
    constexpr tensor operator sym(tensor a, float b) { return detail::binary(Op::name, a, detail::lift(a.g, b)); } \
    constexpr tensor operator sym(float a, tensor b) { return detail::binary(Op::name, detail::lift(b.g, a), b); }
PLGPU_TENSOR_OP(+, add)
PLGPU_TENSOR_OP(-, sub)
PLGPU_TENSOR_OP(*, mul)
PLGPU_TENSOR_OP(/, div)
PLGPU_TENSOR_OP(<=, le)
#undef PLGPU_TENSOR_OP
constexpr tensor operator&(tensor a, tensor b) { return detail::binary(Op::bit_and, a, b); }  // masks

constexpr tensor exp(tensor a) { return detail::unary(Op::exp, a); }
constexpr tensor sqrt(tensor a) { return detail::unary(Op::sqrt, a); }
constexpr tensor rsqrt(tensor a) { return detail::unary(Op::rsqrt, a); }
constexpr tensor tanh(tensor a) { return detail::unary(Op::tanh, a); }
constexpr tensor where(tensor mask, tensor a, float b) {
    return {a.g, a.g->add({.kind = Kind::where,
                           .in = {mask.id, a.id, detail::lift(a.g, b).id},
                           .s = detail::broadcast(mask.shape(), a.shape())})};
}
// Over the last axis, which stays, with size 1.
constexpr tensor sum(tensor a) { return detail::reduce(Op::reduce_sum, a); }
constexpr tensor max(tensor a) { return detail::reduce(Op::reduce_max, a); }
constexpr tensor mean(tensor a) { return sum(a) * (1.0f / float(a.last())); }

constexpr tensor reshape(tensor a, Shape s) {
    auto product = [](const Shape& x) {  // of the sizes; a run-time size counts as a prime of its own
        long long n = 1;
        for (int i = 0; i < x.rank; ++i) n *= x.d[i] == kRows ? 1'000'003 : x.d[i] == kPositions ? 1'000'033 : x.d[i];
        return n;
    };
    if (product(a.shape()) != product(s)) {
        detail::fail("reshape: the new shape has another number of elements", a.shape(), s);
    }
    return {a.g, a.g->add({.kind = Kind::reshape, .in = {a.id, -1, -1}, .s = s})};
}
// Columns [first, first + count) of the last axis.
constexpr tensor slice(tensor a, int first, int count) {
    Shape s = a.shape();
    s.d[s.rank - 1] = count;
    if (first < 0 || count < 1 || first + count > a.last()) {
        detail::fail("slice: columns past the end of the last axis", a.shape(), s);
    }
    return {a.g, a.g->add({.kind = Kind::slice, .in = {a.id, -1, -1}, .s = s, .param = first})};
}
// Side by side on the last axis.
constexpr tensor concat(tensor a, tensor b) {
    Shape s = a.shape();
    s.d[s.rank - 1] = b.last();
    if (!(s == b.shape())) detail::fail("concat: sizes differ before the last axis", a.shape(), b.shape());
    s.d[s.rank - 1] += a.last();
    return {a.g, a.g->add({.kind = Kind::concat, .in = {a.id, b.id, -1}, .s = s})};
}
// The positions of x's rows in the text. For a KV cache: of all its rows.
constexpr tensor position(tensor x) { return {x.g, x.g->add({.kind = Kind::position, .s = {x.size(0)}})}; }
// Rows of a table.
constexpr tensor gather(tensor table, tensor index) {
    if (index.shape().rank != 1) detail::fail("gather: the index must have one axis", index.shape());
    Shape s = table.shape();
    s.d[0] = index.size(0);
    return {table.g, table.g->add({.kind = Kind::gather, .in = {table.id, index.id, -1}, .s = s})};
}
// The row of a step's last token.
constexpr tensor last(tensor x) {
    Shape s = x.shape();
    if (s.d[0] == 1) return x;
    s.d[0] = 1;
    return {x.g, x.g->add({.kind = Kind::last, .in = {x.id, -1, -1}, .s = s})};
}
// A product summed over the axes whose label the result lacks: einsum("tk,nk->tn", x, w).
constexpr tensor einsum(std::string_view eq, tensor a, tensor b) {
    Node x{.kind = Kind::einsum, .in = {a.id, b.id, -1}};
    int part = 0, at = 0, ranks[3] = {};
    for (char c : eq) {
        if (c == ',' || c == '>') {
            if (++part == 3) break;
            at = 0;
        } else if (c != '-' && c != ' ') {
            if (at == 4) detail::fail("einsum: tensors have at most 4 axes");
            x.eq[part] |= std::uint32_t(c) << 8 * at++;
            ranks[part] = at;
        }
    }
    if (part != 2 || ranks[0] != a.shape().rank || ranks[1] != b.shape().rank) {
        detail::fail("einsum: write \"ab,cb->ac\", with one letter for each axis", a.shape(), b.shape());
    }
    auto size = [&](char c) {
        int found = 0;
        for (int side : {0, 1})
            for (int i = 0; i < ranks[side]; ++i) {
                if (x.label(side, i) != c) continue;
                const int d = (side ? b : a).size(i);
                if (found && d != found) detail::fail("einsum: one letter, two sizes", a.shape(), b.shape());
                found = d;
            }
        if (!found) detail::fail("einsum: the result has a letter that no operand has");
        return found;
    };
    for (int side : {0, 1})
        for (int i = 0; i < ranks[side]; ++i) size(x.label(side, i));
    for (int i = 0; i < ranks[2]; ++i) x.s.d[x.s.rank++] = size(x.label(2, i));
    return {a.g, a.g->add(x)};
}
// Rows x times a matrix w [outputs, inputs].
constexpr tensor matmul(tensor x, tensor w) {
    if (x.shape().rank != 2 || w.shape().rank != 2 || x.last() != w.last()) {
        detail::fail("matmul(x, w): x is [rows, k] and w is [n, k], with the same k", x.shape(), w.shape());
    }
    return einsum("tk,nk->tn", x, w);
}

// ---- What models are written with. Functions, not nodes: the planner sees only what's above.
constexpr tensor rms_norm(tensor x, tensor gain, float eps) { return x * rsqrt(mean(x * x) + eps) * gain; }
constexpr tensor softmax(tensor x) {
    tensor e = exp(x - max(x));
    return e / sum(e);
}
constexpr tensor silu(tensor x) { return x / (exp(-1.0f * x) + 1.0f); }
constexpr tensor gelu(tensor x) { return 0.5f * x * (1.0f + tanh(0.7978845608f * (x + 0.044715f * x * x * x))); }
// Rotary position embedding of x [..., d]: cos and sin have d / 2 columns.
constexpr tensor rope(tensor x, tensor cos, tensor sin) {
    const int half = x.last() / 2;
    tensor a = slice(x, 0, half), b = slice(x, half, half);
    return concat(a * cos - b * sin, b * cos + a * sin);
}

// What a model's math reads: the checkpoint's weights, by name, tables the host makes, and KV caches. A # in a name
// stands for `layer`.
struct Source {
    Graph* g;
    int layers;     // the model's
    int layer = 0;  // the one being written: for (from.layer = 0; from.layer < from.layers; ++from.layer)

    constexpr tensor weight(Shape s, std::string_view name) { return leaf(Kind::weight, s, name, false); }
    // A matrix [n, k] that the checkpoint stores as [k, n].
    constexpr tensor transposed(Shape s, std::string_view name) { return leaf(Kind::weight, s, name, true); }
    // Rows `index` of a table with `columns` columns and a row for each position, which the host makes: the model's
    // table(name, positions).
    constexpr tensor table(int columns, std::string_view name, tensor index) {
        return gather(leaf(Kind::input, {kPositions, columns}, name, false), index);
    }
    // The KV cache `name` of this layer with this step's rows at its end: [positions, ...].
    constexpr tensor cache(std::string_view name, tensor rows) {
        Shape s = rows.shape();
        s.d[0] = kPositions;
        const int state = g->leaf(Kind::state, s, name, layer);
        const int id = g->add({.kind = Kind::append, .in = {state, rows.id, -1}, .s = s});
        g->roots.push_back(id);
        return {g, id};
    }

private:
    constexpr tensor leaf(Kind k, Shape s, std::string_view name, bool transposed) {
        return {g, g->leaf(k, s, name, name.find('#') == name.npos ? -1 : layer, transposed)};
    }
};

}  // namespace plgpu::model
