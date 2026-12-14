// Host twin of plgpu's tracer types: tiles are vectors, scalars have size 0. Build with -fwrapv.
#pragma once
#include <algorithm>
#include <memory>
#include <cstdint>
#include <limits>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <vector>
namespace hf {
template <class T>
struct hv {
    int n = 0;
    std::vector<T> d;
    int c = 0;  // n == 0: scalar in d[0]; c: columns of a 2-D tile
    T at(int i, int C = 0) const { return d[!n ? 0 : c == 1 && C > 1 ? i / C : i]; }
    T operator[](int) const = delete;
    hv<T> operator[](int k) { return {0, {d[k]}}; }
};
template <class T>
struct is_hv : std::false_type {};
template <class T>
struct is_hv<hv<T>> : std::true_type {};
template <class A>
auto lift(const A& a) {
    if constexpr (is_hv<A>::value)
        return a;
    else
        return hv<A>{0, {a}};
}
template <class A, class B>
concept some = is_hv<A>::value || is_hv<B>::value;
template <class F, class... A>
auto mapn(F f, const A&... a) {
    int n = std::max({a.n...}), c = std::max({a.c...});
    using R = decltype(f(a.at(0)...));
    hv<R> r;
    r.n = n;
    r.c = c;
    for (int i = 0; i < std::max(n, 1); ++i) r.d.push_back(f(a.at(i, c)...));
    return r;
}
#define BIN(op)                                                               \
    template <class A, class B>                                               \
        requires some<A, B>                                                   \
    auto operator op(const A& a, const B& b) {                                \
        return mapn([](auto x, auto y) { return x op y; }, lift(a), lift(b)); \
    }
BIN(+)
BIN(-)
BIN(*) BIN(/) BIN(%) BIN(<) BIN(<=) BIN(>) BIN(>=) BIN(==) BIN(!=) BIN(<<) BIN(>>)
#define BITS(op)                                                 \
    template <class A, class B>                                  \
        requires some<A, B>                                      \
    auto operator op(const A& a, const B& b) {                   \
        return mapn(                                             \
            [](auto x, auto y) {                                 \
                if constexpr (std::is_same_v<decltype(x), bool>) \
                    return bool(x op y);                         \
                else                                             \
                    return x op y;                               \
            },                                                   \
            lift(a), lift(b));                                   \
    }
    BITS(&) BITS(|) BITS(^) template <class T>
    auto operator-(const hv<T>& a) {
    return mapn([](auto x) { return -x; }, a);
}
inline auto operator!(const hv<bool>& a) {
    return mapn([](auto x) -> bool { return !x; }, a);
}
template <class T, class A>
auto cast(const hv<A>& a) {
    return mapn([](auto x) { return T(x); }, a);
}
template <class T>
hv<T> named(const char*, const hv<T>& a) {
    return a;
}
template <class A, class B>
    requires some<A, B>
auto max(const A& a, const B& b) {
    return mapn(
        [](auto x, auto y) {
            using C = decltype(x + y);
            return std::max<C>(x, y);
        },
        lift(a), lift(b));
}
template <class A, class B>
    requires some<A, B>
auto min(const A& a, const B& b) {
    return mapn(
        [](auto x, auto y) {
            using C = decltype(x + y);
            return std::min<C>(x, y);
        },
        lift(a), lift(b));
}
template <class A, class B>
auto where(const hv<bool>& m, const A& a, const B& b) {
    return mapn(
        [](bool c, auto x, auto y) {
            using C = decltype(x + y);
            return c ? C(x) : C(y);
        },
        m, lift(a), lift(b));
}
template <class T>
hv<T> sum(const hv<T>& a) {
    T s{};
    for (T x : a.d) s += x;
    return {0, {s}};
}
template <class T>
hv<T> max(const hv<T>& a) {
    return {0, {*std::max_element(a.d.begin(), a.d.end())}};
}
template <class T>
hv<T> min(const hv<T>& a) {
    return {0, {*std::min_element(a.d.begin(), a.d.end())}};
}
template <class T>
struct am {
    hv<T> best;
    hv<unsigned> index;
};
template <class T>
am<T> argmax(const hv<T>& a) {
    auto it = std::max_element(a.d.begin(), a.d.end());
    return {{0, {*it}}, {0, {unsigned(it - a.d.begin())}}};
}
template <class T>
hv<T> cumsum(const hv<T>& a) {
    hv<T> r = a;
    for (int i = 1; i < r.n; ++i) r.d[i] += r.d[i - 1];
    return r;
}
struct descending_t {};
inline constexpr descending_t descending{};
template <class T>
hv<T> sort(hv<T> a) {
    std::sort(a.d.begin(), a.d.end());
    return a;
}
template <class T>
hv<T> sort(hv<T> a, descending_t) {
    std::sort(a.d.begin(), a.d.end(), std::greater<>());
    return a;
}
template <class K, class V>
struct sr {
    hv<K> keys;
    hv<V> values;
};
template <class K, class V>
sr<K, V> sbk(const hv<K>& k, const hv<V>& v, bool desc) {
    std::vector<int> p(k.n);
    std::iota(p.begin(), p.end(), 0);
    std::stable_sort(p.begin(), p.end(), [&](int x, int y) { return desc ? k.d[x] > k.d[y] : k.d[x] < k.d[y]; });
    sr<K, V> r{{k.n, {}}, {k.n, {}}};
    for (int i : p) {
        r.keys.d.push_back(k.d[i]);
        r.values.d.push_back(v.d[i]);
    }
    return r;
}
template <class K, class V>
auto sort_by_key(const hv<K>& k, const hv<V>& v) {
    return sbk(k, v, false);
}
template <class K, class V>
auto sort_by_key(const hv<K>& k, const hv<V>& v, descending_t) {
    return sbk(k, v, true);
}
template <class T, class I>
hv<T> permute(const hv<T>& a, const hv<I>& i) {
    hv<T> r{a.n, {}};
    for (I x : i.d) r.d.push_back(a.d[std::min<unsigned>(unsigned(x), a.n - 1)]);
    return r;
}
template <class T>
hv<T> row_sum(const hv<T>& a) {
    hv<T> r{a.n / a.c, {}, 1};
    r.d.assign(r.n, 0);
    for (int i = 0; i < a.n; ++i) r.d[i / a.c] += a.d[i];
    return r;
}
template <class T>
hv<T> row_max(const hv<T>& a) {
    hv<T> r{a.n / a.c, {}, 1};
    r.d.assign(r.n, -1e30f);
    for (int i = 0; i < a.n; ++i) r.d[i / a.c] = std::max(r.d[i / a.c], a.d[i]);
    return r;
}
template <class A>
hv<float> dot(const hv<A>& a, const hv<A>& b, hv<float> acc) {
    const int C = acc.c, K = a.c, R = a.n / K;
    for (int i = 0; i < R; ++i)
        for (int k = 0; k < K; ++k)
            for (int j = 0; j < C; ++j) acc.d[i * C + j] += a.d[i * K + k] * b.d[k * C + j];
    return acc;
}
template <class L, class H>
struct bounds {
    L lo;
    H hi;
};
template <class L, class H>
bounds(L, H) -> bounds<L, H>;
template <class T>
struct in {
    const std::vector<T>* v;
};
template <class T>
struct out {
    std::vector<T>* v;
};
template <class T>
struct sh {
    std::shared_ptr<std::vector<T>> v;
};
struct prog {
    unsigned id, idy = 0;
    hv<unsigned> global_id() { return {0, {id}}; }
    template <class T, int N>
    sh<T> shared() {
        return {std::make_shared<std::vector<T>>(N, T(0))};
    }
    template <class B, class I, class V, class M>
    void add_(B& b, const I& i, const V& v, const M& m) {
        for (int k = 0; k < std::max({i.n, v.n, m.n, 1}); ++k)
            if (m.at(k)) b[i.at(k)] += v.at(k);
    }
    template <class T, class I, class V>
    void atomic_add(const sh<T>& b, const hv<I>& i, const V& v) {
        add_(*b.v, i, lift(v), hv<bool>{0, {true}});
    }
    template <class T, class I, class V>
    void atomic_add(const sh<T>& b, const hv<I>& i, const V& v, const hv<bool>& m) {
        add_(*b.v, i, lift(v), m);
    }
    template <class T, class I, class V>
    void atomic_add(const out<T>& b, const hv<I>& i, const V& v) {
        add_(*b.v, i, lift(v), hv<bool>{0, {true}});
    }
    template <class T, class I, class V>
    void atomic_add(const out<T>& b, const hv<I>& i, const V& v, const hv<bool>& m) {
        add_(*b.v, i, lift(v), m);
    }
    template <class T, class I>
    auto load(const sh<T>& b, const hv<I>& i) {
        return mapn([&](auto x) { return (*b.v)[x]; }, i);
    }
    template <class T, class I, class F>
    auto load(const sh<T>& b, const hv<I>& i, const hv<bool>& m, const F& f) {
        return mapn([&](auto x, bool c) { return c ? (*b.v)[x] : T(f); }, i, m);
    }
    hv<unsigned> program_id(int axis = 0) { return {0, {axis ? idy : id}}; }
    template <int R, int C>
    hv<unsigned> row_index() {
        hv<unsigned> r{R * C, {}, C};
        for (int i = 0; i < R * C; ++i) r.d.push_back(i / C);
        return r;
    }
    template <int R, int C>
    hv<unsigned> col_index() {
        hv<unsigned> r{R * C, {}, C};
        for (int i = 0; i < R * C; ++i) r.d.push_back(i % C);
        return r;
    }
    template <class T, int R, int C, class V>
    hv<T> full(const V& v) {
        hv<T> r{R * C, {}, C};
        r.d.assign(R * C, T(lift(v).at(0)));
        return r;
    }
    template <int R, int C, class T, class I, class J, class L>
    auto load_block(const in<T>& b, const I& row, const J& col, const L& ld) {
        return cast<T>(load(
            b, (cast<unsigned>(lift(row)) + row_index<R, C>()) * ld + cast<unsigned>(lift(col)) + col_index<R, C>()));
    }
    template <int R, int C, class T, class I, class J, class L>
    auto load_block_transposed(const in<T>& b, const I& row, const J& col, const L& ld) {
        return cast<T>(load(
            b, (cast<unsigned>(lift(row)) + col_index<R, C>()) * ld + cast<unsigned>(lift(col)) + row_index<R, C>()));
    }
    template <int R, int C, class T, class I, class J, class L, class A, class B, class X, class Y>
    auto load_block(const in<T>& b, const I& row, const J& col, const L& ld, bounds<A, B> r, bounds<X, Y> c, float f) {
        auto rr = cast<int>(lift(row)) + cast<int>(row_index<R, C>()),
             cc = cast<int>(lift(col)) + cast<int>(col_index<R, C>());
        return load(b, rr * cast<int>(lift(ld)) + cc,
                    (rr >= lift(r.lo)) & (rr < lift(r.hi)) & (cc >= lift(c.lo)) & (cc < lift(c.hi)), f);
    }
    template <int R, int C, class T, class I, class J, class L, class A, class B, class X, class Y>
    auto load_block_transposed(const in<T>& b, const I& row, const J& col, const L& ld, bounds<A, B> r, bounds<X, Y> c,
                               float f) {
        auto rr = cast<int>(lift(row)) + cast<int>(col_index<R, C>()),
             cc = cast<int>(lift(col)) + cast<int>(row_index<R, C>());
        return load(b, rr * cast<int>(lift(ld)) + cc,
                    (rr >= lift(r.lo)) & (rr < lift(r.hi)) & (cc >= lift(c.lo)) & (cc < lift(c.hi)), f);
    }
    template <int R, int C, int W = 1, class F>
    auto stage(F f) {
        return f(row_index<R, C>(), col_index<R, C>());
    }
    template <int R, int C, int W = 1, class F>
    auto stage_transposed(F f) {
        return f(col_index<R, C>(), row_index<R, C>());
    }
    template <class T, class I, class J, class L>
    void store_block(const out<T>& b, const I& row, const J& col, const L& ld, const hv<T>& t) {
        for (int i = 0; i < t.n; ++i)
            (*b.v)[(lift(row).at(0) + i / t.c) * lift(ld).at(0) + lift(col).at(0) + i % t.c] = t.d[i];
    }
    template <int N>
    hv<unsigned> arange() {
        hv<unsigned> r{N, {}};
        for (int i = 0; i < N; ++i) r.d.push_back(i);
        return r;
    }
    template <int N, class V>
    auto full(const V& v) {
        auto s = lift(v);
        using T = decltype(s.at(0));
        hv<T> r{N, {}};
        r.d.assign(N, s.at(0));
        return r;
    }
    template <class T, class I>
    auto load(const in<T>& b, const hv<I>& i) {
        return mapn([&](auto x) { return (*b.v)[x]; }, i);
    }
    template <class T, class I, class F>
    auto load(const in<T>& b, const hv<I>& i, const hv<bool>& m, const F& f) {
        return mapn([&](auto x, bool c) { return c ? (*b.v)[x] : T(f); }, i, m);
    }
    template <class T, class I, class V>
    void store(const out<T>& b, const hv<I>& i, const hv<V>& v) {
        static_assert(std::is_same_v<T, V>);
        for (int k = 0; k < std::max(i.n, 1); ++k) (*b.v)[i.at(k)] = v.at(k);
    }
    template <class T, class I, class V>
    void store(const out<T>& b, const hv<I>& i, const hv<V>& v, const hv<bool>& m) {
        static_assert(std::is_same_v<T, V>);
        for (int k = 0; k < std::max(i.n, 1); ++k)
            if (m.at(k)) (*b.v)[i.at(k)] = v.at(k);
    }
    template <class L, class H, class... C, class B>
    auto for_range(const L& lo, const H& hi, int step, const std::tuple<C...>& init, B body) {
        auto c = init;
        using X = decltype(lift(lo).at(0) + lift(hi).at(0));
        for (X i = lift(lo).at(0); i < X(lift(hi).at(0)); i += step)
            c = std::apply([&](auto... x) { return body(hv<decltype(i)>{0, {i}}, x...); }, c);
        return c;
    }
    template <class L, class H, class C, class B>
    auto for_range(const L& lo, const H& hi, int step, const hv<C>& init, B body) {
        auto c = init;
        using X = decltype(lift(lo).at(0) + lift(hi).at(0));
        for (X i = lift(lo).at(0); i < X(lift(hi).at(0)); i += step) c = body(hv<X>{0, {i}}, c);
        return c;
    }
};
}  // namespace hf
