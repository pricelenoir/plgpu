// A model graph's values on the CPU, in double, straight from the math.
#pragma once

#include <plgpu/model/math.hpp>

#include <cmath>
#include <map>
#include <span>
#include <vector>

namespace plgpu_test {
using namespace plgpu::model;
using plgpu::Op;
using Values = std::vector<double>;

struct Run {
    std::span<const Node> n_;
    int T, L;
    std::map<int, Values> leaves{};
    int last_row = T - 1;

    int size(int d) const { return d == kRows ? T : d == kPositions ? L : d; }
    int count(const Shape& s) const {
        int c = 1;
        for (int i = 0; i < s.rank; ++i) c *= size(s.d[i]);
        return c;
    }
    // Where element `at` of shape `to` reads an operand of shape `from`, broadcast.
    int project(int at, const Shape& to, const Shape& from) const {
        int out = 0, stride = 1;
        for (int i = to.rank - 1, j = from.rank - 1; i >= 0; --i, --j) {
            const int d = size(to.d[i]), x = at % d;
            at /= d;
            if (j < 0) continue;
            const int f = size(from.d[j]);
            if (f != 1) out += x * stride;
            stride *= f;
        }
        return out;
    }
    template <class Get>  // Get: the values of an operand
    Values eval(int id, Get&& get) const {
        const Node& n = n_[std::size_t(id)];
        const int c = count(n.s);
        Values r(static_cast<std::size_t>(c));
        auto shape = [&](int k) -> const Shape& { return n_[std::size_t(n.in[k])].s; };
        auto each = [&](auto f) {
            for (int i = 0; i < c; ++i) r[std::size_t(i)] = f(i);
        };
        auto in = [&](int k, int i) { return get(n.in[k])[std::size_t(project(i, n.s, shape(k)))]; };
        const int last = n.s.rank ? size(n.s.d[n.s.rank - 1]) : 1;
        switch (n.kind) {
            case Kind::literal:
                each([&](int) { return double(n.imm); });
                break;
            case Kind::position:
                each([&](int i) { return n.s.d[0] == kPositions ? i : L - T + i; });
                break;
            case Kind::unary:
                each([&](int i) {
                    const double x = in(0, i);
                    switch (n.op) {
                        case Op::exp:
                            return std::exp(x);
                        case Op::sqrt:
                            return std::sqrt(x);
                        case Op::rsqrt:
                            return 1 / std::sqrt(x);
                        case Op::tanh:
                            return std::tanh(x);
                        default:
                            throw "unary";
                    }
                });
                break;
            case Kind::binary:
                each([&](int i) {
                    const double x = in(0, i), y = in(1, i);
                    switch (n.op) {
                        case Op::add:
                            return x + y;
                        case Op::sub:
                            return x - y;
                        case Op::mul:
                            return x * y;
                        case Op::div:
                            return x / y;
                        case Op::le:
                            return double(x <= y);
                        case Op::bit_and:
                            return double(x != 0 && y != 0);
                        default:
                            throw "binary";
                    }
                });
                break;
            case Kind::where:
                each([&](int i) { return in(0, i) != 0 ? in(1, i) : in(2, i); });
                break;
            case Kind::reshape:
                r = get(n.in[0]);
                break;
            case Kind::slice: {
                const int from = size(shape(0).d[n.s.rank - 1]);
                each([&](int i) { return get(n.in[0])[std::size_t(i / last * from + n.param + i % last)]; });
                break;
            }
            case Kind::concat: {
                const int a = size(shape(0).d[n.s.rank - 1]), b = last - a;
                each([&](int i) {
                    const int row = i / last, x = i % last;
                    return x < a ? get(n.in[0])[std::size_t(row * a + x)] : get(n.in[1])[std::size_t(row * b + x - a)];
                });
                break;
            }
            case Kind::reduce: {
                const int len = size(shape(0).d[n.s.rank - 1]);
                each([&](int i) {
                    double v = n.op == Op::reduce_sum ? 0 : -INFINITY;
                    for (int j = 0; j < len; ++j) {
                        const double x = get(n.in[0])[std::size_t(i * len + j)];
                        v = n.op == Op::reduce_sum ? v + x : std::max(v, x);
                    }
                    return v;
                });
                break;
            }
            case Kind::einsum: {
                int extent[128] = {};
                std::vector<char> labels;
                for (int k : {0, 1})
                    for (int i = 0; i < shape(k).rank; ++i) {
                        const char l = n.label(k, i);
                        if (!extent[int(l)]) labels.push_back(l);
                        extent[int(l)] = size(shape(k).d[i]);
                    }
                // One loop per label, the last one innermost; each step moves the three positions by their strides.
                struct Loop {
                    int extent, at = 0;
                    std::ptrdiff_t stride[3] = {};
                };
                std::vector<Loop> loops;
                for (char l : labels) {
                    Loop o{extent[int(l)]};
                    const Shape* shapes[3] = {&shape(0), &shape(1), &n.s};
                    for (int part = 0; part < 3; ++part) {
                        std::ptrdiff_t stride = 1;
                        for (int i = shapes[part]->rank - 1; i >= 0; --i) {
                            if (n.label(part, i) == l) o.stride[part] += stride;
                            stride *= size(shapes[part]->d[i]);
                        }
                    }
                    loops.push_back(o);
                }
                const Values &a = get(n.in[0]), &b = get(n.in[1]);
                std::ptrdiff_t at[3] = {};
                for (bool more = true; more;) {
                    r[std::size_t(at[2])] += a[std::size_t(at[0])] * b[std::size_t(at[1])];
                    more = false;
                    for (std::size_t k = loops.size(); k-- > 0 && !more;) {
                        Loop& o = loops[k];
                        more = ++o.at < o.extent;
                        for (int part = 0; part < 3; ++part)
                            at[part] += more ? o.stride[part] : -o.stride[part] * (o.extent - 1);
                        if (!more) o.at = 0;
                    }
                }
                break;
            }
            case Kind::append: {
                r = get(n.in[0]);
                const Values& rows = get(n.in[1]);
                std::copy(rows.begin(), rows.end(), r.end() - std::ptrdiff_t(rows.size()));
                break;
            }
            case Kind::gather: {
                const int row = c / size(n.s.d[0]);
                each([&](int i) {
                    return get(n.in[0])[std::size_t(int(get(n.in[1])[std::size_t(i / row)]) * row + i % row)];
                });
                break;
            }
            case Kind::last:
                each([&](int i) { return get(n.in[0])[std::size_t(last_row * c + i)]; });
                break;
            default:
                throw "leaf";
        }
        return r;
    }
};

}  // namespace plgpu_test
