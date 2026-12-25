// From a model's graph to kernels: what is computed together, what is stored, and where. Every rule is a condition on
// the graph's shapes and uses.
#pragma once

#include <plgpu/model/math.hpp>

#include <meta>
#include <span>

namespace plgpu::model {
// One dispatch: it computes the stored nodes `roots` from other stored nodes and leaves.
struct Dispatch {
    int first_root, roots;  // in Plan::roots
    int first_node, nodes;  // in Plan::body: the nodes it computes, in order
    int first_read,
        reads;    // in Plan::reads: the stored nodes and leaves it reads, in the order of its kernel's arguments
    int same_as;  // the first dispatch with the same work on other buffers; itself if none
};
struct Plan {
    list<int> buffer;   // per node: the shared buffer it's stored in; -1: not stored, or in memory of its own
    list<int> offset;   // per node: its first column in there. A stack's results are the columns of one matrix
    list<int> stride;   // per node: from one column to the next. Results that are always read together alternate
    list<char> narrow;  // per node: only sums read it, so the backend's narrower float will do
    list<int> roots, body, reads;
    list<Dispatch> dispatches;
    list<Shape> buffers;  // [T, kPositions or 1; elements for each]
    int kernels = 0;
};

struct Planner {
    const Node* node;
    int count;
    std::span<const int> outputs;  // the appends and the results
    list<char> stored = list<char>(count, 0), alive = list<char>(count, 0);
    list<int> contraction = list<int>(count, -1);  // in the unstored work behind a node
    list<char> reduces = list<char>(count, 0);     // likewise: is there a reduction
    list<int> uses = list<int>(count, 0);
    list<int> loads = list<int>(count, 0);  // likewise: stored values as large as it
    list<int> cost = list<int>(count, 0);   // likewise: elementwise operations

    constexpr const Node& at(int i) const { return node[i]; }
    static constexpr bool is_leaf(Kind k) { return k <= Kind::position; }
    static constexpr bool is_view(Kind k) { return k == Kind::reshape || k == Kind::slice || k == Kind::last; }
    // A matrix's rows by the tokens' ids. Rows by position are as cheap to read as any value.
    constexpr bool is_lookup(const Node& n) const {
        return at(n.in[0]).kind == Kind::weight && at(n.in[1]).kind == Kind::input;
    }
    constexpr bool heavy(int i) const { return contraction[i] >= 0 || reduces[i]; }

    constexpr void store(int i) {
        while (is_view(at(i).kind)) i = at(i).in[0];  // what's viewed, once
        if (is_leaf(at(i).kind)) return;
        stored[i] = true;
        settle(i);
    }
    constexpr void settle(int i) { contraction[i] = -1, reduces[i] = false, cost[i] = 0, loads[i] = 1; }
    // Sums over the same input, so one loop can compute both.
    constexpr bool share_input(int a, int b) const {
        const Node &x = at(a), &y = at(b);
        return x.in[0] == y.in[0] && at(x.in[1]).kind == Kind::weight && at(y.in[1]).kind == Kind::weight;
    }
    // How many results one program computes from one element of a contraction's first operand: the work of computing
    // the element there instead of loading it is divided by this.
    constexpr int reuse(const Node& c) const { return at(c.in[1]).kind == Kind::weight ? 4 : 128; }
    // Attention for few rows has too few programs to fill a GPU unless the scores are a step of their own.
    constexpr bool few_rows(const Node& n) const { return n.s.d[0] == 1; }

    // Between a sum and x, which needs it: the first value that several others use, or x.
    constexpr int epilogue_end(int x) const {
        int best = x;
        for (int i = x, from = contraction[x]; i != from;) {
            int next = -1;
            for (int o : at(i).in) {
                if (next < 0 && o >= 0 && contraction[o] == from) next = o;
            }
            if (next < 0) break;  // behind here, two sums run in one loop
            i = next;
            if (uses[i] > 1) best = i;
        }
        return best;
    }

    static constexpr Shape elements(const Shape& s) {  // the run-time sizes, then the product of the rest
        Shape flat;
        flat.rank = 2;
        for (int i = 0; i < s.rank; ++i) {
            if (s.d[i] < 0)
                flat.d[0] = s.d[i];
            else
                flat.d[1] *= s.d[i];
        }
        return flat;
    }
    // Equal but for their operands.
    static constexpr bool same_work(const Node& x, const Node& y) {
        return x.kind == y.kind && x.op == y.op && x.s == y.s && x.imm == y.imm && x.param == y.param &&
               x.eq[0] == y.eq[0] && x.eq[1] == y.eq[1] && x.eq[2] == y.eq[2];
    }

    // What must be in memory because of who reads it.
    constexpr void choose_stored() {
        for (int i = 0; i < count; ++i) {
            const Node& n = at(i);
            if (!alive[i] || is_leaf(n.kind)) continue;
            if (n.kind == Kind::einsum) {
                for (int side : {0, 1}) {
                    const int x = n.in[side];
                    // A softmax over the summed axis can run inside the loop that sums.
                    const bool over_row = side == 0 && at(n.in[1]).kind == Kind::append && reduces[x] &&
                                          n.label(0, at(x).s.rank - 1) == n.label(1, 0);
                    if (over_row && (contraction[x] < 0 || !few_rows(n))) continue;
                    // Sums over many rows read whole blocks of memory.
                    if (heavy(x) || (few_rows(n) ? cost[x] * 8 > reuse(n) : cost[x] > 0)) store(x);
                }
            }
            if (n.kind == Kind::reduce && contraction[n.in[0]] >= 0) {
                const Node& c = at(contraction[n.in[0]]);
                if (at(c.in[1]).kind == Kind::weight || few_rows(c)) store(epilogue_end(n.in[0]));
            }
            // A program has a few neighbouring sums: math that pairs columns further apart reads them from memory.
            if ((n.kind == Kind::slice || n.kind == Kind::concat) && contraction[n.in[0]] >= 0) {
                store(epilogue_end(n.in[0]));
            }
            const bool elementwise = n.kind == Kind::unary || n.kind == Kind::binary || n.kind == Kind::where;
            for (int x : n.in) {  // for many rows, math after a matmul is a kernel of its own
                if (!elementwise || x < 0 || contraction[x] < 0) continue;
                const Node& c = at(contraction[x]);
                if (c.s.d[0] == kRows && at(c.in[1]).kind == Kind::weight) store(x), contraction[x] = -1;
            }
            int own = n.kind == Kind::unary || n.kind == Kind::binary || n.kind == Kind::where;
            for (int x : n.in) {
                if (x < 0) continue;
                const int c = contraction[x];
                int& mine = contraction[i];
                if (c >= 0 && mine >= 0 && c != mine && n.kind != Kind::einsum && !share_input(c, mine)) {
                    store(c < mine ? n.in[0] : x);
                    if (c < mine) mine = c;
                }
                if (contraction[x] >= 0) mine = contraction[x];
                reduces[i] |= reduces[x];
                own += cost[x];
                if (elements(at(x).s) == elements(n.s))
                    loads[i] = std::min(
                        loads[i] + (is_leaf(at(x).kind) && at(x).kind != Kind::position && at(x).kind != Kind::literal
                                        ? 1
                                        : loads[x]),
                        8);
            }
            cost[i] = std::min(own, 1 << 20);
            if (n.kind == Kind::einsum) contraction[i] = i;
            if (n.kind == Kind::reduce) reduces[i] = true;
            if (n.kind == Kind::append || (n.kind == Kind::gather && is_lookup(n))) {
                stored[i] = true;
                settle(i);
            }
        }
    }
    // Sums and reductions two kernels need are stored where the kernels part ways. Cheap work is done twice.
    constexpr void store_shared() {
        list<int> owner(count, -1);  // the stored node whose kernel uses it; -2: several
        for (int i = count - 1; i >= 0; --i) {
            if (!alive[i] || is_leaf(at(i).kind)) continue;
            int& mine = owner[i];
            // For many rows, neither is reading several values again: a chain of residual adds would read every
            // layer's.
            const bool wide = at(i).s.d[0] == kRows && loads[i] > 1;
            if (mine == -2 && (heavy(i) || wide) && !is_view(at(i).kind)) stored[i] = true;
            if (stored[i]) mine = i;
            for (int x : at(i).in) {
                if (x < 0) continue;
                int& o = owner[x];
                o = o == -1 || o == mine ? mine : -2;
            }
        }
    }
    // Matrices times the same input make one kernel, unless other kernels' math has claimed them: a stored sum brings
    // the ones after it along.
    constexpr void store_stackable() {
        list<int> first(count, -1);  // per input: a stored sum that reads it
        for (int i = 0; i < count; ++i) {
            const Node& n = at(i);
            if (!alive[i] || n.kind != Kind::einsum || at(n.in[1]).kind != Kind::weight) continue;
            int& f = first[n.in[0]];
            if (stored[i])
                f = i;
            else if (f >= 0)
                stored[i] = true;
        }
    }
    constexpr void collect(int i, list<int>& mark, int stamp, list<int>& body, list<int>& reads, bool top) const {
        if (i < 0 || mark[i] == stamp) return;
        const Kind k = at(i).kind;
        if (k == Kind::literal || k == Kind::position) {
            mark[i] = stamp;
            body.push_back(i);
            return;
        }
        if (is_leaf(k) || (stored[i] && !top)) {
            mark[i] = stamp;
            reads.push_back(i);
            return;
        }
        for (int x : at(i).in) collect(x, mark, stamp, body, reads, false);
        mark[i] = stamp;
        body.push_back(i);
    }

    constexpr Plan run() {
        for (int r : outputs) alive[r] = true;
        for (int i = count - 1; i >= 0; --i) {
            if (!alive[i]) continue;
            for (int x : at(i).in)
                if (x >= 0) alive[x] = true, ++uses[x];
        }
        choose_stored();
        for (int r : outputs) stored[r] = true;
        store_shared();
        store_stackable();

        Plan p;
        list<int> mark(count, -1), computed(count, -1);  // the dispatch that computes it
        list<int> last_read(count, -1);
        struct Work {
            list<int> roots, body, reads;
            int x = -1;  // a sum with weights and nothing else: what it reads
        };
        list<Work> work;
        for (int i = 0; i < count; ++i) {
            if (!alive[i] || !stored[i]) continue;
            Work w;
            w.roots.push_back(i);
            collect(i, mark, i, w.body, w.reads, true);
            if (at(i).kind == Kind::einsum && at(at(i).in[1]).kind == Kind::weight) w.x = at(i).in[0];
            // Matrices times the same input: one kernel with the matrices stacked.
            Work* same = nullptr;
            for (int back = work.size(); w.x >= 0 && back-- > 0 && back + 4 > work.size();) {
                if (work[back].x == w.x) same = &work[back];
            }
            if (same) {
                same->roots.push_back(i);
                same->body.append(w.body);
                for (int r : w.reads) {
                    bool known = false;
                    for (int have : same->reads) known = known || have == r;
                    if (!known) same->reads.push_back(r);
                }
            } else {
                work.push_back(std::move(w));
            }
        }
        list<int> reader(count, -1);  // the only dispatch that reads it; -2: several
        for (int d = 0; d < work.size(); ++d) {
            for (int r : work[d].reads) {
                last_read[r] = int(d);
                reader[r] = reader[r] == -1 ? d : -2;
            }
        }
        bool many = false;
        for (int i = 0; i < count && !many; ++i) many = at(i).s.d[0] == kRows;
        p.narrow.assign(count, many);
        for (int i = count - 1; i >= 0; --i) {
            const Node& n = at(i);
            if (!alive[i] || n.s.d[0] == 1) p.narrow[i] = false;
            if (!alive[i] || n.kind == Kind::einsum) continue;
            for (int x : n.in)
                if (x >= 0 && !((is_view(n.kind) || n.kind == Kind::append) && p.narrow[i])) p.narrow[x] = false;
        }
        p.narrow[outputs.back()] = false;
        // Buffers: a kernel's results take one that nothing still needs, of the same size.
        p.buffer.assign(count, -1);
        p.offset.assign(count, 0);
        p.stride.assign(count, 1);
        struct Buffer {
            Shape s;
            int busy_until;
            bool narrow;
        };
        list<Buffer> buffers;
        for (int d = 0; d < work.size(); ++d) {
            // Attention over many rows reads the cache's rows as rows: they are stored that way too.
            if (at(work[d].roots[0]).kind == Kind::append && !many) continue;
            Shape s = elements(at(work[d].roots[0]).s);
            int busy_until = d, columns = 0;
            const list<int>& roots = work[d].roots;
            bool together = many && roots.size() > 1 && reader[roots[0]] >= 0, narrow = true;
            for (int r : roots)
                together = together && reader[r] == reader[roots[0]] && at(r).s == at(roots[0]).s,
                narrow = narrow && p.narrow[r];
            int place = 0;
            for (int r : roots) {
                p.offset[r] = together ? place++ : columns;
                p.stride[r] = together ? roots.size() : 1;
                p.narrow[r] = narrow;
                columns += elements(at(r).s).d[1];
                busy_until = std::max(last_read[r], busy_until);
            }
            s.d[1] = columns;
            int b = 0;
            while (b < buffers.size() &&
                   !(buffers[b].s == s && buffers[b].narrow == narrow && buffers[b].busy_until < d))
                ++b;
            if (b == buffers.size()) buffers.push_back({s, 0, narrow});
            buffers[b].busy_until = busy_until;
            for (int r : work[d].roots) p.buffer[r] = b;
        }
        for (const Buffer& b : buffers) p.buffers.push_back(b.s);
        // Equal work on other buffers is the same kernel. A value's place in its dispatch stands for it.
        list<int> place(count, -1), firsts;
        list<std::uint32_t> hashes;
        auto operand = [&](int x) { return x < 0 ? -1 : place[x]; };
        list<list<int>> operands;  // per kernel: its body's operands, as places
        for (int d = 0; d < work.size(); ++d) {
            const Work& w = work[d];
            int next = 0;
            std::uint32_t h = std::uint32_t(w.reads.size());
            list<int> mine;
            for (int r : w.reads) {
                place[r] = next++;
                h = h * 31 + std::uint32_t(at(r).s.d[at(r).s.rank - 1]) + (at(r).kind == Kind::weight);
            }
            for (int b : w.body) {
                for (int x : at(b).in) {
                    mine.push_back(operand(x));
                    h = h * 31 + std::uint32_t(mine.back());
                }
                h = h * 31 + std::uint32_t(at(b).kind) * 64 + std::uint32_t(at(b).op);
                place[b] = next++;
            }
            int same = int(d);
            for (int k = 0; k < firsts.size() && same == int(d); ++k) {
                if (hashes[k] != h || operands[k] != mine) continue;
                const Work& o = work[firsts[k]];
                bool equal = o.body.size() == w.body.size() && o.reads.size() == w.reads.size() &&
                             o.roots.size() == w.roots.size();
                for (int i = 0; equal && i < w.roots.size(); ++i) {
                    int x = 0, y = 0;
                    while (o.body[x] != o.roots[i]) ++x;
                    while (w.body[y] != w.roots[i]) ++y;
                    equal = x == y && p.narrow[o.roots[i]] == p.narrow[w.roots[i]];
                }
                for (int i = 0; equal && i < w.reads.size(); ++i) {
                    const Node &x = at(o.reads[i]), &y = at(w.reads[i]);
                    equal = x.s == y.s && (x.kind == Kind::weight) == (y.kind == Kind::weight) &&
                            p.offset[o.reads[i]] == p.offset[w.reads[i]] &&
                            p.stride[o.reads[i]] == p.stride[w.reads[i]] &&
                            p.narrow[o.reads[i]] == p.narrow[w.reads[i]];
                }
                for (int i = 0; equal && i < w.body.size(); ++i) equal = same_work(at(o.body[i]), at(w.body[i]));
                if (equal) same = firsts[k];
            }
            if (same == int(d)) {
                hashes.push_back(h);
                operands.push_back(std::move(mine));
                firsts.push_back(same);
            }
            p.dispatches.push_back(
                {p.roots.size(), w.roots.size(), p.body.size(), w.body.size(), p.reads.size(), w.reads.size(), same});
            p.roots.append(w.roots);
            p.body.append(w.body);
            p.reads.append(w.reads);
        }
        p.kernels = int(firsts.size());
        return p;
    }
};

// ---- As constants. M, a model: its math is M::logits(from, tokens), for steps of Rows tokens (1, or kRows: many).
struct StaticGraph {
    std::span<const Node> nodes;
    std::span<const int> roots;
    std::span<const Leaf> leaves;
    std::span<const char> matrix;  // per node: a weight that is multiplied, or looked up by token: stored in the
                                   // weights' format
    const char* error = nullptr;
};
template <class M, int Layers, int Rows>
consteval StaticGraph make_graph() {
    try {
        Graph g;
        Source from{&g, Layers};
        const tensor logits = M::logits(from, {&g, g.leaf(Kind::input, {Rows}, "tokens", -1)});
        if (logits.shape().rank != 2 || logits.size(0) != 1) {
            detail::fail("logits() must return one row, the last token's: use last()", logits.shape());
        }
        g.roots.push_back(logits.id);
        list<char> matrix(g.n.size(), 0);
        for (const Node& n : g.n) {
            if (n.kind == Kind::einsum && g.n[n.in[1]].kind == Kind::weight) matrix[n.in[1]] = true;
            if (n.kind == Kind::gather && g.n[n.in[0]].kind == Kind::weight && g.n[n.in[1]].kind == Kind::input)
                matrix[n.in[0]] = true;
        }
        return {std::define_static_array(g.n), std::define_static_array(g.roots), std::define_static_array(g.leaves),
                std::define_static_array(matrix)};
    } catch (const detail::math_error& e) {
        return {.error = std::define_static_string(std::string_view(e.text))};
    } catch (const plgpu::detail::trace_failure& f) {
        return {.error = f.message};
    }
}
template <class M, int Layers, int Rows>
inline constexpr StaticGraph kGraph = make_graph<M, Layers, Rows>();

struct StaticPlan {
    std::span<const int> buffer, offset, stride, roots, body, reads;
    std::span<const char> narrow;
    std::span<const Dispatch> dispatches;
    std::span<const Shape> buffers;
    int kernels = 0;
};
// An evaluation of its own: GCC limits the operations of each one.
template <class M, int Layers, int Rows>
consteval StaticPlan make_plan() {
    constexpr StaticGraph g = kGraph<M, Layers, Rows>;
    if (g.error) return {};
    const Plan p = Planner{g.nodes.data(), int(g.nodes.size()), g.roots}.run();
    return {std::define_static_array(p.buffer),  std::define_static_array(p.offset),
            std::define_static_array(p.stride),  std::define_static_array(p.roots),
            std::define_static_array(p.body),    std::define_static_array(p.reads),
            std::define_static_array(p.narrow),  std::define_static_array(p.dispatches),
            std::define_static_array(p.buffers), p.kernels};
}
}  // namespace plgpu::model
