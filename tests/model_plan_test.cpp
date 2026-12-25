// Runs plans on the CPU, dispatch by dispatch, in the plan's shared buffers, and compares every output with the math
// evaluated directly. Small random models, every architecture, one token and a prompt. The results must be identical.
#include "../examples/llm/models.hpp"
#include "model_eval.hpp"

#include <cmath>
#include <map>
#include <print>
#include <random>
#include <vector>

using namespace plgpu_test;

template <class M>
bool check(const char* name, int layers, int T, int L) {
    Graph g;
    Source from{&g, layers};
    const int tokens = g.leaf(Kind::input, {T == 1 ? 1 : kRows}, "tokens", -1);
    g.roots.push_back(M::logits(from, {&g, tokens}).id);
    Run run{{g.n.begin(), std::size_t(g.n.size())}, T, L};
    std::mt19937 rng(7);
    std::vector<bool> is_index(std::size_t(g.n.size()));
    int rows = 1 << 30;
    for (const Node& n : g.n)
        if (n.kind == Kind::gather && g.n[n.in[1]].kind == Kind::input)
            is_index[std::size_t(n.in[1])] = true, rows = std::min(rows, g.n[n.in[0]].s.d[0]);
    for (int i = 0; i < g.n.size(); ++i) {
        if (g.n[i].kind > Kind::state) continue;
        Values v(std::size_t(run.count(g.n[i].s)));
        for (double& x : v)
            x = is_index[std::size_t(i)] ? int(rng() % unsigned(rows)) : std::normal_distribution<double>(0, 1)(rng);
        run.leaves[i] = std::move(v);
    }
    std::map<int, Values> direct = run.leaves;
    for (int i = 0; i < g.n.size(); ++i)
        if (g.n[i].kind > Kind::state) direct[i] = run.eval(i, [&](int x) -> const Values& { return direct.at(x); });

    const Plan p = Planner{g.n.begin(), g.n.size(), {g.roots.begin(), g.roots.end()}}.run();
    std::vector<Values> buffers;  // [T][columns] or [columns]
    for (const Shape& s : p.buffers) buffers.emplace_back(std::size_t(run.count(s)), NAN);
    auto columns = [&](int x) { return run.count(p.buffers[p.buffer[x]]) / run.size(p.buffers[p.buffer[x]].d[0]); };
    std::map<int, Values> memory = run.leaves;  // leaves and grown states
    bool ok = true;
    auto fail = [&](const std::string& what) { std::println("FAIL {}: {}", name, what), ok = false; };
    for (const Dispatch& d : p.dispatches) {
        std::map<int, Values> local, read_back;
        auto get = [&](int x) -> const Values& {
            if (p.buffer[x] < 0) {
                if (auto it = memory.find(x); it != memory.end()) return it->second;
                throw "read before it was computed";
            }
            for (int r = d.first_root; r < d.first_root + d.roots; ++r)
                if (p.buffer[p.roots[r]] == p.buffer[x]) fail("a dispatch overwrites what it reads");
            Values& v = read_back[x];
            const int rows = run.size(p.buffers[p.buffer[x]].d[0]), mine = run.count(g.n[x].s) / rows;
            v.clear();
            for (int i = 0; i < rows * mine; ++i)
                v.push_back(buffers[std::size_t(p.buffer[x])]
                                   [std::size_t(i / mine * columns(x) + p.offset[x] + i % mine * p.stride[x])]);
            return v;
        };
        int x = -1;  // what its matrices multiply: one loop reads one input
        for (int b = d.first_node; b < d.first_node + d.nodes; ++b) {
            const Node& n = g.n[p.body[b]];
            if (n.kind != Kind::einsum || g.n[n.in[1]].kind != Kind::weight) continue;
            if (x >= 0 && x != n.in[0]) fail("a dispatch multiplies two inputs");
            x = n.in[0];
        }
        // With the code of the first dispatch like it, whose reads and results stand for this one's.
        const Dispatch& code = p.dispatches[d.same_as];
        auto get_here = [&](int x) -> const Values& {
            for (int i = 0; i < code.reads; ++i)
                if (p.reads[code.first_read + i] == x) return get(p.reads[d.first_read + i]);
            return local.at(x);
        };
        for (int b = 0; b < code.nodes; ++b)
            local[p.body[code.first_node + b]] = run.eval(p.body[code.first_node + b], get_here);
        for (int r = 0; r < d.roots; ++r) {
            const int root = p.roots[d.first_root + r];
            const Values& value = local[p.roots[code.first_root + r]];
            if (value != direct[root]) fail("value " + std::to_string(root) + " differs");
            if (p.buffer[root] >= 0) {
                const int mine = int(value.size()) / run.size(p.buffers[p.buffer[root]].d[0]);
                for (int i = 0; i < int(value.size()); ++i)
                    buffers[std::size_t(p.buffer[root])]
                           [std::size_t(i / mine * columns(root) + p.offset[root] + i % mine * p.stride[root])] =
                               value[std::size_t(i)];
            }
            if (p.buffer[root] < 0 || g.n[root].kind == Kind::append) memory[root] = value;
        }
    }
    for (int r : g.roots) {
        const Values& got = memory.contains(r) ? memory[r] : buffers[std::size_t(p.buffer[r])];
        if (got != direct[r]) fail("output " + std::to_string(r) + " differs");
        for (double x : got)
            if (!std::isfinite(x)) return fail("not finite"), false;
    }
    std::println("{} {}, {} layers, {} tokens: {} dispatches, {} outputs", ok ? "ok  " : "FAIL", name, layers, T,
                 p.dispatches.size(), g.roots.size());
    return ok;
}

struct TinyQwen {
    static constexpr int kWidth = 12, kHeads = 4, kKvHeads = 2, kHeadDim = 6, kInner = 10, kVocab = 11;
    static constexpr float kRootHeadDim = 2.5f, kEps = 1e-6f;
    static constexpr bool kQkNorm = true, kTied = true;
    static constexpr tensor logits(Source& from, tensor tokens) { return llm::qwen3<TinyQwen>(from, tokens); }
};
struct TinyLlama : TinyQwen {
    static constexpr bool kQkNorm = false, kTied = false;
    static constexpr tensor logits(Source& from, tensor tokens) { return llm::qwen3<TinyLlama>(from, tokens); }
};
struct TinyGpt {
    static constexpr int kWidth = 12, kHeads = 3, kVocab = 11, kMaxText = 16;
    static constexpr float kRootHeadDim = 2;
    static constexpr tensor logits(Source& from, tensor tokens) { return llm::gpt2<TinyGpt>(from, tokens); }
};
struct TinyGemma {
    static constexpr int kWidth = 12, kHeads = 2, kHeadDim = 6, kInner = 10, kVocab = 11, kWindow = 3;
    static constexpr float kRootWidth = 3.5, kRootHeadDim = 2.5;
    static constexpr tensor logits(Source& from, tensor tokens) { return llm::gemma3<TinyGemma>(from, tokens); }
};

// What the models above don't have: layers that differ in one constant, a result that adds two matrices' products with
// different inputs (GPT-NeoX's parallel blocks), a value read again many layers later, and a reduction of a reduction.
struct Odd {
    static constexpr tensor logits(Source& from, tensor tokens) {
        constexpr int D = 6;
        tensor first = gather(from.weight({11, D}, "table"), tokens), x = first;
        for (from.layer = 0; from.layer < from.layers; ++from.layer) {
            tensor a = tanh(x) * (1.0f + float(from.layer)), c = rms_norm(x, from.weight({D}, "#.gain"), 1e-3f);
            x = 0.1f * x + matmul(a, from.weight({D, D}, "#.a")) + matmul(c, from.weight({D, D}, "#.c")) -
                0.5f * max(x - mean(x));
        }
        return last(x + first);
    }
};

int main() {
    bool ok = true;
    for (int layers : {1, 2, 7}) {
        ok &= check<TinyQwen>("Qwen3", layers, 1, 6);
        ok &= check<TinyQwen>("Qwen3", layers, 5, 8);
        ok &= check<TinyLlama>("Llama", layers, 1, 6);
        ok &= check<TinyLlama>("Llama", layers, 5, 8);
        ok &= check<TinyGpt>("GPT-2", layers, 1, 6);
        ok &= check<TinyGpt>("GPT-2", layers, 5, 8);
        ok &= check<TinyGemma>("Gemma 3", layers, 1, 6);
        ok &= check<TinyGemma>("Gemma 3", layers, 5, 8);
        ok &= check<Odd>("odd", layers, 1, 6);
        ok &= check<Odd>("odd", layers, 5, 8);
    }
    std::println("{}", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
