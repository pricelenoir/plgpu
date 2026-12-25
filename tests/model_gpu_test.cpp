// Every kernel of a planned model on its own, on every backend, against the math on the CPU: each dispatch gets exact
// inputs, and its result is compared. Small models with random weights, at positions around the tiles' edges.
#include "../examples/llm/models.hpp"
#include "backends.hpp"
#include "gemv_harness.hpp"
#include "model_eval.hpp"

#include <print>
#include <random>
#include <set>

using namespace plgpu_test;

struct TinyQwen {
    static constexpr int kLayers = 2;
    static std::vector<float> table(const std::string& name, int positions) {
        return rope_table(name.ends_with("sin"), 1e6, kHeadDim, positions);
    }
    static constexpr int kWidth = 256, kHeads = 4, kKvHeads = 2, kHeadDim = 64, kInner = 512, kVocab = 1024;
    static constexpr float kRootHeadDim = 8, kEps = 1e-6f;
    static constexpr bool kQkNorm = true, kTied = true;
    static constexpr tensor logits(Source& from, tensor tokens) { return llm::qwen3<TinyQwen>(from, tokens); }
};
struct TinyLlama : TinyQwen {
    static constexpr int kHeads = 8;
    static constexpr bool kQkNorm = false, kTied = false;
    static constexpr tensor logits(Source& from, tensor tokens) { return llm::qwen3<TinyLlama>(from, tokens); }
};
struct TinyGpt {
    static constexpr int kLayers = 2;
    static constexpr int kWidth = 256, kHeads = 4, kVocab = 1021, kMaxText = 256;
    static constexpr float kRootHeadDim = 8;
    static constexpr tensor logits(Source& from, tensor tokens) { return llm::gpt2<TinyGpt>(from, tokens); }
};
struct TinyGemma {
    static constexpr int kLayers = 2;
    static std::vector<float> table(const std::string& name, int positions) {
        return rope_table(name.ends_with("sin"), 1e6, kHeadDim, positions);
    }
    static constexpr int kWidth = 640, kHeads = 4, kHeadDim = 256, kInner = 512, kVocab = 1021, kWindow = 40;
    static constexpr float kRootWidth = 25.3, kRootHeadDim = 16;
    static constexpr tensor logits(Source& from, tensor tokens) { return llm::gemma3<TinyGemma>(from, tokens); }
};

constexpr int kCapacity = 256;

template <Format F>
struct RandomFile {  // weights as the format rounds them, so that the CPU computes with the same ones
    std::map<std::string, std::vector<float>> made;
    std::set<std::string> transposed;  // in the checkpoint; the format's blocks run along the matrix's rows
    std::mt19937 rng{3};
    std::expected<std::vector<float>, std::string> read(const std::string& name,
                                                        const std::vector<std::size_t>& shape) {
        std::vector<float> m = values(name, shape);
        if (!transposed.contains(name)) return m;
        std::vector<float> t(m.size());
        for (std::size_t k = 0; k < shape[0]; ++k)
            for (std::size_t n = 0; n < shape[1]; ++n) t[k * shape[1] + n] = m[n * shape[0] + k];
        return t;
    }
    std::vector<float> values(const std::string& name, const std::vector<std::size_t>& shape) {
        auto [it, fresh] = made.try_emplace(name);
        if (fresh) {
            const bool matrix = shape.size() == 2;
            it->second.resize(matrix ? shape[0] * shape[1] : shape[0]);
            std::normal_distribution<float> d(matrix ? 0.0f : 1.0f, matrix ? 0.05f : 0.1f);
            for (float& x : it->second) x = d(rng);
            if (matrix) it->second = dequantize<F>(quantize_values<F>(it->second), it->second.size());
        }
        return it->second;
    }
};
template <class S>
std::string name_of(const Node& n) {
    const Leaf& l = S::g.leaves[std::size_t(n.param)];
    std::string name = l.name;
    if (const auto at = name.find('#'); at != name.npos) name.replace(at, 1, std::to_string(l.layer));
    return name;
}

template <class T>
T stored_as(double x) {
    if constexpr (std::same_as<T, plgpu::half>)
        return plgpu::half::from_float(float(x));
    else
        return T(x);
}
double value_of(float x) { return x; }
double value_of(plgpu::half x) { return x.to_float(); }

// Steps of `rows` tokens from each of `starts`, the last `padding` of them repeating the one before.
template <class S, Format F, class Device>
bool check(const std::string& name, const Device& dev, int rows, int padding, const std::vector<int>& starts) {
    RandomFile<F> file;
    constexpr Precision KV = S::config.kv_cache;
    for (int x = 0; x < int(S::g.nodes.size()); ++x)
        if (S::at(x).kind == Kind::weight && S::g.leaves[std::size_t(S::at(x).param)].transposed)
            file.transposed.insert(name_of<S>(S::at(x)));
    auto tokens = dev.template buffer<int>(kCapacity);
    std::vector<int> ids(kCapacity);
    for (int& t : ids) t = int(file.rng() % 1021);
    dev.upload(tokens, ids);
    auto host = [&](const std::string& n) {
        int columns = 0;
        for (const Node& x : S::g.nodes)
            if (x.kind == Kind::input && name_of<S>(x) == n) columns = x.s.last();
        return rope_table(n.ends_with("sin"), 1e6, 2 * columns, kCapacity);
    };
    Memory<F, Device> memory{kCapacity};
    auto step = PlannedStep<S, F, Device>::load(
        dev, [&](const auto& n, const auto& shape) { return file.read(n, shape); }, memory, rows, tokens, host);
    if (!step) return std::println("{}", step.error()), false;

    bool ok = true;
    double worst = 0;
    int checked = 0;
    for (int pos : starts) {
        const int L = pos + rows, count = L - padding;
        Run run{S::g.nodes, rows, L, {}, rows - 1 - padding};
        std::map<int, Values> v;
        for (int x = 0; x < int(S::g.nodes.size()); ++x) {
            const Node& n = S::at(x);
            if (n.kind == Kind::weight) {
                std::vector<std::size_t> shape;
                for (int i = 0; i < n.s.rank; ++i) shape.push_back(std::size_t(n.s.d[i]));
                const auto w = file.values(name_of<S>(n), shape);
                v[x] = Values(w.begin(), w.end());
            } else if (n.kind == Kind::input) {
                if (name_of<S>(n) == "tokens") {
                    for (int i = 0; i < rows; ++i) v[x].push_back(ids[std::size_t(std::min(pos + i, count - 1))]);
                } else {
                    const auto t = host(name_of<S>(n));
                    v[x] = Values(t.begin(), t.begin() + run.count(n.s));
                }
            } else if (n.kind == Kind::state) {
                for (int i = 0; i < run.count(n.s); ++i)
                    v[x].push_back(std::normal_distribution<double>(0, 1)(file.rng));
            } else {
                v[x] = run.eval(x, [&](int o) -> const Values& { return v.at(o); });
            }
        }
        // f(element of the buffer x is stored in, its value) for each element.
        auto each = [&](int x, auto f) {
            const Values& value = v.at(x);
            if (S::at(x).s.d[S::at(x).s.rank - 1] == kPositions) {  // rows of positions
                for (std::size_t i = 0; i < value.size(); ++i)
                    f(i / std::size_t(L) * kCapacity + i % std::size_t(L), value[i]);
                return;
            }
            const std::size_t height = std::size_t(run.size(S::at(x).s.d[0])), width = value.size() / height;
            for (std::size_t i = 0; i < value.size(); ++i)
                f(i / width * std::size_t(S::columns(x)) + std::size_t(S::p.offset[std::size_t(x)]) +
                      i % width * std::size_t(S::p.stride[std::size_t(x)]),
                  value[i]);
        };
        auto each_max = [&](int x, auto f) {  // the maxima of a row's blocks of positions
            const std::size_t keys = kScoreKeys<KV>;
            std::map<std::size_t, double> m;
            each(x, [&](std::size_t i, double y) {
                auto [it, fresh] = m.try_emplace(i / keys, y);
                if (!fresh) it->second = std::max(it->second, y);
            });
            for (const auto& [i, y] : m) f(i, y);
        };
        // A KV cache keeps each dimension's positions together.
        auto each_cached = [&](const Values& value, auto f) {
            const std::size_t width = value.size() / std::size_t(L);
            for (std::size_t i = 0; i < value.size(); ++i) f(i % width * kCapacity + i / width, value[i]);
        };
        auto put = [&](const auto& buffer, double rest, auto&& elements) {
            auto all = dev.download(buffer);
            using T = std::remove_cvref_t<decltype(all[0])>;
            if (rest != 0) std::ranges::fill(all, stored_as<T>(rest));
            elements([&](std::size_t i, double y) { all[i] = stored_as<T>(y); });
            dev.upload(buffer, all);
        };
        for (int d = 0; d < int(S::p.dispatches.size()); ++d) {
            auto put_cache = [&](int append, const Values& value) {
                put(step->cache(append), 0, [&](auto f) { each_cached(value, f); });
            };
            for (int i = 0; i < S::dispatch(d).reads; ++i) {
                const int x = S::read(d, i);
                const std::size_t b = std::size_t(x);
                const bool scores = S::at(x).s.d[S::at(x).s.rank - 1] == kPositions;
                if (S::p.buffer[b] < 0) {
                    if (S::at(x).kind == Kind::append) put_cache(x, v[x]);
                } else if (S::p.narrow[b]) {
                    put(step->stored_narrow(x), 0, [&](auto f) { each(x, f); });
                } else {
                    put(step->stored(x), scores ? -1e30 : 0, [&](auto f) { each(x, f); });
                    if (max_of<S>(x) >= 0) put(step->maxima(x), 0, [&](auto f) { each_max(x, f); });
                }
            }
            const int root = S::root(d);
            const bool append = S::at(root).kind == Kind::append;
            if (append) put_cache(root, v[S::at(root).in[0]].size() ? v[S::at(root).in[0]] : v[root]);
            auto batch = dev.batch();
            if (auto r = step->encode_one(batch, d, Tokens{pos, rows, count}); !r)
                return std::println("dispatch {}: {}", d, r.error()), false;
            if (auto r = batch.run(); !r) return std::println("dispatch {}: {}", d, r.error()), false;
            for (int i = 0; i < S::dispatch(d).roots; ++i) {
                const int x = S::root(d, i);
                auto compare = [&](const char* what, const auto& got, auto&& elements) {
                    double error = 0, scale = 1e-30;
                    elements([&](std::size_t at, double want) {
                        const double y = value_of(got[at]);
                        if (want < -1e29 && y < -1e29) return;  // masked
                        const double e = std::abs(y - want);
                        error = e > error || e != e ? e : error, scale = std::max(scale, std::abs(want));
                    });
                    const double e = error / scale;
                    ++checked;
                    if (!(e < 2e-3))
                        std::println("FAIL {}, position {}, dispatch {} (like {}), {}: error {}", name, pos, d,
                                     S::dispatch(d).same_as, what, e),
                            ok = false;
                    worst = !(e <= worst) ? e : worst;
                };
                if (append) compare("cache", dev.download(step->cache(x)), [&](auto f) { each_cached(v[x], f); });
                if (max_of<S>(x) >= 0)
                    compare("maxima", dev.download(step->maxima(x)), [&](auto f) { each_max(x, f); });
                if (S::p.buffer[std::size_t(x)] < 0) continue;
                if (S::p.narrow[std::size_t(x)])
                    compare("value", dev.download(step->stored_narrow(x)), [&](auto f) { each(x, f); });
                else
                    compare("value", dev.download(step->stored(x)), [&](auto f) { each(x, f); });
            }
        }
    }
    std::println("{} {}: {} results, worst error {:.1e} of the largest value", ok ? "PASS" : "FAIL", name, checked,
                 worst);
    return ok;
}

// Model::generate: a text read in one call or several, by chunks or token by token, continues the same way.
template <class M, Format F, class Device>
bool check_text(const std::string& name, const Device& dev) {
    RandomFile<F> file;
    // A random model repeats one token unless its table is small (the input's own row is the likeliest) and so are its
    // biases (they add the same to every row's logits).
    auto read = [&](const std::string& n, const auto& shape) {
        auto v = file.read(n, shape);
        if (v && (n == "wte.weight" || n == "model.embed_tokens.weight" || n.ends_with(".bias")))
            for (float& x : *v) x *= 0.01f;
        return v;
    };
    auto model = unwrap(Model<M, F, Device>::load(dev, read, kCapacity), "load");
    std::vector<int> ids(150);
    for (int& id : ids) id = int(file.rng() % 1021);
    auto part = [&](int from, int to) { return std::vector<int>(ids.begin() + from, ids.begin() + to); };
    const std::vector<int> want = unwrap(model.generate(ids, 40), "generate");
    bool ok = report(want.size() == 40 && std::set(want.begin(), want.end()).size() > 5,
                     name + ", generate: 40 tokens, varied");
    model.reset();
    unwrap(model.generate(part(0, 70), 0), "generate");
    std::vector<int> got = unwrap(model.generate(part(70, 150), 15), "generate"), streamed;
    const std::vector<int> rest =
        unwrap(model.generate({}, 25, {},
                              [&](std::span<const int> t) { streamed.insert(streamed.end(), t.begin(), t.end()); }),
               "generate");
    got.insert(got.end(), rest.begin(), rest.end());
    ok &=
        report(got == want, name + ", generate: the same in three calls") & report(streamed == rest, name + ", each()");
    model.reset();
    const int end = want[20];
    const auto at = std::ranges::find(want, end);
    got = unwrap(model.generate(ids, 40, {end}), "generate");
    ok &= report(std::ranges::equal(got, std::span(want.begin(), at)), name + ", generate: stops at the end token");
    got = unwrap(model.generate({}, 1), "generate");
    ok &= report(got == std::vector{end}, name + ", generate: goes on after it");
    return ok & report(!model.generate({M::kVocab}, 1), name + ", generate: rejects an id outside the vocabulary");
}

template <class M, Format F, class Device>
bool check_model(const std::string& name, const Device& dev) {
    using One = Step<M, 2, 1, typename Device::Backend>;
    using Many = Step<M, 2, kRows, typename Device::Backend>;
    bool ok = check<One, F>(name + ", one token", dev, 1, 0, {0, 5, 127, 128, 200, 255});
    ok &= check<Many, F>(name + ", 64 rows", dev, 64, 0, {0, 64});
    return ok & check<Many, F>(name + ", 128 rows, 14 of them padding", dev, 128, 14, {0, 128});
}

// MODEL: one model per program, so that they build in parallel.
int main() {
    return finish(
        on_every_backend([]<template <auto> class KernelT, class Device>(const char* backend, const Device& dev) {
            return check_model<MODEL, Format::FORMAT>(backend, dev) & check_text<MODEL, Format::FORMAT>(backend, dev);
        }));
}
