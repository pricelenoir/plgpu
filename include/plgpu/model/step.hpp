// Runs a planned step. Buffers, weights and dispatches all come from the plan. The steps of one model share its weights
// and KV caches.
#pragma once

#include <plgpu/model/lower.hpp>
#include <plgpu/model/quantize.hpp>

#include <algorithm>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace plgpu::model {

// A model's weights and KV caches, by leaf.
template <Format F, class Device>
struct Memory {
    static constexpr Precision KV = kTuning<typename Device::Backend>.kv_cache;
    using Floats = decltype(std::declval<const Device&>().template buffer<float>(1));
    using Cache = decltype(std::declval<const Device&>().template buffer<precision_t<KV>>(1));
    struct Matrix {
        decltype(std::declval<const Device&>().template buffer<storage_t<F>>(1)) w;
        decltype(std::declval<const Device&>().template buffer<scale_t>(1)) scales;  // q8 and q4 only
    };
    using Matrices = std::pair<std::vector<int>, bool>;  // one below the other, or (true) their rows in turn
    int capacity;
    std::map<int, Floats> leaves;
    std::map<int, Cache> caches;
    std::map<Matrices, Matrix> matrices;
};

template <class S>
int leaf_of(int x) {
    return S::at(x).param;
}
// The matrices dispatch d reads, in the order its kernel sums them.
template <class S>
std::pair<std::vector<int>, bool> matrices_of(int d) {
    const Work w = work_of<S>(d);
    std::pair<std::vector<int>, bool> r;
    if (w.embeds) {
        for (int i = 0; i < S::dispatch(d).reads; ++i)
            if (S::is_matrix(S::read(d, i))) r.first.push_back(leaf_of<S>(S::read(d, i)));
    }
    for (int i = 0; i < w.matrices; ++i) r.first.push_back(leaf_of<S>(S::at(w.matrix[i]).in[1]));
    r.second = w.matrices > 1 && (S::dispatch(d).roots == 1 || S::p.stride[std::size_t(S::root(d))] > 1);
    return r;
}

// The tokens a step takes.
struct Tokens {
    int pos = 0, rows = 1;  // positions [pos, pos + rows)
    int count = 0;          // rows from here on are padding
};

template <class S, Format F, class Device>
class PlannedStep {
    static_assert(std::same_as<typename S::Backend, typename Device::Backend>);
    using Shared = Memory<F, Device>;
    template <auto K>
    using KernelT = typename decltype(std::declval<const Device&>().template load<K>())::value_type;
    static constexpr Precision KV = S::config.kv_cache;
    using Floats = typename Shared::Floats;
    using Cache = typename Shared::Cache;
    static constexpr Precision P = S::config.precision;
    using Narrow = decltype(std::declval<const Device&>().template buffer<precision_t<P>>(1));
    using Batch = decltype(std::declval<const Device&>().batch());
    using Encode = std::function<std::expected<void, std::string>(Batch&, const Tokens&)>;

public:
    // For steps of up to `rows` tokens, a chunk of texts of up to memory.capacity. `tokens`: the token ids; the step
    // for position pos reads tokens[pos] on. read_weight(name, shape): a weight's values, an expected<vector<float>,
    // string>. host(name): a host-made table's.
    template <class Read, class Ids, class Host>
    static std::expected<PlannedStep, std::string> load(const Device& dev, Read&& read_weight, Shared& memory, int rows,
                                                        const Ids& tokens, Host&& host) {
        PlannedStep s;
        s.memory_ = &memory;
        std::string error;
        auto read = [&](int leaf) {
            int x = 0;
            while (S::at(x).kind > Kind::state || S::at(x).param != leaf) ++x;
            const Leaf& l = S::g.leaves[std::size_t(leaf)];
            std::string name = l.name;
            if (const auto at = name.find('#'); at != name.npos) name.replace(at, 1, std::to_string(l.layer));
            std::vector<std::size_t> shape;
            for (int i = 0; i < S::at(x).s.rank; ++i) shape.push_back(std::size_t(S::at(x).s.d[i]));
            if (l.transposed) std::swap(shape[0], shape[1]);
            std::expected<std::vector<float>, std::string> v = read_weight(name, shape);
            if (!v && error.empty()) error = v.error();
            if (!v) return std::vector<float>(1);
            if (!l.transposed) return std::move(*v);
            std::vector<float> t(v->size());
            for (std::size_t r = 0; r < shape[0]; ++r)
                for (std::size_t c = 0; c < shape[1]; ++c) t[c * shape[0] + r] = (*v)[r * shape[1] + c];
            return t;
        };
        std::vector<bool> narrow(S::p.buffers.size());
        for (std::size_t x = 0; x < S::g.nodes.size(); ++x)
            if (S::p.buffer[x] >= 0 && S::p.narrow[x]) narrow[std::size_t(S::p.buffer[x])] = true;
        for (std::size_t b = 0; b < S::p.buffers.size(); ++b) {
            const std::size_t n = size(S::p.buffers[b], memory.capacity, rows) + kSpare;
            s.pool_.push_back(dev.template buffer<float>(narrow[b] ? 1 : n));
            s.narrow_.push_back(dev.template buffer<precision_t<P>>(narrow[b] ? n : 1));
        }
        for (int x = 0; x < int(S::g.nodes.size()); ++x) {
            const int b = S::p.buffer[std::size_t(x)];
            if (b < 0 || max_of<S>(x) < 0 || s.maxima_.contains(b)) continue;
            s.maxima_.emplace(b, dev.template buffer<float>(size(S::at(x).s, memory.capacity / kScoreKeys<KV>, rows)));
        }
        for (int d = 0; d < int(S::p.dispatches.size()); ++d) {
            if (S::at(S::root(d)).kind == Kind::append) s.caches_end_ = std::size_t(d + 1);
            for (int i = 0; i < S::dispatch(d).reads; ++i) {
                const int x = S::read(d, i), leaf = leaf_of<S>(x);
                const Node& n = S::at(x);
                if (n.kind == Kind::weight && !S::is_matrix(x) && !memory.leaves.contains(leaf)) {
                    dev.upload(
                        memory.leaves.try_emplace(leaf, dev.template buffer<float>(size(n.s, 1, 1))).first->second,
                        read(leaf));
                } else if (n.kind == Kind::input && role_of<S>(d, i) == Role::plain && !memory.leaves.contains(leaf)) {
                    const std::vector<float> v = host(std::string(S::g.leaves[std::size_t(leaf)].name));
                    dev.upload(memory.leaves.try_emplace(leaf, dev.template buffer<float>(v.size())).first->second, v);
                } else if (n.kind == Kind::state) {
                    memory.caches.try_emplace(leaf,
                                              dev.template buffer<precision_t<KV>>(size(n.s, memory.capacity, 1)));
                }
            }
            const auto matrices = matrices_of<S>(d);
            if (matrices.first.empty() || memory.matrices.contains(matrices)) continue;
            std::vector<std::vector<float>> parts;
            for (int leaf : matrices.first) parts.push_back(read(leaf));
            if (!error.empty()) return std::unexpected(error);
            std::size_t width = 0;
            for (int i = 0; i < S::dispatch(d).reads; ++i)
                if (S::is_matrix(S::read(d, i))) width = std::size_t(S::at(S::read(d, i)).s.d[1]);
            std::vector<float> all;
            if (matrices.second) {
                for (std::size_t r = 0; r < parts[0].size() / width; ++r)
                    for (const auto& m : parts)
                        all.insert(all.end(), m.begin() + std::ptrdiff_t(r * width),
                                   m.begin() + std::ptrdiff_t((r + 1) * width));
            } else {
                for (const auto& m : parts) all.insert(all.end(), m.begin(), m.end());
            }
            all.resize((all.size() / width + kSpare - 1) / kSpare * kSpare * width);  // whole programs
            const HostWeights<F> q = quantize_values<F>(all);
            typename Shared::Matrix stored{dev.template buffer<storage_t<F>>(q.w.size()),
                                           dev.template buffer<scale_t>(q.scales.size())};
            dev.upload(stored.w, q.w);
            if constexpr (kQuantized<F>) dev.upload(stored.scales, q.scales);
            memory.matrices.emplace(matrices, std::move(stored));
        }
        if (!error.empty()) return std::unexpected(error);
        s.encode_.resize(S::p.dispatches.size());
        std::expected<void, std::string> ok;
        [&]<std::size_t... D>(std::index_sequence<D...>) {
            ((ok = ok ? s.template load_kernel<int(D)>(dev, tokens) : ok), ...);
        }(std::make_index_sequence<S::p.dispatches.size()>{});
        if (!ok) return std::unexpected(ok.error());
        return s;
    }

    // Dispatches [first, last) of a step. The logits of its last token are in logits() after, if it is the text's last.
    std::expected<void, std::string> encode(Batch& batch, const Tokens& t, std::size_t first = 0,
                                            std::size_t last = std::size_t(-1)) const {
        last = std::min(last, t.count > t.pos + t.rows ? caches_end_ : encode_.size());
        for (std::size_t d = first; d < last; ++d)
            if (S::dispatch(int(d)).same_as != skip)
                if (auto r = encode_[d](batch, t); !r) return r;
        return {};
    }
    int skip = -1;  // for profiles: leave this kernel out
    std::size_t dispatches() const { return encode_.size(); }
    std::expected<void, std::string> encode_one(Batch& batch, int d, const Tokens& t) const {
        return encode_[std::size_t(d)](batch, t);
    }
    const Floats& logits() const { return stored(S::g.roots.back()); }
    // For tests: the buffer of a stored value, in either precision, and of a KV cache.
    const Floats& stored(int x) const {
        const int b = S::p.buffer[std::size_t(x)];
        return b >= 0 ? pool_[std::size_t(b)] : memory_->leaves.at(leaf_of<S>(x));
    }
    const Narrow& stored_narrow(int x) const { return narrow_[std::size_t(S::p.buffer[std::size_t(x)])]; }
    const Floats& maxima(int x) const { return maxima_.at(S::p.buffer[std::size_t(x)]); }
    const Cache& cache(int append) const { return memory_->caches.at(leaf_of<S>(S::at(append).in[0])); }

private:
    Shared* memory_ = nullptr;
    std::vector<Floats> pool_;      // the plan's buffers: here, or, if narrow,
    std::vector<Narrow> narrow_;    // here
    std::map<int, Floats> maxima_;  // per buffer of rows of positions: the max of each block of them
    std::vector<Narrow> scratch_;   // a layer's weights, dequantized
    std::vector<Encode> encode_;
    std::size_t caches_end_ = 0;  // dispatches from here on only make the logits

    static constexpr std::size_t kSpare = kDecodeRows<F>;  // results that aren't whole programs run over their end
    static std::size_t size(const Shape& s, int capacity, int rows) {
        std::size_t n = 1;
        for (int i = 0; i < s.rank; ++i)
            n *= std::size_t(s.d[i] == kPositions ? capacity : s.d[i] == kRows ? rows : s.d[i]);
        return n;
    }
    // Load dispatch D's kernel, if it is the first of its kind, and bind it for every dispatch that uses it.
    template <int D, class Ids>
    std::expected<void, std::string> load_kernel(const Device& dev, const Ids& tokens) {
        if constexpr (S::dispatch(D).same_as == D) {
            constexpr auto K = kPlanned<S, F, D>;
            auto loaded = dev.template load<K>();
            if (!loaded) return std::unexpected(loaded.error());
            auto kernel = std::make_shared<KernelT<K>>(std::move(*loaded));
            std::function<Encode(const typename Shared::Matrix&)> unpack;
            plgpu::out<precision_t<P>> scratch;
            plgpu::in<precision_t<P>> unpacked_weights;
            if constexpr (unpacked<S>(work_of<S>(D))) {
                constexpr auto U = unpack_kernel<S, F, D>();
                auto u = dev.template load<U>();
                if (!u) return std::unexpected(u.error());
                constexpr Products m = products_of<S>(D);
                constexpr std::size_t n = std::size_t(m.outputs) * std::size_t(m.together) * std::size_t(m.width);
                scratch_.push_back(dev.template buffer<precision_t<P>>(n));
                scratch = scratch_.back(), unpacked_weights = scratch_.back();
                auto shared = std::make_shared<KernelT<U>>(std::move(*u));
                unpack = [shared, scratch](const typename Shared::Matrix& w) -> Encode {
                    std::conditional_t<S::config.gemm_weights == WeightLayout::panels, DequantPanelsArgs<F, P>,
                                       DequantArgs<F, P>>
                        a{.wf = scratch, .w = w.w, .scales = {}, .count = int(n)};
                    if constexpr (requires { a.k; }) a.k = m.width;
                    bind_scales<F>(a, w.scales);
                    return [shared, a](Batch& batch, const Tokens&) {
                        return batch.dispatch(*shared, a, n / kDequantWeightsBlock);
                    };
                };
            }
            // Rows of earlier chunks come back from the KV cache.
            using Earlier = KernelT<cache_rows<P>>;
            std::shared_ptr<Earlier> earlier;
            if constexpr (requires(args_t<S, F, D> a) { a.rows; }) {
                static_assert(P == KV);
                auto e = dev.template load<cache_rows<P>>();
                if (!e) return std::unexpected(e.error());
                earlier = std::make_shared<Earlier>(std::move(*e));
            }
            for (int d = D; d < int(S::p.dispatches.size()); ++d) {
                if (S::dispatch(d).same_as != D) continue;
                args_t<S, F, D> args{};
                bind(args, d, tokens);
                Encode before;
                if constexpr (requires { args.wf; })
                    args.wf = unpacked_weights, before = unpack(memory_->matrices.at(matrices_of<S>(d)));
                if constexpr (requires { args.rows; }) {
                    CacheRowsArgs<P> a{.y = stored_narrow(S::root(d)),
                                       .x = cache(S::root(d)),
                                       .cols = S::columns(S::root(d)),
                                       .ld_in = memory_->capacity};
                    before = [earlier, a](Batch& batch, const Tokens& t) -> std::expected<void, std::string> {
                        if (t.pos == 0) return {};
                        return batch.dispatch(*earlier, a, std::size_t(t.pos) * std::size_t(S::columns(S::root(D))));
                    };
                }
                encode_[std::size_t(d)] =
                    [kernel, args, before](Batch& batch, const Tokens& t) mutable -> std::expected<void, std::string> {
                    if (before)
                        if (auto r = before(batch, t); !r) return r;
                    if constexpr (requires { args.pos; }) args.pos = t.pos;
                    if constexpr (requires { args.count; }) args.count = t.count;
                    if constexpr (requires { args.last; }) args.last = t.count - 1 - t.pos;
                    const Grid at = grid<S, F, D>(t.pos, t.rows);
                    // A 1-D grid as a count: WebGPU's runtime folds one that is too long for a dimension.
                    if constexpr (plgpu::detail::kernel_traits<std::remove_const_t<decltype(K)>>::threads == 0 ||
                                  plgpu::needs_count<K>()) {
                        return batch.dispatch(*kernel, args, at.x);
                    } else {
                        return batch.dispatch(*kernel, args, typename Device::Groups{at.x, at.y, 1});
                    }
                };
            }
        }
        return {};
    }
    template <class T>
    void bind_out(plgpu::out<T>& y, int x) const {
        if constexpr (std::same_as<T, precision_t<P>>) {
            if (S::p.narrow[std::size_t(x)]) y = stored_narrow(x);
        }
        if constexpr (std::same_as<T, float>) {
            if (!S::p.narrow[std::size_t(x)]) y = stored(x);
        }
    }
    template <class Args, class Ids>
    void bind(Args& args, int d, const Ids& tokens) const {
        const Node& root = S::at(S::root(d));
        // By role: buffers in different roles can have the same type.
        if constexpr (std::same_as<decltype(args.y), plgpu::out<precision_t<KV>>>) {
            if (root.kind == Kind::append) args.y = cache(S::root(d));
        }
        if (root.kind != Kind::append) bind_out(args.y, S::root(d));
        if constexpr (requires { args.rows; }) bind_out(args.rows, S::root(d));
        if constexpr (requires { args.block_max; }) args.block_max = maxima_.at(S::p.buffer[std::size_t(S::root(d))]);
        if constexpr (requires { args.maxima; }) {
            for (int i = 0; i < S::dispatch(d).reads; ++i)
                if (max_of<S>(S::read(d, i)) >= 0) args.maxima = maxima_.at(S::p.buffer[std::size_t(S::read(d, i))]);
        }
        std::vector<int> reads;  // x0, x1, ...
        for (int i = 0; i < S::dispatch(d).reads; ++i) {
            const Role r = role_of<S>(d, i);
            if (r != Role::unused && r != Role::matrix) reads.push_back(i);
        }
        if constexpr (requires { args.w; }) {
            const auto& m = memory_->matrices.at(matrices_of<S>(d));
            args.w = m.w;
            bind_scales<F>(args, m.scales);
        }
        if constexpr (requires { args.capacity; }) args.capacity = memory_->capacity;
        if constexpr (requires { args.width; }) args.width = products_of<S>(d).width;
        std::size_t next = 0;
        template for (constexpr auto m : plgpu::detail::argument_members<Args>()) {
            if constexpr (std::meta::identifier_of(m)[0] == 'x') {
                const int i = reads[next++], x = S::read(d, i);
                const Role role = role_of<S>(d, i);
                const bool narrow = S::p.buffer[std::size_t(x)] >= 0 && S::p.narrow[std::size_t(x)];
                using A = typename[:std::meta::type_of(m):];
                if constexpr (std::same_as<A, plgpu::in<int>>) args.[:m:] = tokens;
                if constexpr (std::same_as<A, plgpu::in<precision_t<KV>>>) {
                    if (role == Role::cache) args.[:m:] = cache(x);
                }
                if constexpr (std::same_as<A, plgpu::in<precision_t<P>>>) {
                    if (role == Role::plain && narrow) args.[:m:] = stored_narrow(x);
                }
                if constexpr (std::same_as<A, plgpu::in<float>>) {
                    if (role == Role::plain && !narrow) args.[:m:] = stored(x);
                }
            }
        }
    }
};

// A text's tokens [start, count), start a multiple of kPrefillRows: in chunks of `rows`, each in several submissions if
// it is long. work_per_row: multiply-adds per token. then(batch): what to do after the last one.
template <class Step, class Device, class Then>
std::expected<void, std::string> run_text(const Device& dev, const Step& step, int start, int count, int rows,
                                          long long work_per_row, Then&& then) {
    Submissions in_flight(dev, 2);
    for (; start < count; start += rows) {
        const Tokens t{start, std::min(prefill_rows(count - start), rows), count};
        // Few enough multiply-adds per submission for 10 to 20 ms on a laptop.
        const std::size_t parts = std::size_t(std::max(1LL, t.rows * work_per_row >> 35));
        const std::size_t n = step.dispatches();
        for (std::size_t i = 0; i < parts; ++i) {
            const bool end = i + 1 == parts && start + rows >= count;
            auto r = in_flight.submit([&](auto& batch) -> std::expected<void, std::string> {
                if (auto e = step.encode(batch, t, n * i / parts, n * (i + 1) / parts); !e || !end) return e;
                return then(batch);
            });
            if (!r) return r;
        }
    }
    return in_flight.wait_all();
}

// Multiply-adds per token of a step's matrices.
template <class S>
constexpr long long work_per_row() {
    long long n = 0;
    for (const Node& x : S::g.nodes)
        if (x.kind == Kind::einsum && S::is_matrix(x.in[1]))
            n += (long long)(S::at(x.in[1]).s.d[0]) * S::at(x.in[1]).s.d[1];
    return n;
}

// The likeliest next token.
template <class Device>
class Argmax {
    template <auto K>
    using KernelT = typename decltype(std::declval<const Device&>().template load<K>())::value_type;
    using Floats = decltype(std::declval<const Device&>().template buffer<float>(1));

public:
    static std::expected<Argmax, std::string> load(const Device& dev) {
        auto blocks = dev.template load<argmax_blocks>();
        if (!blocks) return std::unexpected(blocks.error());
        auto pick = dev.template load<argmax>();
        if (!pick) return std::unexpected(pick.error());
        return Argmax(dev, std::move(*blocks), std::move(*pick));
    }
    // tokens[t + 1] = the index of the largest of the `vocab` logits.
    template <class Batch, class Ids>
    std::expected<void, std::string> encode(Batch& batch, const Floats& logits, int vocab, const Ids& tokens,
                                            int t) const {
        const int blocks = (vocab + kArgmaxBlock - 1) / kArgmaxBlock;
        if (auto r = batch.dispatch(blocks_, {.best = best_, .index = index_, .logits = logits, .vocab = vocab},
                                    std::size_t(blocks));
            !r)
            return r;
        return batch.dispatch(pick_, {.tokens = tokens, .best = best_, .index = index_, .blocks = blocks, .t = t},
                              std::size_t(1));
    }

private:
    KernelT<argmax_blocks> blocks_;
    KernelT<argmax> pick_;
    Floats best_, index_;
    Argmax(const Device& dev, KernelT<argmax_blocks> blocks, KernelT<argmax> pick)
        : blocks_(std::move(blocks)),
          pick_(std::move(pick)),
          best_(dev.template buffer<float>(kArgmaxMaxBlocks)),
          index_(dev.template buffer<float>(kArgmaxMaxBlocks)) {}
};
}  // namespace plgpu::model
