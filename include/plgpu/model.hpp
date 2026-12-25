// A language model from its math. Write the forward pass on whole tensors; at compile time plgpu decides what to
// compute together, what to store and how, and writes the GPU kernels.
//
//     struct Tiny {
//         static constexpr int kLayers = 4;
//         static constexpr tensor logits(Source& from, tensor tokens) {
//             tensor table = from.weight({32000, 512}, "embed.weight"), x = gather(table, tokens);
//             for (from.layer = 0; from.layer < from.layers; ++from.layer)
//                 x = x + matmul(silu(matmul(x, from.weight({2048, 512}, "layers.#.up"))), from.weight({512, 2048},
//                 "layers.#.down"));
//             return matmul(last(x), table);
//         }
//     };
//     auto model = plgpu::model::Model<Tiny, Format::q4, Device>::load(device, read_weight, 4096);
//     model->generate(prompt, 100);
//
// examples/llm/models.hpp has Qwen3, Llama 3.2, GPT-2 and Gemma 3.
#pragma once

#include <plgpu/model/step.hpp>

#include <cmath>

namespace plgpu::model {

// A model M with its weights in format F, on a Device. M has kLayers, logits(from, tokens) and, if its math uses
// tables, a static table(name, positions) that returns a vector<float> of [positions, columns].
template <class M, Format F, class Device>
class Model {
public:
    using One = Step<M, M::kLayers, 1, typename Device::Backend>;       // for one token
    using Many = Step<M, M::kLayers, kRows, typename Device::Backend>;  // for a prompt

    // read(string name, vector<size_t> shape): a weight from the checkpoint, an expected<vector<float>, string>.
    // positions: the longest text.
    template <class Read>
    static std::expected<Model, std::string> load(const Device& dev, Read&& read, int positions) {
        Model m(dev, (positions + kValueTile - 1) / kValueTile * kValueTile);
        const int capacity = m.memory_->capacity;
        auto table = [&](const std::string& name) -> std::vector<float> {
            if constexpr (requires { M::table(name, capacity); })
                return M::table(name, capacity);
            else
                return {};
        };
        auto one = PlannedStep<One, F, Device>::load(dev, read, *m.memory_, 1, m.tokens_, table);
        if (!one) return std::unexpected(one.error());
        auto many = PlannedStep<Many, F, Device>::load(dev, read, *m.memory_, m.chunk_, m.tokens_, table);
        if (!many) return std::unexpected(many.error());
        auto pick = Argmax<Device>::load(dev);
        if (!pick) return std::unexpected(pick.error());
        m.one_ = std::move(*one), m.many_ = std::move(*many), m.pick_ = std::move(*pick);
        return m;
    }

    // Adds `tokens` to the text, then up to `more` tokens of the model's own, each the likeliest, until one of `end`.
    // Returns those (without the end), and calls each(ids) as they arrive.
    std::expected<std::vector<int>, std::string> generate(const std::vector<int>& tokens, int more,
                                                          const std::vector<int>& end = {},
                                                          const std::function<void(std::span<const int>)>& each = {}) {
        if (std::ranges::any_of(tokens, [](int id) { return id < 0 || id >= kVocab; })) {
            return std::unexpected("generate: a token id outside the model's vocabulary");
        }
        text_.insert(text_.end(), tokens.begin(), tokens.end());
        const std::size_t first = text_.size();
        if (first == 0) return std::unexpected("generate: the text is empty");
        if (int(first) >= memory_->capacity)
            return std::unexpected("generate: the text is longer than the model was loaded for");
        const int stop = std::min(int(first) + more, memory_->capacity);
        text_.resize(std::size_t(memory_->capacity) + 1);
        dev_->upload(tokens_, text_);
        text_.resize(first);
        if (auto r = read_text(); !r) return std::unexpected(r.error());
        // Read back now and then: the GPU waits for the CPU there.
        for (int count = 1; int(text_.size()) < stop; count = std::min(2 * count, 16)) {
            const int from = int(text_.size()), to = std::min(from + count, stop);
            for (; cached_ + 1 < to; ++cached_) {
                if (auto r = submit_token(cached_, true); !r) return std::unexpected(r.error());
            }
            if (auto r = in_flight_->wait_all(); !r) return std::unexpected(r.error());
            const std::vector<int> all = dev_->download(tokens_);
            for (int t = from; t < to; ++t) {
                if (std::ranges::contains(end, all[std::size_t(t)])) {
                    cached_ = t;  // what follows the end was computed for nothing
                    if (each && t > from) each(std::span(text_).subspan(std::size_t(from)));
                    return std::vector<int>(text_.begin() + std::ptrdiff_t(first), text_.end());
                }
                text_.push_back(all[std::size_t(t)]);
            }
            if (each) each(std::span(text_).subspan(std::size_t(from)));
        }
        return std::vector<int>(text_.begin() + std::ptrdiff_t(first), text_.end());
    }
    // Start a new text.
    void reset() { text_.clear(), cached_ = 0; }

private:
    const Device* dev_;
    std::unique_ptr<Memory<F, Device>> memory_;
    decltype(std::declval<const Device&>().template buffer<int>(1)) tokens_;  // the text
    std::unique_ptr<Submissions<Device>> in_flight_;
    std::optional<PlannedStep<One, F, Device>> one_;
    std::optional<PlannedStep<Many, F, Device>> many_;
    std::optional<Argmax<Device>> pick_;
    std::vector<int> text_;
    int cached_ = 0;  // tokens in the KV caches
    int chunk_;       // rows of a prompt at a time

    static constexpr int kVocab = One::at(One::g.roots.back()).s.d[1];
    Model(const Device& dev, int capacity)
        : dev_(&dev),
          memory_(std::make_unique<Memory<F, Device>>(capacity)),
          tokens_(dev.template buffer<int>(std::size_t(capacity) + 1)),
          in_flight_(std::make_unique<Submissions<Device>>(dev, 4)),
          chunk_(std::min(capacity, 2048)) {}

    // Token t through the model; with `pick`, also token t + 1.
    std::expected<void, std::string> submit_token(int t, bool pick) {
        return in_flight_->submit([&](auto& batch) -> std::expected<void, std::string> {
            if (auto r = one_->encode(batch, {t, 1, t + 1 + !pick}); !r || !pick) return r;
            return pick_->encode(batch, one_->logits(), kVocab, tokens_, t);
        });
    }
    // The text's tokens that aren't in the KV caches yet; the last one gives the first new token.
    std::expected<void, std::string> read_text() {
        const int count = int(text_.size());
        cached_ = std::min(cached_, count - 1);  // the last token's row is always computed: it gives the next one
        for (; cached_ < count && (cached_ % kPrefillRows != 0 || count - cached_ < 4); ++cached_) {
            if (auto r = submit_token(cached_, cached_ + 1 == count); !r) return r;
        }
        if (auto r = in_flight_->wait_all(); !r || cached_ == count) return r;
        const int start = std::exchange(cached_, count);
        return run_text(*dev_, *many_, start, count, chunk_, work_per_row<Many>(),
                        [&](auto& batch) { return pick_->encode(batch, many_->logits(), kVocab, tokens_, count - 1); });
    }
};

// Rotary embeddings: how fast each pair of dimensions turns, theta^(-2i / dims).
inline std::vector<double> rope_frequencies(double theta, int dims) {
    std::vector<double> f;
    for (int i = 0; i < dims / 2; ++i) f.push_back(std::pow(theta, -2.0 * i / dims));
    return f;
}
// For a model's table(): cos or sin of position * frequency, [positions, frequencies].
inline std::vector<float> rope_table(bool sine, const std::vector<double>& frequencies, int positions) {
    std::vector<float> t;
    for (int p = 0; p < positions; ++p)
        for (double f : frequencies) t.push_back(float(sine ? std::sin(p * f) : std::cos(p * f)));
    return t;
}
inline std::vector<float> rope_table(bool sine, double theta, int dims, int positions) {
    return rope_table(sine, rope_frequencies(theta, dims), positions);
}

}  // namespace plgpu::model
