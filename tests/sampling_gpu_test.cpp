// Temperature / top-k / top-p sampling (kernels/sampling.hpp) on every runtime, against a CPU version in double.
//
// The candidates left before the draw must hold the vocabulary's best 64 logits, for one, two and more passes. Then
// many tokens are drawn from fixed logits: each must be the token whose stretch of the cumulative distribution holds
// that draw's random number (a neighbor is accepted within float rounding of the boundary). That covers the kernels;
// that the random numbers are uniform is checked on the CPU, which computes the same integers.
#include "backends.hpp"
#include "gpu_test.hpp"

#include "../kernels/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace plgpu_test;
namespace k = plgpu_kernels;

// Token ids by falling logit, ties to the lower id.
std::vector<int> ranking(std::span<const float> logits) {
    std::vector<int> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::ranges::stable_sort(ids, [&](int a, int b) { return logits[std::size_t(a)] > logits[std::size_t(b)]; });
    return ids;
}

// Whether the sampler may draw `got` as token t + 1.
bool allowed(int got, std::span<const float> logits, std::span<const int> ranked, const k::Sampling& s, int t) {
    constexpr double kRounding = 1e-5;
    const std::size_t n = std::min(ranked.size(), std::size_t(s.top_k));
    std::vector<double> cdf{0.0};
    for (std::size_t r = 0; r < n; ++r) {
        const double x = logits[std::size_t(ranked[r])], best = logits[std::size_t(ranked[0])];
        cdf.push_back(cdf.back() + std::exp((x - best) / s.temperature));
    }
    std::size_t size = 0;
    while (size < n && cdf[size] < s.top_p * cdf[n]) ++size;
    const double target = double(k::random_bits(s.seed, unsigned(t)) >> 8) * 0x1p-24 * cdf[size];
    for (std::size_t r = 0; r < size; ++r) {
        if (ranked[r] == got) return target >= cdf[r] - kRounding * cdf[n] && target <= cdf[r + 1] + kRounding * cdf[n];
    }
    return false;
}

template <template <auto> class KernelT, class Device>
bool run(const char* name, const Device& dev) {
    const auto kernels = unwrap(k::load_sample_kernels<KernelT>(dev), "load");
    bool ok = true;

    // Draws from a vocabulary of `vocab` random logits, `draws` tokens in one submission.
    auto check = [&](int vocab, int draws, const k::Sampling& s) {
        // Few distinct values, so that ties are common.
        std::vector<float> logits = random_floats(std::size_t(vocab), -8.0f, 8.0f, unsigned(vocab));
        for (float& x : logits) x = std::round(x * 64.0f) / 64.0f;
        const std::vector<int> ranked = ranking(logits);
        auto lb = uploaded(dev, logits);
        auto tokens = uploaded(dev, std::vector<int>(std::size_t(draws) + 1, -1));
        const auto buffers = k::make_sample_buffers(dev, vocab);
        auto batch = dev.batch();
        for (int t = 0; t < draws; ++t) {
            if (auto r = k::encode_sample(batch, kernels, buffers, lb, vocab, tokens, t, s); !r) {
                return report(false, std::format("{} encode: {}", name, r.error()));
            }
        }
        if (auto r = batch.run(); !r) return report(false, std::format("{} run: {}", name, r.error()));

        // The last pass's candidates: every other pass writes the other pair.
        int blocks = k::sample_blocks(vocab), pass = 0;
        for (; blocks * k::kTopCandidates > k::kSampleBlock; ++pass)
            blocks = k::sample_blocks(blocks * k::kTopCandidates);
        const auto value = dev.download(buffers.value[pass % 2]);
        const auto id = dev.download(buffers.id[pass % 2]);
        std::vector<int> best;  // the candidates' ids, best first
        for (int c : ranking(std::span(value).first(std::size_t(blocks * k::kTopCandidates)))) {
            if (std::isfinite(value[std::size_t(c)])) best.push_back(id[std::size_t(c)]);
        }
        const std::size_t keep = std::min(ranked.size(), std::size_t(k::kTopCandidates));
        const bool same = best.size() >= keep && std::equal(ranked.begin(), ranked.begin() + long(keep), best.begin());

        const auto got = dev.download(tokens);
        int wrong = 0;
        for (int t = 0; t < draws; ++t) wrong += !allowed(got[std::size_t(t) + 1], logits, ranked, s, t);
        return report(
            same && wrong == 0,
            std::format("{} vocab {}, {} passes, temperature {}, top-k {}, top-p {}: best 64 {}, {} of {} draws "
                        "wrong",
                        name, vocab, pass + 1, s.temperature, s.top_k, s.top_p, same ? "right" : "WRONG", wrong,
                        draws));
    };
    ok &= check(20, 100, {.temperature = 1.0f, .top_k = 64, .top_p = 1.0f, .seed = 1});  // fewer tokens than top_k
    ok &= check(5000, 200, {.temperature = 0.8f, .top_k = 40, .top_p = 0.95f, .seed = 2});
    ok &= check(5000, 200, {.temperature = 1.5f, .top_k = 64, .top_p = 1.0f, .seed = 3});
    ok &= check(5000, 100, {.temperature = 2.0f, .top_k = 50, .top_p = 0.3f, .seed = 4});
    ok &= check(5000, 20, {.temperature = 1.0f, .top_k = 1, .top_p = 0.5f, .seed = 5});  // the likeliest
    ok &= check(151936, 10, {.temperature = 1.0f, .top_k = 40, .top_p = 0.9f, .seed = 4000000000u});
    ok &= check(2200000, 2, {.temperature = 1.0f, .top_k = 64, .top_p = 1.0f, .seed = 7});
    return ok;
}

// Chi-square of consecutive tokens' random numbers in 64 equal bins: 63 on average, above 130 once in a million.
bool uniform_bits() {
    bool ok = true;
    for (unsigned seed : {0u, 1u, 2u, 12345u, 4294967295u}) {
        constexpr int kDraws = 64000;
        std::vector<int> bins(64);
        for (unsigned t = 0; t < unsigned(kDraws); ++t) ++bins[k::random_bits(seed, t) >> 26];
        double chi = 0.0;
        for (int n : bins) chi += (n - kDraws / 64.0) * (n - kDraws / 64.0) / (kDraws / 64.0);
        ok &= report(chi < 130.0, std::format("random bits of seed {}: chi-square {:.0f}", seed, chi));
    }
    return ok;
}

}  // namespace

int main() {
    const bool uniform = uniform_bits();
    return finish(on_every_backend([]<template <auto> class KernelT>(const char* name, const auto& dev) {
                      return run<KernelT>(name, dev);
                  }) &&
                  uniform);
}
