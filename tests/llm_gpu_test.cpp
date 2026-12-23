// The LLM example's decode layers on every runtime vs. a double-precision CPU reference of Hugging Face's
// Qwen3DecoderLayer and LlamaDecoderLayer: Qwen3's (head dim 128, per-head QK-norm, 2 query heads per KV head), and a
// smaller one of Llama 3.2's kind (head dim 64, no QK-norm, 4 query heads per KV head, rescaled RoPE). 2 layers with
// random weights, f32, 8 steps; each step's output must be within max |gpu - ref| / max |ref| <= 1e-4 (the decode
// test's metric). The reference reads the checkpoint-form weights (LayerWeights), so the load-time preparation
// (stacking, norm folding, gate/up interleaving in upload_layer) is checked too. The prefill (prefill_block.hpp) of
// prompts of 1, 40, 64 and 100 rows, f32 and q4, against the same rows run through the decode step one at a time: the
// last row's output and both KV caches at positions < P, <= 1e-4. Also with half weight scratch on Metal, <= 1e-3
// (rounding each weight to half: ~2e-4 per GEMM); half flash attention inputs bring it to ~6-7e-4. Half KV caches and
// the half prefill (WebGPU's shapes) run on OpenCL and CUDA too.
#include "backends.hpp"
#include "block_harness.hpp"
#include "gpu_test.hpp"

#include "../examples/llm/model.hpp"
#include "../kernels/prefill_block.hpp"

#include <cmath>
#include <format>
#include <print>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using plgpu_test::unwrap;

namespace k = plgpu_kernels;
constexpr auto F = k::Format::f32;
constexpr int kLayers = 2, kSteps = 8;

struct SmallLlama : llm::Llama32 {
    static constexpr const char* kName = "small Llama";
    static constexpr int kModel = 512, kHeads = 16, kKvHeads = 4, kInter = 1024;
    static constexpr int kQkv = (kHeads + 2 * kKvHeads) * kHeadDim;
};

std::vector<float> random(std::size_t n, float lo, float hi, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

template <class S>
llm::LayerWeights random_layer(std::mt19937& rng) {
    const std::size_t d = S::kModel, q = S::kHeads * S::kHeadDim, kv = S::kKvHeads * S::kHeadDim, i = S::kInter;
    auto norm = [&](std::size_t n) { return random(n, 0.5f, 1.5f, rng); };
    auto mat = [&](std::size_t out, std::size_t in) { return random(out * in, -0.05f, 0.05f, rng); };
    const std::size_t qk = S::kQkNorm ? S::kHeadDim : 0;
    return {norm(d),   mat(q, d), mat(kv, d), mat(kv, d), norm(qk), norm(qk),
            mat(d, q), norm(d),   mat(i, d),  mat(i, d),  mat(d, i)};
}

// ---- CPU reference: one token through Hugging Face's layer, in double ----

using Vec = std::vector<double>;

Vec matvec(const std::vector<float>& w, const Vec& x) {
    Vec y(w.size() / x.size(), 0.0);
    for (std::size_t o = 0; o < y.size(); ++o) {
        for (std::size_t i = 0; i < x.size(); ++i) y[o] += double(w[o * x.size() + i]) * x[i];
    }
    return y;
}

// RMSNorm of x[off, off + n) with weight g, in place.
template <class S>
void rms_norm(Vec& x, std::size_t off, std::size_t n, const std::vector<float>& g) {
    double ss = 0;
    for (std::size_t i = 0; i < n; ++i) ss += x[off + i] * x[off + i];
    const double r = 1.0 / std::sqrt(ss / double(n) + double(S::kEps));
    for (std::size_t i = 0; i < n; ++i) x[off + i] *= r * double(g[i]);
}

// rotate_half RoPE on every head of x at position pos.
template <class S>
void rope(Vec& x, int heads, int pos) {
    constexpr int kHalf = S::kHeadDim / 2;
    static const std::vector<double> frequencies = S::rope_frequencies();
    for (int h = 0; h < heads; ++h) {
        for (int i = 0; i < kHalf; ++i) {
            const double a = pos * frequencies[std::size_t(i)];
            double& x0 = x[std::size_t(h * S::kHeadDim + i)];
            double& x1 = x[std::size_t(h * S::kHeadDim + i + kHalf)];
            const double r0 = x0 * std::cos(a) - x1 * std::sin(a), r1 = x1 * std::cos(a) + x0 * std::sin(a);
            x0 = r0;
            x1 = r1;
        }
    }
}

struct RefCache {
    std::vector<Vec> k, v;  // per position: [kv_heads * head_dim]
};

template <class S>
Vec reference_layer(const llm::LayerWeights& w, RefCache& cache, const Vec& x, int pos) {
    constexpr std::size_t kHd = S::kHeadDim;
    Vec xn = x;
    rms_norm<S>(xn, 0, xn.size(), w.input_norm);
    Vec q = matvec(w.wq, xn), kk = matvec(w.wk, xn), v = matvec(w.wv, xn);
    if (S::kQkNorm) {
        for (int h = 0; h < S::kHeads; ++h) rms_norm<S>(q, std::size_t(h) * kHd, kHd, w.q_norm);
        for (int h = 0; h < S::kKvHeads; ++h) rms_norm<S>(kk, std::size_t(h) * kHd, kHd, w.k_norm);
    }
    rope<S>(q, S::kHeads, pos);
    rope<S>(kk, S::kKvHeads, pos);
    cache.k.push_back(kk);
    cache.v.push_back(v);

    Vec attn(std::size_t(S::kHeads) * kHd, 0.0);
    for (int h = 0; h < S::kHeads; ++h) {
        const std::size_t g = std::size_t(h / (S::kHeads / S::kKvHeads)) * kHd;  // its KV head
        Vec s(std::size_t(pos) + 1);
        double m = -1e300;
        for (std::size_t j = 0; j <= std::size_t(pos); ++j) {
            double dot = 0;
            for (std::size_t c = 0; c < kHd; ++c) dot += q[std::size_t(h) * kHd + c] * cache.k[j][g + c];
            s[j] = dot / std::sqrt(double(kHd));
            m = std::max(m, s[j]);
        }
        double total = 0;
        for (double& e : s) total += (e = std::exp(e - m));
        for (std::size_t j = 0; j <= std::size_t(pos); ++j) {
            for (std::size_t c = 0; c < kHd; ++c) attn[std::size_t(h) * kHd + c] += s[j] / total * cache.v[j][g + c];
        }
    }
    Vec h1 = matvec(w.wo, attn);
    for (std::size_t i = 0; i < h1.size(); ++i) h1[i] += x[i];
    Vec hn = h1;
    rms_norm<S>(hn, 0, hn.size(), w.post_norm);
    const Vec gate = matvec(w.w_gate, hn), up = matvec(w.w_up, hn);
    Vec act(gate.size());
    for (std::size_t i = 0; i < act.size(); ++i) act[i] = gate[i] / (1.0 + std::exp(-gate[i])) * up[i];
    Vec y = matvec(w.w_down, act);
    for (std::size_t i = 0; i < y.size(); ++i) y[i] += h1[i];
    return y;
}

// ---- GPU vs. reference ----

// A downloaded buffer as floats (KV caches may be half).
template <class T>
std::vector<float> floats(const std::vector<T>& v) {
    if constexpr (std::same_as<T, float>) {
        return v;
    } else {
        std::vector<float> out;
        for (const T& x : v) out.push_back(x.to_float());
        return out;
    }
}

// KV: the caches' precision. Half rounds K and V to 11 significant bits (relative 4.9e-4), so its tolerance is wider.
template <class S, template <auto> class KernelT, k::Precision KV = k::Precision::f32, class Device>
bool run(const char* name, const Device& dev) {
    auto kernels = k::load_decode_kernels<KernelT, F, S, KV>(dev);
    if (!kernels) {
        std::println("FAIL {} load: {}", name, kernels.error());
        return false;
    }
    std::mt19937 rng(2026);
    std::vector<llm::LayerWeights> weights;
    for (int l = 0; l < kLayers; ++l) weights.push_back(random_layer<S>(rng));
    const k::RopeTables tables = k::rope_tables(S::rope_frequencies(), k::kDecodeMaxLen);
    using Buffers = decltype(k::make_decode_buffers<F, S, KV>(dev));
    std::vector<Buffers> layers;
    for (int l = 0; l < kLayers; ++l) {
        layers.push_back(k::make_decode_buffers<F, S, KV>(dev));
        llm::upload_layer<S, F>(dev, layers.back(), weights[std::size_t(l)], tables);
    }
    std::vector<RefCache> caches(kLayers);
    constexpr double kTolerance = KV == k::Precision::f16 ? 2e-3 : 1e-4;

    bool ok = true;
    double worst = 0;
    for (int pos = 0; pos < kSteps; ++pos) {
        const std::vector<float> x = random(S::kModel, -1.0f, 1.0f, rng);
        dev.upload(layers[0].x, x);
        auto batch = dev.batch();
        for (int l = 0; l < kLayers; ++l) {
            const auto& in = l == 0 ? layers[0].x : layers[std::size_t(l) - 1].y;
            if (auto e = k::encode_decode_step<F>(batch, *kernels, layers[std::size_t(l)], pos, in,
                                                  layers[std::size_t(l)].y);
                !e) {
                std::println("FAIL {} encode: {}", name, e.error());
                return false;
            }
        }
        if (auto e = batch.run(); !e) {
            std::println("FAIL {} run: {}", name, e.error());
            return false;
        }
        Vec ref(x.begin(), x.end());
        for (int l = 0; l < kLayers; ++l)
            ref = reference_layer<S>(weights[std::size_t(l)], caches[std::size_t(l)], ref, pos);
        const std::vector<float> got = dev.download(layers.back().y);
        const double err = plgpu_test::max_scaled_error(got, ref);
        worst = std::max(worst, err);
        ok &= err <= kTolerance;
    }
    std::println("{} {} {}{}: {} layers x {} steps, worst max_scaled_error {:.2e} (<= {:.0e})", ok ? "ok  " : "FAIL",
                 name, S::kName, KV == k::Precision::f16 ? ", half KV cache" : "", kLayers, kSteps, worst, kTolerance);
    return ok;
}

// ---- Prefill vs. the decode step ----

// C: the prefill configuration under test. Metal also runs an f32 one, to separate half rounding from the rest.
constexpr k::PrefillConfig kMetalF32{k::Precision::f32, 32, 16, 128, 64, 16, 256, k::WeightLayout::rows,
                                     k::Precision::f32};
// WebGPU's shapes with half weights (as panels), attention inputs and KV caches, for OpenCL and CUDA.
constexpr k::PrefillConfig kPortableHalf{k::Precision::f16, 16, 16, 256, 64, 32, 128, k::WeightLayout::panels,
                                         k::Precision::f16};

template <class S, k::Format Fmt, template <auto> class KernelT, k::PrefillConfig C, class Device>
bool run_prefill(const char* name, const Device& dev) {
    auto dk = k::load_decode_kernels<KernelT, Fmt, S, C.kv_cache>(dev);
    auto pk = k::load_prefill_kernels<KernelT, Fmt, S, C>(dev);
    if (!dk || !pk) {
        std::println("FAIL {} prefill load: {}", name, !dk ? dk.error() : pk.error());
        return false;
    }
    // A prompt and caches past kDecodeMaxLen, on the small model only: the step it's compared with runs once per token.
    constexpr int kLongPrompt = 1100;
    constexpr bool kLong =
        S::kModel < 1024 && Fmt == k::Format::f32 &&
        (plgpu_test::kIsMetal<Device> || plgpu_test::kIsWebGpu<Device> || plgpu_test::kIsOpenCl<Device>);
    constexpr int kMaxLen = kLong ? k::prefill_rows(kLongPrompt) : k::kDecodeMaxLen;
    std::vector<int> prompts{1, 40, 64, 100};
    if (kLong) prompts.push_back(kLongPrompt);
    std::mt19937 rng(7);
    std::vector<llm::LayerWeights> weights;
    for (int l = 0; l < kLayers; ++l) weights.push_back(random_layer<S>(rng));
    const k::RopeTables tables = k::rope_tables(S::rope_frequencies(), kMaxLen);
    using Buffers = decltype(k::make_decode_buffers<Fmt, S, C.kv_cache>(dev));
    auto make = [&] {
        std::vector<Buffers> ls;
        for (int l = 0; l < kLayers; ++l) {
            ls.push_back(k::make_decode_buffers<Fmt, S, C.kv_cache>(dev, kMaxLen));
            llm::upload_layer<S, Fmt>(dev, ls.back(), weights[std::size_t(l)], tables);
        }
        return ls;
    };
    // The long prompt runs in three chunks; the others are one.
    constexpr int kChunk = 512;
    auto pb = k::make_prefill_buffers<S, C>(dev, kLong ? kLongPrompt : 128, kChunk);
    bool ok = true;
    for (int prompt : prompts) {
        auto by_step = make(), by_prefill = make();
        const int rows = k::prefill_rows(prompt);
        std::vector<float> x = random(std::size_t(prompt) * S::kModel, -1.0f, 1.0f, rng);
        // Padded rows repeat the last row, as embed_rows does.
        for (int r = prompt; r < rows; ++r) x.insert(x.end(), x.end() - S::kModel, x.end());
        const int last_chunk = (rows - 1) / kChunk * kChunk;
        for (int start = 0; start < rows; start += kChunk) {
            const int n = std::min(rows - start, kChunk);
            dev.upload(pb.x, std::vector<float>(x.begin() + start * S::kModel, x.begin() + (start + n) * S::kModel));
            auto batch = dev.batch();
            for (int l = 0; l < kLayers; ++l) {
                const bool even = l % 2 == 0;
                if (auto e = k::encode_prefill_layer<Fmt>(batch, *pk, by_prefill[std::size_t(l)], pb, n,
                                                          even ? pb.x : pb.y, even ? pb.y : pb.x, start);
                    !e) {
                    std::println("FAIL {} prefill encode: {}", name, e.error());
                    return false;
                }
            }
            if (auto e = batch.run(); !e) {
                std::println("FAIL {} prefill run: {}", name, e.error());
                return false;
            }
        }
        std::vector<float> last;
        for (int pos = 0; pos < prompt; ++pos) {
            dev.upload(by_step[0].x,
                       std::vector<float>(x.begin() + pos * S::kModel, x.begin() + (pos + 1) * S::kModel));
            auto b = dev.batch();
            for (int l = 0; l < kLayers; ++l) {
                const auto& in = l == 0 ? by_step[0].x : by_step[std::size_t(l) - 1].y;
                (void)k::encode_decode_step<Fmt>(b, *dk, by_step[std::size_t(l)], pos, in, by_step[std::size_t(l)].y);
            }
            if (auto e = b.run(); !e) {
                std::println("FAIL {} decode run: {}", name, e.error());
                return false;
            }
        }
        const std::vector<float> final_rows = dev.download(kLayers % 2 == 0 ? pb.x : pb.y);
        const std::vector<float> got(final_rows.begin() + (prompt - 1 - last_chunk) * S::kModel,
                                     final_rows.begin() + (prompt - last_chunk) * S::kModel);
        const std::vector<float> want = dev.download(by_step.back().y);
        double worst = plgpu_test::max_scaled_error(got, Vec(want.begin(), want.end()));
        // Both caches, positions < prompt: element (dim c, position j) at c * max_len + j.
        const auto max_len = std::size_t(by_step[0].max_len);
        for (int l = 0; l < kLayers; ++l) {
            for (int which = 0; which < 2; ++which) {
                const auto& cp = which == 0 ? by_prefill[std::size_t(l)].k_cache : by_prefill[std::size_t(l)].v_cache;
                const auto& cs = which == 0 ? by_step[std::size_t(l)].k_cache : by_step[std::size_t(l)].v_cache;
                const std::vector<float> a = floats(dev.download(cp)), c = floats(dev.download(cs));
                std::vector<float> ga;
                Vec gc;
                for (int d = 0; d < S::kKvHeads * S::kHeadDim; ++d) {
                    for (int j = 0; j < prompt; ++j) {
                        ga.push_back(a[std::size_t(d) * max_len + std::size_t(j)]);
                        gc.push_back(c[std::size_t(d) * max_len + std::size_t(j)]);
                    }
                }
                worst = plgpu_test::worse(worst, plgpu_test::max_scaled_error(ga, gc));
            }
        }
        // Half: the caches compared are each rounded to half from slightly different f32 values, and a one-ulp flip is
        // up to 2^-10 (9.8e-4) of the largest element, on top of the half weights' error.
        const double tolerance = C.precision == k::Precision::f16 ? 2e-3 : 1e-4;
        const bool pass = worst <= tolerance;
        ok &= pass;
        std::println("{} {} {} prefill {}{}: {} rows vs. the decode step, worst max_scaled_error {:.2e} (<= {:.0e})",
                     pass ? "ok  " : "FAIL", name, S::kName, plgpu::kernel_name<k::embed_rows<Fmt>>() + 11,
                     C.precision == k::Precision::f16 ? ", half weights, attention and KV cache" : "", prompt, worst,
                     tolerance);
    }
    return ok;
}

template <class S, template <auto> class KernelT, class Device>
bool run_model(const char* name, const Device& dev) {
    bool ok = run<S, KernelT>(name, dev);
    if constexpr (!plgpu_test::kIsWebGpu<Device>) ok &= run<S, KernelT, k::Precision::f16>(name, dev);
    auto prefill = [&]<k::PrefillConfig C> {
        ok &= run_prefill<S, k::Format::f32, KernelT, C>(name, dev);
        ok &= run_prefill<S, k::Format::q4, KernelT, C>(name, dev);
    };
    if constexpr (plgpu_test::kIsMetal<Device>) {
        prefill.template operator()<kMetalF32>();
        prefill.template operator()<k::kMetalPrefill>();
    } else {
        prefill.template operator()<k::kWebGpuPrefill>();
        if constexpr (!plgpu_test::kIsWebGpu<Device>) prefill.template operator()<kPortableHalf>();
        if constexpr (!plgpu_test::kIsWebGpu<Device> && !plgpu_test::kIsOpenCl<Device>) {
            // Its GEMMs read the stored weights, each format in its own way.
            prefill.template operator()<k::kCudaPrefill>();
            ok &= run_prefill<S, k::Format::q8, KernelT, k::kCudaPrefill>(name, dev);
            ok &= run_prefill<S, k::Format::bf16, KernelT, k::kCudaPrefill>(name, dev);
        }
    }
    return ok;
}

}  // namespace

int main() {
    const bool ok = plgpu_test::on_every_backend([]<template <auto> class KernelT>(const char* name, const auto& dev) {
        const bool small = run_model<SmallLlama, KernelT>(name, dev);
        return run_model<llm::Qwen3, KernelT>(name, dev) && small;
    });
    return plgpu_test::finish(ok);
}
