// Flash attention (one kernel) vs. the CPU reference attention on the transformer block's inputs (q, k after RoPE; v
// from qkv), and vs. the GPU unfused attention (bgemm scores, causal softmax, bgemm values) at longer sequences.
// Metric: max |a - b| / max |b|, tolerance 1e-4 (as the block test).
#include "backends.hpp"
#include "block_harness.hpp"
#include "gpu_test.hpp"

#include "../kernels/attention.hpp"
#include "../kernels/flash_attention.hpp"

#include <print>
#include <type_traits>
#include <vector>

namespace {

using namespace plgpu_test;
namespace k = plgpu_kernels;
using S = BlockShape;
constexpr int kH = S::kHeads, kKv = S::kKvHeads, kHd = S::kHeadDim, kQ = kH * kHd, kK = kKv * kHd;
constexpr double kTolerance = 1e-4;

std::vector<float> to_float(const std::vector<double>& v) { return {v.begin(), v.end()}; }

// Run what encode(batch) records and return `out`.
template <class Device, class Buffer, class Encode>
std::vector<float> run(const Device& dev, const Buffer& out, Encode&& encode) {
    auto b = dev.batch();
    unwrap(encode(b), "attention dispatch");
    unwrap(b.run(), "attention run");
    return dev.download(out);
}

// Flash attention on q, k and v of shape s; returns out [n, kQ]. bq: queries per program (the configuration's BQ).
template <class Device, class Kernel, class Buffer>
std::vector<float> run_flash(const Device& dev, const Kernel& kernel, int bq, const k::AttentionShape& s,
                             const Buffer& q, const Buffer& kb, const Buffer& v) {
    auto out = dev.template buffer<float>(std::size_t(s.n) * kQ);
    return run(dev, out, [&](auto& b) {
        return b.dispatch(kernel, k::flash_args(s, out, q, kb, v),
                          typename Device::Groups{std::size_t(s.n / bq), std::size_t(kH), 1});
    });
}

// The same with the three unfused kernels.
template <auto Softmax, class Device, class Buffer>
std::vector<float> run_unfused(const Device& dev, const k::AttentionShape& s, const Buffer& q, const Buffer& kb,
                               const Buffer& v) {
    const auto scores_k = unwrap(dev.template load<k::attention_scores>(), "attention_scores");
    const auto softmax_k = unwrap(dev.template load<Softmax>(), "causal softmax");
    const auto values_k = unwrap(dev.template load<k::attention_values>(), "attention_values");
    const std::size_t square = std::size_t(kH) * s.n * s.n;
    auto scores = dev.template buffer<float>(square), probs = dev.template buffer<float>(square);
    auto out = dev.template buffer<float>(std::size_t(s.n) * kQ);
    return run(dev, out, [&](auto& b) {
        return k::encode_unfused_attention(b, scores_k, softmax_k, values_k, s, out, q, kb, v, scores, probs);
    });
}

}  // namespace

int main() {
    const HostBlock host = make_host_block();
    const RefBlock ref = reference_block(host);
    return finish(on_every_backend([&]<template <auto> class KernelT>(const char* backend, const auto& dev) {
        bool ok = true;
        auto check = [&]<auto K>(int bq) {
            constexpr const char* kName = plgpu::kernel_name<K>();
            auto flash = dev.template load<K>();
            if (!flash) {
                std::println("FAIL {} {} compile: {}", backend, kName, flash.error());
                ok = false;
                return;
            }
            {  // the transformer block's attention, vs. the CPU reference
                auto q = uploaded(dev, to_float(ref.q));
                auto kb = uploaded(dev, to_float(ref.k));
                auto v = uploaded(dev, to_float(ref.qkv));
                const auto out = run_flash(dev, *flash, bq, S::kAttention, q, kb, v);
                const double err = max_scaled_error(out, ref.attn);
                ok &= err <= kTolerance;
                std::println("{} {} {:<26} S=256 vs. CPU reference attention: scaled err {:.3e}",
                             err <= kTolerance ? "ok  " : "FAIL", backend, kName, err);
            }
            auto longer = [&]<auto Softmax>(int n) {  // random q, k, v; flash vs. the GPU unfused path
                const auto hq = random_floats(std::size_t(n) * kQ, -1, 1, n),
                           hk = random_floats(std::size_t(n) * kK, -1, 1, n + 1),
                           hv = random_floats(std::size_t(n) * kK, -1, 1, n + 2);
                auto q = uploaded(dev, hq);
                auto kb = uploaded(dev, hk);
                auto v = uploaded(dev, hv);
                const k::AttentionShape shape{n, kH, kKv, kHd, /*ldv=*/kK, /*v_col0=*/0};
                const auto a = run_flash(dev, *flash, bq, shape, q, kb, v);
                const auto b = run_unfused<Softmax>(dev, shape, q, kb, v);
                const double err = max_scaled_error(a, std::vector<double>(b.begin(), b.end()));
                ok &= err <= kTolerance;
                std::println("{} {} {:<26} S={} vs. GPU unfused attention: scaled err {:.3e}",
                             err <= kTolerance ? "ok  " : "FAIL", backend, kName, n, err);
            };
            longer.template operator()<k::causal_softmax_1024>(1024);
            longer.template operator()<k::causal_softmax_2048>(2048);
        };
        check.template operator()<k::flash_attention_32_16_128>(32);
        if constexpr (kIsMetal<std::remove_cvref_t<decltype(dev)>>) {
            // The default and the other register-path configurations, and one that converts layouts through threadgroup
            // memory.
            check.template operator()<k::flash_attention>(k::kFlashQueries);
            check.template operator()<k::flash_attention_64_16_256>(64);
            check.template operator()<k::flash_attention_32_32_128>(32);
            check.template operator()<k::flash_attention_32_16_256>(32);
        } else {
            check.template operator()<k::flash_attention_webgpu>(k::kFlashQueries);
        }
        return ok;
    }));
}
