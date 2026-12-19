// A whole transformer block, 14 plgpu dispatches in one submission, on every runtime, against a
// double-precision CPU reference. Every intermediate tensor is checked, which also tests each new kernel (rope via q/k,
// bgemm via scores and attn, causal_softmax via probs, add via h and y) in place.
//
// Metric: max |gpu - ref| / max |ref| per tensor. Tolerance 1e-4: the deepest float32 dot products here are 3072
// long (~sqrt(3072) * 2^-24 ~ 3e-6 relative), compounded through five GEMMs, two norms and a softmax; 1e-4 leaves
// margin while still catching any indexing mistake (those give errors of order 1).
#include "backends.hpp"
#include "block_harness.hpp"
#include "gpu_test.hpp"

#include <chrono>
#include <print>
#include <string>
#include <string_view>
#include <type_traits>

namespace {

using namespace plgpu_test;
namespace k = plgpu_kernels;

constexpr double kTolerance = 1e-4;

template <template <auto> class KernelT, class Device, class Encode>
bool run_backend(const char* name, const Device& dev, const HostBlock& host, const RefBlock& ref, Encode&& encode) {
    auto kernels = k::load_block_kernels<KernelT>(dev);
    if (!kernels) {
        std::println("FAIL {}: {}", name, kernels.error());
        return false;
    }
    auto buffers = k::make_block_buffers(dev);
    upload_block(dev, buffers, host);
    auto batch = dev.batch();
    if (auto e = encode(batch, *kernels, buffers); !e) {
        std::println("FAIL {} encode: {}", name, e.error());
        return false;
    }
    auto t = batch.run();
    if (!t) {
        std::println("FAIL {} run: {}", name, t.error());
        return false;
    }
    bool ok = true;
    const std::pair<const char*, std::pair<const decltype(buffers.x)*, const std::vector<double>*>> checks[] = {
        {"xn (rms_norm)", {&buffers.xn, &ref.xn}},
        {"qkv (gemm)", {&buffers.qkv, &ref.qkv}},
        {"q (rope)", {&buffers.q, &ref.q}},
        {"k (rope)", {&buffers.k, &ref.k}},
        {"scores (bgemm, Bᵀ)", {&buffers.scores, &ref.scores}},
        {"probs (causal_softmax)", {&buffers.probs, &ref.probs}},
        {"attn (bgemm)", {&buffers.attn, &ref.attn}},
        {"h (gemm + add)", {&buffers.h, &ref.h}},
        {"act (gemm + silu_mul)", {&buffers.act, &ref.act}},
        {"y (block output)", {&buffers.y, &ref.y}}};
    for (const auto& [label, bufs] : checks) {
        if (std::string_view(name).ends_with("flash") && (bufs.second == &ref.scores || bufs.second == &ref.probs))
            continue;
        const double err = max_scaled_error(dev.download(*bufs.first), *bufs.second);
        const bool pass = err <= kTolerance;
        ok &= pass;
        std::println("{} {:<11} {:<26} scaled err {:.3e}", pass ? "ok  " : "FAIL", name, label, err);
    }
    return ok;
}

}  // namespace

int main() {
    const HostBlock host = make_host_block();
    const auto t0 = std::chrono::steady_clock::now();
    const RefBlock ref = reference_block(host);
    std::println("CPU reference: {:.1f} s",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    const bool ok = on_every_backend([&]<template <auto> class KernelT>(const char* name, const auto& dev) {
        bool ok = run_backend<KernelT>(name, dev, host, ref, [](auto& batch, const auto& kernels, const auto& buffers) {
            return k::encode_block(batch, kernels, buffers);
        });
        // With flash attention, in the backend's own configuration.
        constexpr auto kFlash = [] {
            if constexpr (kIsMetal<std::remove_cvref_t<decltype(dev)>>) {
                return k::flash_attention;
            } else {
                return k::flash_attention_webgpu;
            }
        }();
        const auto flash = unwrap(dev.template load<kFlash>(), "flash attention");
        ok &= run_backend<KernelT>((std::string(name) + "+flash").c_str(), dev, host, ref,
                                   [&](auto& batch, const auto& kernels, const auto& buffers) {
                                       return k::encode_block_flash(batch, kernels, buffers, flash);
                                   });
        return ok;
    });
    return finish(ok);
}
