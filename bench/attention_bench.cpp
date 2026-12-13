// Causal attention (16 heads, GQA 2:1, head 64), flash (one kernel) vs. unfused (bgemm scores, causal softmax, bgemm
// values): Metal GPU time, interleaved and amortized.
#include "bench_util.hpp"
#include "gpu_test.hpp"

#include <plgpu/metal_runtime.hpp>

#include "../kernels/attention.hpp"
#include "../kernels/flash_attention.hpp"

#include <cmath>
#include <format>
#include <memory>
#include <print>
#include <random>

namespace {

namespace k = plgpu_kernels;
namespace mr = plgpu::metal_runtime;
using namespace plgpu_bench;
constexpr int kH = 16, kKv = 8, kHd = 64, kQ = kH * kHd, kK = kKv * kHd;

template <auto Softmax>
void bench(const mr::Device& dev, int n) {
    auto flash = or_die(dev.load<k::flash_attention>());
    auto scores_k = or_die(dev.load<k::attention_scores>());
    auto softmax_k = or_die(dev.load<Softmax>());
    auto values_k = or_die(dev.load<k::attention_values>());
    std::mt19937 rng(n);
    std::uniform_real_distribution<float> d(-1, 1);
    auto q = dev.buffer<float>(std::size_t(n) * kQ), kb = dev.buffer<float>(std::size_t(n) * kK);
    auto v = dev.buffer<float>(std::size_t(n) * kK), out = dev.buffer<float>(std::size_t(n) * kQ);
    auto scores = dev.buffer<float>(std::size_t(kH) * n * n), probs = dev.buffer<float>(std::size_t(kH) * n * n);
    for (auto* b : {&q, &kb, &v})
        for (float& x : b->span()) x = d(rng);
    const k::AttentionShape shape{n, kH, kKv, kHd, /*ldv=*/kK, /*v_col0=*/0};
    auto flash_fn = batched(dev, [&](mr::Device::Batch& b) {
        return b.dispatch(flash, k::flash_args(shape, out, q, kb, v),
                          mr::Device::Groups{std::size_t(n / k::kFlashQueries), std::size_t(kH), 1});
    });
    auto unfused_fn = batched(dev, [&](mr::Device::Batch& b) {
        return k::encode_unfused_attention(b, scores_k, softmax_k, values_k, shape, out, q, kb, v, scores, probs);
    });
    // Other flash configurations, each checked against the default one first.
    auto config = [&]<auto K>(int bq) {
        auto kernel = std::make_shared<mr::Kernel<K>>(or_die(dev.load<K>()));
        auto check_ptr = std::make_shared<mr::TypedBuffer<float>>(dev.buffer<float>(out.size()));
        auto& check = *check_ptr;
        auto encode = [&, kernel, bq](mr::Device::Batch& b, const mr::TypedBuffer<float>& dst) {
            return b.dispatch(*kernel, k::flash_args(shape, dst, q, kb, v),
                              mr::Device::Groups{std::size_t(n / bq), std::size_t(kH), 1});
        };
        auto b = dev.batch();
        or_die(encode(b, check));
        or_die(b.run());
        flash_fn(1);
        double err = 0;
        for (std::size_t i = 0; i < out.size(); ++i) {
            err = plgpu_test::worse(err, std::abs(check.span()[i] - out.span()[i]));
        }
        if (err > 1e-4) die(std::format("{} disagrees with flash_attention: {}", plgpu::kernel_name<K>(), err));
        return batched(dev, [encode, check_ptr](mr::Device::Batch& b) { return encode(b, *check_ptr); });
    };
    // The register-path configurations (BQ = 8 x simdgroups) vs. the threadgroup-path ones.
    const auto st = measure({flash_fn, unfused_fn, config.template operator()<k::flash_attention_16_32_128>(16),
                             config.template operator()<k::flash_attention_32_16_128>(32),
                             config.template operator()<k::flash_attention_64_16_256>(64),
                             config.template operator()<k::flash_attention_32_32_128>(32),
                             config.template operator()<k::flash_attention_32_16_256>(32)},
                            5, 5, n <= 256 ? 20 : 4);
    // Causal FLOPs: about half of 4 * heads * n^2 * 64.
    const double flops = 0.5 * 4.0 * kH * double(n) * n * kHd;
    std::println("S={:<5} unfused {}", n, us(st[1].gpu_amortized));
    const char* names[] = {"64x32, 256 (default, regs)", "",
                           "16x32, 128 (threadgroup)",   "32x16, 128 (registers)",
                           "64x16, 256 (registers)",     "32x32, 128 (registers)",
                           "32x16, 256 (threadgroup)"};
    for (std::size_t i : {0, 2, 3, 4, 5, 6}) {
        std::println("        {:<26} {}  unfused/flash {:4.2f}x  ({:.2f} TFLOPS causal, {:.1f}% SoL)", names[i],
                     us(st[i].gpu_amortized), st[1].gpu_amortized / st[i].gpu_amortized,
                     flops / st[i].gpu_amortized / 1e12, 100 * flops / kPeakFlops / st[i].gpu_amortized);
    }
}

}  // namespace

int main() {
    const auto dev = or_die(mr::Device::create());
    bench<k::causal_softmax_256>(dev, 256);
    bench<k::causal_softmax_1024>(dev, 1024);
    bench<k::causal_softmax_2048>(dev, 2048);
    return 0;
}
