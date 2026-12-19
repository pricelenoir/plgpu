// A compile-time sweep of GEMM configurations (plain and split-K) over the transformer block's four GEMM shapes. Each
// configuration is a template instantiation, iterated with `template for` over a tuple of types. Every result is
// checked against a double CPU reference before its time counts. Times: Metal GPU time, amortized, interleaved.
// PLGPU_PREFILL_SHAPES=1: Qwen3's prefill shapes at M = 384 instead, plain gemm on Wᵀ [k, n] against gemm_wt on
// W [n, k] (what the prefill runs), no split-K.
#include "bench_util.hpp"
#include "gpu_test.hpp"

#include <plgpu/metal_runtime.hpp>

#include "../kernels/attention.hpp"
#include "../kernels/gemm.hpp"
#include "../kernels/sum_partials.hpp"

#include <cmath>
#include <cstdlib>
#include <memory>
#include <print>
#include <random>
#include <tuple>
#include <vector>

namespace {

namespace mr = plgpu::metal_runtime;
namespace k = plgpu_kernels;
using namespace plgpu_bench;

template <int BM_, int BN_, int BK_, int T_>
struct Cfg {
    static constexpr int BM = BM_, BN = BN_, BK = BK_, T = T_;
};
using Configs = std::tuple<Cfg<32, 32, 32, 128>, Cfg<64, 64, 32, 128>, Cfg<64, 64, 32, 256>, Cfg<64, 64, 16, 256>,
                           Cfg<128, 64, 32, 256>, Cfg<64, 128, 32, 256>, Cfg<128, 128, 32, 256>, Cfg<128, 64, 16, 256>,
                           Cfg<64, 128, 16, 256>, Cfg<128, 128, 16, 256>, Cfg<128, 128, 16, 512>>;

struct Shape {
    const char* name;
    int m, n, kk;
};

}  // namespace

int main() {
    const auto dev = or_die(mr::Device::create());
    auto sum = or_die(dev.load<k::sum_partials>());
    const bool prefill = std::getenv("PLGPU_PREFILL_SHAPES") != nullptr;
    const std::vector<Shape> shapes = prefill ? std::vector<Shape>{{"qkv     384x4096x1024", 384, 4096, 1024},
                                                                   {"o       384x1024x2048", 384, 1024, 2048},
                                                                   {"gate_up 384x6144x1024", 384, 6144, 1024},
                                                                   {"down    384x1024x3072", 384, 1024, 3072}}
                                              : std::vector<Shape>{{"qkv     256x2048x1024", 256, 2048, 1024},
                                                                   {"o       256x1024x1024", 256, 1024, 1024},
                                                                   {"gate_up 256x6144x1024", 256, 6144, 1024},
                                                                   {"down    256x1024x3072", 256, 1024, 3072}};
    for (const Shape& s : shapes) {
        std::mt19937 rng(s.n + s.kk);
        std::uniform_real_distribution<float> d(-1, 1);
        auto a = dev.buffer<float>(std::size_t(s.m) * s.kk), b = dev.buffer<float>(std::size_t(s.kk) * s.n);
        auto c = dev.buffer<float>(std::size_t(s.m) * s.n), partial = dev.buffer<float>(4 * std::size_t(s.m) * s.n);
        for (float& v : a.span()) v = d(rng);
        for (float& v : b.span()) v = d(rng);
        auto bt = dev.buffer<float>(std::size_t(s.kk) * s.n);  // B transposed: [n, k], the layout of a weight W
        for (int p = 0; p < s.kk; ++p) {
            for (int j = 0; j < s.n; ++j) bt.span()[std::size_t(j) * s.kk + p] = b.span()[std::size_t(p) * s.n + j];
        }
        std::vector<double> ref(std::size_t(s.m) * s.n, 0.0);
        for (int i = 0; i < s.m; ++i) {
            for (int p = 0; p < s.kk; ++p) {
                const double av = a.span()[std::size_t(i) * s.kk + p];
                for (int j = 0; j < s.n; ++j) ref[std::size_t(i) * s.n + j] += av * b.span()[std::size_t(p) * s.n + j];
            }
        }
        const double flops = 2.0 * s.m * s.n * s.kk;
        std::println("\n{}: {:.2f} GFLOP", s.name, flops / 1e9);
        // Candidates are first checked for correctness, then timed *interleaved* (bench_util's measure): timed one
        // after another, GPU clock changes favor whichever runs later.
        std::vector<std::string> names;
        std::vector<DispatchFn> fns;
        auto add = [&](const std::string& label, auto encode) {
            std::fill(c.span().begin(), c.span().end(), 0.0f);
            auto bt = dev.batch();
            if (auto e = encode(bt); !e) die(label + ": " + e.error());
            or_die(bt.run());
            const double err = plgpu_test::max_scaled_error(c.span(), ref);
            if (!(err <= 1e-5)) {
                std::println("  {:<36} WRONG (err {:.1e}), skipped", label, err);
                return;
            }
            names.push_back(label);
            fns.push_back(batched(dev, encode));
        };
        template for (auto cfg : Configs{}) {  // each element is an empty Cfg<...>: its type carries the configuration
            using C = decltype(cfg);
            if (s.m % C::BM == 0 && s.n % C::BN == 0 && s.kk % C::BK == 0) {
                constexpr auto kGemm = k::gemm<C::BM, C::BN, C::BK, C::T>;
                constexpr auto kSplit = k::bgemm<C::BM, C::BN, C::BK, C::T, false>;
                // Shared, captured by value: the timing lambdas outlive this loop iteration.
                const std::shared_ptr<mr::Kernel<kGemm>> g =
                    std::make_shared<mr::Kernel<kGemm>>(or_die(dev.load<kGemm>()));
                const std::shared_ptr<mr::Kernel<kSplit>> sk =
                    std::make_shared<mr::Kernel<kSplit>>(or_die(dev.load<kSplit>()));
                const std::size_t gx = s.n / C::BN, gy = s.m / C::BM;
                const mr::TypedBuffer<float>*pa = &a, *pb = &b, *pc = &c, *pp = &partial;
                const int m = s.m, n = s.n, kk = s.kk;
                add(plgpu::kernel_name<kGemm>(), [=](mr::Device::Batch& bt) {
                    return bt.dispatch(*g, {.c = *pc, .a = *pa, .b = *pb, .m = m, .n = n, .k = kk},
                                       mr::Device::Groups{gx, gy, 1});
                });
                if (prefill) {
                    constexpr auto kTrans = k::gemm_wt<C::BM, C::BN, C::BK, C::T, k::Precision::f32>;
                    const std::shared_ptr<mr::Kernel<kTrans>> tk =
                        std::make_shared<mr::Kernel<kTrans>>(or_die(dev.load<kTrans>()));
                    const mr::TypedBuffer<float>* pbt = &bt;
                    add(plgpu::kernel_name<kTrans>(), [=](mr::Device::Batch& b2) {
                        return b2.dispatch(*tk, {.c = *pc, .a = *pa, .w = *pbt, .m = m, .n = n, .k = kk},
                                           mr::Device::Groups{gy, gx, 1});
                    });
                }
                for (int parts : {2, 4}) {
                    if (prefill) break;
                    const int slice = kk / parts;
                    if (slice % C::BK != 0) continue;
                    const int count = m * n;
                    add(std::format("{} split-K {}", plgpu::kernel_name<kGemm>(), parts),
                        [=, &sum](mr::Device::Batch& bt) -> std::expected<void, std::string> {
                            if (std::expected<void, std::string> e =
                                    bt.dispatch(*sk,
                                                {.c = *pp,
                                                 .a = *pa,
                                                 .b = *pb,
                                                 .m = m,
                                                 .n = n,
                                                 .k = slice,
                                                 .lda = kk,
                                                 .ldb = n,
                                                 .ldc = n,
                                                 .a_row = 0,
                                                 .a_col = slice,
                                                 .b_col0 = 0,
                                                 .b_row = slice,
                                                 .b_col = 0,
                                                 .c_row = m,
                                                 .c_col = 0,
                                                 .group = 1},
                                                mr::Device::Groups{gx, gy, std::size_t(parts)});
                                !e)
                                return e;
                            return bt.dispatch(sum, {.y = *pc, .partial = *pp, .count = count, .parts = parts},
                                               std::size_t(count));
                        });
                }
            }
        }
        const auto stats = measure(fns, 5, 3, 3);
        std::size_t best = 0;
        for (std::size_t i = 0; i < stats.size(); ++i) {
            const double tm = stats[i].gpu_amortized;
            if (tm < stats[best].gpu_amortized) best = i;
            std::println("  {:<36} {}  {:5.2f} TFLOPS  {:4.1f}% SoL", names[i], us(tm), flops / tm / 1e12,
                         100 * flops / kPeakFlops / tm);
        }
        std::println("  best: {} ({})", names[best], us(stats[best].gpu_amortized));
    }
    return 0;
}
