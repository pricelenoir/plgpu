// The differential fuzzer's driver for functions of tensors (gen_math.py): plan<f> on the GPU against f on host rows,
// for rows of several lengths. Every output must match exactly. Build and run through run.sh.
#include "common.hpp"

#include <plgpu/tensor.hpp>

#include <algorithm>
#include <random>
#include <vector>

using Host = hf::hv<float>;

namespace hf {
inline hv<float> abs(const hv<float>& a) {
    return mapn([](float x) { return x < 0 ? -x : x; }, a);
}
// x: a row [k]; w: a whole matrix [n, k].
inline hv<float> matmul(const hv<float>& x, const hv<float>& w) {
    hv<float> out{w.n / x.n, std::vector<float>(w.n / x.n)};
    for (int j = 0; j < w.n; ++j) out.d[j / x.n] += x.d[j % x.n] * w.d[j];
    return out;
}
}  // namespace hf

template <class Device>
struct Run {
    const Device& dev;
    const char* name;

    // A function around a matmul: an [m, n] result, the shared dimension kk.
    template <auto F, auto Kernel, int BM, int BN>
    void product(auto host, int m, int n, int kk) {
        auto k = load_kernel<Kernel>(dev);
        if (!k) {
            std::println("LOADFAIL {} {}: {}", name, plgpu::kernel_name<Kernel>(), k.error());
            ++failures;
            return;
        }
        std::mt19937 rng(m + n);
        std::vector<float> x(m * kk), w(n * kk), z(m * n), g(n), want;
        for (auto* v : {&x, &w, &z, &g}) std::ranges::generate(*v, [&] { return float(int(rng() % 33) - 16); });
        const float h = 3;
        for (int r = 0; r < m; ++r) {
            const Host out = host(Host{kk, {x.begin() + r * kk, x.begin() + (r + 1) * kk}}, Host{n * kk, w},
                                  Host{n, {z.begin() + r * n, z.begin() + (r + 1) * n}}, Host{n, g}, Host{0, {h}});
            want.insert(want.end(), out.d.begin(), out.d.end());
        }
        auto up = [&](const auto& v) { return plgpu_test::uploaded(dev, v); };
        want.push_back(-77);  // past the end: must stay as it was
        auto out = up(std::vector<float>(want.size(), -77));
        auto r = dev.dispatch(
            *k, {.out = out, .x = up(x), .w = up(w), .z = up(z), .g = up(g), .h = h, .m = m, .n = n, .k = kk},
            plgpu::plan_groups<F, BM, BN>(dev, m, n));
        ++runs;
        if (!r) std::println("RUNFAIL {} {}: {}", name, plgpu::kernel_name<Kernel>(), r.error());
        if (!r || !same(dev.download(out), want, [&](std::size_t i) {
                return std::format("{} {} {}x{}x{} [{}, {}]", name, plgpu::kernel_name<Kernel>(), m, n, kk, i / n,
                                   i % n);
            })) {
            ++failures;
        }
    }

    template <auto F>
    void go(auto host) {
        if constexpr (plgpu::detail::math_shape<F>().matmul) {
            product<F, plgpu::plan<F>, 64, 64>(host, 128, 192, 48);
            product<F, plgpu::plan<F>, 64, 64>(host, 1, 70, 5);
            product<F, plgpu::plan<F>, 64, 64>(host, 90, 70, 39);
            product<F, plgpu::matmul_plan<F, 32, 16, 16, 128>, 32, 16>(host, 64, 48, 48);
        } else {
            rows<F>(host);
        }
    }

    template <auto F>
    void rows(auto host) {
        constexpr auto kKernel = plgpu::plan<F>;
        auto k = load_kernel<kKernel>(dev);
        if (!k) {
            std::println("LOADFAIL {} {}: {}", name, plgpu::kernel_name<kKernel>(), k.error());
            ++failures;
            return;
        }
        constexpr int kLimit = plgpu::detail::math_function<decltype(F)>::max_row;
        constexpr int kRows = 3;
        for (const int n : {1, 37, 256, 300, 1024, 2053}) {
            if (kLimit > 0 && n > kLimit) continue;
            std::mt19937 rng(n);
            std::vector<float> x(kRows * n), z(kRows * n), g(n);
            for (auto* values : {&x, &z, &g})
                std::ranges::generate(*values, [&] { return float(int(rng() % 33) - 16); });
            const float h = float(int(rng() % 9) - 4);
            std::vector<float> want;
            for (int r = 0; r < kRows; ++r) {
                auto row = [&](const std::vector<float>& v) {
                    return Host{n, std::vector<float>(v.begin() + r * n, v.begin() + (r + 1) * n)};
                };
                const Host out = host(row(x), row(z), Host{n, g}, Host{0, {h}});
                want.insert(want.end(), out.d.begin(), out.d.end());
            }
            want.push_back(-77);  // past the end: must stay as it was
            auto up = [&](const auto& v) { return plgpu_test::uploaded(dev, v); };
            auto out = up(std::vector<float>(want.size(), -77));
            auto r = dev.dispatch(*k, {.out = out, .x = up(x), .z = up(z), .g = up(g), .h = h, .n = n},
                                  plgpu::plan_count<F>(kRows, n));
            if (!r) {
                std::println("RUNFAIL {} {}: {}", name, plgpu::kernel_name<kKernel>(), r.error());
                ++failures;
                return;
            }
            ++runs;
            if (!same(dev.download(out), want, [&](std::size_t i) {
                    return std::format("{} {} n = {} [{}]", name, plgpu::kernel_name<kKernel>(), n, i);
                })) {
                ++failures;
                return;
            }
        }
    }
};

#include FUZZ

int main() {
    on_variant_backends([](const char* name, const auto& dev) {
        Run<std::remove_cvref_t<decltype(dev)>> r{dev, name};
        run_all(r);
    });
    std::println("{} runs, {} failures", runs, failures);
    return failures != 0;
}
