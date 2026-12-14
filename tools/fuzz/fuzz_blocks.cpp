// The differential fuzzer's driver for 2-D tile kernels (gen_blocks.py): staged blocks, dot, row reductions and their
// layouts. Each kernel runs on a 2 x 2 grid of R x C output blocks of a 256 x 256 matrix, on the GPU and on the host
// twin, and the three outputs must match exactly. Build and run through run.sh.
#include "common.hpp"

#include <array>
#include <cstdint>
#include <random>
#include <vector>

template <template <class> class In, template <class> class Out, template <class> class Uniform>
struct ArgsT {
    Out<float> c0, c1, c2;
    In<float> a, b, v;
    In<std::uint8_t> w;  // q4 nibbles for stage bodies
    Uniform<int> sn;
    Uniform<unsigned> su;
    Uniform<float> sf;
    Uniform<int> ld;
    Uniform<unsigned> kn;  // the dot loops' k extent
};
using Args = ArgsT<plgpu::in, plgpu::out, plgpu::uniform>;
using HostArgs = ArgsT<hf::in, hf::out, hf::hv>;

// plgpu::bounds or its host twin, by the context type.
template <class T, class L, class H>
constexpr auto bd(const L& l, const H& h) {
    if constexpr (std::is_same_v<T, hf::prog>) {
        return hf::bounds<L, H>{l, h};
    } else {
        return plgpu::bounds<L, H>{l, h};
    }
}

template <class Device>
struct Run {
    const Device& dev;
    const char* name;

    template <auto K, int R, int C, int KStep, class Body>
    void go(Body body) {
        auto k = load_kernel<K>(dev);
        if (!k) {
            std::println("LOADFAIL {} {}: {}", name, plgpu::kernel_name<K>(), k.error());
            ++failures;
            return;
        }
        constexpr std::size_t L = 256;
        for (int round = 0; round < 2; ++round) {
            std::mt19937 rng(round * 77 + R);
            std::vector<float> a(L * L), b(L * L), v(L);
            std::vector<std::uint8_t> w(L * L / 2);
            for (auto& x : a) x = int(rng() % 9) - 4;
            for (auto& x : b) x = (int(rng() % 9) - 4) / 2.0f;
            for (auto& x : v) x = (int(rng() % 129) - 64) / 4.0f;
            for (auto& x : w) x = std::uint8_t(rng());
            const int sn = std::array{3, -9}[round];
            const unsigned su = std::array{5u, 10u}[round], kn = std::array{2u * KStep, 1u * KStep}[round];
            const float sf = std::array{0.5f, -4.0f}[round];

            std::vector<float> c0(L * L, -77), c1 = c0, c2 = c0;
            auto up = [&](const auto& x) { return plgpu_test::uploaded(dev, x); };
            auto g0 = up(c0), g1 = up(c1), g2 = up(c2);
            auto r = dev.dispatch(*k,
                                  {.c0 = g0,
                                   .c1 = g1,
                                   .c2 = g2,
                                   .a = up(a),
                                   .b = up(b),
                                   .v = up(v),
                                   .w = up(w),
                                   .sn = sn,
                                   .su = su,
                                   .sf = sf,
                                   .ld = int(L),
                                   .kn = kn},
                                  typename Device::Groups{2, 2, 1});
            if (!r) {
                std::println("RUNFAIL {} {}: {}", name, plgpu::kernel_name<K>(), r.error());
                ++failures;
                return;
            }
            HostArgs h{{&c0}, {&c1},     {&c2},     {&a},      {&b},          {&v},
                       {&w},  {0, {sn}}, {0, {su}}, {0, {sf}}, {0, {int(L)}}, {0, {kn}}};
            for (unsigned y = 0; y < 2; ++y) {
                for (unsigned x = 0; x < 2; ++x) {
                    hf::prog t{x, y};
                    body(t, h);
                }
            }
            ++runs;
            auto check = [&](const char* what, const auto& got, const auto& want) {
                return same(got, want, [&](std::size_t i) {
                    return std::format("{} {} ({}x{}) round {} {}[{}, {}]", name, plgpu::kernel_name<K>(), R, C, round,
                                       what, i / L, i % L);
                });
            };
            if (!(check("c0", dev.download(g0), c0) && check("c1", dev.download(g1), c1) &&
                  check("c2", dev.download(g2), c2))) {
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
