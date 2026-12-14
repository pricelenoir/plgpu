// The differential fuzzer's driver for 1-D and elementwise kernels (gen.py, gen_memory.py). FUZZ names the generated
// file: each kernel runs on the GPU and on the host twin over the same random data, and every output buffer must match
// exactly. Build and run through run.sh.
#include "common.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <random>
#include <vector>

template <template <class> class In, template <class> class Out, template <class> class Uniform, class Bf16, class Half>
struct ArgsT {
    Out<int> yi;
    Out<unsigned> yu;
    Out<float> yf;
    Out<int> ym;
    In<int> a;
    In<unsigned> b;
    In<float> c;
    In<std::int8_t> q;
    In<std::uint8_t> w;
    Out<int> gi;  // atomic targets
    Out<unsigned> gu;
    Out<float> gf;
    In<Bf16> bx;
#ifdef FUZZ_HALF
    Out<Half> hy;
    In<Half> hx;
#endif
    Uniform<int> sn;
    Uniform<unsigned> su;
    Uniform<float> sf;
    Uniform<unsigned> lim;
};
using Args = ArgsT<plgpu::in, plgpu::out, plgpu::uniform, plgpu::bf16, plgpu::half>;
using HostArgs = ArgsT<hf::in, hf::out, hf::hv, float, _Float16>;

// Half conversions with the same rounding on both sides.
template <class A>
constexpr auto tohalf(const A& a) {
    if constexpr (hf::is_hv<A>::value) {
        return hf::mapn([](float x) { return _Float16(x); }, a);
    } else {
        return plgpu::cast<plgpu::half>(a);
    }
}
template <class A>
constexpr auto rh(const A& a) {
    if constexpr (hf::is_hv<A>::value) {
        return hf::mapn([](float x) { return float(_Float16(x)); }, a);
    } else {
        return plgpu::cast<float>(plgpu::cast<plgpu::half>(a));
    }
}

template <class Device>
struct Run {
    const Device& dev;
    const char* name;

    // Kernel K over P programs of N elements (N = 1, P threads: an elementwise kernel), four rounds of data.
    template <auto K, int N, int P = 4, class Body>
    void go(Body body) {
        auto k = load_kernel<K>(dev);
        if (!k) {
            std::println("LOADFAIL {} {}: {}", name, plgpu::kernel_name<K>(), k.error());
            ++failures;
            return;
        }
        constexpr unsigned kLanes = N == 1 ? P : N;
        for (int round = 0; round < 4; ++round) {
            std::mt19937 rng(round * 77 + N);
            const std::size_t in = P * N + 1100;
            std::vector<int> a(in);
            std::vector<unsigned> b(in);
            std::vector<float> c(in), bx_values(in);
            std::vector<std::int8_t> q(in);
            std::vector<std::uint8_t> w(in);
            std::vector<plgpu::bf16> bx(in);
            for (auto& x : a) x = int(rng() % 2001) - 1000;
            for (auto& x : b) x = rng() % 3 ? rng() : rng() % 10;
            for (auto& x : c) x = (int(rng() % 129) - 64) / 4.0f;
            for (auto& x : q) x = std::int8_t(rng());
            for (auto& x : w) x = std::uint8_t(rng());
            for (std::size_t i = 0; i < in; ++i) {
                bx_values[i] = (int(rng() % 129) - 64) / 2.0f;  // exact in bf16
                bx[i] = plgpu::bf16{std::uint16_t(std::bit_cast<std::uint32_t>(bx_values[i]) >> 16)};
            }
            const int sn = std::array{3, -9, 9, -8}[round];
            const unsigned su = std::array{5u, 0u, 11u, 8u}[round];
            const float sf = std::array{0.5f, -4.0f, 3.0f, 2.5f}[round];
            const unsigned lim = std::array{kLanes, kLanes / 2 + 3, 0u, kLanes / 2}[round];

            std::vector<int> yi(P * N * 3, -77), ym(P * N, -77), gi(64, 5);
            std::vector<unsigned> yu(P * N * 3, 77), gu(64, 6);
            std::vector<float> yf(P * N * 3, -77), gf(64, 0.5f);
            auto up = [&](const auto& v) { return plgpu_test::uploaded(dev, v); };
            auto yi_gpu = up(yi), ym_gpu = up(ym), gi_gpu = up(gi);
            auto yu_gpu = up(yu), gu_gpu = up(gu);
            auto yf_gpu = up(yf), gf_gpu = up(gf);
#ifdef FUZZ_HALF
            std::vector<_Float16> hx(in), hy(P * N, _Float16(-7));
            std::vector<plgpu::half> hx_gpu_values(in), hy_gpu_values(P * N, plgpu::half::from_float(-7));
            for (std::size_t i = 0; i < in; ++i) {
                hx[i] = _Float16((int(rng() % 513) - 256) / 4.0f);
                hx_gpu_values[i] = plgpu::half::from_float(float(hx[i]));
            }
            auto hy_gpu = up(hy_gpu_values);
#endif
            auto r = dev.dispatch(*k,
                                  {.yi = yi_gpu,
                                   .yu = yu_gpu,
                                   .yf = yf_gpu,
                                   .ym = ym_gpu,
                                   .a = up(a),
                                   .b = up(b),
                                   .c = up(c),
                                   .q = up(q),
                                   .w = up(w),
                                   .gi = gi_gpu,
                                   .gu = gu_gpu,
                                   .gf = gf_gpu,
                                   .bx = up(bx),
#ifdef FUZZ_HALF
                                   .hy = hy_gpu,
                                   .hx = up(hx_gpu_values),
#endif
                                   .sn = sn,
                                   .su = su,
                                   .sf = sf,
                                   .lim = lim},
                                  P);
            if (!r) {
                std::println("RUNFAIL {} {}: {}", name, plgpu::kernel_name<K>(), r.error());
                ++failures;
                return;
            }
            HostArgs h{{&yi},     {&yu},     {&yf},     {&ym},     {&a},  {&b},         {&c},
                       {&q},      {&w},      {&gi},     {&gu},     {&gf}, {&bx_values},
#ifdef FUZZ_HALF
                       {&hy},     {&hx},
#endif
                       {0, {sn}}, {0, {su}}, {0, {sf}}, {0, {lim}}};
            for (unsigned id = 0; id < P; ++id) {
                hf::prog t{id};
                body(t, h);
            }
            ++runs;
            auto check = [&](const char* what, const auto& got, const auto& want) {
                return same(got, want, [&](std::size_t i) {
                    return std::format("{} {} round {} {}[{}] (out {}, program {}, element {})", name,
                                       plgpu::kernel_name<K>(), round, what, i, i / N % 3, i / N / 3, i % N);
                });
            };
            bool ok = check("yi", dev.download(yi_gpu), yi) && check("yu", dev.download(yu_gpu), yu) &&
                      check("yf", dev.download(yf_gpu), yf) && check("ym", dev.download(ym_gpu), ym) &&
                      check("gi", dev.download(gi_gpu), gi) && check("gu", dev.download(gu_gpu), gu) &&
                      check("gf", dev.download(gf_gpu), gf);
#ifdef FUZZ_HALF
            std::vector<float> got, want;
            for (auto x : dev.download(hy_gpu)) got.push_back(x.to_float());
            for (auto x : hy) want.push_back(float(x));
            ok = ok && check("hy", got, want);
#endif
            if (!ok) {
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
