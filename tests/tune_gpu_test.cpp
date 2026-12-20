// plgpu::tune on every runtime: it picks the fast version of a kernel over a much slower default, leaves out one that
// can't run, and reports when none can. Also the choice between close times, and the exact header write_tuned writes.
#include "backends.hpp"
#include "gpu_test.hpp"

#include <plgpu/tune.hpp>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <print>
#include <string>
#include <vector>

namespace tuned_kernels {

enum class Mode { plain, refused };

struct SpinArgs {
    plgpu::out<float> y;
    plgpu::in<float> x;
    plgpu::uniform<int> n;
};
// Steps dependent steps per element.
template <int Steps, Mode M>
constexpr void spin(plgpu::ctx& t, const SpinArgs& p) {
    if constexpr (M == Mode::refused) t.require(p.n < 0, "n < 0");
    auto i = t.global_id();
    t.store(p.y, i, t.for_range(0, Steps, 1, t.load(p.x, i), [](auto, auto v) { return plgpu::sqrt(v + 1.0f); }));
}

}  // namespace tuned_kernels

namespace {

using tuned_kernels::Mode, tuned_kernels::spin;

bool expect(bool ok, const std::string& what) {
    std::println("{} {}", ok ? "ok  " : "FAIL", what);
    return ok;
}

std::size_t pick(std::vector<double> seconds) {
    std::vector<plgpu::TunedVariant> v;
    for (double s : seconds) v.push_back({.kernel = "", .seconds = s, .error = s < 0 ? "failed" : ""});
    return plgpu::detail::pick(v);
}

bool check_pick() {
    bool ok = expect(pick({1.0}) == 0, "one kernel");
    ok &= expect(pick({1.0, 0.98, 0.99}) == 0, "the default stays if nothing is clearly faster");
    ok &= expect(pick({1.0, 0.96, 0.95}) == 2, "the fastest, if it's clearly faster than the default");
    ok &= expect(pick({-1, 0.9, 0.89}) == 2, "a default that can't run is replaced by the fastest");
    ok &= expect(pick({1.0, -1, 1.1}) == 0, "a kernel that can't run isn't chosen");
    return ok;
}

bool check_header() {
    const auto path = std::filesystem::temp_directory_path() / "plgpu_tune_test.hpp";
    const plgpu::Tuned r{{{plgpu::detail::kernel_expression<spin<8, Mode::plain>>(), 2e-6, ""},
                          {plgpu::detail::kernel_expression<spin<4, Mode::refused>>(), 0, "no\nlog"}},
                         0};
    bool ok = expect(plgpu::write_tuned(path.string(), "a GPU", {{"fast", r}}).has_value(), "the header is written");
    std::ifstream in(path);
    const std::string text{std::istreambuf_iterator<char>(in), {}};
    ok &= expect(text ==
                     "// Written by plgpu's tuner on a GPU. Include the kernels' own headers before this one.\n"
                     "#pragma once\n\nnamespace tuned {\n\n"
                     "// tuned_kernels::spin<8, tuned_kernels::Mode::plain>: 2.0 us (chosen)\n"
                     "// tuned_kernels::spin<4, tuned_kernels::Mode::refused>: can't run: no\n"
                     "inline constexpr auto fast = tuned_kernels::spin<8, tuned_kernels::Mode::plain>;\n\n"
                     "}  // namespace tuned\n",
                 "the header's text");
    std::filesystem::remove(path);
    return ok &
           expect(!plgpu::write_tuned("/nonexistent/tuned.hpp", "", {}), "a path that can't be written is an error");
}

}  // namespace

int main() {
    bool ok = check_pick() & check_header();
    ok &= plgpu_test::on_every_backend([]<template <auto> class>(const char* name, const auto& dev) {
        constexpr int kN = 1 << 14;
        const auto x = plgpu_test::uploaded(dev, std::vector<float>(kN, 1.0f));
        const auto y = dev.template buffer<float>(kN);
        const tuned_kernels::SpinArgs args{.y = y, .x = x, .n = kN};
        const std::size_t count = kN;
        const auto r =
            plgpu::tune<spin<4000, Mode::plain>, spin<1, Mode::refused>, spin<2, Mode::plain>>(dev, args, count);
        bool ok = expect(r && r->best == 2 && r->variants[1].error.contains("n < 0"),
                         std::string(name) + ": the fast kernel is chosen\n" + (r ? r->report("       ") : r.error()));
        const auto none = plgpu::tune<spin<1, Mode::refused>>(dev, args, []<auto K> { return std::size_t(1); });
        return ok & expect(!none && none.error().contains("n < 0"), std::string(name) + ": no kernel can run");
    });
    return plgpu_test::finish(ok);
}
