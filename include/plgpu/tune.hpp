// plgpu/tune.hpp: time several versions of a kernel on a GPU and write the fastest one's name to a header.
//
// For a small program of its own, run once per kind of GPU (examples/tune_gemm); CMake's plgpu_add_tuner builds it. The
// app includes the header it writes, so the app compiles only the winner.
//
//     auto r = plgpu::tune<gemm<64, 64, 16, 256>, gemm<32, 32, 32, 128>>(device, args, grid);
//     if (r) plgpu::write_tuned("tuned.hpp", device.name(), {{"gemm", *r}});
#pragma once

#include <plgpu/plgpu.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <expected>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace plgpu {

struct TunedVariant {
    std::string kernel;   // as C++ spells it: my::gemm<64, 64, 16, 256>
    double seconds = 0;   // the median time of one dispatch
    std::string error{};  // why it couldn't run, if it couldn't
};

struct Tuned {
    std::vector<TunedVariant> variants;  // in the order listed
    std::size_t best = 0;

    // One line per variant, each starting with `prefix`.
    std::string report(std::string_view prefix = "") const {
        std::string out;
        for (std::size_t i = 0; i < variants.size(); ++i) {
            const TunedVariant& v = variants[i];
            out += v.error.empty()
                       ? std::format("{}{}: {:.1f} us{}\n", prefix, v.kernel, v.seconds * 1e6,
                                     i == best ? " (chosen)" : "")
                       : std::format("{}{}: can't run: {}\n", prefix, v.kernel, v.error.substr(0, v.error.find('\n')));
        }
        return out;
    }
};

namespace detail {

consteval std::string qualified_name(std::meta::info r) {
    const std::meta::info parent = std::meta::parent_of(r);
    return (parent == ^^::? std::string() : qualified_name(parent) + "::") + std::string(std::meta::identifier_of(r));
}

// A kernel as C++ code outside its namespace.
template <auto Kernel>
consteval const char* kernel_expression() {
    const std::meta::info r = std::meta::reflect_function(*Kernel);
    if (std::meta::has_identifier(r)) return std::define_static_string(qualified_name(r));
    std::string out = qualified_name(std::meta::template_of(r)) + "<";
    bool first = true;
    for (std::meta::info arg : std::meta::template_arguments_of(r)) {
        const std::string value = spell_template_argument(arg);
        if (value == "x")
            throw trace_failure{"tune: a kernel's template arguments must be integers, bools or enumerators"};
        if (!first) out += ", ";
        first = false;
        const std::meta::info type = std::meta::dealias(std::meta::type_of(arg));
        if (std::meta::is_enum_type(type)) out += qualified_name(type) + "::";
        out += value;
    }
    return std::define_static_string(out + ">");
}

// The fastest variant that ran, or the first one if that isn't at least 3% slower: medians differ by a percent or two
// from run to run, and the choice shouldn't.
inline std::size_t pick(const std::vector<TunedVariant>& variants) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < variants.size(); ++i) {
        if (!variants[i].error.empty()) continue;
        if (!variants[best].error.empty() || variants[i].seconds < variants[best].seconds) best = i;
    }
    const TunedVariant& first = variants[0];
    return first.error.empty() && variants[best].seconds > 0.97 * first.seconds ? 0 : best;
}

}  // namespace detail

// Time Kernels on `device` and choose one. They share one argument struct; the first is the default, which only a
// clearly faster one replaces. Each is run many times on the same `args`, so use buffers of a typical size whose
// contents may be overwritten. Results aren't checked.
// grid: what dispatch() takes (a count or Groups), or a lambda []<auto K> { ... } returning it for kernel K.
template <auto First, auto... Rest, class Device, class Grid>
std::expected<Tuned, std::string> tune(const Device& device, const args_of<First>& args, const Grid& grid) {
    static_assert((std::same_as<args_of<First>, args_of<Rest>> && ...), "the kernels must take the same arguments");
    using Clock = std::chrono::steady_clock;
    constexpr int kWarmUpRounds = 3, kRounds = 15;
    constexpr double kWarmUpSeconds = 1, kSampleSeconds = 0.01;
    struct Candidate {
        std::function<std::expected<double, std::string>(int repeat)> run;  // seconds for `repeat` dispatches
        std::vector<double> samples{};                                      // seconds per dispatch
        int repeat = 1;
    };
    Tuned result;
    std::vector<Candidate> candidates;

    auto add = [&]<auto K> {
        result.variants.push_back({.kernel = detail::kernel_expression<K>()});
        auto loaded = device.template load<K>();
        if (!loaded) {
            result.variants.back().error = loaded.error();
            candidates.emplace_back();
            return;
        }
        using Kernel = std::remove_cvref_t<decltype(*loaded)>;
        const std::shared_ptr<Kernel> kernel = std::make_shared<Kernel>(std::move(*loaded));
        candidates.push_back({.run = [&device, &args, &grid, kernel](int repeat) -> std::expected<double, std::string> {
            const auto size = [&] {
                if constexpr (requires { grid.template operator()<K>(); }) {
                    return grid.template operator()<K>();
                } else {
                    return grid;
                }
            }();
            const auto time = device.dispatch(*kernel, args, size, repeat);
            if (!time) return std::unexpected(time.error());
            if constexpr (requires { time->gpu_seconds; }) {
                return time->gpu_seconds;
            } else {
                return time->seconds;
            }
        }});
    };
    add.template operator()<First>();
    (add.template operator()<Rest>(), ...);

    // One sample of every variant in turn: a GPU's clocks rise under load, so variants timed one after the other would
    // each see different ones.
    auto round = [&](auto&& record) {
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            if (!result.variants[i].error.empty()) continue;
            if (const auto s = candidates[i].run(candidates[i].repeat)) {
                record(candidates[i], *s / candidates[i].repeat);
            } else {
                result.variants[i].error = s.error();
            }
        }
    };
    // Warm up, and find how many dispatches fill a sample.
    const auto start = Clock::now();
    for (int r = 0; r < kWarmUpRounds || std::chrono::duration<double>(Clock::now() - start).count() < kWarmUpSeconds;
         ++r) {
        round([&](Candidate& c, double seconds) {
            c.repeat = static_cast<int>(std::clamp(kSampleSeconds / std::max(seconds, 1e-9), 1.0, 1000.0));
        });
    }
    for (int r = 0; r < kRounds; ++r) round([](Candidate& c, double seconds) { c.samples.push_back(seconds); });
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (!result.variants[i].error.empty()) continue;
        std::vector<double>& s = candidates[i].samples;
        std::ranges::sort(s);
        result.variants[i].seconds = s[s.size() / 2];
    }
    if (std::ranges::none_of(result.variants, [](const TunedVariant& v) { return v.error.empty(); })) {
        return std::unexpected("none of the kernels can run:\n" + result.report());
    }
    result.best = detail::pick(result.variants);
    return result;
}

struct TunedName {
    std::string name;  // what the header calls the chosen kernel
    Tuned result;
};

// Write a header that names each chosen kernel: `tuned::<name>`. It doesn't include the kernels' own headers: include
// those first.
inline std::expected<void, std::string> write_tuned(const std::string& path, std::string_view device,
                                                    const std::vector<TunedName>& kernels) {
    std::ofstream out(path);
    out << "// Written by plgpu's tuner on " << device << ". Include the kernels' own headers before this one.\n"
        << "#pragma once\n\nnamespace tuned {\n";
    for (const auto& [name, result] : kernels) {
        out << '\n'
            << result.report("// ") << "inline constexpr auto " << name << " = " << result.variants[result.best].kernel
            << ";\n";
    }
    out << "\n}  // namespace tuned\n";
    out.close();
    if (!out) return std::unexpected("can't write " + path);
    return {};
}

}  // namespace plgpu
