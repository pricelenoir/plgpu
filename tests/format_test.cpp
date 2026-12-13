// Tests for the constexpr number formatting the emitters use (plgpu/detail/format.hpp).
//
// When the Metal compiler reads our float literal, it must get back the exact float the kernel author wrote. MSL parses
// literals like C++ does (correctly rounded), so we check with strtof.
#include <plgpu/detail/format.hpp>

#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <print>
#include <random>
#include <string>

using plgpu::detail::format_float;
using plgpu::detail::format_int;
using plgpu::detail::format_uint;

// Compile-time spot checks: the formatter runs in constant evaluation.
static_assert(format_int(0) == "0");
static_assert(format_int(-42) == "-42");
static_assert(format_int(std::numeric_limits<long long>::min()) == "-9223372036854775808");
static_assert(format_uint(4294967295u) == "4294967295");
static_assert(format_float(1.0f) == "1.0");
static_assert(format_float(-0.0f) == "-0.0");
static_assert(format_float(0.5f) == "0.5");
static_assert(format_float(0.1f) == "0.1");
static_assert(format_float(1234.0f) == "1234.0");
static_assert(format_float(3.14159265f) == "3.1415927");
static_assert(format_float(1e-10f) == "1.0e-10");
static_assert(format_float(0.0001f) == "0.0001");
static_assert(format_float(16777216.0f) == "1.6777216e7");
static_assert(format_float(std::numeric_limits<float>::max()) == "3.4028235e38");
static_assert(format_float(std::numeric_limits<float>::denorm_min()) == "1.0e-45");

namespace {

int failures = 0;

void check_round_trip(float f, int& longer_than_shortest) {
    const std::string s = format_float(f);
    const float back = std::strtof(s.c_str(), nullptr);
    if (std::bit_cast<std::uint32_t>(back) != std::bit_cast<std::uint32_t>(f)) {
        if (++failures <= 10) std::println("FAIL {:a}: formatted \"{}\", reads back as {:a}", f, s, back);
    }
    // Compare the significant-digit count with std::to_chars' shortest form (informational).
    char buf[64];
    auto r = std::to_chars(buf, buf + sizeof buf, f, std::chars_format::scientific);
    std::string shortest(buf, r.ptr);
    // Significant digits: the mantissa's digits without leading or trailing zeros ("1234.0" -> 4, "0.001" -> 1).
    const auto digits = [](const std::string& x) {
        std::string d;
        for (char c : x.substr(0, x.find_first_of("eE"))) {
            if (c >= '0' && c <= '9') d += c;
        }
        const auto first = d.find_first_not_of('0');
        if (first == std::string::npos) return 1;
        return static_cast<int>(d.find_last_not_of('0') - first + 1);
    };
    if (digits(s) > digits(shortest)) ++longer_than_shortest;
}

}  // namespace

int main() {
    std::mt19937 rng(7);
    std::uniform_int_distribution<std::uint32_t> bits;
    constexpr int kRandom = 2'000'000;
    int longer = 0;
    int tested = 0;
    for (int i = 0; i < kRandom; ++i) {
        const float f = std::bit_cast<float>(bits(rng));
        if (!std::isfinite(f)) continue;
        check_round_trip(f, longer);
        ++tested;
    }
    // Values kernels actually use.
    for (float f : {1.0f, 2.0f, 0.5f, 0.1f, 1e-5f, 1e-6f, 0.044715f, 0.7978845608f, 1.4426950409f, 0.6931471806f}) {
        check_round_trip(f, longer);
        ++tested;
    }
    std::println("{} {} floats round-trip through strtof; {} printed with more digits than the shortest form",
                 failures == 0 ? "ok  " : "FAIL", tested - failures, longer);
    return failures == 0 ? 0 : 1;
}
