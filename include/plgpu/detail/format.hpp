// plgpu/detail/format.hpp: number formatting usable in constant evaluation.
//
// The emitters build shader text at compile time, but std::to_string isn't constexpr and std::to_chars is constexpr
// only for integers (P2291), not floating point. So we format by hand.
#pragma once

#include <bit>
#include <cstdint>
#include <string>

namespace plgpu::detail {

constexpr std::string format_uint(unsigned long long v) {
    char buf[24] = {};
    int len = 0;
    do {
        buf[len++] = static_cast<char>('0' + v % 10);
        v /= 10;
    } while (v != 0);
    std::string s;
    while (len > 0) s += buf[--len];
    return s;
}

constexpr std::string format_int(long long v) {
    // Negate in unsigned arithmetic so LLONG_MIN doesn't overflow.
    return v < 0 ? "-" + format_uint(0ull - static_cast<unsigned long long>(v)) : format_uint(v);
}

constexpr std::string format_hex(std::uint32_t v) {
    constexpr char kDigits[] = "0123456789abcdef";
    std::string s = "0x";
    for (int shift = 28; shift >= 0; shift -= 4) s += kDigits[(v >> shift) & 0xf];
    return s;
}

// x * 10^e, in double. Exact powers up to 10^22, close enough beyond (see format_float).
constexpr double scale10(double x, int e) {
    double p = 1.0;
    for (int i = 0; i < (e < 0 ? -e : e); ++i) p *= 10.0;
    return e < 0 ? x / p : x * p;
}

// The shortest decimal that reads back as exactly `f`, with no type suffix: "1.0", "0.1", "3.1415927",
// "1.0e-10". The emitter adds the backend's suffix. `f` must be finite; emitters spell inf and NaN themselves.
//
// Method: for p = 1, 2, ..., 9 significant digits, round f to p digits and check whether that decimal converts back to
// f. Nine digits always round-trip for float (FLT_DECIMAL_DIG = 9). The rounding works in double, whose 53-bit
// significand is so much finer than float's 24 bits that its own rounding error (~1e-15 relative) can't change which
// float a candidate converts to, except in extremely rare ties. tests/format_test.cpp checks round-tripping against
// strtof on random floats.
constexpr std::string format_float(float f) {
    const bool negative = (std::bit_cast<std::uint32_t>(f) >> 31) != 0;
    std::string out = negative ? "-" : "";
    if (f == 0.0f) return out + "0.0";
    const double x = negative ? -static_cast<double>(f) : static_cast<double>(f);

    int e = 0;  // decimal exponent: 10^e <= x < 10^(e+1)
    while (scale10(x, -e) >= 10.0) ++e;
    while (scale10(x, -e) < 1.0) --e;

    unsigned long long digits = 0;
    int exponent = e;
    for (int p = 1; p <= 9; ++p) {
        // digits * 10^(e - p + 1) is x rounded to p significant digits.
        unsigned long long d = static_cast<unsigned long long>(scale10(x, p - 1 - e) + 0.5);
        int de = e;
        if (d >= static_cast<unsigned long long>(scale10(1.0, p))) {  // rounding carried: 9.96 -> 10.0
            d /= 10;
            ++de;
        }
        if (p == 9 || static_cast<float>(scale10(static_cast<double>(d), de - p + 1)) == static_cast<float>(x)) {
            digits = d;
            exponent = de;
            break;
        }
    }

    std::string s = format_uint(digits);  // s[0] is the digit at 10^exponent
    while (s.size() > 1 && s.back() == '0') s.pop_back();
    const std::string tail = s.size() > 1 ? s.substr(1) : "0";
    if (exponent >= 0 && exponent < 7) {  // 1.5, 1234.0, 1234567.0
        const auto int_digits = static_cast<std::size_t>(exponent) + 1;
        std::string int_part = s.substr(0, int_digits);
        while (int_part.size() < int_digits) int_part += '0';
        return out + int_part + "." + (s.size() > int_digits ? s.substr(int_digits) : "0");
    }
    if (exponent < 0 && exponent >= -4) {  // 0.5, 0.0001
        return out + "0." + std::string(static_cast<std::size_t>(-exponent - 1), '0') + s;
    }
    return out + s.substr(0, 1) + "." + tail + "e" + format_int(exponent);  // 1.0e-10, 3.4028235e38
}

}  // namespace plgpu::detail
