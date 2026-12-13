// plgpu/detail/text.hpp: a growable char buffer for building shader text during constant evaluation.
//
// Why not std::string: in GCC 16's constant evaluator, every libstdc++ string operation runs its full generic machinery
// (local-buffer initialization loops, capacity checks, traits copies) as interpreted steps. Per appended line this
// buffer measured ~2.7x cheaper, and std::vector<char> ~2.4x more expensive. Emitting text is the entire compile cost
// of a kernel (tracing is nearly free).
//
// Usable at runtime too: nothing here is consteval.
#pragma once

#include <cstddef>
#include <string_view>
#include <utility>

namespace plgpu::detail {

class text {
public:
    constexpr text() = default;
    constexpr ~text() { delete[] data_; }
    constexpr text(text&& o) noexcept
        : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)), cap_(std::exchange(o.cap_, 0)) {}
    constexpr text& operator=(text&& o) noexcept {
        std::swap(data_, o.data_);
        std::swap(size_, o.size_);
        std::swap(cap_, o.cap_);
        return *this;
    }
    text(const text&) = delete;
    text& operator=(const text&) = delete;

    constexpr text& operator+=(std::string_view s) {
        reserve(size_ + s.size());
        for (char c : s) data_[size_++] = c;
        return *this;
    }
    constexpr text& operator+=(char c) {
        reserve(size_ + 1);
        data_[size_++] = c;
        return *this;
    }
    constexpr void append_uint(unsigned long long v) {
        char digits[20] = {};
        int n = 0;
        do {
            digits[n++] = static_cast<char>('0' + v % 10);
            v /= 10;
        } while (v != 0);
        reserve(size_ + static_cast<std::size_t>(n));
        while (n > 0) data_[size_++] = digits[--n];
    }
    constexpr void append_int(long long v) {
        if (v < 0) {
            *this += '-';
            append_uint(0ull - static_cast<unsigned long long>(v));  // unsigned negate: no overflow at LLONG_MIN
        } else {
            append_uint(static_cast<unsigned long long>(v));
        }
    }
    constexpr void append_spaces(std::size_t n) {
        reserve(size_ + n);
        for (std::size_t i = 0; i < n; ++i) data_[size_++] = ' ';
    }

    constexpr std::string_view view() const { return {data_, size_}; }
    constexpr void truncate(std::size_t size) {
        if (size < size_) size_ = size;
    }
    constexpr std::size_t size() const { return size_; }

private:
    constexpr void reserve(std::size_t need) {
        if (need <= cap_) return;
        std::size_t cap = cap_ ? cap_ : 256;
        while (cap < need) cap *= 2;
        char* grown = new char[cap];
        for (std::size_t i = 0; i < size_; ++i) grown[i] = data_[i];
        delete[] data_;
        data_ = grown;
        cap_ = cap;
    }

    char* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t cap_ = 0;
};

}  // namespace plgpu::detail
