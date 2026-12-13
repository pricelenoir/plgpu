// A minimal JSON reader for the two files the Qwen3 example reads: safetensors headers and tokenizer.json. It parses
// the whole text into a tree; objects keep their members in file order. Errors come back as std::nullopt (no
// exceptions).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace qwen3::json {

struct Value;
using Array = std::vector<Value>;
using Object = std::vector<std::pair<std::string, Value>>;

struct Value {
    std::variant<std::nullptr_t, bool, double, std::string, std::unique_ptr<Array>, std::unique_ptr<Object>> v;

    const std::string* string() const { return std::get_if<std::string>(&v); }
    std::optional<double> number() const {
        if (auto* d = std::get_if<double>(&v)) return *d;
        return std::nullopt;
    }
    // A whole number from 0 to 2^53 (a double's exact range): an offset, a size or an id.
    std::optional<std::size_t> index() const {
        const double d = number().value_or(-1);
        if (!(d >= 0 && d <= 9007199254740992.0) || d != double(std::size_t(d))) return std::nullopt;
        return std::size_t(d);
    }
    const Array* array() const {
        auto* a = std::get_if<std::unique_ptr<Array>>(&v);
        return a ? a->get() : nullptr;
    }
    const Object* object() const {
        auto* o = std::get_if<std::unique_ptr<Object>>(&v);
        return o ? o->get() : nullptr;
    }
    // An object's member, or nullptr. Linear: fine for the small objects looked up by name here.
    const Value* operator[](std::string_view key) const {
        if (const Object* o = object()) {
            for (const auto& [k, val] : *o) {
                if (k == key) return &val;
            }
        }
        return nullptr;
    }
};

inline void append_utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) {
        out += char(cp);
    } else if (cp < 0x800) {
        out += char(0xC0 | (cp >> 6));
        out += char(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += char(0xE0 | (cp >> 12));
        out += char(0x80 | ((cp >> 6) & 0x3F));
        out += char(0x80 | (cp & 0x3F));
    } else {
        out += char(0xF0 | (cp >> 18));
        out += char(0x80 | ((cp >> 12) & 0x3F));
        out += char(0x80 | ((cp >> 6) & 0x3F));
        out += char(0x80 | (cp & 0x3F));
    }
}

namespace detail {

class Parser {
public:
    explicit Parser(std::string_view s) : s_(s) {}

    std::optional<Value> document() {
        auto v = value();
        skip_space();
        if (!v || i_ != s_.size()) return std::nullopt;
        return v;
    }

private:
    std::string_view s_;
    std::size_t i_ = 0;
    int depth_ = 0;

    static constexpr int kMaxDepth = 64;  // the parser recurses: a nesting limit keeps it on the stack

    void skip_space() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
    }
    bool eat(char c) {
        skip_space();
        if (i_ < s_.size() && s_[i_] == c) {
            ++i_;
            return true;
        }
        return false;
    }
    bool literal(std::string_view word) {
        if (s_.substr(i_, word.size()) != word) return false;
        i_ += word.size();
        return true;
    }

    std::optional<Value> value() {
        skip_space();
        if (i_ >= s_.size()) return std::nullopt;
        const char c = s_[i_];
        if (c == '{' || c == '[') {
            if (depth_ == kMaxDepth) return std::nullopt;
            ++depth_;
            auto v = c == '{' ? object() : array();
            --depth_;
            return v;
        }
        if (c == '"') {
            auto str = string();
            if (!str) return std::nullopt;
            return Value{std::move(*str)};
        }
        if (literal("true")) return Value{true};
        if (literal("false")) return Value{false};
        if (literal("null")) return Value{nullptr};
        return number();
    }

    std::optional<Value> number() {
        const std::string text(s_.substr(i_, std::min<std::size_t>(64, s_.size() - i_)));
        char* end = nullptr;
        const double d = std::strtod(text.c_str(), &end);
        if (end == text.c_str()) return std::nullopt;
        i_ += std::size_t(end - text.c_str());
        return Value{d};
    }

    std::optional<unsigned> hex4() {
        if (i_ + 4 > s_.size()) return std::nullopt;
        unsigned v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[i_++];
            const int digit = c >= '0' && c <= '9'   ? c - '0'
                              : c >= 'a' && c <= 'f' ? c - 'a' + 10
                              : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                                     : -1;
            if (digit < 0) return std::nullopt;
            v = v * 16 + unsigned(digit);
        }
        return v;
    }

    std::optional<std::string> string() {
        if (!eat('"')) return std::nullopt;
        std::string out;
        while (i_ < s_.size()) {
            const char c = s_[i_++];
            if (c == '"') return out;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (i_ >= s_.size()) return std::nullopt;
            const char e = s_[i_++];
            switch (e) {
                case '"':
                    out += '"';
                    break;
                case '\\':
                    out += '\\';
                    break;
                case '/':
                    out += '/';
                    break;
                case 'b':
                    out += '\b';
                    break;
                case 'f':
                    out += '\f';
                    break;
                case 'n':
                    out += '\n';
                    break;
                case 'r':
                    out += '\r';
                    break;
                case 't':
                    out += '\t';
                    break;
                case 'u': {
                    auto cp = hex4();
                    if (!cp) return std::nullopt;
                    if (*cp >= 0xD800 && *cp < 0xDC00) {  // a UTF-16 surrogate pair
                        if (!literal("\\u")) return std::nullopt;
                        auto lo = hex4();
                        if (!lo || *lo < 0xDC00 || *lo > 0xDFFF) return std::nullopt;
                        *cp = 0x10000 + ((*cp - 0xD800) << 10) + (*lo - 0xDC00);
                    }
                    append_utf8(out, *cp);
                    break;
                }
                default:
                    return std::nullopt;
            }
        }
        return std::nullopt;
    }

    std::optional<Value> array() {
        eat('[');
        auto a = std::make_unique<Array>();
        if (eat(']')) return Value{std::move(a)};
        do {
            auto v = value();
            if (!v) return std::nullopt;
            a->push_back(std::move(*v));
        } while (eat(','));
        if (!eat(']')) return std::nullopt;
        return Value{std::move(a)};
    }

    std::optional<Value> object() {
        eat('{');
        auto o = std::make_unique<Object>();
        if (eat('}')) return Value{std::move(o)};
        do {
            skip_space();
            auto key = string();
            if (!key || !eat(':')) return std::nullopt;
            auto v = value();
            if (!v) return std::nullopt;
            o->emplace_back(std::move(*key), std::move(*v));
        } while (eat(','));
        if (!eat('}')) return std::nullopt;
        return Value{std::move(o)};
    }
};

}  // namespace detail

inline std::optional<Value> parse(std::string_view text) { return detail::Parser(text).document(); }

}  // namespace qwen3::json
