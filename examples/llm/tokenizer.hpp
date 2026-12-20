// Qwen3's and Llama 3's tokenizers from tokenizer.json: byte-level BPE (GPT-2 style), as Hugging Face's `tokenizers`
// runs it.
//
// Encoding a text:
//   1. split out added tokens (<|im_start|>, <think>, ...), which map straight to their ids;
//   2. split the rest into pieces with the pre-tokenizer pattern
//        (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//      (implemented as a scanner below, alternative by alternative); Llama 3 has \p{N}{1,3};
//   3. map each piece's bytes to printable characters (bytes_to_unicode), then apply BPE merges, lowest rank first.
//   With
//      ignore_merges (Llama 3), a piece that is a token as a whole is that token;
//   4. look each resulting symbol up in the vocabulary.
// Decoding maps each token's characters back to bytes.
// shortcut: tokenizer.json's NFC normalizer isn't applied; text is assumed to be NFC already (true of ASCII and of
// most typed text). Add normalization if a prompt with combining characters tokenizes differently from Hugging Face.
#pragma once

#include "json.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <expected>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace llm {

class Tokenizer {
public:
    static std::expected<Tokenizer, std::string> load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return std::unexpected("can't open " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        auto doc = json::parse(ss.str());
        if (!doc) return std::unexpected(path + ": not valid JSON");
        const json::Value* model = (*doc)["model"];
        const json::Value* vocab = model ? (*model)["vocab"] : nullptr;
        const json::Value* merges = model ? (*model)["merges"] : nullptr;
        const json::Value* added = (*doc)["added_tokens"];
        if (!vocab || !vocab->object() || !merges || !merges->array() || !added || !added->array()) {
            return std::unexpected(path + ": expected model.vocab, model.merges and added_tokens");
        }
        Tokenizer t;
        for (const auto& [token, id] : *vocab->object()) {
            if (!t.add(token, id.index())) return std::unexpected(path + ": bad id for token \"" + token + '"');
        }
        int rank = 0;
        for (const auto& m : *merges->array()) {
            // Either "a b" or ["a", "b"] depending on the tokenizers version that wrote the file.
            if (const std::string* s = m.string()) {
                t.ranks_.emplace(*s, rank++);
            } else if (const json::Array* pair = m.array();
                       pair && pair->size() == 2 && (*pair)[0].string() && (*pair)[1].string()) {
                t.ranks_.emplace(*(*pair)[0].string() + " " + *(*pair)[1].string(), rank++);
            } else {
                return std::unexpected(path + ": merge " + std::to_string(rank) + " isn't a pair of strings");
            }
        }
        for (const auto& a : *added->array()) {
            const std::string* content = a["content"] ? a["content"]->string() : nullptr;
            const auto id = a["id"] ? a["id"]->index() : std::nullopt;
            if (!content || content->empty() || !t.add(*content, id)) {
                return std::unexpected(path + ": an added token has no text or no usable id");
            }
            t.added_.emplace_back(*content, int(*id));
        }
        // Longest first, so a match is never a prefix of a longer added token.
        std::ranges::sort(t.added_, [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        const json::Value* ignore = (*model)["ignore_merges"];
        const bool* whole = ignore ? std::get_if<bool>(&ignore->v) : nullptr;
        t.whole_pieces_ = whole && *whole;
        t.digits_per_piece_ = digits_per_piece((*doc)["pre_tokenizer"]);
        t.build_byte_maps();
        return t;
    }

    std::vector<int> encode(std::string_view text) const {
        std::vector<int> ids;
        std::size_t start = 0;
        while (start < text.size()) {
            // The earliest added token at or after `start`.
            std::size_t best = text.size(), best_len = 0;
            int best_id = -1;
            for (const auto& [content, id] : added_) {
                const std::size_t at = text.find(content, start);
                if (at < best) best = at, best_len = content.size(), best_id = id;
            }
            encode_ordinary(text.substr(start, best - start), ids);
            if (best_id < 0) break;
            ids.push_back(best_id);
            start = best + best_len;
        }
        return ids;
    }

    // The bytes token `id` stands for (added tokens: their text).
    std::string decode(int id) const {
        if (id < 0 || std::size_t(id) >= tokens_.size()) return {};
        const std::string& token = tokens_[std::size_t(id)];
        for (const auto& [content, added_id] : added_) {
            if (added_id == id) return content;
        }
        std::string out;
        for (std::size_t i = 0; i < token.size();) {
            const unsigned cp = next_codepoint(token, i);
            auto it = char_to_byte_.find(cp);
            if (it != char_to_byte_.end()) out += char(it->second);
        }
        return out;
    }

private:
    std::unordered_map<std::string, int> ids_;
    std::vector<std::string> tokens_;
    std::unordered_map<std::string, int> ranks_;  // "a b" -> merge rank
    std::vector<std::pair<std::string, int>> added_;
    std::string byte_to_char_[256];  // byte -> its printable character, UTF-8
    std::unordered_map<unsigned, unsigned char> char_to_byte_;
    bool whole_pieces_ = false;
    std::size_t digits_per_piece_ = 1;

    // From the split pattern, the only part of it that differs between the models.
    static std::size_t digits_per_piece(const json::Value* pre_tokenizer) {
        const json::Value* steps = pre_tokenizer ? (*pre_tokenizer)["pretokenizers"] : nullptr;
        if (!steps || !steps->array()) return 1;
        for (const json::Value& step : *steps->array()) {
            const json::Value* pattern = step["pattern"];
            const json::Value* regex = pattern ? (*pattern)["Regex"] : nullptr;
            if (regex && regex->string() && regex->string()->contains("\\p{N}{1,3}")) return 3;
        }
        return 1;
    }

    // False if `id` isn't a usable token id.
    bool add(const std::string& token, std::optional<std::size_t> id) {
        constexpr std::size_t kMaxTokens = 1 << 24;  // far above any real vocabulary; bounds tokens_
        if (!id || *id >= kMaxTokens) return false;
        ids_[token] = int(*id);
        if (tokens_.size() <= *id) tokens_.resize(*id + 1);
        tokens_[*id] = token;
        return true;
    }

    // GPT-2's bytes_to_unicode: printable bytes map to themselves, the other 68 to code points 256, 257, ...
    void build_byte_maps() {
        unsigned next = 256;
        for (unsigned b = 0; b < 256; ++b) {
            const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
            const unsigned cp = printable ? b : next++;
            json::append_utf8(byte_to_char_[b], cp);
            char_to_byte_[cp] = static_cast<unsigned char>(b);
        }
    }

    // The code point starting at s[i] (UTF-8), advancing i. Invalid bytes come back as themselves.
    static unsigned next_codepoint(std::string_view s, std::size_t& i) {
        const auto b = static_cast<unsigned char>(s[i]);
        const int len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 1;
        if (i + std::size_t(len) > s.size()) {
            ++i;
            return b;
        }
        unsigned cp = len == 1 ? b : len == 2 ? (b & 0x1F) : len == 3 ? (b & 0x0F) : (b & 0x07);
        for (int k = 1; k < len; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + std::size_t(k)]) & 0x3F);
        i += std::size_t(len);
        return cp;
    }

    // Character classes for the pre-tokenizer.
    // shortcut: outside ASCII, every code point counts as a letter (\p{L}) except common Unicode spaces and
    // punctuation blocks, and only ASCII digits count as \p{N}. Exact for ASCII; a non-ASCII digit or symbol may
    // split differently from Hugging Face's. Upgrade to real Unicode tables if a prompt's ids ever differ.
    static bool is_space(unsigned c) {
        return c == ' ' || (c >= '\t' && c <= '\r') || c == 0x85 || c == 0xA0 || c == 0x1680 ||
               (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
    }
    static bool is_digit(unsigned c) { return c >= '0' && c <= '9'; }
    static bool is_letter(unsigned c) {
        if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        if (is_space(c)) return false;
        const bool punctuation = (c >= 0xA1 && c <= 0xBF && c != 0xAA && c != 0xB5 && c != 0xBA) || c == 0xD7 ||
                                 c == 0xF7 || (c >= 0x2010 && c <= 0x2BFF) || (c >= 0x3001 && c <= 0x303F) ||
                                 (c >= 0xFF01 && c <= 0xFF0F) || (c >= 0xFF1A && c <= 0xFF20) ||
                                 (c >= 0x1F000 && c <= 0x1FAFF);
        return !punctuation;
    }

    // Split `text` (no added tokens in it) into pre-tokenizer pieces and BPE-encode each.
    void encode_ordinary(std::string_view text, std::vector<int>& ids) const {
        std::vector<unsigned> cps;
        std::vector<std::size_t> at;  // byte offset of each code point, plus the end
        for (std::size_t i = 0; i < text.size();) {
            at.push_back(i);
            cps.push_back(next_codepoint(text, i));
        }
        at.push_back(text.size());
        const std::size_t n = cps.size();
        auto cls_letter = [&](std::size_t k) { return k < n && is_letter(cps[k]); };
        auto cls_digit = [&](std::size_t k) { return k < n && is_digit(cps[k]); };
        auto cls_space = [&](std::size_t k) { return k < n && is_space(cps[k]); };
        auto newline = [&](std::size_t k) { return k < n && (cps[k] == '\r' || cps[k] == '\n'); };
        auto other = [&](std::size_t k) {
            return k < n && !is_space(cps[k]) && !is_letter(cps[k]) && !is_digit(cps[k]);
        };

        std::size_t i = 0;
        while (i < n) {
            std::size_t end = i;
            // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (cps[i] == '\'' && i + 1 < n) {
                auto lower = [&](std::size_t k) { return k < n && cps[k] < 128 ? char(cps[k] | 0x20) : '\0'; };
                const char a = lower(i + 1), b = lower(i + 2);
                if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
                    end = i + 3;
                } else if (a == 's' || a == 't' || a == 'm' || a == 'd') {
                    end = i + 2;
                }
            }
            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if (end == i) {
                std::size_t k = i;
                if (!newline(k) && !cls_letter(k) && !cls_digit(k) && cls_letter(k + 1)) ++k;
                if (cls_letter(k)) {
                    while (cls_letter(k)) ++k;
                    end = k;
                }
            }
            // 3. \p{N} or \p{N}{1,3}
            if (end == i) {
                while (end - i < digits_per_piece_ && cls_digit(end)) ++end;
            }
            // 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`
            if (end == i) {
                std::size_t k = i;
                if (cps[k] == ' ' && other(k + 1)) ++k;
                if (other(k)) {
                    while (other(k)) ++k;
                    while (newline(k)) ++k;
                    end = k;
                }
            }
            if (end == i && cls_space(i)) {
                std::size_t run = i;
                while (cls_space(run)) ++run;  // the whole whitespace run [i, run)
                // 5. \s*[\r\n]+: up to the run's last newline
                std::size_t last_nl = n;
                for (std::size_t k = i; k < run; ++k) {
                    if (newline(k)) last_nl = k;
                }
                if (last_nl != n) {
                    end = last_nl + 1;
                } else if (run < n && run - i > 1) {
                    end = run - 1;  // 6. \s+(?!\S): leave the last space for the next word
                } else {
                    end = run;  // 7. \s+
                }
            }
            if (end == i) end = i + 1;  // unreachable with the classes above; never loop forever
            bpe(text.substr(at[i], at[end] - at[i]), ids);
            i = end;
        }
    }

    void bpe(std::string_view piece, std::vector<int>& ids) const {
        std::vector<std::string> symbols;
        std::string whole;
        for (char c : piece) whole += symbols.emplace_back(byte_to_char_[static_cast<unsigned char>(c)]);
        if (auto it = ids_.find(whole); whole_pieces_ && it != ids_.end()) return ids.push_back(it->second);
        while (symbols.size() > 1) {
            int best_rank = INT_MAX;
            std::size_t best = 0;
            for (std::size_t k = 0; k + 1 < symbols.size(); ++k) {
                auto it = ranks_.find(symbols[k] + " " + symbols[k + 1]);
                if (it != ranks_.end() && it->second < best_rank) best_rank = it->second, best = k;
            }
            if (best_rank == INT_MAX) break;
            // Merge every occurrence of the best pair, left to right.
            const std::string a = symbols[best], b = symbols[best + 1];
            std::vector<std::string> merged;
            for (std::size_t k = 0; k < symbols.size(); ++k) {
                if (k + 1 < symbols.size() && symbols[k] == a && symbols[k + 1] == b) {
                    merged.push_back(a + b);
                    ++k;
                } else {
                    merged.push_back(symbols[k]);
                }
            }
            symbols = std::move(merged);
        }
        // A symbol outside the vocabulary is dropped, as Hugging Face does for a model without an unknown token.
        for (const auto& s : symbols) {
            if (auto it = ids_.find(s); it != ids_.end()) ids.push_back(it->second);
        }
    }
};

}  // namespace llm
