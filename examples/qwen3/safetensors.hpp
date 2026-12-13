// Reading tensors from a .safetensors file: 8 bytes of little-endian header length, a JSON header mapping each
// tensor's name to {"dtype", "shape", "data_offsets": [begin, end]}, then the raw data (offsets count from the end of
// the header). Only what Qwen3's checkpoint uses: BF16 and F32 tensors, read as float.
#pragma once

#include "json.hpp"

#include <bit>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace qwen3 {

class SafeTensors {
public:
    struct Tensor {
        std::string dtype;
        std::vector<std::size_t> shape;
        std::size_t begin = 0, end = 0;  // byte offsets into the data section
    };

    static std::expected<SafeTensors, std::string> open(const std::string& path) {
        static_assert(std::endian::native == std::endian::little);
        SafeTensors st;
        st.file_.open(path, std::ios::binary);
        if (!st.file_) return std::unexpected("can't open " + path);
        std::error_code ec;
        const std::uint64_t file_size = std::filesystem::file_size(path, ec);
        if (ec) return std::unexpected("can't read " + path + ": " + ec.message());
        std::uint64_t header_len = 0;
        st.file_.read(reinterpret_cast<char*>(&header_len), 8);
        if (!st.file_ || header_len > file_size - 8) {
            return std::unexpected(path + ": not a safetensors file, or truncated");
        }
        std::string header(header_len, '\0');
        st.file_.read(header.data(), std::streamsize(header_len));
        if (!st.file_) return std::unexpected(path + ": read failed");
        st.data_start_ = 8 + header_len;
        const std::size_t data_size = file_size - st.data_start_;
        auto doc = json::parse(header);
        if (!doc || !doc->object()) return std::unexpected(path + ": the header isn't a JSON object");
        for (const auto& [name, info] : *doc->object()) {
            if (name == "__metadata__") continue;
            const auto* dtype = info["dtype"];
            const auto* shape = info["shape"];
            const auto* offsets = info["data_offsets"];
            if (!dtype || !dtype->string() || !shape || !shape->array() || !offsets || !offsets->array() ||
                offsets->array()->size() != 2) {
                return std::unexpected(path + ": bad header entry for " + name);
            }
            const auto begin = (*offsets->array())[0].index(), end = (*offsets->array())[1].index();
            if (!begin || !end || *begin > *end || *end > data_size) {
                return std::unexpected(path + ": the data of " + name + " is outside the file");
            }
            Tensor t{*dtype->string(), {}, *begin, *end};
            for (const auto& d : *shape->array()) t.shape.push_back(d.index().value_or(0));
            st.tensors_.emplace(name, std::move(t));
        }
        return st;
    }

    const Tensor* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }

    // The tensor as float, checked against the shape the caller expects.
    std::expected<std::vector<float>, std::string> read(const std::string& name,
                                                        const std::vector<std::size_t>& shape) {
        const Tensor* t = find(name);
        if (!t) return std::unexpected("missing tensor " + name);
        if (t->shape != shape) return std::unexpected(name + " has an unexpected shape");
        std::size_t count = 1;
        for (std::size_t d : shape) count *= d;
        const std::size_t width = t->dtype == "BF16" ? 2 : t->dtype == "F32" ? 4 : 0;
        if (width == 0) return std::unexpected(name + ": unsupported dtype " + t->dtype);
        if (t->end - t->begin != count * width) return std::unexpected(name + ": byte size doesn't match its shape");
        std::vector<float> out(count);
        file_.seekg(std::streamoff(data_start_ + t->begin));
        if (width == 4) {
            file_.read(reinterpret_cast<char*>(out.data()), std::streamsize(count * 4));
        } else {
            std::vector<std::uint16_t> raw(count);
            file_.read(reinterpret_cast<char*>(raw.data()), std::streamsize(count * 2));
            for (std::size_t i = 0; i < count; ++i) out[i] = std::bit_cast<float>(std::uint32_t(raw[i]) << 16);
        }
        if (!file_) return std::unexpected(name + ": read failed");
        return out;
    }

private:
    std::ifstream file_;
    std::size_t data_start_ = 0;
    std::unordered_map<std::string, Tensor> tensors_;
};

}  // namespace qwen3
