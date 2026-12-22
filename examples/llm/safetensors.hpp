// Reading tensors from .safetensors files: 8 bytes of little-endian header length, a JSON header mapping each
// tensor's name to {"dtype", "shape", "data_offsets": [begin, end]}, then the raw data (offsets count from the end of
// the header). Only what the checkpoints here use: BF16 and F32 tensors, read as float. Large checkpoints are split
// over several files, each with its own header.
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

namespace llm {

class SafeTensors {
public:
    struct Tensor {
        std::string dtype;
        std::vector<std::size_t> shape;
        std::size_t file = 0, begin = 0, end = 0;  // the file, and byte offsets in it
    };

    // A file, or a directory: then every .safetensors file in it.
    static std::expected<SafeTensors, std::string> open(const std::string& path) {
        SafeTensors st;
        std::error_code ec;
        if (!std::filesystem::is_directory(path, ec)) {
            if (auto r = st.add(path); !r) return std::unexpected(r.error());
            return st;
        }
        for (std::filesystem::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->path().extension() != ".safetensors") continue;
            if (auto r = st.add(it->path().string()); !r) return std::unexpected(r.error());
        }
        if (ec) return std::unexpected("can't read " + path + ": " + ec.message());
        if (st.files_.empty()) return std::unexpected("no .safetensors file in " + path);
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
        // BF16 goes into the second half of `out` and is widened from the front, which never catches up with the values
        // still to read: a second buffer would add gigabytes for a large model's embedding table.
        char* raw = reinterpret_cast<char*>(out.data()) + count * (4 - width);
        std::ifstream& file = files_[t->file];
        file.seekg(std::streamoff(t->begin));
        file.read(raw, std::streamsize(count * width));
        for (std::size_t i = 0; width == 2 && i < count; ++i) {
            std::uint16_t bits;
            std::memcpy(&bits, raw + 2 * i, 2);
            out[i] = std::bit_cast<float>(std::uint32_t(bits) << 16);
        }
        if (!file) return std::unexpected(name + ": read failed");
        return out;
    }

private:
    std::expected<void, std::string> add(const std::string& path) {
        static_assert(std::endian::native == std::endian::little);
        std::ifstream file(path, std::ios::binary);
        if (!file) return std::unexpected("can't open " + path);
        std::error_code ec;
        const std::uint64_t file_size = std::filesystem::file_size(path, ec);
        if (ec) return std::unexpected("can't read " + path + ": " + ec.message());
        std::uint64_t header_len = 0;
        file.read(reinterpret_cast<char*>(&header_len), 8);
        if (!file || header_len > file_size - 8) {
            return std::unexpected(path + ": not a safetensors file, or truncated");
        }
        std::string header(header_len, '\0');
        file.read(header.data(), std::streamsize(header_len));
        if (!file) return std::unexpected(path + ": read failed");
        const std::size_t data_start = 8 + header_len, data_size = file_size - data_start;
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
            Tensor t{*dtype->string(), {}, files_.size(), data_start + *begin, data_start + *end};
            for (const auto& d : *shape->array()) t.shape.push_back(d.index().value_or(0));
            tensors_.emplace(name, std::move(t));
        }
        files_.push_back(std::move(file));
        return {};
    }

    std::vector<std::ifstream> files_;
    std::unordered_map<std::string, Tensor> tensors_;
};

}  // namespace llm
