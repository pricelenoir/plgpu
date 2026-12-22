// A file with a model's weights as the kernels read them, so that a second run skips reading the checkpoint and
// quantizing it. The file is a text header that says what it was made from, then the bytes of the weight buffers.
#pragma once

#include "../../kernels/decode_block.hpp"

#include <algorithm>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace llm {

// Raise it when the quantizer (kernels/quantize.hpp), the buffers' layout (upload_layer) or their order below changes:
// files written before are then ignored.
inline constexpr int kCacheVersion = 1;

// Call f(buffer) for every weight buffer of the model, in the file's order. The RoPE tables aren't among them: they
// depend on the context length.
template <class Model, class F>
void for_each_weight_buffer(const Model& m, F&& f) {
    auto matrix = [&](const auto& weights) {
        f(weights.w);
        f(weights.scales);
    };
    for (const auto& l : m.layers) {
        for (const auto* w : {&l.w_qkv, &l.w_o, &l.w_gu, &l.w_down}) matrix(*w);
        for (const auto* b : {&l.input_norm, &l.post_norm, &l.q_norm, &l.k_norm}) f(*b);
    }
    matrix(m.embedding);
    if (m.lm_head) matrix(*m.lm_head);
    f(m.final_norm);
}

// The header for weights made from the checkpoint in `dir`: a changed checkpoint gives another one. `what` names the
// model and the format.
inline std::expected<std::string, std::string> cache_header(const std::string& dir, const std::string& what) {
    std::vector<std::string> files;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().extension() != ".safetensors") continue;
        const auto size = it->file_size(ec);
        if (ec) break;
        const auto time = it->last_write_time(ec);
        if (ec) break;
        files.push_back(std::format("{} {} {}\n", it->path().filename().string(), size,
                                    static_cast<long long>(time.time_since_epoch().count())));
    }
    if (ec) return std::unexpected("can't read " + dir + ": " + ec.message());
    std::ranges::sort(files);  // a directory lists its files in any order
    std::string header = std::format("plgpu weights {}\n{}\n", kCacheVersion, what);
    for (const std::string& f : files) header += f;
    return header + "\n";
}

template <class Model>
std::size_t weight_bytes(const Model& m) {
    std::size_t bytes = 0;
    for_each_weight_buffer(
        m, [&]<class Buffer>(const Buffer& b) { bytes += b.size() * sizeof(typename Buffer::value_type); });
    return bytes;
}

// Fill the model's weight buffers from the file. False if there's no such file, or it isn't the one `header` and the
// model's sizes ask for: the weights must then be loaded from the checkpoint.
template <class Device, class Model>
bool read_cache(const Device& dev, const Model& m, const std::string& path, const std::string& header) {
    std::error_code ec;
    if (std::filesystem::file_size(path, ec) != header.size() + weight_bytes(m) || ec) return false;
    std::ifstream file(path, std::ios::binary);
    std::string found(header.size(), '\0');
    file.read(found.data(), std::streamsize(found.size()));
    if (!file || found != header) return false;
    for_each_weight_buffer(m, [&]<class Buffer>(const Buffer& b) {
        std::vector<typename Buffer::value_type> values(b.size());
        file.read(reinterpret_cast<char*>(values.data()), std::streamsize(values.size() * sizeof(values[0])));
        if (file) dev.upload(b, values);
    });
    return bool(file);
}

// Write the model's weight buffers to the file. Under another name until it's complete, so that a run that is stopped
// halfway doesn't leave a broken one.
template <class Device, class Model>
std::expected<void, std::string> write_cache(const Device& dev, const Model& m, const std::string& path,
                                             const std::string& header) {
    const std::string partial = path + ".partial";
    std::ofstream file(partial, std::ios::binary);
    file << header;
    for_each_weight_buffer(m, [&](const auto& b) {
        if (!file) return;
        const auto values = dev.download(b);
        file.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size() * sizeof(values[0])));
    });
    file.close();
    std::error_code ec;
    if (file) {
        std::filesystem::rename(partial, path, ec);
        if (!ec) return {};
    }
    std::filesystem::remove(partial, ec);
    return std::unexpected("can't write " + path);
}

}  // namespace llm
