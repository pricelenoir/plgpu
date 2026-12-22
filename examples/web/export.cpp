// Export a model for the browser demo.
//
//   web_export <model dir> <output dir>
//
// No C++ runs in the page. This program encodes every token position of the llm example's greedy decode loop on a
// Device that records instead of running, and writes what it saw:
//   model.json  the WGSL of each kernel, and each dispatch's buffers, uniforms and grid at every position
//   model.bin   the buffers' first contents (q4 weights and tables)
// plgpu.js replays them. tokenizer.json is copied next to them.
#include <plgpu/detail/runtime.hpp>

#include "../llm/model.hpp"

#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace k = plgpu_kernels;
using plgpu::detail::Groups;

struct Handle {  // a buffer's number, from 1: binding rejects a null handle
    std::size_t id;
    void* get() const { return reinterpret_cast<void*>(id); }
};
template <class T>
using Buffer = plgpu::detail::StorageBuffer<T, Handle>;

template <auto K>
struct Kernel {};

struct Dispatch {
    std::string kernel;
    std::vector<std::pair<int, std::size_t>> buffers;  // binding, buffer number
    // What may differ between positions, as JSON: [aligned, x, y, z, [[binding, 32-bit value], ...]].
    std::string variant;
};

class Device {
public:
    struct Memory {
        std::size_t bytes;
        std::vector<unsigned char> data;  // empty: zeros
    };
    struct Sources {
        const char *plain, *subgroups, *plain_aligned, *subgroups_aligned;  // aligned: null if the kernel has none
    };

    template <class T>
    Buffer<T> buffer(std::size_t count) const {
        memory.push_back({Buffer<T>::bytes_for(count), {}});
        return Buffer<T>(Handle{memory.size()}, count);
    }
    template <class T>
    void upload(const Buffer<T>& b, const std::vector<T>& data) const {
        plgpu::detail::check_upload(data.size(), b.size());
        Memory& m = memory[reinterpret_cast<std::size_t>(b.native_handle()) - 1];
        m.data.assign(m.bytes, 0);
        std::memcpy(m.data.data(), data.data(), data.size() * sizeof(T));
    }
    template <class T>
    std::vector<T> download(const Buffer<T>& b) const {
        const Memory& m = memory[reinterpret_cast<std::size_t>(b.native_handle()) - 1];
        std::vector<T> out(b.size());
        if (!m.data.empty()) std::memcpy(out.data(), m.data.data(), out.size() * sizeof(T));
        return out;
    }
    template <auto K>
    std::expected<Kernel<K>, std::string> load() const {
        return {};
    }

    class Batch {
    public:
        using Groups = plgpu::detail::Groups;
        explicit Batch(const Device& dev) : dev_(&dev) {}

        template <auto K>
        std::expected<void, std::string> dispatch(const Kernel<K>&, const plgpu::args_of<K>& args, std::size_t count) {
            return record<K>(args, plgpu::detail::folded_grid<K>(count), count);
        }
        template <auto K>
            requires(plgpu::detail::kernel_traits<decltype(K)>::threads > 0)
        std::expected<void, std::string> dispatch(const Kernel<K>&, const plgpu::args_of<K>& args, Groups groups) {
            return record<K>(args, groups, groups.x);
        }
        std::vector<Dispatch> dispatches;

    private:
        template <auto K>
        std::expected<void, std::string> record(const plgpu::args_of<K>& args, Groups g, std::size_t count) {
            if (std::max({g.x, g.y, g.z}) > plgpu::detail::kMaxWebGpuGroups) return std::unexpected("grid too large");
            Dispatch d{.kernel = std::string(plgpu::kernel_name<K>()), .buffers = {}, .variant = {}};
            std::string uniforms;
            auto uniform = [&](int binding, const void* bytes) {
                std::uint32_t bits;
                std::memcpy(&bits, bytes, sizeof bits);  // int, unsigned or float
                uniforms += std::format("{}[{},{}]", uniforms.empty() ? "" : ",", binding, bits);
            };
            auto bound = plgpu::detail::bind_arguments<K>(args, [&](const plgpu::HostBinding& h) {
                if (h.bytes) return uniform(h.slot, h.bytes);
                d.buffers.emplace_back(h.slot, reinterpret_cast<std::size_t>(h.buffer) - 1);
            });
            if (!bound) return bound;
            const auto programs = static_cast<std::uint32_t>(count);
            if (plgpu::needs_count<K>()) uniform(plgpu::wgsl_emit::kCountBinding, &programs);
            constexpr Sources s{plgpu::compile<plgpu::wgsl, K>(), plgpu::compile<plgpu::wgsl_subgroups, K>(),
                                plgpu::compile_wgsl_aligned<K>(false), plgpu::compile_wgsl_aligned<K>(true)};
            const bool aligned = s.plain_aligned && plgpu::detail::fits_aligned<K>(args);
            d.variant = std::format("[{},{},{},{},[{}]]", int(aligned), g.x, g.y, g.z, uniforms);
            dev_->sources.emplace(d.kernel, s);
            dispatches.push_back(std::move(d));
            return {};
        }
        const Device* dev_;
    };
    Batch batch() const { return Batch(*this); }

    // The recording. mutable: kernels take their device const.
    mutable std::vector<Memory> memory;
    mutable std::map<std::string, Sources> sources;
};

std::string quote(std::string_view s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '\n') {
            out += "\\n";
        } else {
            if (c == '"' || c == '\\') out += '\\';
            out += c;
        }
    }
    return out + '"';
}

std::string join(const auto& items, auto&& spell) {
    std::string out;
    for (const auto& item : items) out += (out.empty() ? "" : ",") + spell(item);
    return out;
}

template <class S>
int export_model(const std::string& dir, const std::filesystem::path& out_dir) {
    constexpr auto F = k::Format::q4;
    constexpr int kPositions = k::kDecodeMaxLen;
    Device dev;
    auto kernels = k::load_token_kernels<Kernel, F, S>(dev);
    auto model = llm::load<S, F>(dev, dir, kPositions);
    if (!model) {
        std::println(stderr, "{}", model.error());
        return 1;
    }
    auto encode = [&](int t, bool sample) {
        auto batch = dev.batch();
        if (auto r = k::encode_token<F>(batch, *kernels, *model, t, t, sample); !r) {
            std::println(stderr, "position {}: {}", t, r.error());
            std::exit(1);
        }
        return std::move(batch.dispatches);
    };

    // The same dispatches on the same buffers at every position; only their variants differ. Layers repeat each other's
    // sequences of variants, so each distinct variant and sequence is written once.
    const std::vector<Dispatch> first = encode(0, true);
    std::map<std::string, std::size_t> variant_ids;
    std::vector<std::string> variants;
    std::vector<std::vector<std::size_t>> steps(first.size());
    for (int t = 0; t < kPositions; ++t) {
        const std::vector<Dispatch> now = encode(t, true);
        for (std::size_t i = 0; i < first.size(); ++i) {
            if (now.size() != first.size() || now[i].kernel != first[i].kernel || now[i].buffers != first[i].buffers) {
                std::println(stderr, "position {} dispatches differently from position 0", t);
                return 1;
            }
            const auto [it, added] = variant_ids.emplace(now[i].variant, variants.size());
            if (added) variants.push_back(now[i].variant);
            steps[i].push_back(it->second);
        }
    }
    std::map<std::vector<std::size_t>, std::size_t> sequence_ids;
    std::vector<std::vector<std::size_t>> sequences;
    std::string dispatches;
    for (std::size_t i = 0; i < first.size(); ++i) {
        const auto [it, added] = sequence_ids.emplace(steps[i], sequences.size());
        if (added) sequences.push_back(steps[i]);
        dispatches += std::format(
            "{}[{},{},[{}]]", i == 0 ? "" : ",\n", quote(first[i].kernel), it->second,
            join(first[i].buffers, [](const auto& b) { return std::format("[{},{}]", b.first, b.second); }));
    }

    std::filesystem::create_directories(out_dir);
    std::ofstream bin(out_dir / "model.bin", std::ios::binary), json(out_dir / "model.json", std::ios::binary);
    // Each buffer: its size, and where its contents start in model.bin (-1: zeros). Equal contents are written once.
    std::vector<bool> used(dev.memory.size());
    for (const Dispatch& d : first) {
        for (const auto& [binding, id] : d.buffers) used[id] = true;
    }
    std::vector<long long> offsets(dev.memory.size(), -1);
    long long end = 0;
    std::string buffers;
    for (std::size_t i = 0; i < dev.memory.size(); ++i) {
        const Device::Memory& m = dev.memory[i];
        if (used[i] && !m.data.empty()) {
            for (std::size_t j = 0; j < i && offsets[i] < 0; ++j) {
                if (offsets[j] >= 0 && dev.memory[j].data == m.data) offsets[i] = offsets[j];
            }
            if (offsets[i] < 0) {
                offsets[i] = end;
                bin.write(reinterpret_cast<const char*>(m.data.data()), std::streamsize(m.bytes));
                end += static_cast<long long>(m.bytes);
            }
        }
        buffers += std::format("{}[{},{}]", i == 0 ? "" : ",", used[i] ? m.bytes : 0, offsets[i]);
    }
    const std::string modules = join(dev.sources, [](const auto& entry) {
        const auto& [name, s] = entry;
        auto text = [](const char* source) { return source ? quote(source) : std::string("null"); };
        return std::format("\n{}:{{\"plain\":[{},{}],\"subgroups\":[{},{}]}}", quote(name), text(s.plain),
                           text(s.plain_aligned), text(s.subgroups), text(s.subgroups_aligned));
    });
    const auto number = [](auto n) { return std::to_string(n); };
    json << std::format(
        "{{\"name\":{},\"positions\":{},\"chat\":[{},{},{}],\"end\":[{}],\"tokens\":{},\"prompt_dispatches\":{},\n"
        "\"kernels\":{{{}}},\n\"buffers\":[{}],\n\"dispatches\":[{}],\n\"sequences\":[{}],\n\"variants\":[{}]}}\n",
        quote(S::kName), kPositions, quote(S::kTextStart), quote(S::kChatBefore), quote(S::kChatAfter),
        join(S::kEnd, number), reinterpret_cast<std::size_t>(model->tokens.native_handle()) - 1,
        encode(0, false).size(), modules, buffers, dispatches,
        join(sequences, [&](const auto& s) { return "[" + join(s, number) + "]"; }),
        join(variants, [](const std::string& v) { return v; }));
    json.close();
    bin.close();
    std::error_code copied;
    std::filesystem::copy_file(dir + "/tokenizer.json", out_dir / "tokenizer.json",
                               std::filesystem::copy_options::overwrite_existing, copied);
    if (!json || !bin || copied) {
        std::println(stderr, "writing to {} failed", out_dir.string());
        return 1;
    }
    std::println("{}: {} dispatches per token, {} variants, {} MB of weights", S::kName, first.size(), variants.size(),
                 end / 1000000);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::println(stderr, "usage: web_export <model dir> <output dir>");
        return 2;
    }
    const auto status = llm::with_model(argv[1], [&]<class S> { return export_model<S>(argv[1], argv[2]); });
    if (!status) std::println(stderr, "{}", status.error());
    return status.value_or(1);
}
