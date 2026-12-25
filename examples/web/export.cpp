// Export a model for the browser demo.
//
//   web_export <model dir> <output dir>
//
// No C++ runs in the page. This program encodes the model's planned steps, for every token position, on a Device that
// records instead of running, and writes what it saw:
//   model.json  the WGSL of each kernel, and each dispatch's buffers, uniforms and grid at every position
//   model.bin   the buffers' first contents (weights and tables)
// plgpu.js replays them. tokenizer.json is copied next to them.
#include <plgpu/detail/runtime.hpp>
#include <plgpu/model.hpp>

#include "../llm/models.hpp"
#include "../llm/safetensors.hpp"

#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <map>
#include <print>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace plgpu::model;

// The model in the page, and what isn't math about it: its name, the text around a message, and the end tokens.
using M = llm::Qwen3_06B;
constexpr Format F = Format::q4;
constexpr std::string_view kPage =
    R"("name":"Qwen3-0.6B","chat":["","<|im_start|>user\n","<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"],"end":[151645,151643])";
constexpr int kText = 4096, kChunk = 256;  // the longest conversation; a prompt's tokens per step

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
    using Backend = plgpu::wgsl;
    using Groups = plgpu::detail::Groups;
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
            // Kernels of two programs can have one name: a number after # tells them apart.
            for (int n = 2;; ++n) {
                const auto [it, added] = dev_->sources.emplace(d.kernel, s);
                if (added || std::string_view(it->second.plain) == s.plain) break;
                d.kernel = std::format("{}#{}", plgpu::kernel_name<K>(), n);
            }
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

// What the page can run: the dispatches for each of `count` indices, the first `plain` of them if no token is to be
// picked. They're the same kernels on the same buffers at every index; only their variants differ.
struct Program {
    std::string name;
    int count;
    std::function<std::vector<Dispatch>(int)> encode;
    std::size_t plain;
};

// model.json and model.bin. `more`: fields for the page, as JSON.
inline bool write(const Device& dev, const std::vector<Program>& programs, const std::string& more,
                  const std::filesystem::path& out_dir) {
    std::map<std::string, std::size_t> variant_ids;
    std::vector<std::string> variants;
    std::map<std::vector<std::size_t>, std::size_t> sequence_ids;
    std::vector<std::vector<std::size_t>> sequences;
    std::vector<bool> used(dev.memory.size());
    std::string text;
    for (const Program& p : programs) {
        const std::vector<Dispatch> first = p.encode(0);
        std::vector<std::vector<std::size_t>> steps(first.size());
        for (int t = 0; t < p.count; ++t) {
            const std::vector<Dispatch> now = p.encode(t);
            for (std::size_t i = 0; i < first.size(); ++i) {
                if (now.size() != first.size() || now[i].kernel != first[i].kernel ||
                    now[i].buffers != first[i].buffers) {
                    std::println(stderr, "{}: index {} dispatches differently from index 0", p.name, t);
                    return false;
                }
                const auto [it, added] = variant_ids.emplace(now[i].variant, variants.size());
                if (added) variants.push_back(now[i].variant);
                steps[i].push_back(it->second);
            }
        }
        std::string dispatches;
        for (std::size_t i = 0; i < first.size(); ++i) {
            const auto [it, added] = sequence_ids.emplace(steps[i], sequences.size());
            if (added) sequences.push_back(steps[i]);
            for (const auto& [binding, id] : first[i].buffers) used[id] = true;
            dispatches += std::format(
                "{}[{},{},[{}]]", i == 0 ? "" : ",\n", quote(first[i].kernel), it->second,
                join(first[i].buffers, [](const auto& b) { return std::format("[{},{}]", b.first, b.second); }));
        }
        text += std::format("{}{}:{{\"plain\":{},\"dispatches\":[{}]}}", text.empty() ? "" : ",\n", quote(p.name),
                            p.plain, dispatches);
    }
    std::filesystem::create_directories(out_dir);
    std::ofstream bin(out_dir / "model.bin", std::ios::binary), json(out_dir / "model.json", std::ios::binary);
    // Each buffer: its size, and where its contents start in model.bin (-1: zeros). Equal contents are written once.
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
        "{{{},\n\"kernels\":{{{}}},\n\"buffers\":[{}],\n\"programs\":{{{}}},\n\"sequences\":[{}],\n\"variants\":[{}]}}\n",
        more, modules, buffers, text, join(sequences, [&](const auto& s) { return "[" + join(s, number) + "]"; }),
        join(variants, [](const std::string& v) { return v; }));
    json.close(), bin.close();
    std::println("{} variants, {} sequences, {} MB of weights", variants.size(), sequences.size(), end / 1000000);
    return bool(json) && bool(bin);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::println(stderr, "usage: web_export <model dir> <output dir>");
        return 2;
    }
    auto die = [](const std::string& what) {
        std::println(stderr, "web_export: {}", what);
        std::exit(1);
    };
    Device dev;
    auto file = llm::SafeTensors::open(argv[1]);
    if (!file) die(file.error());
    auto read = [&](const std::string& name, const auto& shape) { return file->read(name, shape); };
    auto table = [](const std::string& name) { return M::table(name, kText); };
    const Buffer<int> tokens = dev.buffer<int>(kText + 1);
    Memory<F, Device> memory{kText};
    using One = Step<M, M::kLayers, 1, plgpu::wgsl>;
    using Many = Step<M, M::kLayers, kRows, plgpu::wgsl>;
    auto one = PlannedStep<One, F, Device>::load(dev, read, memory, 1, tokens, table);
    if (!one) die(one.error());
    auto many = PlannedStep<Many, F, Device>::load(dev, read, memory, kChunk, tokens, table);
    if (!many) die(many.error());
    auto pick = Argmax<Device>::load(dev);
    if (!pick) die(pick.error());
    // `t.count` tokens so far; the last one's row gives the next token.
    auto record = [&](const auto& step, const Tokens& t) {
        auto batch = dev.batch();
        if (auto r = step.encode(batch, t); !r) die(r.error());
        if (auto r = pick->encode(batch, step.logits(), M::kVocab, tokens, t.count - 1); !r) die(r.error());
        return std::move(batch.dispatches);
    };
    auto plain = [&](const auto& step, Tokens t) {  // dispatches of a step that doesn't end the text
        ++t.count;
        auto batch = dev.batch();
        if (auto r = step.encode(batch, t); !r) die(r.error());
        return batch.dispatches.size();
    };
    const std::vector<Program> programs{
        {"token", kText, [&](int t) { return record(*one, {t, 1, t + 1}); }, plain(*one, {0, 1, 1})},
        // Index c: the tokens up to c, from the start of their chunk. Later chunks' kernels also read earlier rows.
        {"first", kChunk, [&](int c) { return record(*many, {0, prefill_rows(c + 1), c + 1}); },
         plain(*many, {0, kChunk, kChunk})},
        {"later", kText - kChunk,
         [&](int i) {
             const int c = i + kChunk, start = c / kChunk * kChunk;
             return record(*many, {start, prefill_rows(c + 1 - start), c + 1});
         },
         plain(*many, {kChunk, kChunk, 2 * kChunk})}};
    const std::filesystem::path in = argv[1], out = argv[2];
    const std::string more = std::format("\"positions\":{},\"chunk\":{},\"tokens\":{},{}", kText, kChunk,
                                         reinterpret_cast<std::size_t>(tokens.native_handle()) - 1, kPage);
    if (!write(dev, programs, more, out)) die("can't write to " + out.string());
    std::error_code error;
    std::filesystem::copy_file(in / "tokenizer.json", out / "tokenizer.json",
                               std::filesystem::copy_options::overwrite_existing, error);
    if (error) die("can't copy tokenizer.json: " + error.message());
}
