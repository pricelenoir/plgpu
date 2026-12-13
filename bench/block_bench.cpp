// The transformer block on Metal and WebGPU, as one batched submission, against the block's compute speed of light;
// plus, on Metal, one submission per dispatch and a per-kernel GPU-time breakdown.
#include "bench_util.hpp"
#include "block_harness.hpp"

#include <plgpu/metal_runtime.hpp>
#include <plgpu/webgpu_runtime.hpp>

#include <print>
#include <vector>

namespace {

using namespace plgpu_test;
using namespace plgpu_bench;
namespace k = plgpu_kernels;
namespace mr = plgpu::metal_runtime;
namespace wr = plgpu::webgpu_runtime;

// FLOPs: five GEMMs (2mnk each) plus attention's two batched GEMMs (2 * heads * S * S * 64 each).
constexpr double kFlops =
    2.0 * 256 * (1024.0 * 2048 + 1024.0 * 1024 + 1024.0 * 6144 + 3072.0 * 1024) + 2 * (2.0 * 16 * 256 * 256 * 64);

// An encode_block() target that submits every dispatch on its own and records its GPU time (Metal).
struct PerDispatch {
    using Groups = mr::Device::Groups;
    const mr::Device& dev;
    std::vector<double> gpu;
    template <auto K, class Count>
    std::expected<void, std::string> dispatch(const mr::Kernel<K>& kernel, const plgpu::args_of<K>& args, Count n) {
        auto b = dev.batch();
        if (auto e = b.dispatch(kernel, args, n); !e) return e;
        auto t = b.run();
        if (!t) return std::unexpected(t.error());
        gpu.push_back(t->gpu_seconds);
        return {};
    }
};

template <template <auto> class KernelT, class Device, class Encode>
double block_wall(const Device& dev, int rounds, Encode&& encode) {
    auto kernels = or_die(k::load_block_kernels<KernelT>(dev));
    auto buffers = k::make_block_buffers(dev);
    upload_block(dev, buffers, make_host_block());
    std::vector<double> t;
    for (int r = 0; r < rounds + 2; ++r) {
        const double s = wall_seconds([&] {
            auto b = dev.batch();
            or_die(encode(b, kernels, buffers));
            or_die(b.run());
        });
        if (r >= 2) t.push_back(s);  // the first two warm up
    }
    return median(t);
}

}  // namespace

int main() {
    const auto md = or_die(mr::Device::create());
    const auto wd = or_die(wr::Device::create());
    std::println("block: S=256, d=1024, 16/8 heads x 64, MLP 3072; {:.2f} GFLOP; speed of light {} at {:.2f} TFLOPS",
                 kFlops / 1e9, us(kFlops / kPeakFlops), kPeakFlops / 1e12);

    auto unfused = [](auto& b, const auto& kernels, const auto& buffers) {
        return k::encode_block(b, kernels, buffers);
    };
    auto flash = or_die(md.load<k::flash_attention>());
    const double metal = block_wall<mr::Kernel>(md, 15, unfused);
    const double metal_flash = block_wall<mr::Kernel>(md, 15, [&](auto& b, const auto& kernels, const auto& buffers) {
        return k::encode_block_flash(b, kernels, buffers, flash);
    });
    const double webgpu = block_wall<wr::Kernel>(wd, 7, unfused);
    std::println("Metal  batched  {}  ({:.2f} TFLOPS, {:.1f}% SoL)", us(metal), kFlops / metal / 1e12,
                 100 * kFlops / kPeakFlops / metal);
    std::println("Metal  batched, flash attention  {}  ({:.2f} TFLOPS, {:.1f}% SoL)", us(metal_flash),
                 kFlops / metal_flash / 1e12, 100 * kFlops / kPeakFlops / metal_flash);
    std::println("WebGPU batched  {}  ({:.2f} TFLOPS, {:.1f}% SoL, {:.2f}x Metal)", us(webgpu), kFlops / webgpu / 1e12,
                 100 * kFlops / kPeakFlops / webgpu, webgpu / metal);

    // One submission per dispatch, and where the GPU time goes (Metal, median over rounds).
    auto kernels = or_die(k::load_block_kernels<mr::Kernel>(md));
    auto buffers = k::make_block_buffers(md);
    upload_block(md, buffers, make_host_block());
    std::vector<double> walls;
    std::vector<std::vector<double>> per(14);
    for (int r = 0; r < 12; ++r) {
        PerDispatch pd{md, {}};
        const double s = wall_seconds([&] { or_die(k::encode_block(pd, kernels, buffers)); });
        if (r < 2) continue;
        walls.push_back(s);
        for (std::size_t i = 0; i < pd.gpu.size(); ++i) per[i].push_back(pd.gpu[i]);
    }
    std::println("Metal  one submission per dispatch  {}  ({:.2f}x batched)", us(median(walls)), median(walls) / metal);
    const char* names[] = {"rms_norm",
                           "gemm qkv (256x2048x1024)",
                           "rope q",
                           "rope k",
                           "scores q·kᵀ (16 heads)",
                           "causal_softmax",
                           "probs·v (16 heads)",
                           "gemm o (256x1024x1024)",
                           "add",
                           "rms_norm",
                           "gemm gate_up (256x6144x1024)",
                           "silu_mul",
                           "gemm down (256x1024x3072)",
                           "add"};
    double total = 0;
    for (const auto& v : per) total += median(v);
    std::println("  per-kernel GPU time (each in its own command buffer; sum {}):", us(total));
    for (std::size_t i = 0; i < per.size(); ++i) {
        std::println("    {:<30} {}  {:5.1f}%", names[i], us(median(per[i])), 100 * median(per[i]) / total);
    }
    return 0;
}
