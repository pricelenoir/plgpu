// Decode, one token per step, on Metal and WebGPU, in every weight format (iterated by reflection).
//
// The check is exact by construction: with causal attention, decoding tokens 0..P-1 one at a time computes the same
// thing as row t of the prefill block over the same inputs. So step t's output is compared with row t of the block's
// CPU reference, whose weights are replaced by their dequantized values for q8/q4. Metric and tolerance as the block
// test: max |gpu - ref| / max |ref| <= 1e-4 per step.
//
// The step reads weights prepared at load time: RMSNorm weights folded into Wqkv and Wgu, Wgu's gate and up rows
// interleaved. The reference gets exactly those effective weights: the dequantized prepared matrices, folds kept and
// interleaving undone, with unit norm weights (W diag(g) applied to a weightless rmsnorm is the same math).
#include "backends.hpp"
#include "block_harness.hpp"
#include "gpu_test.hpp"
#include "gemv_harness.hpp"

#include "../kernels/decode_block.hpp"

#include <print>
#include <span>
#include <vector>

namespace {

using namespace plgpu_test;
namespace k = plgpu_kernels;
namespace mr = plgpu::metal_runtime;
namespace wr = plgpu::webgpu_runtime;
using S = BlockShape;

constexpr int kSteps = 64;
constexpr double kTolerance = 1e-4;

// [in, out] -> [out, in]
std::vector<float> transpose(const std::vector<float>& w, int in, int out) {
    std::vector<float> t(w.size());
    for (int i = 0; i < in; ++i) {
        for (int o = 0; o < out; ++o) t[std::size_t(o) * in + i] = w[std::size_t(i) * out + o];
    }
    return t;
}

template <Format F>
struct Quantized {
    HostWeights<F> qkv, o, gu, down;
    HostBlock dequantized;  // the HostBlock whose weights are exactly what the GPU computes with
};

// Undo interleave_gate_up on an [out, in] matrix.
std::vector<float> deinterleave_gate_up(const std::vector<float>& w, std::size_t inter, std::size_t in) {
    std::vector<float> out(w.size());
    for (std::size_t r = 0; r < inter; ++r) {
        for (std::size_t c = 0; c < in; ++c) {
            out[r * in + c] = w[(2 * r) * in + c];
            out[(inter + r) * in + c] = w[(2 * r + 1) * in + c];
        }
    }
    return out;
}

template <Format F>
Quantized<F> quantize_block(const HostBlock& h) {
    constexpr std::size_t kInter = S::kInter, kModel = S::kModel;
    Quantized<F> q;
    q.dequantized = h;
    // prepare([out, in]) -> quantize -> dequantize -> restore([out, in]) -> transpose back to the reference's [in,
    // out].
    auto one = [&](const std::vector<float>& w, int in, int out, HostWeights<F>& dst, std::vector<float>& deq,
                   auto&& prepare, auto&& restore) {
        dst = quantize_values<F>(prepare(transpose(w, in, out)));
        deq = transpose(restore(dequantize(dst, w.size())), out, in);
    };
    auto same = [](std::vector<float> w) { return w; };
    one(
        h.w_qkv, S::kModel, S::kQkv, q.qkv, q.dequantized.w_qkv,
        [&](std::vector<float> w) { return k::fold_norm(std::move(w), h.norm1); }, same);
    one(h.w_o, S::kHeads * S::kHeadDim, S::kModel, q.o, q.dequantized.w_o, same, same);
    one(
        h.w_gu, S::kModel, 2 * S::kInter, q.gu, q.dequantized.w_gu,
        [&](std::vector<float> w) {
            return k::interleave_gate_up(k::fold_norm(std::move(w), h.norm2), kInter, kModel);
        },
        [&](const std::vector<float>& w) { return deinterleave_gate_up(w, kInter, kModel); });
    one(h.w_down, S::kInter, S::kModel, q.down, q.dequantized.w_down, same, same);
    std::fill(q.dequantized.norm1.begin(), q.dequantized.norm1.end(), 1.0f);  // folded into the weights
    std::fill(q.dequantized.norm2.begin(), q.dequantized.norm2.end(), 1.0f);
    return q;
}

template <template <auto> class KernelT, Format F, class Device>
bool run_backend(const char* name, const Device& dev, const Quantized<F>& q, const RefBlock& ref,
                 const HostBlock& host) {
    auto kernels = k::load_decode_kernels<KernelT, F>(dev);
    if (!kernels) {
        std::println("FAIL {} {}: {}", name, plgpu::kernel_name<k::gemv_decode<F>>(), kernels.error());
        return false;
    }
    auto b = k::make_decode_buffers<F>(dev);
    // RoPE tables: rows 0..S-1 from the prefill tables (the decode cache allows 1024; P = 64 steps use 64).
    std::vector<float> cos(std::size_t(k::kDecodeMaxLen) * S::kHeadDim / 2), sin(cos.size());
    std::copy(host.cos_table.begin(), host.cos_table.end(), cos.begin());
    std::copy(host.sin_table.begin(), host.sin_table.end(), sin.begin());
    dev.upload(b.cos_table, cos);
    dev.upload(b.sin_table, sin);
    auto weights = [&](const auto& dst, const HostWeights<F>& src) {
        dev.upload(dst.w, src.w);
        dev.upload(dst.scales, src.scales);
    };
    weights(b.w_qkv, q.qkv);
    weights(b.w_o, q.o);
    weights(b.w_gu, q.gu);
    weights(b.w_down, q.down);
    double worst = 0;
    for (int t = 0; t < kSteps; ++t) {
        dev.upload(b.x, std::vector<float>(host.x.begin() + std::size_t(t) * S::kModel,
                                           host.x.begin() + std::size_t(t + 1) * S::kModel));
        auto batch = dev.batch();
        if (auto e = k::encode_decode_step<F>(batch, *kernels, b, t); !e) {
            std::println("FAIL {} encode: {}", name, e.error());
            return false;
        }
        if (auto e = batch.run(); !e) {
            std::println("FAIL {} run: {}", name, e.error());
            return false;
        }
        const auto y = dev.download(b.y);
        worst = std::max(
            worst, max_scaled_error(y, std::span<const double>(ref.y).subspan(std::size_t(t) * S::kModel, S::kModel)));
    }
    bool ok = worst <= kTolerance;
    std::println("{} {:<7} {:<10} {} decode steps vs. prefill rows: worst scaled err {:.3e}", ok ? "ok  " : "FAIL",
                 name, plgpu::kernel_name<k::gemv_decode<F>>(), kSteps, worst);

    // The chained loop (each output is the next input) with 1, 4 and 16 steps in flight must give the same bits: the
    // same kernels in the same order, only the CPU waits differ. 16 steps (even), so the result is in x.
    constexpr int kChain = 16;
    const std::vector<float> x0(host.x.begin(), host.x.begin() + S::kModel);
    std::vector<float> first;
    for (int depth : {1, 4, kChain}) {
        dev.upload(b.x, x0);
        if (auto e = k::decode_loop<F>(dev, *kernels, b, 0, kChain, depth); !e) {
            std::println("FAIL {} decode_loop: {}", name, e.error());
            return false;
        }
        const auto out = dev.download(b.x);
        if (depth == 1) {
            first = out;
            continue;
        }
        const bool same = out == first;
        ok &= same;
        std::println("{} {:<7} {:<10} decode_loop, {} chained steps, {} in flight: {}", same ? "ok  " : "FAIL", name,
                     plgpu::kernel_name<k::gemv_decode<F>>(), kChain, depth,
                     same ? "bit-identical to 1 in flight" : "DIFFERS");
    }
    return ok;
}

}  // namespace

int main() {
    const HostBlock host = make_host_block();
    const auto md = unwrap(mr::Device::create(), "Metal device");
    const auto wd = unwrap(wr::Device::create(), "WebGPU device");
    namespace cr = plgpu::opencl_runtime;
    const auto cd = unwrap(cr::Device::create(), "OpenCL device");
    bool ok = true;
    template for (constexpr auto e : kFormats) {
        constexpr Format F = [:e:];
        const Quantized<F> q = quantize_block<F>(host);
        const RefBlock ref = reference_block(q.dequantized);
        ok &= run_backend<mr::Kernel, F>("Metal", md, q, ref, q.dequantized);
        ok &= run_backend<wr::Kernel, F>("WebGPU", wd, q, ref, q.dequantized);
        ok &= run_backend<cr::Kernel, F>("OpenCL", cd, q, ref, q.dequantized);
    }
#ifdef PLGPU_CUDA_EMU_CXX
    namespace ce = plgpu::cuda_emu;  // The CUDA output, compiled to PTX and run on a CPU emulator
    const auto ed = unwrap(ce::Device::create(), "CUDA emulator");
    template for (constexpr auto e : kFormats) {
        constexpr Format F = [:e:];
        const Quantized<F> q = quantize_block<F>(host);
        ok &= run_backend<ce::Kernel, F>("CUDA (emulator)", ed, q, reference_block(q.dequantized), q.dequantized);
    }
#endif
    return finish(ok);
}
