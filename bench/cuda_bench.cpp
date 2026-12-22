// plgpu's kernels on an NVIDIA GPU against ceilings measured on the same card, since a card's sustained clocks depend
// on its power limit: a memory copy, FP32 multiply-adds in registers, and FP16 matrix multiplies on the tensor cores
// (in registers too). Wall clock around a batch of dispatches long enough to hide the launch cost, interleaved.
#include "bench_util.hpp"
#include "gemv_harness.hpp"
#include "row_kernels_harness.hpp"
#include "runtimes.hpp"
#include "silu_mul_harness.hpp"

#include "../kernels/flash_attention.hpp"
#include "../kernels/gemm.hpp"
#include "../kernels/gemv.hpp"
#include "../kernels/prefill_block.hpp"
#include "../kernels/rms_norm.hpp"
#include "../kernels/scale_by.hpp"
#include "../kernels/silu_mul.hpp"
#include "../kernels/softmax.hpp"

#include <print>
#include <string>
#include <vector>

namespace {

namespace cu = plgpu::cuda_runtime;
namespace k = plgpu_kernels;
using namespace plgpu_test;
using namespace plgpu_bench;

// The ceilings take scale_by's arguments and name, so the typed API launches them.
#define CEILING(body)                                                                                         \
    "extern \"C\" __global__ void scale_by(float* y, const float* x, const float factor, const unsigned n) {" \
    "  const unsigned tid = threadIdx.x, gid = blockIdx.x * 256 + tid;" body "}"

constexpr const char* kCopy = CEILING("if (gid < n) y[gid] = x[gid];");

constexpr int kFmaSteps = 4096, kFmasPerStep = 8;
constexpr const char* kFma = CEILING(R"(
  float a[8];
  for (int i = 0; i < 8; ++i) a[i] = gid + i;
  for (int s = 0; s < 4096; ++s) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = fmaf(a[i], factor, 0.5f);
  }
  float sum = 0;
  for (int i = 0; i < 8; ++i) sum += a[i];
  if (sum == 0.123f) y[gid] = sum;
)");

// mma.sync: a warp adds a 16x8 times 8x8 product of halves to 16x8 floats, 2048 FLOP.
constexpr int kMmaSteps = 4096, kMmasPerStep = 4;
constexpr const char* kMma = CEILING(R"(
  unsigned a0 = 0x3c003c00u + tid, a1 = a0 + 1, b0 = a0 + 2;
  float c[4][4];
  for (int i = 0; i < 16; ++i) c[i / 4][i % 4] = factor;
  for (int s = 0; s < 4096; ++s) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                   : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) : "r"(a0), "r"(a1), "r"(b0));
    }
  }
  float sum = 0;
  for (int i = 0; i < 16; ++i) sum += c[i / 4][i % 4];
  if (sum == 0.123f) y[gid] = sum;
)");

struct Row {
    std::string name;
    double work;  // bytes or FLOP per dispatch
    bool flops;
    DispatchFn run;
    int batch;
};

template <class Encode>
DispatchFn timed(const cu::Device& dev, Encode encode) {
    return [&dev, encode](int repeat) {
        auto b = dev.batch();
        for (int r = 0; r < repeat; ++r) or_die(encode(b));
        return or_die(b.run()).seconds;
    };
}

}  // namespace

int main() {
    const auto dev = or_die(cu::Device::create());
    std::println("{}", dev.name());
    std::vector<Row> rows;
    using Batch = cu::Device::Batch;
    using Groups = cu::Device::Groups;

    constexpr std::size_t kElems = std::size_t(4096) * 4096;  // 67 MB per buffer of floats
    auto big_in = uploaded(dev, random_floats(2 * kElems, -8, 8, 1));
    auto big_out = dev.buffer<float>(kElems);
    auto small = uploaded(dev, random_floats(4096, 0.5f, 1.5f, 2));

    const auto copy = or_die(dev.load<k::scale_by>(kCopy)), fma = or_die(dev.load<k::scale_by>(kFma)),
               mma = or_die(dev.load<k::scale_by>(kMma));
    auto ceiling = [&](const auto& kernel, std::size_t threads) {
        return timed(dev, [&, threads](Batch& b) {
            return b.dispatch(kernel, {.y = big_out, .x = big_in, .factor = 0.999f}, threads);
        });
    };
    constexpr std::size_t kThreads = 1 << 20;
    rows.push_back({"ceiling: copy", 8.0 * kElems, false, ceiling(copy, kElems), 10});
    rows.push_back(
        {"ceiling: FP32 registers", 2.0 * kThreads * kFmaSteps * kFmasPerStep, true, ceiling(fma, kThreads), 2});
    rows.push_back({"ceiling: tensor cores, FP16", 2048.0 * kThreads / 32 * kMmaSteps * kMmasPerStep, true,
                    ceiling(mma, kThreads), 2});

    const auto silu = or_die(dev.load<k::silu_mul>());
    rows.push_back({"silu_mul", 12.0 * kElems, false,
                    timed(dev,
                          [&](Batch& b) {
                              return b.dispatch(silu, {.act = big_out, .gate_up = big_in, .n = 4096, .inter = 4096},
                                                kElems);
                          }),
                    10});
    const auto norm = or_die(dev.load<k::rms_norm>());
    rows.push_back({"rms_norm 1024", 8.0 * kElems, false,
                    timed(dev,
                          [&](Batch& b) {
                              return b.dispatch(norm,
                                                {.y = big_out, .x = big_in, .weight = small, .n = 1024, .eps = 1e-6f},
                                                kElems / 1024);
                          }),
                    10});
    const auto soft = or_die(dev.load<k::softmax>());
    rows.push_back(
        {"softmax 4096", 8.0 * kElems, false,
         timed(dev, [&](Batch& b) { return b.dispatch(soft, {.y = big_out, .x = big_in, .n = 4096}, kElems / 4096); }),
         10});

    auto gemv = [&]<Format F> {
        constexpr int kN = 16384, kK = 4096;
        const auto h = quantize<F>(kN, kK, 11);
        const auto kernel = std::make_shared<cu::Kernel<k::gemv<F>>>(or_die(dev.load<k::gemv<F>>()));
        const auto w = std::make_shared<cu::TypedBuffer<k::storage_t<F>>>(uploaded(dev, h.w));
        const auto scales = std::make_shared<cu::TypedBuffer<k::scale_t>>(uploaded(dev, h.scales));
        rows.push_back({plgpu::kernel_name<k::gemv<F>>(), double(kN) * kK * k::kBytesPerWeight<F>, false,
                        timed(dev,
                              [&, kernel, w, scales](Batch& b) {
                                  k::GemvArgs<F> args{
                                      .y = big_out, .x = small, .w = *w, .scales = {}, .n = kN, .k = kK};
                                  k::bind_scales<F>(args, *scales);
                                  return b.dispatch(*kernel, args, std::size_t(kN));
                              }),
                        10});
    };
    template for (constexpr auto e : kFormats) gemv.template operator()<([:e:])>();

    constexpr int kM = 384, kN = 1024, kK = 1024;  // a Qwen3 prompt's GEMM: 384 tokens
    auto gemm = [&]<int BM, int BN, int BK, int T, k::Precision P> {
        constexpr auto K = k::gemm_wt<BM, BN, BK, T, P>;
        const auto kernel = std::make_shared<cu::Kernel<K>>(or_die(dev.load<K>()));
        using Buffer = cu::TypedBuffer<k::precision_t<P>>;
        auto a = std::make_shared<Buffer>(dev.buffer<k::precision_t<P>>(kM * kK)),
             w = std::make_shared<Buffer>(dev.buffer<k::precision_t<P>>(kN * kK));
        rows.push_back({plgpu::kernel_name<K>(), 2.0 * kM * kN * kK, true,
                        timed(dev,
                              [&, kernel, a, w](Batch& b) {
                                  return b.dispatch(*kernel,
                                                    {.c = big_out, .a = *a, .w = *w, .m = kM, .n = kN, .k = kK},
                                                    Groups{kM / BM, kN / BN, 1});
                              }),
                        20});
    };
    gemm.operator()<64, 64, 32, 256, k::Precision::f32>();
    gemm.operator()<64, 64, 32, 128, k::Precision::f16>();
    gemm.operator()<64, 64, 16, 128, k::Precision::f16>();

    {
        constexpr int kS = 384, kHeads = 16, kHd = 128;  // Qwen3's, for the same prompt
        constexpr int kQueries = k::kCudaPrefill.flash_queries;
        static const auto flash = or_die(
            dev.load<k::flash_attention_block<kQueries, k::kCudaPrefill.flash_keys, kHd, k::kCudaPrefill.flash_threads,
                                              k::Precision::f16, k::Precision::f16>>());
        static const auto half_in = dev.buffer<plgpu::half>(kS * kHeads * kHd);
        static const auto half_out = dev.buffer<plgpu::half>(kS * kHeads * kHd);
        const k::AttentionShape shape{kS, kHeads, 8, kHd, /*ldv=*/8 * kHd, /*v_col0=*/0};
        rows.push_back({"flash attention, 384 tokens", 0.5 * 4 * kHeads * double(kS) * kS * kHd, true,
                        timed(dev,
                              [&, shape](Batch& b) {
                                  return b.dispatch(
                                      flash,
                                      k::flash_args<k::Precision::f16>(shape, half_out, half_in, half_in, half_in),
                                      Groups{std::size_t(kS / kQueries), kHeads, 1});
                              }),
                        10});
    }
    {  // what one launch costs when the kernel has nothing to do
        rows.push_back({"a launch (256 threads)", 0, false, ceiling(copy, 256), 1000});
    }

    for (const Row& r : rows) r.run(1);
    std::vector<std::vector<double>> times(rows.size());
    for (int round = 0; round < 7; ++round) {
        for (std::size_t i = 0; i < rows.size(); ++i) times[i].push_back(rows[i].run(rows[i].batch) / rows[i].batch);
    }
    const double bandwidth = rows[0].work / median(times[0]), peak = rows[1].work / median(times[1]);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const double t = median(times[i]), rate = rows[i].work / t;
        const std::string share = rows[i].work == 0 ? ""
                                  : rows[i].flops
                                      ? std::format("{:7.2f} TFLOPS {:4.0f}%", rate / 1e12, rate / peak * 100)
                                      : std::format("{:7.1f} GB/s   {:4.0f}%", rate / 1e9, rate / bandwidth * 100);
        std::println("{:<34} {} {}  [{:.0f}-{:.0f} µs]", rows[i].name, us(t), share,
                     *std::ranges::min_element(times[i]) * 1e6, *std::ranges::max_element(times[i]) * 1e6);
    }
}
