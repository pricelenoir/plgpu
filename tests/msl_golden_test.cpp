// Golden tests: the MSL emitted for each kernel must match tests/golden/<kernel>.metal byte for byte, and the WGSL
// tests/golden/<kernel>.wgsl, the OpenCL C tests/golden/<kernel>.cl, and the CUDA tests/golden/<kernel>.cu.
// Any codegen change shows up here as a diff to review. If the change is intended, copy the new output (written
// into the build directory as <kernel>.actual.metal, PLGPU_ACTUAL_DIR) over the golden file.
//
// The goldens are read at *runtime* from the source tree (PLGPU_GOLDEN_DIR), not #embed-ed: with GNU Make 3.81's
// 1-second timestamps, a golden rewritten right after a build doesn't trigger a rebuild, and the test would silently
// compare against the old copy.
#include <plgpu/plgpu.hpp>

#include "../kernels/attention.hpp"
#include "../kernels/flash_attention.hpp"
#include "../kernels/gemm.hpp"
#include "../kernels/gemv.hpp"
#include "../kernels/prefill_block.hpp"
#include "../kernels/rms_norm.hpp"
#include "../kernels/rope.hpp"
#include "../kernels/scale_by.hpp"
#include "../kernels/silu_mul.hpp"
#include "../kernels/softmax.hpp"

#include <fstream>
#include <iterator>
#include <print>
#include <string>
#include <string_view>

namespace {

std::string read_golden(std::string_view kernel, std::string_view ext) {
    std::ifstream in(std::string(PLGPU_GOLDEN_DIR) + "/" + std::string(kernel) + std::string(ext), std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// ext: ".metal" for MSL goldens, ".wgsl" for WGSL goldens, ".cl" for OpenCL C, ".cu" for CUDA.
bool check(std::string_view kernel, std::string_view actual, std::string_view ext = ".metal") {
    const std::string golden = read_golden(kernel, ext);
    if (actual == golden) {
        std::println("ok   {}: emitted code matches tests/golden/{}{} ({} bytes)", kernel, kernel, ext, actual.size());
        return true;
    }
    const std::string out = std::string(PLGPU_ACTUAL_DIR) + "/" + std::string(kernel) + ".actual" + std::string(ext);
    std::ofstream(out) << actual;
    std::println("FAIL {}: emitted code differs from tests/golden/{}{}; actual output written to {}", kernel, kernel,
                 ext, out);
    std::println("---- actual ----\n{}---- golden ----\n{}", actual, golden);
    return false;
}

// An argument struct templated on a type: its name in the signature spells type arguments as `x`.
template <class T>
struct TypedArgs {
    plgpu::in<T> x;
    plgpu::out<T> y;
};
constexpr void copy_typed(plgpu::ctx& t, const TypedArgs<float>& p) {
    const auto i = t.global_id();
    t.store(p.y, i, t.load(p.x, i));
}

}  // namespace

int main() {
    bool ok = true;
    {
        const std::string_view msl = plgpu::compile<plgpu::metal, copy_typed>();
        const bool named = msl.find("copy_typed(plgpu::ctx&, const TypedArgs_x&)") != std::string_view::npos;
        std::println("{} type-templated argument struct", named ? "ok  " : "FAIL");
        ok &= named;
    }
    ok &= check("silu_mul", plgpu::compile<plgpu::metal, plgpu_kernels::silu_mul>());
    ok &= check("scale_by", plgpu::compile<plgpu::metal, plgpu_kernels::scale_by>());
    ok &= check("rms_norm", plgpu::compile<plgpu::metal, plgpu_kernels::rms_norm>());
    ok &= check("softmax", plgpu::compile<plgpu::metal, plgpu_kernels::softmax>());
    using plgpu_kernels::Format;
    ok &= check("gemv_q4", plgpu::compile<plgpu::metal, plgpu_kernels::gemv<Format::q4>>());
    ok &= check("gemm_32_32_32_128", plgpu::compile<plgpu::metal, plgpu_kernels::gemm<32, 32, 32, 128>>());
    ok &= check("rope", plgpu::compile<plgpu::metal, plgpu_kernels::rope>());
    ok &= check("attention_scores", plgpu::compile<plgpu::metal, plgpu_kernels::attention_scores>());
    // Flash attention on the register path (no threadgroup round trips for the scores or p).
    ok &= check("flash_attention_regs", plgpu::compile<plgpu::metal, plgpu_kernels::flash_attention>());
    // WGSL: the same kernels through the second emitter.
    ok &= check("silu_mul", plgpu::compile<plgpu::wgsl, plgpu_kernels::silu_mul>(), ".wgsl");
    ok &= check("rms_norm", plgpu::compile<plgpu::wgsl, plgpu_kernels::rms_norm>(), ".wgsl");
    ok &= check("gemv_q4", plgpu::compile<plgpu::wgsl, plgpu_kernels::gemv<Format::q4>>(), ".wgsl");
    ok &= check("gemm_32_32_32_128", plgpu::compile<plgpu::wgsl, plgpu_kernels::gemm<32, 32, 32, 128>>(), ".wgsl");
    // Vector staging (4 columns per thread; gemm_32_32_32_128 has 2, so it keeps scalar staging). A is a plain block, W
    // a transposed one.
    ok &= check("gemm_wt_64_64_16_256_f32",
                plgpu::compile<plgpu::wgsl, plgpu_kernels::gemm_wt<64, 64, 16, 256, plgpu_kernels::Precision::f32>>(),
                ".wgsl");
    // Flash attention through WGSL's rows layout, in WebGPU's configuration.
    ok &=
        check("flash_attention_webgpu", plgpu::compile<plgpu::wgsl, plgpu_kernels::flash_attention_webgpu>(), ".wgsl");
    // The subgroups variant of a reduction kernel (same body, different reduction helpers and signature). The _aligned
    // WGSL module of a narrow-type vector kernel (whole-word loads per chunk).
    ok &= check("gemv_q4_aligned", plgpu::compile_wgsl_aligned<plgpu_kernels::gemv<Format::q4>>(false), ".wgsl");
    ok &= check("rms_norm_subgroups", plgpu::compile<plgpu::wgsl_subgroups, plgpu_kernels::rms_norm>(), ".wgsl");
    // OpenCL C: a reduction helper with its local array passed in, and vec4 staging's components.
    ok &= check("rms_norm", plgpu::compile<plgpu::opencl, plgpu_kernels::rms_norm>(), ".cl");
    ok &= check("gemm_64_64_32_256", plgpu::compile<plgpu::opencl, plgpu_kernels::gemm<64, 64, 32, 256>>(), ".cl");
    // CUDA: the warp-shuffle reduction helper, __shared__ arrays and make_float4 staging.
    ok &= check("rms_norm", plgpu::compile<plgpu::cuda, plgpu_kernels::rms_norm>(), ".cu");
    ok &= check("gemm_64_64_32_256", plgpu::compile<plgpu::cuda, plgpu_kernels::gemm<64, 64, 32, 256>>(), ".cu");
    ok &= check("gemm_wt_64_64_16_128_f16",  // tensor cores
                plgpu::compile<plgpu::cuda, plgpu_kernels::gemm_wt<64, 64, 16, 128, plgpu_kernels::Precision::f16>>(),
                ".cu");
    ok &= check("flash_attention_block_16_32_128_256_f16_f16",  // tensor cores with tiles in the rows layout
                plgpu::compile<plgpu::cuda,
                               plgpu_kernels::flash_attention_block<16, 32, 128, 256, plgpu_kernels::Precision::f16,
                                                                    plgpu_kernels::Precision::f16>>(),
                ".cu");
    ok &= check("gemm_stored_q4_64_128_32_256_f16",  // tensor cores with a computed block
                plgpu::compile<plgpu::cuda, plgpu_kernels::gemm_stored<plgpu_kernels::Format::q4, 64, 128, 32, 256,
                                                                       plgpu_kernels::Precision::f16>>(),
                ".cu");
    return ok ? 0 : 1;
}
