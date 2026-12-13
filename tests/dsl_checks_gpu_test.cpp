// The DSL's safety checks on the GPU:
//   - checked mode: a correct kernel reports nothing and computes the same output; an unmasked tail store reports the
//     out-of-bounds write, from dispatch() and from a batch's wait(); a checked GEMM exercises store_block's check: in
//     bounds, then with c one row short;
//   - require: n = 5000 into a 4096-long tile fails at dispatch with the message;
//   - plgpu::named: the emitted MSL and WGSL spell named locals `name_N`;
//   - a carry returned unchanged, and two carries swapped, are copied before the yields.
#include "gpu_test.hpp"
#include "row_kernels_harness.hpp"

#include <plgpu/metal_runtime.hpp>

#include "../kernels/decode.hpp"
#include "../kernels/gemm.hpp"
#include "../kernels/layer_norm.hpp"

#include <print>
#include <string>
#include <string_view>
#include <tuple>

namespace {

namespace mr = plgpu::metal_runtime;
namespace k = plgpu_kernels;
using namespace plgpu_test;

// layer_norm_row with the store mask forgotten.
constexpr void unmasked_store(plgpu::program<1024>& t, const k::LayerNormArgs& p) {
    auto base = t.program_id() * p.n;
    auto idx = t.arange<4096>();
    auto in_row = idx < p.n;
    auto x = t.load(p.x, base + idx, in_row, 0.0f);
    auto mean = plgpu::sum(x) / p.n;
    auto d = plgpu::where(in_row, x - mean, 0.0f);
    t.store(p.y, base + idx, d * plgpu::rsqrt(plgpu::sum(d * d) / p.n + p.eps));
}

struct SwapArgs {
    plgpu::out<float> y;
    plgpu::uniform<int> n;
};
// a, b = 1, 2; n times: a, b = b, a; plus a carry returned unchanged. y = a + 10 * c.
constexpr void swap_carries(plgpu::program<32>& t, const SwapArgs& p) {
    auto [a, b, c] =
        t.for_range(0, p.n, 1, std::tuple{t.full<float, 32>(1), t.full<float, 32>(2), t.full<float, 32>(3)},
                    [&](auto, auto a, auto b, auto c) { return std::tuple{b, a, c}; });
    t.store(p.y, t.arange<32>(), a + 10.0f * c);
}

// require() conditions are evaluated with C++'s conversions: n - 1 is int, and comparing it with an unsigned
// converts it to unsigned, so n = 0 gives 4294967295 < m, false.
struct ReqArgs {
    plgpu::out<float> y;
    plgpu::uniform<int> n;
    plgpu::uniform<unsigned> m;
};
constexpr void unsigned_require(plgpu::program<32>& t, const ReqArgs& p) {
    t.require(p.n - 1 < p.m, "n - 1 < m");
    t.require((p.n << 30) >= 0, "n << 30 >= 0 (int wraps)");
    t.store(p.y, t.arange<32>(), 1.0f);
}

bool contains(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }

}  // namespace

int main() {
    const auto dev = unwrap(mr::Device::create(), "Metal device");
    bool ok = true;
    constexpr int kRows = 8, kN = 1000;
    auto x = dev.buffer<float>(std::size_t{kRows} * kN), y = dev.buffer<float>(std::size_t{kRows} * kN);
    auto w = dev.buffer<float>(kN), b = dev.buffer<float>(kN);
    fill_uniform(x.span(), -3.0f, 3.0f, 1);
    fill_uniform(w.span(), 0.5f, 1.5f, 2);
    fill_uniform(b.span(), -0.5f, 0.5f, 3);
    const k::LayerNormArgs args{.y = y, .x = x, .weight = w, .bias = b, .n = kN, .eps = 1e-5f};

    // Checked mode, correct kernel: no fault, the reference's output.
    auto checked = dev.load_checked<k::layer_norm_row>();
    if (!checked) return report(false, "load_checked<layer_norm_row>: " + checked.error()), 1;
    auto r = dev.dispatch(*checked, args, kRows);
    ok &= report(r.has_value(), "checked layer_norm_row: no fault" + (r ? std::string() : ": " + r.error()));
    const double err = max_scaled_error(y.span(), layer_norm_reference(x.span(), w.span(), b.span(), kRows, kN, 1e-5f));
    ok &= report(err <= 1e-5, std::format("checked layer_norm_row: scaled err {:.2e}", err));

    // Checked mode, forgotten store mask: the last row's tail writes past the end of y.
    auto bad = dev.load_checked<unmasked_store>();
    if (!bad) return report(false, "load_checked<unmasked_store>: " + bad.error()), 1;
    r = dev.dispatch(*bad, args, kRows);
    ok &= report(!r && r.error() == "unmasked_store: out-of-bounds write to `y`",
                 "unmasked_store under checked mode: " + (r ? std::string("no error") : r.error()));
    {  // the same from a batch: reported by wait()
        auto batch = dev.batch();
        auto d = batch.dispatch(*bad, args, kRows);
        auto done = batch.run();
        ok &= report(d.has_value() && !done && contains(done.error(), "out-of-bounds write to `y`"),
                     "unmasked_store in a batch: " + (done ? std::string("no error") : done.error()));
    }
    {  // the Kernel object dies before wait(): the batch keeps its own reference to the fault word
        auto batch = dev.batch();
        {
            auto doomed = dev.load_checked<unmasked_store>();
            if (!doomed || !batch.dispatch(*doomed, args, kRows)) return report(false, "doomed kernel"), 1;
        }
        auto done = batch.run();
        ok &= report(!done && contains(done.error(), "out-of-bounds write to `y`"),
                     "unmasked_store in a batch, kernel destroyed before wait: " +
                         (done ? std::string("no error") : done.error()));
    }
    r = dev.dispatch(*checked, args, kRows);  // the fault word was cleared
    ok &= report(r.has_value(), "checked layer_norm_row again after a faulting kernel: no fault");

    {  // store_block under checked mode: a 64x64 GEMM, then the same with c one row short
        constexpr int kM = 64;
        auto gemm = dev.load_checked<k::gemm<32, 32, 32, 128>>();
        if (!gemm) return report(false, "load_checked<gemm>: " + gemm.error()), 1;
        auto a = dev.buffer<float>(kM * kM), bm = dev.buffer<float>(kM * kM), c = dev.buffer<float>(kM * kM);
        auto short_c = dev.buffer<float>(kM * (kM - 1));
        fill_uniform(a.span(), -1.0f, 1.0f, 4);
        fill_uniform(bm.span(), -1.0f, 1.0f, 5);
        const mr::Device::Groups grid{kM / 32, kM / 32, 1};
        auto g = dev.dispatch(*gemm, {.c = c, .a = a, .b = bm, .m = kM, .n = kM, .k = kM}, grid);
        const double err = gemm_error(c.span(), a.span(), bm.span(), kM, kM, kM);
        ok &= report(g.has_value() && err <= 1e-5,
                     std::format("checked gemm in bounds: no fault, normalized error {:.1e}", err));
        g = dev.dispatch(*gemm, {.c = short_c, .a = a, .b = bm, .m = kM, .n = kM, .k = kM}, grid);
        ok &= report(!g && contains(g.error(), "out-of-bounds write to `c`"),
                     "checked gemm, c one row short: " + (g ? std::string("no error") : g.error()));
        auto short_a = dev.buffer<float>(kM * (kM - 1));  // load_block reads past it (staging copies)
        g = dev.dispatch(*gemm, {.c = c, .a = short_a, .b = bm, .m = kM, .n = kM, .k = kM}, grid);
        ok &= report(!g && g.error() == "gemm_32_32_32_128: out-of-bounds read of `a`",
                     "checked gemm, a one row short: " + (g ? std::string("no error") : g.error()));
    }

    // require: n = 5000 into the 4096-long tile.
    auto row = dev.load<k::layer_norm_row>();
    if (!row) return report(false, "load<layer_norm_row>: " + row.error()), 1;
    const k::LayerNormArgs long_rows{.y = y, .x = x, .weight = w, .bias = b, .n = 5000, .eps = 1e-5f};
    r = dev.dispatch(*row, long_rows, 1);
    ok &= report(!r && r.error() == "layer_norm_row: requires n <= 4096 (the row is one tile)",
                 "n = 5000 rejected at dispatch: " + (r ? std::string("no error") : r.error()));
    ok &= report(dev.dispatch(*row, args, kRows).has_value(), "layer_norm_row n=1000 passes its require()");

    // require() with C++'s int/unsigned rules (host-only: no dispatch needed)
    ok &=
        report(plgpu::check_requirements<unsigned_require>({.n = 0, .m = 5u}) == "unsigned_require: requires n - 1 < m",
               "require: (0 - 1) < 5u is false, as in C++");
    ok &=
        report(plgpu::check_requirements<unsigned_require>({.n = 1, .m = 5u}).empty(), "require: n = 1, m = 5 passes");
    ok &= report(plgpu::check_requirements<unsigned_require>({.n = 2, .m = 5u}) ==
                     "unsigned_require: requires n << 30 >= 0 (int wraps)",
                 "require: 2 << 30 wraps negative, as in C++");

    // A decode step past the end of the KV cache: the transposed cache would wrap into the next dimension's row.
    const auto append_at = [](int pos) {
        return plgpu::check_requirements<k::decode_append<64>>({.pos = pos, .k_col = 0, .kv_dim = 64, .max_len = 8});
    };
    ok &= report(append_at(7).empty() && append_at(8) ==
                                             "decode_append_64_f32: requires pos < max_len (the KV cache is "
                                             "full)",
                 "decode_append: the last cache position is accepted, the one after it rejected");

    // plgpu::named
    constexpr std::string_view msl = plgpu::compile<plgpu::metal, k::layer_norm_row>();
    constexpr std::string_view wgsl = plgpu::compile<plgpu::wgsl, k::layer_norm_row>();
    ok &=
        report(contains(msl, "const float mean_") && contains(msl, "rstd_"), "MSL spells named locals mean_N, rstd_N");
    ok &= report(contains(wgsl, "let mean_") && contains(wgsl, "rstd_"), "WGSL spells named locals mean_N, rstd_N");
    ok &= report(!contains(msl, "4096 (the row"), "require() leaves no trace in the MSL");

    // Carries returned unchanged and swapped.
    auto swap = dev.load<swap_carries>();
    if (!swap) return report(false, "load<swap_carries>: " + swap.error()), 1;
    auto out = dev.buffer<float>(32);
    for (int n : {0, 1, 2, 5}) {
        if (!dev.dispatch(*swap, {.y = out, .n = n}, 1)) return report(false, "swap_carries dispatch"), 1;
        const float want = (n % 2 ? 2.0f : 1.0f) + 30.0f;
        ok &= report(out.span()[0] == want && out.span()[31] == want,
                     std::format("swap_carries n={}: {} (want {})", n, out.span()[0], want));
    }

    return finish(ok);
}
