// Find the fastest gemm (kernels/gemm.hpp) for this GPU among the versions CMakeLists.txt lists, and write its name to
// a header:
//
//   cmake --build --preset default --target tune_gemm
//   build/default/tune_gemm tuned.hpp
//
// A program that includes kernels/gemm.hpp and then tuned.hpp can load it with device.load<tuned::gemm>().
#include <plgpu/metal_runtime.hpp>
#include <plgpu/tune.hpp>

#include "../../kernels/gemm.hpp"

#include <print>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::println(stderr, "usage: tune_gemm <header to write>");
        return 2;
    }
    using Device = plgpu::metal_runtime::Device;
    const auto device = Device::create();
    if (!device) {
        std::println(stderr, "{}", device.error());
        return 1;
    }
    // C = A B at the size to tune for.
    constexpr std::size_t m = 256, n = 2048, k = 1024;
    const auto a = device->buffer<float>(m * k), b = device->buffer<float>(k * n), c = device->buffer<float>(m * n);
    const auto result =
        plgpu::tune<PLGPU_TUNE_VARIANTS>(*device, {.c = c, .a = a, .b = b, .m = m, .n = n, .k = k}, []<auto K> {
            return Device::Groups{n / plgpu::template_argument<K>(1), m / plgpu::template_argument<K>(0), 1};
        });
    if (!result) {
        std::println(stderr, "{}", result.error());
        return 1;
    }
    std::print("{}", result->report());
    if (const auto e = plgpu::write_tuned(argv[1], device->name(), {{"gemm", *result}}); !e) {
        std::println(stderr, "{}", e.error());
        return 1;
    }
}
