// A first GPU kernel: standardize each row of a matrix (mean 0, variance 1), and check the result against the CPU.
//
// To make it your own, change standardize(), its arguments in dispatch(), and the CPU version it's compared with.
#include <plgpu/tensor.hpp>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#ifdef __APPLE__
#include <plgpu/metal_runtime.hpp>
namespace gpu = plgpu::metal_runtime;
#else
#include <plgpu/opencl_runtime.hpp>
namespace gpu = plgpu::opencl_runtime;
#endif

// The kernel. x is [rows, n]; mean() is over a row. The build turns this into GPU code.
constexpr auto standardize(plgpu::tensor<2> x, plgpu::scalar eps) {
    auto centered = x - mean(x);
    return centered / sqrt(mean(centered * centered) + eps);
}

// The same in plain C++, one row at a time.
std::vector<float> standardize_on_cpu(const std::vector<float>& x, int rows, int n, float eps) {
    std::vector<float> y(x.size());
    for (int r = 0; r < rows; ++r) {
        const float* row = &x[r * n];
        double mean = 0, variance = 0;
        for (int i = 0; i < n; ++i) mean += row[i] / double(n);
        for (int i = 0; i < n; ++i) variance += (row[i] - mean) * (row[i] - mean) / n;
        for (int i = 0; i < n; ++i) y[r * n + i] = float((row[i] - mean) / std::sqrt(variance + eps));
    }
    return y;
}

int fail(const std::string& error) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return 1;
}

int main() {
    const int rows = 1000, n = 700;
    const float eps = 1e-6f;
    std::vector<float> x(rows * n);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(i * 7919 % 1000) / 100;

    auto device = gpu::Device::create();
    if (!device) return fail(device.error());
    auto kernel = device->load<plgpu::plan<standardize>>();
    if (!kernel) return fail(kernel.error());

    // Memory the GPU can read and write.
    auto input = device->buffer<float>(x.size());
    auto output = device->buffer<float>(x.size());
    device->upload(input, x);

    // The arguments are the function's parameters by name, plus `out` and the length of a row.
    auto done = device->dispatch(*kernel, {.out = output, .x = input, .eps = eps, .n = n},
                                 plgpu::plan_count<standardize>(rows, n));
    if (!done) return fail(done.error());

    const std::vector<float> got = device->download(output), want = standardize_on_cpu(x, rows, n, eps);
    float worst = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float difference = std::fabs(got[i] - want[i]);
        if (!(difference <= worst)) worst = difference;  // written so that a NaN counts
    }
    std::printf("%d values, largest difference from the CPU: %g\n", rows * n, worst);
    return worst < 1e-4f ? 0 : 1;
}
