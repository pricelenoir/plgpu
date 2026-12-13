# plgpu

Write GPU kernels once in standard C++26. Your C++ build turns them into Metal, WebGPU (WGSL), OpenCL C or CUDA source
and stores it in your binary.

plgpu is header-only. It calls your kernel at compile time with tracer objects that record each operation, then prints
the recorded graph as shader source. C++26 reflection reads the argument struct to generate the shader's parameters and
the host-side bindings.

## Example

```cpp
#include <plgpu/metal_runtime.hpp>

struct SiluMulArgs {
    plgpu::out<float> act;     // [n, inter]
    plgpu::in<float> gate_up;  // [n, 2 * inter]
    plgpu::uniform<int> n;
    plgpu::uniform<int> inter;
};

constexpr void silu_mul(plgpu::ctx& t, const SiluMulArgs& p) {
    auto i = t.global_id();
    auto r = i / p.inter, j = i % p.inter;
    auto g = t.load(p.gate_up, r * 2 * p.inter + j);
    auto u = t.load(p.gate_up, r * 2 * p.inter + p.inter + j);
    t.store(p.act, i, g / (1.0f + plgpu::exp(-g)) * u);
}

int main() {
    const int n = 4, inter = 3072;
    auto dev = plgpu::metal_runtime::Device::create();
    if (!dev) return 1;
    auto act = dev->buffer<float>(n * inter);
    auto gate_up = dev->buffer<float>(2 * n * inter);
    auto kernel = dev->load<silu_mul>();
    if (!kernel) return 1;
    auto done = dev->dispatch(*kernel, {.act = act, .gate_up = gate_up, .n = n, .inter = inter}, n * inter);
    return done ? 0 : 1;
}
```

To get the generated source as a string:

```cpp
constexpr const char* msl = plgpu::compile<plgpu::metal, silu_mul>();  // or wgsl, opencl, cuda
```

Kernels can also work on tiles, with reductions, loops, sorts and matrix products. See [`kernels/`](kernels/) for
softmax, RMSNorm, GEMV, GEMM, attention and more.

## Build

You need GCC 16 or later and CMake 3.28. The runtimes and GPU tests need macOS 15 or later on Apple silicon.

```sh
brew install gcc cmake
tools/fetch_wgpu_native.sh  # WebGPU runtime; also needed for the Qwen3 example
cmake --preset default
cmake --build --preset default
ctest --preset default
```

To use plgpu in your own project, add `include/` to the include path and compile with `-std=c++26 -freflection`. With
CMake, link `plgpu_metal`, `plgpu_webgpu` or `plgpu_opencl` to get a runtime too.

## Run Qwen3-0.6B

```sh
mkdir -p third_party/qwen3-0.6b
for f in tokenizer.json model.safetensors; do
  curl -L -o third_party/qwen3-0.6b/$f https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/$f
done
./build/default/qwen3 third_party/qwen3-0.6b "What is the capital of France?"
```

`--format` is `q4`, `q8` (the default) or `bf16`, from smallest to most accurate. `q4` is the fastest, but 4 bits are too
coarse for a model this small: expect wrong answers and repeated text. `--backend` is `metal` (the default), `webgpu` or
`opencl`.

## Status

The Metal, WebGPU and OpenCL backends are tested on an M1 Pro. The CUDA output is tested on a CPU emulator and hasn't
run on NVIDIA hardware, and there is no CUDA runtime yet.

## License

MIT. See [LICENSE](LICENSE).
