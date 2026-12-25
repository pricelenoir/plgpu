# plgpu

Write GPU kernels once in standard C++26. Your C++ build turns them into Metal, WebGPU (WGSL), OpenCL C or CUDA source
and stores it in your binary.

plgpu is header-only. It calls your kernel at compile time with tracer objects that record each operation, then prints
the recorded graph as shader source. C++26 reflection reads the argument struct to generate the shader's parameters and
the host-side bindings.

[**Try it in Compiler Explorer**](https://godbolt.org/clientstate/eyJzZXNzaW9ucyI6W3siaWQiOjEsImxhbmd1YWdlIjoiYysrIiwic291cmNlIjoiLy8gQSBHUFUga2VybmVsIGluIHN0YW5kYXJkIEMrKywgdHVybmVkIGludG8gc2hhZGVyIHNvdXJjZSB3aGlsZSB0aGlzIGZpbGUgY29tcGlsZXMuXG4vLyAtRFNIQURFUj1tZXRhbCwgd2dzbCwgb3BlbmNsIG9yIGN1ZGEgcGlja3MgdGhlIGxhbmd1YWdlLlxuI2luY2x1ZGUgPGh0dHBzOi8vcmF3LmdpdGh1YnVzZXJjb250ZW50LmNvbS9wcmljZWxlbm9pci9wbGdwdS9tYWluL3NpbmdsZV9pbmNsdWRlL3BsZ3B1LmhwcD5cblxuI2luY2x1ZGUgPGNzdGRpbz5cblxuc3RydWN0IFJtc05vcm1BcmdzIHtcbiAgICBwbGdwdTo6b3V0PGZsb2F0PiB5OyAgLy8gW3Jvd3MsIG5dXG4gICAgcGxncHU6OmluPGZsb2F0PiB4O1xuICAgIHBsZ3B1Ojp1bmlmb3JtPGludD4gbjtcbn07XG5cbi8vIE9uZSBwcm9ncmFtICgyNTYgR1BVIHRocmVhZHMpIHBlciByb3c6IHkgPSB4IC8gc3FydChtZWFuKHggKiB4KSkuXG5jb25zdGV4cHIgdm9pZCBybXNfbm9ybShwbGdwdTo6cHJvZ3JhbTwyNTY%2BJiB0LCBjb25zdCBSbXNOb3JtQXJncyYgcCkge1xuICAgIHQucmVxdWlyZShwLm4gPD0gMTAyNCwgXCJhIHJvdyBpcyBhdCBtb3N0IDEwMjQgbG9uZ1wiKTtcbiAgICBhdXRvIGNvbCA9IHQuYXJhbmdlPDEwMjQ%2BKCk7ICAvLyBzcHJlYWQgb3ZlciB0aGUgdGhyZWFkcywgNCBlYWNoXG4gICAgYXV0byBpbl9yb3cgPSBjb2wgPCBwLm47XG4gICAgYXV0byB4ID0gdC5sb2FkKHAueCwgdC5wcm9ncmFtX2lkKCkgKiBwLm4gKyBjb2wsIGluX3JvdywgMC4wZik7XG4gICAgYXV0byBzY2FsZSA9IHBsZ3B1OjpuYW1lZChcInNjYWxlXCIsIHBsZ3B1Ojpyc3FydChwbGdwdTo6c3VtKHggKiB4KSAvIHBsZ3B1OjpjYXN0PGZsb2F0PihwLm4pKSk7XG4gICAgdC5zdG9yZShwLnksIHQucHJvZ3JhbV9pZCgpICogcC5uICsgY29sLCB4ICogc2NhbGUsIGluX3Jvdyk7XG4gICAgLy8gTWlzdGFrZXMgYXJlIGNvbXBpbGUgZXJyb3JzLiBUcnkgbWF4KHgpIGluc3RlYWQgb2Ygc3VtKHggKiB4KTogdGhlIGxhbmVzIHBhc3QgdGhlIHJvdydzIGVuZCBob2xkIDAsIG5vdCAtaW5maW5pdHkuXG59XG5cbmludCBtYWluKCkgeyBzdGQ6OnB1dHMocGxncHU6OmNvbXBpbGU8cGxncHU6OlNIQURFUiwgcm1zX25vcm0%2BKCkpOyB9XG4iLCJjb21waWxlcnMiOltdLCJleGVjdXRvcnMiOlt7ImFyZ3VtZW50cyI6IiIsImFyZ3VtZW50c1Zpc2libGUiOmZhbHNlLCJjb21waWxlciI6eyJpZCI6ImcxNjIiLCJsaWJzIjpbXSwib3B0aW9ucyI6Ii1zdGQ9YysrMjYgLWZyZWZsZWN0aW9uIC1EU0hBREVSPW1ldGFsIn0sImNvbXBpbGVyRmxhZ3NWaXNpYmxlIjp0cnVlLCJjb21waWxlck91dHB1dFZpc2libGUiOnRydWUsImNvbXBpbGVyVmlzaWJsZSI6ZmFsc2UsInN0ZGluIjoiIiwic3RkaW5WaXNpYmxlIjpmYWxzZSwid3JhcCI6ZmFsc2V9LHsiYXJndW1lbnRzIjoiIiwiYXJndW1lbnRzVmlzaWJsZSI6ZmFsc2UsImNvbXBpbGVyIjp7ImlkIjoiZzE2MiIsImxpYnMiOltdLCJvcHRpb25zIjoiLXN0ZD1jKysyNiAtZnJlZmxlY3Rpb24gLURTSEFERVI9d2dzbCJ9LCJjb21waWxlckZsYWdzVmlzaWJsZSI6dHJ1ZSwiY29tcGlsZXJPdXRwdXRWaXNpYmxlIjp0cnVlLCJjb21waWxlclZpc2libGUiOmZhbHNlLCJzdGRpbiI6IiIsInN0ZGluVmlzaWJsZSI6ZmFsc2UsIndyYXAiOmZhbHNlfSx7ImFyZ3VtZW50cyI6IiIsImFyZ3VtZW50c1Zpc2libGUiOmZhbHNlLCJjb21waWxlciI6eyJpZCI6ImcxNjIiLCJsaWJzIjpbXSwib3B0aW9ucyI6Ii1zdGQ9YysrMjYgLWZyZWZsZWN0aW9uIC1EU0hBREVSPW9wZW5jbCJ9LCJjb21waWxlckZsYWdzVmlzaWJsZSI6dHJ1ZSwiY29tcGlsZXJPdXRwdXRWaXNpYmxlIjp0cnVlLCJjb21waWxlclZpc2libGUiOmZhbHNlLCJzdGRpbiI6IiIsInN0ZGluVmlzaWJsZSI6ZmFsc2UsIndyYXAiOmZhbHNlfSx7ImFyZ3VtZW50cyI6IiIsImFyZ3VtZW50c1Zpc2libGUiOmZhbHNlLCJjb21waWxlciI6eyJpZCI6ImcxNjIiLCJsaWJzIjpbXSwib3B0aW9ucyI6Ii1zdGQ9YysrMjYgLWZyZWZsZWN0aW9uIC1EU0hBREVSPWN1ZGEifSwiY29tcGlsZXJGbGFnc1Zpc2libGUiOnRydWUsImNvbXBpbGVyT3V0cHV0VmlzaWJsZSI6dHJ1ZSwiY29tcGlsZXJWaXNpYmxlIjpmYWxzZSwic3RkaW4iOiIiLCJzdGRpblZpc2libGUiOmZhbHNlLCJ3cmFwIjpmYWxzZX1dfV19): one kernel, and its
Metal, WGSL, OpenCL and CUDA source.

## Your first kernel

You need GCC 16 or later and CMake 3.28 or later (`brew install gcc cmake` on macOS). On Linux you also need your GPU's
OpenCL driver and the OpenCL headers and loader (`ocl-icd-opencl-dev` on Debian and Ubuntu).

```sh
git clone https://github.com/pricelenoir/plgpu
cd plgpu/examples/first_kernel
cmake -B build -DCMAKE_CXX_COMPILER=g++-16
cmake --build build
build/first_kernel
```

The example standardizes the rows of a matrix on the GPU, on Metal on a Mac and OpenCL elsewhere, and prints the largest
difference from the same math on the CPU. Its kernel is only the formula, and the build decides how to run it:

```cpp
#include <plgpu/tensor.hpp>

constexpr auto standardize(plgpu::tensor<2> x, plgpu::scalar eps) {  // x is [rows, n]
    auto centered = x - mean(x);                                     // mean, sum, max and min are over a row
    return centered / sqrt(mean(centered * centered) + eps);
}
```

Change the formula in [`main.cpp`](examples/first_kernel/main.cpp) to make it your own, or copy the folder and point its
`CMakeLists.txt` at plgpu. `matmul(x, w)` multiplies by a weight matrix, and the math around it runs in the same kernel:

```cpp
constexpr auto project(plgpu::tensor<2> x, plgpu::tensor<2> w, plgpu::tensor<1> bias) {
    return max(matmul(x, w) + bias, 0);  // x [m, k], w [n, k], bias [n]
}
```

A function can have one `matmul`, or reductions over rows, and works on floats. [`tensor.hpp`](include/plgpu/tensor.hpp)
lists the operations and shows how to dispatch a `matmul`.

## Write a kernel by hand

For control over threads, memory and loops, write the kernel itself:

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

The kernel runs once, at compile time, and becomes this MSL in the binary (each `auto` in the kernel is a node in a
graph, not a number):

```metal
// Generated by plgpu from silu_mul(plgpu::ctx&, const SiluMulArgs&). Edit the C++ kernel, not this file.
#include <metal_stdlib>
using namespace metal;

kernel void silu_mul(device float* act [[buffer(0)]],
                     device const float* gate_up [[buffer(1)]],
                     constant int& n [[buffer(2)]],
                     constant int& inter [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
  const uint v0 = gid / inter;
  const uint v1 = gid % inter;
  const uint v2 = v0 * 2;
  const uint v3 = v2 * inter;
  const uint v4 = v3 + v1;
  const float v5 = gate_up[v4];
  const uint v6 = v0 * 2;
  const uint v7 = v6 * inter;
  const uint v8 = v7 + inter;
  const uint v9 = v8 + v1;
  const float v10 = gate_up[v9];
  const float v11 = -v5;
  const float v12 = exp(v11);
  const float v13 = 1.0f + v12;
  const float v14 = v5 / v13;
  const float v15 = v14 * v10;
  act[gid] = v15;
}
```

To get the generated source as a string:

```cpp
constexpr const char* msl = plgpu::compile<plgpu::metal, silu_mul>();  // or wgsl, opencl, cuda
```

Kernels can also work on tiles, with reductions, loops, sorts and matrix products. See [`kernels/`](kernels/) for
softmax, RMSNorm, GEMV, GEMM, attention and more.

## Backends

| Backend | Host runtime | Platform |
|---|---|---|
| Metal | `plgpu/metal_runtime.hpp` | macOS 15 or later, Apple silicon |
| WebGPU | `plgpu/webgpu_runtime.hpp` | macOS 15 or later, Apple silicon |
| OpenCL 1.2 | `plgpu/opencl_runtime.hpp` | macOS; Linux with an NVIDIA GPU |
| CUDA | `plgpu/cuda_runtime.hpp` | Linux with an NVIDIA GPU |

On CUDA, matrix products of half-precision blocks need compute capability 7.5 (Turing) or newer.

## Build

You need GCC 16 or later and CMake 3.28 or later. The CUDA runtime also needs the CUDA Toolkit, which CMake looks for in
`CUDA_PATH` and `/usr/local/cuda`.

```sh
brew install gcc cmake      # macOS
tools/fetch_wgpu_native.sh  # macOS, optional: the WebGPU runtime
cmake --preset default
cmake --build --preset default
ctest --preset default
```

CMake builds the runtimes it finds, and the tests for them. `tools/fuzz/run.sh` compares random kernels on every backend
with the same code run as plain C++.

## Use it in your project

```sh
cmake --install build/default --prefix ~/.local
```

```cmake
find_package(plgpu REQUIRED)
target_link_libraries(app PRIVATE plgpu::plgpu)  # on macOS, plgpu::metal or plgpu::opencl adds a runtime
```

With `add_subdirectory(plgpu)`, link `plgpu_metal`, `plgpu_webgpu`, `plgpu_opencl` or `plgpu_cuda` for a runtime. Without
CMake, add `include/` to the include path and compile with `-std=c++26 -freflection`. To only generate shader source,
[`single_include/plgpu.hpp`](single_include/plgpu.hpp) is the whole library in one file.

## Tune a kernel

The fastest block sizes and thread counts differ between GPUs. If a kernel takes them as template parameters, a small
program can time the versions you list and write the fastest one's name to a header:

```cmake
plgpu_add_tuner(tune_gemm tune_gemm.cpp
                VARIANTS "my::gemm<64, 64, 16, 256>" "my::gemm<32, 32, 32, 128>"  # the default first
                LIBRARIES plgpu::metal)
```

```sh
cmake --build build --target tune_gemm
build/tune_gemm tuned.hpp
```

Your app includes `tuned.hpp` and loads `tuned::gemm`. [`examples/tune_gemm/`](examples/tune_gemm/tune_gemm.cpp) is a
complete tuner.

## Run a language model

[`examples/llm/`](examples/llm/llm.cpp) generates text with Qwen3 (0.6B, 4B or 8B) or Llama 3.2 1B, from Hugging Face's
files:

```sh
mkdir -p third_party/qwen3-0.6b
for f in tokenizer.json model.safetensors; do
  curl -L -o third_party/qwen3-0.6b/$f https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/$f
done
./build/default/llm third_party/qwen3-0.6b "What is the capital of France?"
```

For [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) (8 GB) or [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (16 GB),
download `tokenizer.json` and all the `.safetensors` files, and run it with `--format q4`, which takes about 2.5 or 5 GB of
memory plus the context.

Llama needs the same two files from
[meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct), after accepting its license
there.

Leave out the question to have a conversation: `llm` then reads one message per line.

| Option | Values |
|---|---|
| `--format` | `q4`, `q8` (default) or `bf16`: smaller and faster to more accurate. |
| `--backend` | `metal`, `cuda`, `webgpu` or `opencl`. The default is the first one in your build. |
| `--cache` | Keeps the converted weights in the model's folder, so later runs with `--cache` start in seconds. |
| `--context` | How many tokens a conversation can hold (default 4096). |
| `--temperature` | 0 (default) always takes the likeliest token; 0.7 is usual for varied text. Also `--top-k`, `--top-p` and `--seed`. |

### From its math

A whole model can be written as math on tensors. The compiler decides what to compute together, what to store and in which
kernels. This is a complete model, and the program around it:

```cpp
#include <plgpu/metal_runtime.hpp>
#include <plgpu/model.hpp>
using namespace plgpu::model;

struct Tiny {
    static constexpr int kLayers = 4;
    static constexpr tensor logits(Source& from, tensor tokens) {
        tensor table = from.weight({32000, 512}, "embed.weight");
        tensor x = gather(table, tokens);
        for (from.layer = 0; from.layer < from.layers; ++from.layer) {  // # in a name is the layer
            tensor up = silu(matmul(x, from.weight({2048, 512}, "layers.#.up.weight")));
            x = x + matmul(up, from.weight({512, 2048}, "layers.#.down.weight"));
        }
        return matmul(last(x), table);
    }
};

auto device = plgpu::metal_runtime::Device::create();
auto model = Model<Tiny, Format::q4, plgpu::metal_runtime::Device>::load(*device, read_weight, 4096);
auto answer = model->generate(prompt, 100);
```

`read_weight(name, shape)` takes a `std::string` and a `std::vector<std::size_t>` and returns the weight's values, as a
`std::expected<std::vector<float>, std::string>`. [`examples/llm/models.hpp`](examples/llm/models.hpp) has
Qwen3, Llama 3.2, GPT-2 and Gemma 3, with attention and KV caches, and
[`examples/llm/from_math.cpp`](examples/llm/from_math.cpp) is a whole program:

```sh
./build/default/llm_from_math third_party/qwen3-0.6b "Why is the sky blue?"
```

If two shapes don't fit, the build says which:
`plgpu: matmul(x, w): x is [rows, k] and w is [n, k], with the same k. Here: [rows, 256] and [64, 512]`.

### In a browser

`web_export` writes Qwen3-0.6B's WGSL, dispatches and q4 weights to a folder, and [`examples/web/`](examples/web/) runs them in
a page, with no C++ in it:

```sh
mkdir -p site && cp examples/web/*.html examples/web/*.js site/
./build/default/web_export third_party/qwen3-0.6b site/model
python3 -m http.server -d site 8000  # then open http://localhost:8000 in Chrome
```

## License

MIT. See [LICENSE](LICENSE).
