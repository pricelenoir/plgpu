// A comparison isn't a result: where() makes numbers of it.
#include <plgpu/tensor.hpp>

constexpr auto f(plgpu::tensor<2> x) { return x > 0; }

int main() { return *plgpu::compile<plgpu::metal, plgpu::plan<f>>(); }
