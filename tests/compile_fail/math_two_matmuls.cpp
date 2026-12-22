// The second product would need the first one stored in between.
#include <plgpu/tensor.hpp>

constexpr auto f(plgpu::tensor<2> x, plgpu::tensor<2> w) { return matmul(matmul(x, w), w); }

int main() { return *plgpu::compile<plgpu::metal, plgpu::plan<f>>(); }
