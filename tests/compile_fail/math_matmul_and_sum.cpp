// A program holds a block of the result, not a whole row.
#include <plgpu/tensor.hpp>

constexpr auto f(plgpu::tensor<2> x, plgpu::tensor<2> w) { return matmul(x, w) / sum(x); }

int main() { return *plgpu::compile<plgpu::metal, plgpu::plan<f>>(); }
