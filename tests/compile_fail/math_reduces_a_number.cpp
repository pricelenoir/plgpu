// A reduction of something that is already one number per row.
#include <plgpu/tensor.hpp>

constexpr auto f(plgpu::tensor<2> x) { return x / sum(max(x)); }

int main() { return *plgpu::compile<plgpu::metal, plgpu::plan<f>>(); }
