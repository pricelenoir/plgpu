// A plain float would be a constant of the build, not an argument.
#include <plgpu/tensor.hpp>

constexpr auto f(plgpu::tensor<2> x, float a) { return x * a; }

int main() { return *plgpu::compile<plgpu::metal, plgpu::plan<f>>(); }
