// C++ `if` can't look at a tensor's elements.
#include <plgpu/tensor.hpp>

#include <cmath>

constexpr auto f(plgpu::tensor<2> x) {
    if (x > 0) return x * 2;
    return x * 1;
}

int main() { return *plgpu::compile<plgpu::metal, plgpu::plan<f>>(); }
