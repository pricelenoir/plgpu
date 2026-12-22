// std:: math takes numbers, not tensors.
#include <plgpu/tensor.hpp>

#include <cmath>

constexpr auto f(plgpu::tensor<2> x) {
    return std::sqrt(x);
}

int main() { return *plgpu::compile<plgpu::metal, plgpu::plan<f>>(); }
