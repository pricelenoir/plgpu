// Must fail: a matrix whose columns don't match its input.
#include <plgpu/model.hpp>
using namespace plgpu::model;
struct Wrong {
    static constexpr tensor logits(Source& from, tensor tokens) {
        tensor x = gather(from.weight({1000, 256}, "table"), tokens);
        tensor y = matmul(x, from.weight({64, 512}, "w"));
        return last(y);
    }
};
constexpr auto kDispatches = Step<Wrong, 1, kRows, plgpu::metal>::p.dispatches.size();
