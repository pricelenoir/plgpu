// Must fail: elementwise math on shapes that don't broadcast.
#include <plgpu/model.hpp>
using namespace plgpu::model;
struct Wrong {
    static constexpr tensor logits(Source& from, tensor tokens) {
        tensor x = gather(from.weight({1000, 256}, "table"), tokens);
        tensor y = x + from.weight({128}, "bias");
        return last(y);
    }
};
constexpr auto kDispatches = Step<Wrong, 1, kRows, plgpu::metal>::p.dispatches.size();
