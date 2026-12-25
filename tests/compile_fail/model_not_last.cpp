// Must fail: logits for every row.
#include <plgpu/model.hpp>
using namespace plgpu::model;
struct Wrong {
    static constexpr tensor logits(Source& from, tensor tokens) {
        tensor x = gather(from.weight({1000, 256}, "table"), tokens);
        tensor y = x;
        return y;
    }
};
constexpr auto kDispatches = Step<Wrong, 1, kRows, plgpu::metal>::p.dispatches.size();
