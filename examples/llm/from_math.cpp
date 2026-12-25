// Qwen3-0.6B from its math alone: models.hpp is the whole model, and plgpu/model.hpp makes the kernels.
//
//   llm_from_math <model dir> "a message"
#include <plgpu/metal_runtime.hpp>
#include <plgpu/model.hpp>

#include "models.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"

#include <cstdio>
#include <print>
#include <span>
#include <string>

using Device = plgpu::metal_runtime::Device;
using Model = plgpu::model::Model<llm::Qwen3_06B, plgpu::model::Format::q4, Device>;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::println(stderr, "usage: llm_from_math <model dir> \"a message\"");
        return 2;
    }
    auto fail = [](const std::string& what) {
        std::println(stderr, "{}", what);
        return 1;
    };
    auto device = Device::create();
    if (!device) return fail(device.error());
    auto file = llm::SafeTensors::open(argv[1]);
    if (!file) return fail(file.error());
    auto tokenizer = llm::Tokenizer::load(std::string(argv[1]) + "/tokenizer.json");
    if (!tokenizer) return fail(tokenizer.error());
    auto read = [&](const std::string& name, const auto& shape) { return file->read(name, shape); };
    auto model = Model::load(*device, read, 4096);
    if (!model) return fail(model.error());
    const std::string text =
        "<|im_start|>user\n" + std::string(argv[2]) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    auto answer = model->generate(tokenizer->encode(text), 1000, {151645, 151643}, [&](std::span<const int> ids) {
        for (int id : ids) std::print("{}", tokenizer->decode(id));
        std::fflush(stdout);
    });
    if (!answer) return fail(answer.error());
    std::println("");
}
