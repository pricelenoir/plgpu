// The host's quantizer: plgpu/model/quantize.hpp's, for these kernels.
#pragma once

#include "gemv.hpp"

#include <plgpu/model/quantize.hpp>

namespace plgpu_kernels {
using plgpu::model::HostWeights;
using plgpu::model::quantize_q4_block;
using plgpu::model::quantize_values;
}  // namespace plgpu_kernels
