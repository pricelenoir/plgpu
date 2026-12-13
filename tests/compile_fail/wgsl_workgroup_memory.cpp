// Must fail: in WGSL, the HD64 flash default (64x32x256) declares ~42 KB of workgroup memory, past the 32 KB limit the
// emitters enforce. Metal and wgpu-native would both run it anyway.
#include <plgpu/plgpu.hpp>

#include "../../kernels/flash_attention.hpp"

constexpr const char* kWgsl = plgpu::compile<plgpu::wgsl, plgpu_kernels::flash_attention>();
