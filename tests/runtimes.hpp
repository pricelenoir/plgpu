// The host runtimes this program links: CMake's plgpu_program defines PLGPU_HAVE_* for each.
#pragma once

#ifdef PLGPU_HAVE_METAL
#include <plgpu/metal_runtime.hpp>
#endif
#ifdef PLGPU_HAVE_WEBGPU
#include <plgpu/webgpu_runtime.hpp>
#endif
#ifdef PLGPU_HAVE_OPENCL
#include <plgpu/opencl_runtime.hpp>
#endif
#ifdef PLGPU_HAVE_CUDA
#include <plgpu/cuda_runtime.hpp>
#endif
#ifdef PLGPU_CUDA_EMU_CXX
#include "cuda_emu/runtime.hpp"
#endif

namespace plgpu_test {

// For what differs between backends: their fastest configurations, and WGSL having no half.
template <class Device>
inline constexpr bool kIsMetal = false;
template <class Device>
inline constexpr bool kIsWebGpu = false;
template <class Device>
inline constexpr bool kIsOpenCl = false;

#ifdef PLGPU_HAVE_METAL
namespace mr = plgpu::metal_runtime;
template <>
inline constexpr bool kIsMetal<mr::Device> = true;
#endif
#ifdef PLGPU_HAVE_WEBGPU
template <>
inline constexpr bool kIsWebGpu<plgpu::webgpu_runtime::Device> = true;
#endif
#ifdef PLGPU_HAVE_OPENCL
template <>
inline constexpr bool kIsOpenCl<plgpu::opencl_runtime::Device> = true;
#endif

}  // namespace plgpu_test
