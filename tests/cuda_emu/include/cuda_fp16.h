// Stands in for the CUDA SDK's cuda_fp16.h, which plgpu's emitted CUDA includes for half buffers. No
// SDK is installed here: __half, __half2float and __float2half_rn come from the force-included ptx_shim.cuh (PTX)
// or device.hpp (the CPU emulator), with CUDA's names and signatures.
#pragma once
