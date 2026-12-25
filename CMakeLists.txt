cmake_minimum_required(VERSION 3.28)
project(plgpu VERSION 0.1.0 LANGUAGES CXX)

# plgpu needs C++26 static reflection (P2996): GCC 16 or later with -freflection. Apple Clang does not support it.
set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_VERSION VERSION_LESS 16)
  message(FATAL_ERROR "plgpu needs GCC >= 16 for C++26 reflection; got ${CMAKE_CXX_COMPILER_ID} "
                      "${CMAKE_CXX_COMPILER_VERSION}. Delete the build folder and configure again with "
                      "-DCMAKE_CXX_COMPILER=g++-16, or here with the preset: cmake --preset default")
endif()

include(GNUInstallDirs)

# Header-only library.
add_library(plgpu INTERFACE)
add_library(plgpu::plgpu ALIAS plgpu)
target_include_directories(plgpu INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(plgpu INTERFACE cxx_std_26)
target_compile_options(plgpu INTERFACE -freflection)

# The Metal host runtime (include/plgpu/metal_runtime.hpp): plain C++ calling the Objective-C runtime,
# so it only needs the frameworks linked. No Objective-C compiler is involved.
if(APPLE)
  add_library(plgpu_metal INTERFACE)
  target_link_libraries(plgpu_metal INTERFACE plgpu "-framework Metal" "-framework Foundation" objc)
  set_target_properties(plgpu_metal PROPERTIES EXPORT_NAME metal)
  add_library(plgpu::metal ALIAS plgpu_metal)
  # The OpenCL 1.2 runtime (opencl_runtime.hpp). Deprecated by Apple since macOS 10.14, still shipped.
  add_library(plgpu_opencl INTERFACE)
  target_link_libraries(plgpu_opencl INTERFACE plgpu "-framework OpenCL")
  target_compile_definitions(plgpu_opencl INTERFACE CL_SILENCE_DEPRECATION)
  set_target_properties(plgpu_opencl PROPERTIES EXPORT_NAME opencl)
  add_library(plgpu::opencl ALIAS plgpu_opencl)
else()
  find_package(OpenCL QUIET)
  if(OpenCL_FOUND)
    add_library(plgpu_opencl INTERFACE)
    target_link_libraries(plgpu_opencl INTERFACE plgpu OpenCL::OpenCL)
  endif()
endif()

# The CUDA runtime (cuda_runtime.hpp): the driver API (cuda.h, libcuda) and NVRTC (nvrtc.h, libnvrtc). No nvcc. Found in
# the CUDA Toolkit, or wherever these four variables point.
set(plgpu_cuda_roots $ENV{CUDA_PATH} /usr/local/cuda)
find_path(PLGPU_CUDA_INCLUDE_DIR cuda.h HINTS ${plgpu_cuda_roots} PATH_SUFFIXES include)
find_path(PLGPU_NVRTC_INCLUDE_DIR nvrtc.h HINTS ${plgpu_cuda_roots} PATH_SUFFIXES include)
find_library(PLGPU_CUDA_LIBRARY NAMES cuda libcuda.so.1 HINTS ${plgpu_cuda_roots} PATH_SUFFIXES lib64/stubs)
find_library(PLGPU_NVRTC_LIBRARY NAMES nvrtc HINTS ${plgpu_cuda_roots} PATH_SUFFIXES lib64)
if(PLGPU_CUDA_INCLUDE_DIR AND PLGPU_NVRTC_INCLUDE_DIR AND PLGPU_CUDA_LIBRARY AND PLGPU_NVRTC_LIBRARY)
  add_library(plgpu_cuda INTERFACE)
  target_include_directories(plgpu_cuda SYSTEM INTERFACE ${PLGPU_CUDA_INCLUDE_DIR} ${PLGPU_NVRTC_INCLUDE_DIR})
  target_compile_definitions(plgpu_cuda INTERFACE PLGPU_CUDA_INCLUDE_DIR="${PLGPU_CUDA_INCLUDE_DIR}")
  target_link_libraries(plgpu_cuda INTERFACE plgpu ${PLGPU_CUDA_LIBRARY} ${PLGPU_NVRTC_LIBRARY})
endif()

# The WebGPU runtime (webgpu_runtime.hpp), through wgpu-native. Fetch it first with tools/fetch_wgpu_native.sh.
set(PLGPU_WGPU_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/wgpu-native)
if(APPLE AND EXISTS ${PLGPU_WGPU_DIR}/lib/libwgpu_native.dylib)
  add_library(plgpu_webgpu INTERFACE)
  target_include_directories(plgpu_webgpu INTERFACE ${PLGPU_WGPU_DIR}/include)
  target_link_libraries(plgpu_webgpu INTERFACE plgpu ${PLGPU_WGPU_DIR}/lib/libwgpu_native.dylib)
else()
  message(STATUS "wgpu-native not found in ${PLGPU_WGPU_DIR}: the targets that use WebGPU are skipped "
                 "(run tools/fetch_wgpu_native.sh)")
endif()

include(cmake/plgpuTuner.cmake)  # plgpu_add_tuner()

# `cmake --install`: the headers and a package config, so another project can find_package(plgpu). Only the targets that
# mean the same on every machine are exported: WebGPU's points at this checkout's wgpu-native, CUDA's and Linux's OpenCL
# at this machine's libraries.
option(PLGPU_INSTALL "Generate plgpu's install rules" ${PROJECT_IS_TOP_LEVEL})
if(PLGPU_INSTALL)
  include(CMakePackageConfigHelpers)
  set(PLGPU_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/plgpu)
  set(plgpu_exported plgpu)
  if(APPLE)
    list(APPEND plgpu_exported plgpu_metal plgpu_opencl)
  endif()
  install(TARGETS ${plgpu_exported} EXPORT plgpuTargets)
  install(DIRECTORY include/plgpu DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(EXPORT plgpuTargets NAMESPACE plgpu:: DESTINATION ${PLGPU_CMAKE_DIR})
  configure_package_config_file(cmake/plgpuConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/plgpuConfig.cmake
                                INSTALL_DESTINATION ${PLGPU_CMAKE_DIR})
  write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/plgpuConfigVersion.cmake
                                   COMPATIBILITY SameMinorVersion ARCH_INDEPENDENT)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/plgpuConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/plgpuConfigVersion.cmake
                cmake/plgpuTuner.cmake
          DESTINATION ${PLGPU_CMAKE_DIR})
endif()

# A project that adds plgpu with add_subdirectory gets the libraries above, not the tests, benchmarks and example.
if(NOT PROJECT_IS_TOP_LEVEL)
  return()
endif()

# plgpu's CUDA output, checked without an NVIDIA GPU. Tests that link this run each emitted kernel on a CPU
# emulator (tests/cuda_emu/runtime.hpp, compiling with this build's C++ compiler at run time) and, if Homebrew LLVM's
# clang is there, compile it to PTX first. Apple Clang has no NVPTX target, so only that clang is looked for.
find_program(PLGPU_CUDA_CLANG clang++ HINTS /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin NO_DEFAULT_PATH)
if(NOT PLGPU_CUDA_CLANG)
  set(PLGPU_CUDA_CLANG "")
  message(STATUS "plgpu: no Homebrew LLVM clang; the CUDA tests skip the PTX check")
endif()
add_library(plgpu_cuda_emu INTERFACE)
target_link_libraries(plgpu_cuda_emu INTERFACE plgpu)
target_include_directories(plgpu_cuda_emu INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_compile_definitions(plgpu_cuda_emu INTERFACE
  PLGPU_CUDA_EMU_CXX="${CMAKE_CXX_COMPILER}"
  PLGPU_CUDA_EMU_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_emu"
  PLGPU_CUDA_CLANG="${PLGPU_CUDA_CLANG}")

enable_testing()

# plgpu_program(<name> <source> [targets to link...]): an executable that can include the shared test harnesses. Each
# runtime it links defines PLGPU_HAVE_METAL, _WEBGPU, _OPENCL or _CUDA.
function(plgpu_program name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE plgpu ${ARGN})
  target_include_directories(${name} PRIVATE tests)
  foreach(runtime METAL WEBGPU OPENCL CUDA)
    string(TOLOWER plgpu_${runtime} target)
    if(target IN_LIST ARGN)
      target_compile_definitions(${name} PRIVATE PLGPU_HAVE_${runtime})
    endif()
  endforeach()
endfunction()
# The same, also registered as a test.
function(plgpu_test name source)
  plgpu_program(${name} ${source} ${ARGN})
  add_test(NAME ${name} COMMAND ${name})
endfunction()

# Fails to compile if a C++26 feature plgpu depends on is missing.
plgpu_test(toolchain_probe tests/toolchain_probe.cpp)
plgpu_test(format_test tests/format_test.cpp)
plgpu_test(msl_golden_test tests/msl_golden_test.cpp)
target_compile_definitions(msl_golden_test PRIVATE PLGPU_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden"
                                                   PLGPU_ACTUAL_DIR="${CMAKE_CURRENT_BINARY_DIR}")
# The LLM example's tokenizer and file readers.
plgpu_test(llm_files_test tests/llm_files_test.cpp)
target_compile_definitions(llm_files_test PRIVATE
  PLGPU_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data"
  PLGPU_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/third_party")

# Kernels that must be rejected at compile time with a specific message. Each test runs the compiler and
# passes if the output contains the expected text.
function(plgpu_compile_fail name regex)
  add_test(NAME compile_fail.${name}
           COMMAND ${CMAKE_CXX_COMPILER} -std=c++26 -freflection -fsyntax-only
                   -I${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/tests/compile_fail/${name}.cpp)
  set_tests_properties(compile_fail.${name} PROPERTIES PASS_REGULAR_EXPRESSION "${regex}")
endfunction()
plgpu_compile_fail(plain_int_member "member `Args::n` must be plgpu::in<T>, out<T> or uniform<T>")
plgpu_compile_fail(branch_on_value "C\\+\\+ `if` can't branch on it")
plgpu_compile_fail(double_literal "Apple GPUs have no double")
plgpu_compile_fail(float_modulo "% needs integer operands")
plgpu_compile_fail(atomic_and_store "updated with atomic_add can't also be written with store")
plgpu_compile_fail(atomic_masked_lanes "atomic_add of a tile with masked-off lanes needs a mask")
plgpu_compile_fail(sort_2d_tile "sort, sort_by_key and permute take 1-D tiles")
plgpu_compile_fail(permute_float_index "permute.s index is an int or unsigned tile")
plgpu_compile_fail(sort_too_large "more than 32 KB")
plgpu_compile_fail(element_out_of_range "tile\\[k\\] with k outside the tile")
plgpu_compile_fail(opencl_reserved_name "name of an OpenCL C qualifier, type or builtin")
plgpu_compile_fail(wgsl_reserved_name "name of a WGSL reserved word or builtin")
plgpu_compile_fail(msl_reserved_name "is an MSL keyword, type or builtin")
plgpu_compile_fail(cuda_reserved_name "name of a C.. keyword or a CUDA built-in")
plgpu_compile_fail(mask_and_value "can only be combined with another mask")
plgpu_compile_fail(stage_makes_tile "a stage\\(\\) body computes one element from scalars")
plgpu_compile_fail(stage_value_escapes "a value computed inside a stage\\(\\) body is used outside it")
plgpu_compile_fail(stage_step_count "returns a std::array of W elements")
plgpu_compile_fail(shared_float "a shared array holds int or unsigned")
plgpu_compile_fail(duplicate_slot "arguments `Args::a` and `Args::b` both use buffer slot 1")
plgpu_compile_fail(slot_out_of_range "argument `Args::a` uses buffer slot 31, outside Metal's 0..30")
if(APPLE)  # these two include a runtime
  plgpu_compile_fail(buffer_element_mismatch "a buffer of `int` can't bind to a `plgpu::in<float>` argument")
  plgpu_compile_fail(wrong_args_struct "these arguments aren't this kernel's argument struct")
endif()
plgpu_compile_fail(loop_value_escapes "a value defined inside a for_range body is used after the loop")
# The message is the first error line, as a static_assert.
plgpu_compile_fail(tile_length_mismatch "error: static assertion failed: plgpu: tiles of different lengths can't be combined")
plgpu_compile_fail(tile_not_multiple_of_threads "a tile's length must be a positive multiple of the program's thread count")
plgpu_compile_fail(bf16_arithmetic "cast a bf16 or half value to float")
plgpu_compile_fail(where_half "plgpu::where: cast a bf16 or half value to float first")
plgpu_compile_fail(wgsl_rows_shape "WGSL elementwise math on 2-D tiles .rows layout. needs every 2-D tile")
plgpu_compile_fail(bitwise_on_float "bitwise operators need integer operands")
# Masked-lane analysis, require(), named locals, std:: math on traced values.
plgpu_compile_fail(masked_fill_leak "static assertion failed: plgpu: sum of a tile whose masked-off lanes aren't 0")
plgpu_compile_fail(masked_max_zero_fill "static assertion failed: plgpu: max of a tile whose masked-off lanes aren't -infinity")
plgpu_compile_fail(masked_fill_wraps "static assertion failed: plgpu: max/argmax of an integer tile whose masked-off lanes")
plgpu_compile_fail(require_not_uniform "require\\(\\) conditions may only use uniforms and literals")
plgpu_compile_fail(bad_local_name "plgpu::named needs an identifier")
plgpu_compile_fail(narrow_uniform "plgpu: uniform<T> takes int, unsigned or float")
# Mistakes in a model's math (plgpu/model.hpp).
plgpu_compile_fail(model_matmul "static assertion failed: plgpu: matmul.x, w.: x is .rows, k. and w is .n, k., with the same k. Here: .rows, 256. and .64, 512.")
plgpu_compile_fail(model_shapes "plgpu: elementwise math: sizes differ on an axis where neither is 1. Here: .rows, 256. and .128.")
plgpu_compile_fail(model_not_last "plgpu: logits.. must return one row, the last token's: use last... Here: .rows, 256.")
plgpu_compile_fail(wgsl_half "plgpu::half buffers need the Metal, OpenCL or CUDA backend")
plgpu_compile_fail(wgsl_narrow_block "can't load_block an 8-bit or bf16 buffer")
plgpu_compile_fail(wgsl_workgroup_memory "declares more than 32 KB of WGSL workgroup memory")
plgpu_compile_fail(std_math_on_value "std_math_on_value.cpp:[0-9]+:.*use plgpu's math \\(plgpu::sqrt")
# Functions of tensors (plgpu/tensor.hpp).
plgpu_compile_fail(math_reduces_a_number "this is already one number per row")
plgpu_compile_fail(math_returns_mask "a plan<> function returns numbers; use where")
plgpu_compile_fail(math_std_function "error: use of deleted function .*the functions for tensors are exp, log")
plgpu_compile_fail(math_if "error: use of deleted function .*use where")
plgpu_compile_fail(math_two_matmuls "at most one matmul")
plgpu_compile_fail(math_matmul_and_sum "can.t have both a matmul and a sum")
plgpu_compile_fail(math_plain_parameter "the parameters of a plan<> function are plgpu::tensor<1>, tensor<2> or scalar")

# Another project can add plgpu with add_subdirectory and link it, without setting any compiler flags itself.
add_test(NAME cmake_consumer
         COMMAND ${CMAKE_CTEST_COMMAND}
                 --build-and-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/consumer ${CMAKE_CURRENT_BINARY_DIR}/consumer
                 --build-generator ${CMAKE_GENERATOR}
                 --build-options -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER})
if(TARGET plgpu_metal OR TARGET plgpu_opencl)  # the example's runtime
  add_test(NAME first_kernel
           COMMAND ${CMAKE_CTEST_COMMAND}
                   --build-and-test ${CMAKE_CURRENT_SOURCE_DIR}/examples/first_kernel
                                    ${CMAKE_CURRENT_BINARY_DIR}/first_kernel
                   --build-generator ${CMAKE_GENERATOR}
                   --build-options -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
                   --test-command first_kernel)
endif()
# Or install plgpu and find_package it.
set(PLGPU_TEST_PREFIX ${CMAKE_CURRENT_BINARY_DIR}/install-test)
add_test(NAME install COMMAND ${CMAKE_COMMAND} --install ${CMAKE_CURRENT_BINARY_DIR} --prefix ${PLGPU_TEST_PREFIX})
set_tests_properties(install PROPERTIES FIXTURES_SETUP installed)
add_test(NAME cmake_installed_consumer
         COMMAND ${CMAKE_CTEST_COMMAND}
                 --build-and-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/consumer_installed
                                  ${CMAKE_CURRENT_BINARY_DIR}/consumer_installed
                 --build-generator ${CMAKE_GENERATOR}
                 --build-options -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER} -DCMAKE_PREFIX_PATH=${PLGPU_TEST_PREFIX})
set_tests_properties(cmake_installed_consumer PROPERTIES FIXTURES_REQUIRED installed)

# The GPU tests compare each kernel with a CPU reference on the real device. The *_bench programs are measurements, run
# by hand.
#
# The portable tests run on every runtime this machine has, and on the CUDA emulator if it has no CUDA.
set(all_backends)
foreach(runtime metal webgpu opencl cuda)
  if(TARGET plgpu_${runtime})
    list(APPEND all_backends plgpu_${runtime})
  endif()
endforeach()
set(gpu_backends ${all_backends})
if(NOT TARGET plgpu_cuda)
  list(APPEND all_backends plgpu_cuda_emu)
endif()

plgpu_test(gemm_gpu_test tests/gemm_gpu_test.cpp ${all_backends})
plgpu_test(q4_gemm_gpu_test tests/q4_gemm_gpu_test.cpp ${all_backends})
plgpu_test(dsl_features_gpu_test tests/dsl_features_gpu_test.cpp ${all_backends})  # atomics, scans, sorts, masks, ...
plgpu_test(survey_gpu_test tests/survey_gpu_test.cpp ${all_backends})  # kernels/survey.hpp
plgpu_test(block_gpu_test tests/block_gpu_test.cpp ${all_backends})  # a whole transformer block
plgpu_test(decode_gpu_test tests/decode_gpu_test.cpp ${all_backends})  # decode steps in every weight format
plgpu_test(token_loop_gpu_test tests/token_loop_gpu_test.cpp ${all_backends})  # sampling on the GPU, several layers
plgpu_test(sampling_gpu_test tests/sampling_gpu_test.cpp ${all_backends})  # temperature, top-k, top-p
plgpu_test(llm_gpu_test tests/llm_gpu_test.cpp ${all_backends})  # Qwen3's layer, and one of Llama's kind
# single_include/plgpu.hpp is what tools/single_header.py makes of include/, and compiles on its own.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME single_header_is_current
           COMMAND sh -c "${Python3_EXECUTABLE} tools/single_header.py | cmp - single_include/plgpu.hpp"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()
add_test(NAME single_header_compiles
         COMMAND sh -c "mkdir -p ${CMAKE_CURRENT_BINARY_DIR}/single/plgpu && \
                        cp single_include/plgpu.hpp ${CMAKE_CURRENT_BINARY_DIR}/single/plgpu/ && \
                        for s in metal wgsl opencl cuda; do ${CMAKE_CXX_COMPILER} -std=c++26 -freflection -fsyntax-only \
                        -DSHADER=$s -I${CMAKE_CURRENT_BINARY_DIR}/single examples/compiler_explorer.cpp || exit 1; done"
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
# plgpu/model.hpp: whole plans on the CPU, then every kernel of small models on every backend.
plgpu_test(model_plan_test tests/model_plan_test.cpp)
foreach(model IN ITEMS "TinyQwen;q4" "TinyLlama;q4" "TinyGpt;bf16" "TinyGemma;q8")
  list(GET model 0 name)
  list(GET model 1 format)
  plgpu_test(model_gpu_test_${name} tests/model_gpu_test.cpp ${all_backends})
  target_compile_definitions(model_gpu_test_${name} PRIVATE MODEL=${name} FORMAT=${format})
endforeach()
plgpu_test(tune_gpu_test tests/tune_gpu_test.cpp ${all_backends})  # plgpu/tune.hpp
plgpu_test(tensor_gpu_test tests/tensor_gpu_test.cpp ${all_backends})  # plgpu/tensor.hpp
if(gpu_backends)
  plgpu_test(flash_gpu_test tests/flash_gpu_test.cpp ${gpu_backends})  # 2048 tokens: too slow on the emulator
  plgpu_program(llm examples/llm/llm.cpp ${gpu_backends})  # generate text with Qwen3-0.6B or Llama 3.2 1B
  plgpu_program(llm_profile bench/llm_profile.cpp ${gpu_backends})  # the time of each of its kernels
endif()

if(TARGET plgpu_metal)
  plgpu_program(llm_from_math examples/llm/from_math.cpp plgpu_metal)  # Qwen3-0.6B with every kernel made from its math
endif()
plgpu_program(web_export examples/web/export.cpp plgpu)  # the browser demo's shaders, dispatches and weights
find_program(NODE node)
if(NODE)
  add_test(NAME web_tokenizer_test COMMAND ${NODE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/web_tokenizer_test.mjs)
endif()

# webgpu_gpu_test.cpp checks every kernel on one runtime. On a Mac it also compares flash attention with Metal's.
set(metal)
if(APPLE)
  set(metal plgpu_metal)
endif()
plgpu_test(cuda_emu_test tests/webgpu_gpu_test.cpp plgpu_cuda_emu ${metal})
target_compile_definitions(cuda_emu_test PRIVATE PLGPU_TEST_CUDA_EMU)
if(TARGET plgpu_webgpu)
  plgpu_test(webgpu_gpu_test tests/webgpu_gpu_test.cpp plgpu_webgpu ${metal})
endif()
if(TARGET plgpu_opencl)
  plgpu_test(opencl_gpu_test tests/webgpu_gpu_test.cpp plgpu_opencl ${metal})
  target_compile_definitions(opencl_gpu_test PRIVATE PLGPU_TEST_OPENCL)
endif()
if(TARGET plgpu_cuda)
  plgpu_test(cuda_gpu_test tests/webgpu_gpu_test.cpp plgpu_cuda)
  target_compile_definitions(cuda_gpu_test PRIVATE PLGPU_TEST_CUDA)
  plgpu_program(cuda_bench bench/cuda_bench.cpp plgpu_cuda)
endif()

if(APPLE)
  plgpu_test(silu_mul_gpu_test tests/silu_mul_gpu_test.cpp plgpu_metal)
  plgpu_test(bindings_gpu_test tests/bindings_gpu_test.cpp plgpu_metal)  # typed dispatch
  plgpu_test(row_kernels_gpu_test tests/row_kernels_gpu_test.cpp plgpu_metal)  # RMSNorm, softmax
  plgpu_test(layer_norm_gpu_test tests/layer_norm_gpu_test.cpp plgpu_metal)
  plgpu_test(dsl_checks_gpu_test tests/dsl_checks_gpu_test.cpp plgpu_metal)  # checked mode, require(), carries
  plgpu_test(gemv_gpu_test tests/gemv_gpu_test.cpp plgpu_metal)

  plgpu_program(silu_mul_bench bench/silu_mul_bench.cpp plgpu_metal)
  plgpu_program(row_kernels_bench bench/row_kernels_bench.cpp plgpu_metal)
  plgpu_program(gemv_bench bench/gemv_bench.cpp plgpu_metal)
  plgpu_program(gemm_bench bench/gemm_bench.cpp plgpu_metal)
  plgpu_program(gemm_sweep bench/gemm_sweep.cpp plgpu_metal)  # GEMM configurations at the transformer block's shapes
  plgpu_program(attention_bench bench/attention_bench.cpp plgpu_metal)  # flash vs. unfused
  plgpu_program(survey_bench bench/survey_bench.cpp plgpu_metal)
  plgpu_program(token_bench bench/token_bench.cpp plgpu_metal)  # the on-GPU token loop
  plgpu_program(opencl_bench bench/webgpu_bench.cpp plgpu_opencl plgpu_metal)
  target_compile_definitions(opencl_bench PRIVATE PLGPU_BENCH_OPENCL)
endif()

if(APPLE)
  # The first is the default: kernels/transformer_block.hpp's choice.
  plgpu_add_tuner(tune_gemm examples/tune_gemm/tune_gemm.cpp
                  VARIANTS "plgpu_kernels::gemm<64, 64, 16, 256>" "plgpu_kernels::gemm<64, 64, 32, 256>"
                           "plgpu_kernels::gemm<64, 64, 32, 128>" "plgpu_kernels::gemm<32, 32, 32, 128>"
                           "plgpu_kernels::gemm<128, 64, 32, 256>" "plgpu_kernels::gemm<128, 128, 16, 512>"
                  LIBRARIES plgpu_metal)
endif()

if(APPLE AND TARGET plgpu_webgpu)
  plgpu_program(decode_bench bench/decode_bench.cpp plgpu_webgpu plgpu_metal)
  plgpu_program(block_bench bench/block_bench.cpp plgpu_webgpu plgpu_metal)
  plgpu_program(webgpu_bench bench/webgpu_bench.cpp plgpu_webgpu plgpu_metal)  # the same kernels on both
  plgpu_program(webgpu_subgroups_bench bench/webgpu_subgroups_bench.cpp plgpu_webgpu plgpu_metal)
endif()
