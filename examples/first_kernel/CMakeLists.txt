cmake_minimum_required(VERSION 3.28)
project(first_kernel LANGUAGES CXX)

add_subdirectory(../.. plgpu)  # the path to your copy of plgpu

add_executable(first_kernel main.cpp)
if(APPLE)
  target_link_libraries(first_kernel PRIVATE plgpu_metal)
elseif(TARGET plgpu_opencl)
  target_link_libraries(first_kernel PRIVATE plgpu_opencl)
else()
  message(FATAL_ERROR "CMake can't find OpenCL. Install its headers and loader (Debian, Ubuntu: ocl-icd-opencl-dev).")
endif()
