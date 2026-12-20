# plgpu_add_tuner(<target> <source> VARIANTS <kernel>... LIBRARIES <target>...)
#
# An optional program that finds the fastest of several versions of a kernel (plgpu/tune.hpp). In <source>,
# PLGPU_TUNE_VARIANTS is the list of VARIANTS, for plgpu::tune<PLGPU_TUNE_VARIANTS>(...). LIBRARIES: the plgpu runtime to
# tune for, and what else the program links. It's built only when asked for: cmake --build <dir> --target <target>.
function(plgpu_add_tuner target source)
  cmake_parse_arguments(PARSE_ARGV 2 arg "" "" "VARIANTS;LIBRARIES")
  list(JOIN arg_VARIANTS ", " variants)
  add_executable(${target} EXCLUDE_FROM_ALL ${source})
  target_link_libraries(${target} PRIVATE ${arg_LIBRARIES})
  target_compile_definitions(${target} PRIVATE "PLGPU_TUNE_VARIANTS=${variants}")
endfunction()
