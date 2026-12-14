cmake_minimum_required(VERSION 3.21)
project(radman_nanbeige LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()
rad_add_plugin(nanbeige architectures SOURCES nanbeige.cpp)
target_include_directories(nanbeige PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../build/src/arch")
rad_plugin_gpu_targets(NAN_TARGETS "^gfx12")
rad_add_plugin(libradnanbeige kernels SOURCES rows.cpp HIP_SOURCES attention.hip GPU_TARGETS ${NAN_TARGETS})
target_include_directories(libradnanbeige PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../../build/src/libr4d"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../build/src/kernelcommon")
# This translation unit only registers rows. Avoid optimizing the expanded ABI hash.
set_source_files_properties(rows.cpp PROPERTIES COMPILE_OPTIONS "-O0")
