# libradium -- radman's out-of-tree kernel library (radium_rows.cpp says what it holds).
#
# Built against an engine tree or an installed radiance, never inside upstream's tree:
#   cmake -S plugins/libradium -B build/libradium -G Ninja \
#         -Dradiance_DIR=/path/to/radman/build/engine -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.0/bin/amdclang++
#   scripts/build-tree build/libradium
# The library lands in build/libradium/radiance_home/kernels/libradium.so; put that home ahead of
# the engine's in RADIANCE_HOME and name it before libr4d in `server.kernels`.
cmake_minimum_required(VERSION 3.21)
project(libradium LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

rad_plugin_gpu_targets(RADIUM_GPU_TARGETS "^gfx12")
if(NOT RADIUM_GPU_TARGETS)
  message(FATAL_ERROR "libradium: RDNA4 (gfx12xx) only, and this build targets ${RAD_GPU_TARGETS}")
endif()

rad_add_plugin(libradium kernels
  SOURCES radium_rows.cpp
  HIP_SOURCES radium_lokr.hip radium_elem.hip radium_lora_mm.hip radium_attn_wide.hip radium_fp8_merge.hip
  GPU_TARGETS ${RADIUM_GPU_TARGETS})
