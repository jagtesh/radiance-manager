cmake_minimum_required(VERSION 3.21)
project(radman_neutrino2 LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()
rad_plugin_gpu_targets(N2_TARGETS "^gfx12")
if(NOT N2_TARGETS)
  message(FATAL_ERROR "Neutrino-2 kernels currently target RDNA4 (gfx12)")
endif()

rad_add_plugin(libradneutrino2 kernels
  SOURCES rows.cpp
  HIP_SOURCES fv51_core.hip fv51_moe.hip fv51_kv.hip fv51_e3.hip
  GPU_TARGETS ${N2_TARGETS})
# rows.cpp only registers op schemas and kernel rows.
set_source_files_properties(rows.cpp PROPERTIES COMPILE_OPTIONS "-O0")

rad_add_plugin(neutrino2 architectures SOURCES neutrino2.cpp)
set_source_files_properties(neutrino2.cpp PROPERTIES COMPILE_OPTIONS "-O1")
