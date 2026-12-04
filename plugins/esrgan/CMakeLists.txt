# esrgan -- the ESRGAN-family 4x upscalers as an out-of-tree architecture plugin (esrgan.cpp says
# what it is). Needs an engine with radman's patch 0045 (the pixel generator) and libradium's
# leaky_relu and scale_add rows.
#
# Built against an engine tree's SDK prefix (plugins/libradium/sdk.sh), never inside upstream's tree:
#   plugins/libradium/sdk.sh build/engine upstream build/radiance-sdk
#   cmake -S plugins/esrgan -B build/esrgan -G Ninja -Dradiance_DIR=build/radiance-sdk/lib/cmake/radiance
#   scripts/build-tree build/esrgan
# The plugin lands in build/esrgan/radiance_home/architectures/libesrgan.so.
cmake_minimum_required(VERSION 3.21)
project(esrgan LANGUAGES CXX)
find_package(radiance REQUIRED)
rad_plugin_defaults()

rad_add_plugin(esrgan architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/esrgan.cpp)
