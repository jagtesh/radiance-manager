#!/bin/sh
# sdk.sh ENGINE_BUILD UPSTREAM_SRC PREFIX -- the `find_package(radiance)` prefix of an engine
# build tree, without installing the engine: the ABI headers, the package config and the exported
# radiance::abi, laid out as `cmake --install` lays them out (upstream CMakeLists.txt, "the
# installed package"). A plugin is then configured with -Dradiance_DIR=PREFIX/lib/cmake/radiance.
set -eu
[ $# -eq 3 ] || { echo "usage: sdk.sh ENGINE_BUILD UPSTREAM_SRC PREFIX" >&2; exit 2; }
B=$1; S=$2; P=$3
mkdir -p "$P/include/radiance" "$P/lib/cmake/radiance" "$P/share/radiance"
cmake -E copy_if_different "$S"/abi/*.h "$P/include/radiance/"
mkdir -p "$P/include/radiance/arch"
cmake -E copy_if_different "$S"/arch/common/*.h "$P/include/radiance/arch/"   # arch/CMakeLists.txt installs them there
cp "$B/radiance-config.cmake" "$B/radiance-config-version.cmake" "$S/cmake/RadAddPlugin.cmake" \
   "$P/lib/cmake/radiance/"
cp "$B"/CMakeFiles/Export/*/radianceTargets*.cmake "$P/lib/cmake/radiance/"
echo "sdk.sh: $P (ABI $(sed -n 's/^#define[ \t]*RAD_ABI_VERSION[ \t]*\([0-9]*\).*/\1/p' "$S/abi/rad_abi.h"))"
