#!/usr/bin/env bash
# Rebuild the two native modules used by the 8 KiB indexed Python benchmark.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "usage: bash build.sh MODULE_DIRECTORY" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
python_bin=${PYTHON:-python3}
compiler=${CXX:-c++}
pybind_include=$("$python_bin" -c 'import pybind11; print(pybind11.get_include())')
python_include=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("include"))')
suffix=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
mkdir -p -- "$1"
output=$(cd -- "$1" && pwd)
work=$(mktemp -d "$output/build.XXXXXXXX")

build_module() {
    local module=$1 revision=$2
    shift 2
    local source="$work/$module" build="$work/$module-build"
    mkdir -p "$source"
    git -C "$repo" archive "$revision" CMakeLists.txt cmake src examples/sub_command.cpp examples/sub_command.h |
        tar -x -C "$source"
    patch -s -p1 -d "$source" < "$here/benchmark.patch"
    (cd "$source" && sha256sum --check <<< '7e4396ae0bb2996fc5d34a473c3cd219b063e1c915eaa91fdae20cdfe8fe9d25  examples/sub_command.cpp')
    cmake -S "$source" -B "$build" -DCXXAPI=ON -DRABBITSKETCH_NATIVE_ARCH=ON -DCMAKE_BUILD_TYPE=Release
    cmake --build "$build" --target rabbitsketch_static --parallel "${BUILD_JOBS:-4}"
    "$compiler" -O3 -DNDEBUG -std=c++17 -g1 -funroll-loops -fno-lto -march=native \
        -fopenmp -fPIC -shared "-DRABBIT_BRIDGE_MODULE=$module" "$@" \
        "-I$pybind_include" "-I$python_include" "-I$source/src" "-I$source/examples" \
        "$here/native_bridge.cpp" "$source/examples/sub_command.cpp" "$source/src/probmh.cpp" \
        "$build/librabbitsketch_static.a" -ldeflate -lz -pthread -o "$work/$module$suffix"
    mv -- "$work/$module$suffix" "$output/"
}

build_module _rabbitsketch_index_numa 340ba9266b98cb450706211009a2adb42f468fb7
build_module _rabbitsketch_index_pmh 743177b82801798e969ab1d9a147d086616baafe -DRABBIT_BRIDGE_PMH=1
