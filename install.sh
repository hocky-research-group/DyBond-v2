#!/bin/bash
# Build DyBond-v2 and install it into the HOOMD-blue of the active Python environment.
#
#   bash install.sh
#
# Environment variables (all optional):
#   PYTHON        interpreter whose HOOMD-blue to build against (default: python3, else python)
#   CXX, CC       compilers; they must come from the same compiler family and version line
#                 as HOOMD-blue's build. With a conda-forge HOOMD-blue, install the
#                 conda-forge compilers (cxx-compiler); this script then uses them.
#   DYBOND_ARCH   value for -march, e.g. native or x86-64-v3 (default: none, portable)
#   BUILD_DIR     build directory (default: build/dybond beside this script)
#
# Nothing is installed besides DyBond-v2 itself: missing dependencies are reported and the
# script stops.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
BUILD_DIR=${BUILD_DIR:-$SCRIPT_DIR/build/dybond}

PYTHON=${PYTHON:-$(command -v python3 || command -v python || true)}
if [ -z "$PYTHON" ]; then
    echo "error: no python3 or python on PATH; set PYTHON" >&2
    exit 1
fi
PYTHON=$(command -v "$PYTHON")
echo "Python: $PYTHON ($("$PYTHON" --version 2>&1))"

missing=()
command -v cmake &> /dev/null || missing+=("cmake")
for mod in hoomd numpy pybind11 gsd; do
    "$PYTHON" -c "import $mod" &> /dev/null || missing+=("$mod")
done
if [ ${#missing[@]} -ne 0 ]; then
    echo "error: missing for $PYTHON: ${missing[*]}" >&2
    echo "With conda-forge, for example:" >&2
    echo "  conda install -c conda-forge hoomd cmake 'eigen=3' pybind11 gsd numpy pytest cxx-compiler" >&2
    echo "HOOMD-blue is not on PyPI; see https://hoomd-blue.readthedocs.io for other routes." >&2
    exit 1
fi

read -r HOOMD_VERSION HOOMD_GPU HOOMD_GPU_API HOOMD_PREFIX < <("$PYTHON" - <<'PY'
import pathlib
import hoomd
v = hoomd.version
gpu = getattr(v, "gpu_enabled", False)
api = getattr(v, "gpu_api_version", "none") if gpu else "none"
prefix = pathlib.Path(hoomd.__file__).resolve().parents[4]
print(v.version, "gpu" if gpu else "cpu", api or "none", prefix)
PY
)
HOOMD_CMAKE_DIR=$HOOMD_PREFIX/lib/cmake/hoomd
echo "HOOMD-blue $HOOMD_VERSION ($HOOMD_GPU build) at $HOOMD_PREFIX"
if [ ! -f "$HOOMD_CMAKE_DIR/hoomd-config.cmake" ]; then
    echo "error: no CMake package for this HOOMD-blue at $HOOMD_CMAKE_DIR" >&2
    exit 1
fi

if [ "$HOOMD_GPU" = gpu ] && command -v nvcc &> /dev/null; then
    NVCC_VERSION=$(nvcc --version | grep -o -E 'release [0-9]+\.[0-9]+' | cut -d' ' -f2)
    if [ "$NVCC_VERSION" != "$HOOMD_GPU_API" ]; then
        echo "warning: HOOMD-blue was built with CUDA $HOOMD_GPU_API, nvcc is CUDA $NVCC_VERSION"
    fi
fi

# A plugin must be compiled by the compiler family HOOMD-blue was built with: C++ names
# are mangled differently across compiler versions, and a mismatch shows up as undefined
# hoomd:: symbols when linking. Prefer the conda-forge compilers beside a conda HOOMD-blue.
if [ -z "${CXX:-}" ]; then
    for c in "$HOOMD_PREFIX/bin/clang++" "$HOOMD_PREFIX/bin/x86_64-conda-linux-gnu-c++" \
             "$HOOMD_PREFIX/bin/aarch64-conda-linux-gnu-c++"; do
        if [ -x "$c" ]; then
            export CXX=$c
            export CC=${c%++}
            [ "${CC##*/}" = clang ] || export CC=${c%c++}cc
            break
        fi
    done
fi
echo "C++ compiler: ${CXX:-CMake default}"

ARCH_FLAGS=()
if [ -n "${DYBOND_ARCH:-}" ]; then
    ARCH_FLAGS=(-DCMAKE_CXX_FLAGS="-march=$DYBOND_ARCH" -DCMAKE_C_FLAGS="-march=$DYBOND_ARCH")
fi

rm -rf "$BUILD_DIR"
cmake -B "$BUILD_DIR" -S "$SCRIPT_DIR" \
    -DHOOMD_DIR="$HOOMD_CMAKE_DIR" \
    -DPython_EXECUTABLE="$PYTHON" \
    "${ARCH_FLAGS[@]+"${ARCH_FLAGS[@]}"}"
cmake --build "$BUILD_DIR" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
cmake --install "$BUILD_DIR"
"$PYTHON" -c "import hoomd.dybond; print('installed', hoomd.dybond.__file__)"
echo "Run the tests with: (cd $SCRIPT_DIR/tests && $PYTHON -m pytest)"
