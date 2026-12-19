#!/usr/bin/env bash
# Build libneo_ops.so: Project Neo's kernels (MIT, (c) 2026 JahadTK, https://github.com/JahadTK/Project-Neo)
# at commit f57bd1f, plus our matvec-keep-parts.patch and C entry points (neo_ops.cu), for sm_60.
#
#   build.sh [BUILD_DIR]        default BUILD_DIR: ./neo-build
#
# NEO_REPO  where to clone Neo from: a URL or a local clone (left untouched). Default: GitHub.
# NVCC      an nvcc from CUDA 12.x (13 dropped sm_60). Default: /usr/local/cuda-12*/bin/nvcc, else PATH.
# CXX_HOST  host compiler. Default: g++-13.
# JOBS      parallel compile jobs. Default: 4.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${1:-neo-build}"; OUT=$(cd "${1:-neo-build}" && pwd)
NEO_REPO=${NEO_REPO:-https://github.com/JahadTK/Project-Neo.git}
NEO_COMMIT=f57bd1f
if [ -z "${NVCC:-}" ]; then
    NVCC=$(ls -d /usr/local/cuda-12*/bin/nvcc 2>/dev/null | sort -V | tail -1 || true)
    NVCC=${NVCC:-$(command -v nvcc || true)}
fi
CXX_HOST=$(command -v "${CXX_HOST:-g++-13}") || { echo "no host compiler ${CXX_HOST:-g++-13}; set CXX_HOST" >&2; exit 1; }
[ -x "$NVCC" ] || { echo "no nvcc; set NVCC to a CUDA 12.x one" >&2; exit 1; }
ver=$("$NVCC" --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
[ "$ver" = 12 ] || { echo "$NVCC is CUDA $ver; need CUDA 12.x (13 has no sm_60)" >&2; exit 1; }
CUDA_ROOT=$(dirname "$(dirname "$NVCC")")

SRC=$OUT/Project-Neo
[ -d "$SRC/.git" ] || git clone "$NEO_REPO" "$SRC"
git -C "$SRC" checkout -q -f "$NEO_COMMIT"    # also drops an earlier run's patch
git -C "$SRC" apply "$HERE/matvec-keep-parts.patch"

# Neo's engine as static libraries (its CMakeLists sets -ftz=false: the kernels read quant fields as
# denormal floats, so never add --use_fast_math)
cmake -S "$SRC/engine" -B "$OUT/cmake" -DCMAKE_CUDA_COMPILER="$NVCC" -DCUDAToolkit_ROOT="$CUDA_ROOT" \
    -DCMAKE_CUDA_HOST_COMPILER="$CXX_HOST" -DCMAKE_CXX_COMPILER="$CXX_HOST" -DCMAKE_CUDA_ARCHITECTURES=60
cmake --build "$OUT/cmake" --target solo -j "${JOBS:-4}"

"$NVCC" -ccbin "$CXX_HOST" -arch=sm_60 -std=c++17 -O3 -ftz=false -Xcompiler -fPIC -shared -I"$SRC/engine/src" \
    "$HERE/neo_ops.cu" -Xlinker --whole-archive "$OUT/cmake/libsolo.a" -Xlinker --no-whole-archive \
    "$OUT/cmake/libwebpdec.a" -o "$OUT/libneo_ops.so"
cp "$HERE/LICENSE.Neo" "$OUT/"    # the library contains Neo's code
echo "built $OUT/libneo_ops.so"
echo "use it with: export SGLANG_PASCAL_NEO_LIB=$OUT/libneo_ops.so"
