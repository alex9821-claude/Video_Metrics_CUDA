#!/usr/bin/env bash
# Fetch Netflix/vmaf, build libvmaf with its CUDA backend, then build cuda_vmaf.
#
# Needs: git, meson (>= 0.56.1), ninja, a C compiler, the CUDA toolkit (nvcc) and
#        nv-codec-headers (https://github.com/FFmpeg/nv-codec-headers, "sudo make install").
#
#   ./build_libvmaf.sh                   # CUDA build
#   CUDA=false ./build_libvmaf.sh        # CPU-only libvmaf (no nvcc needed)
#   VMAF_REF=v3.2.1 ./build_libvmaf.sh   # other tag, branch or commit
#
# Result: ./libvmaf-install; then `make` builds cuda_metrics with the vmaf metric.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
URL=${VMAF_URL:-https://github.com/Netflix/vmaf.git}
REF=${VMAF_REF:-3e3ccd9c690d70903e6427601882bce78efd785d}   # the commit this tool was tested against
CUDA=${CUDA:-true}
PREFIX=${PREFIX:-$HERE/libvmaf-install}
SRC=$HERE/vmaf-src

if [ ! -d "$SRC/.git" ]; then
    git init -q "$SRC"
    git -C "$SRC" remote add origin "$URL"
fi
git -C "$SRC" fetch -q --depth 1 origin "$REF"
git -C "$SRC" checkout -q FETCH_HEAD

BUILD=$SRC/libvmaf/build
meson setup "$BUILD" "$SRC/libvmaf" --reconfigure --buildtype=release \
    -Denable_tests=false -Denable_docs=false -Denable_cuda="$CUDA" \
    --prefix "$PREFIX" --libdir lib
ninja -C "$BUILD" install

echo "libvmaf installed in $PREFIX - now run: make"
