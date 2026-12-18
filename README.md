# Video Metrics CUDA

GPU video quality metrics for FFmpeg workflows: **PSNR**, **SSIM** and **VMAF**.

Three ways to use them:

| | What it is | Use it when |
|---|---|---|
| **`cuda_metrics`** (`src/`) | One program, one build. Reads raw frames; **stock ffmpeg** (any version) does the decoding. Each metric is its own source file. | You don't want to patch or rebuild FFmpeg. |
| **Python wrapper** (`python/`) | `video_metrics_cuda`: the same kernels from Python, on numpy arrays or GPU arrays (CuPy / PyTorch), through a C shared library. | You want to test or use the metrics inside another program or training/evaluation code. |
| **FFmpeg filters** (`ffmpeg/`) | `psnr_cuda` and `ssim_cuda`, filters that work directly on CUDA hardware frames in FFmpeg 9.1. | Frames are already on the GPU (NVDEC) inside an FFmpeg pipeline. |

**Platforms:** Linux (Makefile or CMake) and **Windows** (CMake with Visual Studio + the CUDA toolkit; this is the `windows` branch).
See [Windows](#windows).

PSNR and SSIM follow FFmpeg's software `psnr` / `ssim` filters, so numbers are comparable.
VMAF uses [Netflix/vmaf](https://github.com/Netflix/vmaf): its CUDA backend (VIF, ADM and motion kernels) is the
base of the CUDA code, this repo only feeds it.

## Layout

```
Makefile                 the build file on Linux: cuda_metrics, libvmaf, FFmpeg filter install, self test
CMakeLists.txt           the build file on Windows (also works on Linux): cuda_metrics, the shared library, ctest
cmake/mingw-w64-x86_64.cmake   toolchain file to cross-compile the Windows build from Linux (CPU-only)
src/common.h             pixel formats + the Metric interface every metric implements
src/psnr.cu              PSNR metric   (CUDA kernel + CPU reference)
src/ssim.cu              SSIM metric   (CUDA kernels + CPU reference)
src/vmaf.cpp             VMAF metric   (on libvmaf's CUDA backend)
src/reduce.cuh           block-reduction helpers shared by the CUDA metrics
src/main.cu              CLI and frame pipeline (no metric code)
src/capi.cpp             C API of the same metrics, built as libvideometrics_cuda.so for the Python wrapper
python/video_metrics_cuda/  the Python package (ctypes; needs numpy)
python/tests/            unit tests (numpy reference implementations, GPU-vs-CPU, libvmaf comparison)
scripts/run_metrics.sh   ffmpeg -> named pipes -> cuda_metrics, for any two video files (Linux/macOS)
scripts/run_metrics.py   the same on every OS, without named pipes: ffmpeg writes both videos side by side to a pipe
scripts/build_libvmaf.sh / .py   fetch and build Netflix libvmaf (`make libvmaf` runs the .sh)
scripts/selftest.sh / .py        GPU-vs-CPU cross-check on synthetic clips (`make test` / ctest)
scripts/install_ffmpeg_filters.py   applies the patch and copies the filter sources into an FFmpeg tree, any OS
ffmpeg/libavfilter/      vf_psnr_cuda.{c,cu}, vf_ssim_cuda.{c,cu}
ffmpeg/patches/          registration of the filters in FFmpeg's Makefile, allfilters.c and configure
```

Adding a metric means adding one file that implements `Metric` (see `src/common.h`), a factory
declaration, and one line in `main.cu` and the Makefile.

## Build on Linux (one Makefile for everything)

```sh
make                       # cuda_metrics with PSNR + SSIM, and VMAF if libvmaf is found (nvcc, CUDA 11.5+)
make ARCH="-gencode arch=compute_86,code=sm_86"    # pick a GPU architecture instead of -arch=native

make libvmaf               # optional: fetch + build Netflix libvmaf with CUDA into ./libvmaf-install ...
make                       # ... then rebuild so cuda_metrics includes the vmaf metric

make test                  # GPU-vs-CPU self test
make lib                   # shared library for the Python wrapper: build/libvideometrics_cuda.so
make test-python           # unit tests of the Python wrapper
make ffmpeg-filters FFMPEG_SRC=/path/to/FFmpeg     # install psnr_cuda / ssim_cuda into an FFmpeg n9.1 tree
make CPU_ONLY=1            # no CUDA at all: CPU implementations only (use --cpu)
```

`make libvmaf` needs git, meson, ninja, the CUDA toolkit and
[nv-codec-headers](https://github.com/FFmpeg/nv-codec-headers) (`sudo make install` there).
`CUDA=false make libvmaf` builds a CPU-only libvmaf. Set `VMAF=0` to leave the vmaf metric out.

## Windows

Everything builds with CMake. You need: Visual Studio 2019/2022 with the C++ workload, the
[CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (nvcc), CMake 3.18+, Python 3.8+ and git; Ninja is optional
(`pip install ninja meson`). Run the commands from the **x64 Native Tools Command Prompt for VS** so that nvcc finds `cl.exe`.

```bat
:: 1. optional, for VMAF: libvmaf with its CUDA backend (clone nv-codec-headers anywhere, only its headers are used)
git clone https://github.com/FFmpeg/nv-codec-headers C:\src\nv-codec-headers
python scripts\build_libvmaf.py --nv-codec-headers C:\src\nv-codec-headers\include
::   (python scripts\build_libvmaf.py --cpu   builds a CPU-only libvmaf instead; no nvcc needed)

:: 2. cuda_metrics.exe and videometrics_cuda.dll
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DVMAF_ROOT=%CD%\libvmaf-install
cmake --build build

:: 3. test, then use
ctest --test-dir build --output-on-failure
python scripts\run_metrics.py -m psnr,ssim,vmaf reference.mp4 encoded.mp4
```

Set `-DCMAKE_CUDA_ARCHITECTURES` to your GPU's compute capability (86 = RTX 30xx, 89 = RTX 40xx, 75 = RTX 20xx); the
default `native` needs the GPU to be present at build time. Leave out `-DVMAF_ROOT` to build without VMAF, add
`-DVMC_CPU_ONLY=ON` to build without CUDA at all (then run with `--cpu`). With the Visual Studio generator
(`-G "Visual Studio 17 2022" -A x64`) the binaries land in `build\Release`; the scripts and the Python wrapper look in
`build`, `build\Release` and `build\Debug`. libvmaf's DLL is copied next to `cuda_metrics.exe` by the build.

**Python wrapper:** `pip install -e python`, then either set `VIDEO_METRICS_CUDA_LIB=...\build\videometrics_cuda.dll`
or leave it unset (the build directories are searched). The wrapper registers the library's folder,
`libvmaf-install\bin`, `%VMAF_ROOT%\bin` and every folder in `%VIDEO_METRICS_CUDA_DLL_DIRS%` as DLL search paths.

**FFmpeg filters on Windows:** FFmpeg itself is built with MSYS2 (`--toolchain=msvc`, from the same Native Tools prompt):

```sh
python scripts/install_ffmpeg_filters.py /c/src/FFmpeg          # applies the patch, copies the four sources
cd /c/src/FFmpeg && ./configure --toolchain=msvc --enable-nonfree --enable-ffnvcodec --enable-cuda-nvcc --enable-libvmaf ... && make -j
```

(needs nv-codec-headers on the include path; `--enable-cuda-llvm` also works and needs no `--enable-nonfree`.)

What differs from Linux: CMake instead of the Makefile, Python scripts instead of bash (`run_metrics.py` has no
named pipes: ffmpeg pairs the two videos with `hstack` and `cuda_metrics --sbs` reads the result from stdin), the
shared library is a `.dll`, and the sources use no POSIX-only calls (`summary()` returns a string instead of using
`open_memstream`, timing uses `std::chrono`, stdin is switched to binary mode).

## Use `cuda_metrics`

```sh
# any two videos, any codecs: ffmpeg decodes, scales to the reference size and pipes raw frames in
scripts/run_metrics.sh reference.mkv encoded.mp4
scripts/run_metrics.sh -m psnr,ssim,vmaf -o out.csv reference.mov encoded.mp4
scripts/run_metrics.sh -p yuv420p10le -m vmaf -O vmaf.model=vmaf_v0.6.1neg ref.mov enc.mp4
python scripts/run_metrics.py -m psnr,ssim,vmaf ref.mov enc.mp4     # same, on Windows too (no named pipes)

# or raw frames directly
./cuda_metrics -s 1920x1080 -p yuv420p -m psnr,ssim ref.yuv dist.yuv
```

| Option | |
|---|---|
| `-s WxH` | frame size (required) |
| `-p PIXFMT` | `gray`, `yuv420p`, `yuv422p`, `yuv440p`, `yuv444p`, with 9/10/12/14/16 bits as in `yuv420p10le` (VMAF: 8/10/12/16 bit, no 4:4:0, even dimensions) |
| `-m LIST` | metrics, comma separated: `psnr,ssim,vmaf` (default `psnr,ssim`) |
| `-O M.K=V` | option for metric M. VMAF: `model` (repeatable: `vmaf_v0.6.1`, `vmaf_v0.6.1neg`, `vmaf_4k_v0.6.1` or a `.json` path), `feature` (e.g. `psnr`, `ciede`), `output` (`.json/.xml/.csv/.sub`), `threads`, `subsample` |
| `-o FILE` | per-frame CSV |
| `-n N`, `-d DEVICE`, `-q` | stop after N frames, CUDA device, no per-frame output |
| `--cpu` | run the CPU implementations instead of the GPU |
| `--verify N` | compare the first N frames against the CPU implementation, print `OK` / `MISMATCH` |
| `--sbs` | one input holding side-by-side frames (reference left, distorted right, width 2W), as written by ffmpeg's `hstack`; what `run_metrics.py` uses |

Per-frame values go to stdout (`n:1 mse_avg:... psnr_y:... ssim_all:... vmaf:...`), the summary to stderr.
With VMAF selected, rows are printed at the end, because VMAF's temporal features are only final after a flush.
`scripts/run_metrics.sh` / `run_metrics.py` need `ffmpeg` (5.1+) and `ffprobe` (or the `FFMPEG` / `FFPROBE` environment variables).
`run_metrics.py` pairs frames by index and also takes `--ref-args` / `--dist-args` (extra ffmpeg input options, e.g. for raw files).

## Python wrapper

```sh
make lib                                            # (make CPU_ONLY=1 lib for a CPU-only library)
export VIDEO_METRICS_CUDA_LIB=$PWD/build/libvideometrics_cuda.so
pip install -e python                               # or: export PYTHONPATH=$PWD/python
```

```python
import numpy as np
import video_metrics_cuda as vmc

# frames are (Y, U, V) planes: uint8, or uint16 for > 8 bit; shapes/format inferred (yuv420p here)
res = vmc.compute(ref_frames, dist_frames, metrics=("psnr", "ssim", "vmaf"))
res["psnr_y"]            # numpy array with one value per frame
res[3]                   # dict with every value of frame 3
res.pooled()             # whole-clip numbers, defined like FFmpeg's summaries (PSNR from mean MSE, ...)
print(res.summary)       # the same text `cuda_metrics` prints

# one pair of frames
vmc.compute_frame(ref, dist, metrics=("psnr", "ssim"))

# RGB images: converted to yuv444p (BT.709, limited range by default; see rgb_to_yuv444)
vmc.compute_frame(rgb_a, rgb_b, color="rgb")

# 10-bit, 4:2:2, gray ...
vmc.compute(refs, dists, pix_fmt="yuv422p10le")                       # uint16 planes
vmc.compute(gray_refs, gray_dists, pix_fmt="gray")                    # 2-D arrays

# streaming, e.g. inside an evaluation loop
with vmc.Session(1920, 1080, "yuv420p", metrics=("psnr", "ssim", "vmaf")) as s:
    for ref, dist in pairs:
        vals = s.add_frame(ref, dist)     # PSNR / SSIM of this frame, immediately
    res = s.finish()                      # VMAF scores and the summary arrive here

# frames already on the GPU (CuPy, PyTorch CUDA tensors, Numba): no host round trip for PSNR / SSIM
s.add_frame_device(ref_gpu, dist_gpu)     # one contiguous buffer per frame, planes concatenated (Y, U, V)

# VMAF options, like `cuda_metrics -O vmaf.model=...`
vmc.compute(refs, dists, metrics=("vmaf",), options={"vmaf.model": ["vmaf_v0.6.1", "vmaf_v0.6.1neg"],
                                                      "vmaf.feature": "psnr"})

# two video files (any codec): runs ffmpeg + cuda_metrics, see scripts/run_metrics.py
vmc.compute_files("ref.mkv", "enc.mp4", metrics=("psnr", "ssim", "vmaf"))

vmc.capabilities()       # {'cuda': True, 'vmaf': True, 'vmaf_cuda': True, 'version': '1.0'}
```

`cpu=True` runs the CPU implementations (also the only mode of a `CPU_ONLY` library). `device=N` picks the GPU.
VMAF's per-frame scores (and the summary) are only available after `finish()`; `compute()` does that for you.
Errors become Python exceptions; a CUDA failure does not kill the interpreter. Set `VMC_VERBOSE=1` to see which backend
libvmaf selected. Other languages can use the C API in `src/capi.cpp` directly (`vmc_create`, `vmc_add_frame`,
`vmc_add_frame_device`, `vmc_finish`, `vmc_result_json`).

## FFmpeg filters

Targets FFmpeg **9.1**. Both filters take two CUDA hardware-frame inputs (`main`, `reference`) and pass `main`
through unchanged; results go to `lavfi.psnr.*` / `lavfi.ssim.*` frame metadata, an optional `stats_file`, and a
summary at exit.

```sh
make ffmpeg-filters FFMPEG_SRC=~/FFmpeg            # applies the patch, copies the four source files
cd ~/FFmpeg
./configure --enable-nonfree --enable-ffnvcodec --enable-cuda-nvcc \
  --extra-cflags=-I/usr/local/cuda/include --extra-ldflags=-L/usr/local/cuda/lib64 \
  --nvccflags="-gencode arch=compute_86,code=sm_86 -O2"
make -j"$(nproc)"

ffmpeg -hwaccel cuda -hwaccel_output_format cuda -i distorted.mp4 \
       -hwaccel cuda -hwaccel_output_format cuda -i reference.mp4 \
       -lavfi "[0:v][1:v]ssim_cuda=stats_file=ssim.log" -f null -
```

`--enable-cuda-llvm` (clang) works instead of `--enable-cuda-nvcc` and needs no `--enable-nonfree`. Both inputs must
have the same size and pixel format; otherwise convert one with `scale_cuda=format=nv12`. (FFmpeg also has its own
`libvmaf` filters; VMAF is deliberately not duplicated here.)

## What has been tested

No GPU was available while writing this, so **nothing has run on real hardware yet.** What was checked:

* `cuda_metrics` was built CPU-only (`make CPU_ONLY=1`) and run with all three metrics on 8-bit and 10-bit clips
  (including an odd-sized one) against FFmpeg's software `psnr` / `ssim` and libvmaf's own `vmaf` tool: SSIM and
  VMAF identical to the last digit (including every libvmaf feature in the JSON), PSNR/MSE identical to FFmpeg's
  printed precision. CSV output, stdin input, truncated input, multiple VMAF models and the error paths were
  exercised. This validates the pipeline, the metric definitions and the CPU reference implementations.
* The Python wrapper has 21 unit tests (`make test-python`): PSNR and SSIM compared with independent numpy
  implementations of the metric definitions (8/10/12-bit, 4:2:0 / 4:2:2 / 4:4:4 / gray, an odd frame size), RGB
  conversion, streaming vs batch, error handling, and VMAF compared with libvmaf's own `vmaf` tool (identical to
  1e-9). They ran against the CPU-only library; the GPU-vs-CPU and GPU-array tests are skipped without a GPU.
* **Windows (this branch):** the sources, the DLL and the tools were cross-compiled with mingw-w64 from Linux
  (`cmake/mingw-w64-x86_64.cmake`, CPU-only): `cuda_metrics.exe` and `videometrics_cuda.dll` build without warnings, the
  DLL exports all `vmc_*` functions under their plain names and both import only `KERNEL32.dll` / `msvcrt.dll`.
  `CMakeLists.txt` was exercised natively on Linux (CPU-only, with libvmaf, `ctest`: self test and the Python tests
  pass) and the cross-platform scripts (`run_metrics.py` with real H.264 files, scaling and size detection,
  `selftest.py`, `install_ffmpeg_filters.py`) were run on Linux. **Not tested:** executing the Windows binaries (Wine
  does not work in the build environment), MSVC, nvcc and libvmaf on Windows, and the build instructions above
  on a real machine. Please run `ctest` first and report what breaks.
* All CUDA sources compile to PTX for sm_50 / 75 / 86 / 90 (clang's CUDA mode) and the PTX assembles with `ptxas`;
  the CUDA-mode build commands of the Makefile were dry-run (including `make lib`). `vmaf.cpp` and `capi.cpp` were syntax-checked in its
  `HAVE_CUDA` configuration (libvmaf's CUDA backend itself needs `nvcc` and a GPU).
* The FFmpeg filters compile against the n9.1 headers, their kernels also with FFmpeg's `--enable-cuda-llvm` flags,
  and their math was run on the CPU through an emulation of the CUDA execution model with the filters' launch
  geometry (identical SSIM, PSNR within printed precision). `make ffmpeg-filters` was run on a clean n9.1 tree.

First thing to run on a GPU machine: `make test` and `make test-python` (or `./cuda_metrics --verify 3 ...` on your own
clips), which should end with `OK`; then run once with `-m vmaf` and look for `libvmaf ..., CUDA backend` on stderr.

## License

* `src/` except `vmaf.cpp`, `python/`, and `ffmpeg/`: LGPL 2.1 or later, like FFmpeg.
* `src/vmaf.cpp`: BSD+Patent, matching libvmaf, which it links. libvmaf is fetched from Netflix, not copied here.
