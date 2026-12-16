# Video_Metrics_CUDA

GPU video quality metrics for FFmpeg workflows: **PSNR**, **SSIM** and **VMAF**.

Two ways to use them:

| | What it is | Use it when |
|---|---|---|
| **`cuda_metrics`** (`src/`) | One program, one build. Reads raw frames; **stock ffmpeg** (any version) does the decoding. Each metric is its own source file. | You don't want to patch or rebuild FFmpeg. |
| **FFmpeg filters** (`ffmpeg/`) | `psnr_cuda` and `ssim_cuda`, filters that work directly on CUDA hardware frames in FFmpeg 9.1. | Frames are already on the GPU (NVDEC) inside an FFmpeg pipeline. |

PSNR and SSIM follow FFmpeg's software `psnr` / `ssim` filters, so numbers are comparable.
VMAF uses [Netflix/vmaf](https://github.com/Netflix/vmaf): its CUDA backend (VIF, ADM and motion kernels) is the
base of the CUDA code, this repo only feeds it.

## Layout

```
Makefile                 the one build file: cuda_metrics, libvmaf, FFmpeg filter install, self test
src/common.h             pixel formats + the Metric interface every metric implements
src/psnr.cu              PSNR metric   (CUDA kernel + CPU reference)
src/ssim.cu              SSIM metric   (CUDA kernels + CPU reference)
src/vmaf.cpp             VMAF metric   (on libvmaf's CUDA backend)
src/reduce.cuh           block-reduction helpers shared by the CUDA metrics
src/main.cu              CLI and frame pipeline (no metric code)
scripts/run_metrics.sh   ffmpeg -> named pipes -> cuda_metrics, for any two video files
scripts/build_libvmaf.sh fetches and builds Netflix libvmaf (called by `make libvmaf`)
scripts/selftest.sh      GPU-vs-CPU cross-check on synthetic clips (`make test`)
ffmpeg/libavfilter/      vf_psnr_cuda.{c,cu}, vf_ssim_cuda.{c,cu}
ffmpeg/patches/          registration of the filters in FFmpeg's Makefile, allfilters.c and configure
```

Adding a metric means adding one file that implements `Metric` (see `src/common.h`), a factory
declaration, and one line in `main.cu` and the Makefile.

## Build (one Makefile for everything)

```sh
make                       # cuda_metrics with PSNR + SSIM, and VMAF if libvmaf is found (nvcc, CUDA 11.5+)
make ARCH="-gencode arch=compute_86,code=sm_86"    # pick a GPU architecture instead of -arch=native

make libvmaf               # optional: fetch + build Netflix libvmaf with CUDA into ./libvmaf-install ...
make                       # ... then rebuild so cuda_metrics includes the vmaf metric

make test                  # GPU-vs-CPU self test
make ffmpeg-filters FFMPEG_SRC=/path/to/FFmpeg     # install psnr_cuda / ssim_cuda into an FFmpeg n9.1 tree
make CPU_ONLY=1            # no CUDA at all: CPU implementations only (use --cpu)
```

`make libvmaf` needs git, meson, ninja, the CUDA toolkit and
[nv-codec-headers](https://github.com/FFmpeg/nv-codec-headers) (`sudo make install` there).
`CUDA=false make libvmaf` builds a CPU-only libvmaf. Set `VMAF=0` to leave the vmaf metric out.

## Use `cuda_metrics`

```sh
# any two videos, any codecs: ffmpeg decodes, scales to the reference size and pipes raw frames in
scripts/run_metrics.sh reference.mkv encoded.mp4
scripts/run_metrics.sh -m psnr,ssim,vmaf -o out.csv reference.mov encoded.mp4
scripts/run_metrics.sh -p yuv420p10le -m vmaf -O vmaf.model=vmaf_v0.6.1neg ref.mov enc.mp4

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

Per-frame values go to stdout (`n:1 mse_avg:... psnr_y:... ssim_all:... vmaf:...`), the summary to stderr.
With VMAF selected, rows are printed at the end, because VMAF's temporal features are only final after a flush.
`scripts/run_metrics.sh` needs `ffmpeg` (5.1+) and `ffprobe` (or the `FFMPEG` / `FFPROBE` environment variables).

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
* All CUDA sources compile to PTX for sm_50 / 75 / 86 / 90 (clang's CUDA mode) and the PTX assembles with `ptxas`;
  the CUDA-mode build commands of the Makefile were dry-run. `vmaf.cpp` was syntax-checked in its
  `HAVE_CUDA` configuration (libvmaf's CUDA backend itself needs `nvcc` and a GPU).
* The FFmpeg filters compile against the n9.1 headers, their kernels also with FFmpeg's `--enable-cuda-llvm` flags,
  and their math was run on the CPU through an emulation of the CUDA execution model with the filters' launch
  geometry (identical SSIM, PSNR within printed precision). `make ffmpeg-filters` was run on a clean n9.1 tree.

First thing to run on a GPU machine: `make test` (or `./cuda_metrics --verify 3 ...` on your own clips), which
should end with `OK`; then run once with `-m vmaf` and look for `libvmaf ..., CUDA backend` on stderr.

## License

* `src/` except `vmaf.cpp`, and `ffmpeg/`: LGPL 2.1 or later, like FFmpeg.
* `src/vmaf.cpp`: BSD+Patent, matching libvmaf, which it links. libvmaf is fetched from Netflix, not copied here.
