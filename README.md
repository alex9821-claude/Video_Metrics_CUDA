# ffmpeg-cuda-metrics

GPU-accelerated video quality metrics for FFmpeg, as two new CUDA filters:

| Filter      | Metric | Output |
|-------------|--------|--------|
| `psnr_cuda` | PSNR / MSE per component and overall | `lavfi.psnr.*` metadata, optional stats file, summary at exit |
| `ssim_cuda` | SSIM per component and overall (same 4x4-block / 8x8-window scheme as the software `ssim` filter) | `lavfi.ssim.*` metadata, optional stats file, summary at exit |

Both take two CUDA hardware-frame inputs (`main`, `reference`) and pass `main` through unchanged.
Supported: any CUDA `sw_format` (yuv420p, nv12, yuv444p, p010, p016, yuv444p16, ...), 8 to 16 bit.

Targets **FFmpeg 9.1** (`FFFilter` / `FilterLink` APIs). The host code was syntax-checked against the
n9.1 headers and the patch applies cleanly to the n9.1 tag. **The kernels have not been run on a GPU yet.**

## Install

```sh
git clone --branch n9.1 https://github.com/FFmpeg/FFmpeg.git && cd FFmpeg
git apply /path/to/ffmpeg-cuda-metrics/patches/0001-avfilter-add-psnr_cuda-and-ssim_cuda.patch
cp /path/to/ffmpeg-cuda-metrics/libavfilter/vf_{psnr,ssim}_cuda.{c,cu} libavfilter/

./configure --enable-nonfree --enable-ffnvcodec --enable-cuda-nvcc \
  --extra-cflags=-I/usr/local/cuda/include --extra-ldflags=-L/usr/local/cuda/lib64 \
  --nvccflags="-gencode arch=compute_86,code=sm_86 -O2"
make -j"$(nproc)"
```

Use `--enable-cuda-llvm` instead of `--enable-cuda-nvcc` if you prefer clang (no `--enable-nonfree` needed).
Change `compute_86` / `sm_86` to match your GPU.

## Use

```sh
ffmpeg -hwaccel cuda -hwaccel_output_format cuda -i distorted.mp4 \
       -hwaccel cuda -hwaccel_output_format cuda -i reference.mp4 \
       -lavfi "[0:v][1:v]psnr_cuda=stats_file=psnr.log" -f null -

ffmpeg ... -lavfi "[0:v][1:v]ssim_cuda=stats_file=ssim.log" -f null -
```

Both inputs must have the same size and pixel format; otherwise convert one with `scale_cuda=format=nv12`.

## Validating against the CPU filters

Decode to system memory and compare with the software filters:

```sh
ffmpeg -i distorted.mp4 -i reference.mp4 -lavfi "[0:v][1:v]ssim=stats_file=cpu.log" -f null -
```

PSNR should match exactly. SSIM should agree to about 6 decimals (the GPU uses double precision where the CPU uses float).

## License

LGPL 2.1 or later, like FFmpeg.
