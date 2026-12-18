"""Video Metrics CUDA: GPU PSNR, SSIM and VMAF from Python.

    import video_metrics_cuda as vmc
    result = vmc.compute(ref_frames, dist_frames, metrics=("psnr", "ssim", "vmaf"))
    print(result.pooled())

Needs the shared library built by `make lib` (set VIDEO_METRICS_CUDA_LIB, or build in the checkout).
"""
from ._native import load as load_library
from .color import rgb_to_yuv444
from .core import Result, Session, capabilities, compute, compute_frame
from .files import compute_files, find_cuda_metrics
from .pixfmt import PixFmt, pack_frame, parse_pix_fmt

__all__ = ["Session", "Result", "compute", "compute_frame", "compute_files", "capabilities", "load_library",
           "find_cuda_metrics", "rgb_to_yuv444", "parse_pix_fmt", "pack_frame", "PixFmt"]
__version__ = "1.0.0"
