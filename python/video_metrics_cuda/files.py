"""Metrics between two video files, by running scripts/run_metrics.py (stock ffmpeg + cuda_metrics)."""
import os
import subprocess
import sys
from pathlib import Path

from .core import Result
from .pixfmt import parse_pix_fmt


def _root():
    env = os.environ.get("VIDEO_METRICS_CUDA_ROOT")
    return Path(env) if env else Path(__file__).resolve().parents[2]


def find_cuda_metrics(root=None):
    """Path of the built cuda_metrics program (repository root, build/, build/Release, ...), or None."""
    root = Path(root) if root else _root()
    exe = "cuda_metrics.exe" if os.name == "nt" else "cuda_metrics"
    cands = [os.environ.get("VMC_CUDA_METRICS")] + [root / d / exe for d in
             (".", "build", "build/Release", "build/Debug", "build-cpu")]
    for c in cands:
        if c and Path(c).is_file():
            return str(c)
    return None


def compute_files(ref, dist, *, metrics=("psnr", "ssim"), pix_fmt="yuv420p", size=None, options=None,
                  cpu=False, extra_args=(), root=None, timeout=None):
    """Decode both videos with ffmpeg and run the `cuda_metrics` program on them.

    `root` is the repository (default: where this package lives, or $VIDEO_METRICS_CUDA_ROOT); it must
    contain scripts/run_metrics.py and a built `cuda_metrics`. size="WxH" overrides the reference's size.
    ffmpeg / ffprobe are taken from PATH ($FFMPEG / $FFPROBE override). Returns a Result."""
    root = Path(root) if root else _root()
    script = root / "scripts" / "run_metrics.py"
    if not script.is_file():
        raise FileNotFoundError(f"{script} not found; pass root= or set VIDEO_METRICS_CUDA_ROOT")
    cm = find_cuda_metrics(root)
    if not cm:
        raise FileNotFoundError("cuda_metrics is not built (see the README), or set VMC_CUDA_METRICS")
    cmd = [sys.executable, str(script), "-p", pix_fmt, "-m", ",".join(metrics), "--cuda-metrics", cm]
    if size:
        cmd += ["-s", size]
    if cpu:
        cmd.append("--cpu")
    for key, val in (options or {}).items():
        for v in (val if isinstance(val, (list, tuple)) else [val]):
            cmd += ["-O", f"{key}={v}"]
    cmd += list(extra_args) + [str(ref), str(dist)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({proc.returncode}):\n{proc.stderr.strip()}")
    frames = []
    for line in proc.stdout.splitlines():
        if not line.startswith("n:"):
            continue
        row = {}
        for tok in line.split()[1:]:
            k, _, v = tok.rpartition(":")
            row[k] = float(v)
        frames.append(row)
    summary = "\n".join(l for l in proc.stderr.splitlines() if l.startswith(("PSNR", "SSIM", "VMAF"))) + "\n"
    return Result(frames, summary, parse_pix_fmt(pix_fmt))
