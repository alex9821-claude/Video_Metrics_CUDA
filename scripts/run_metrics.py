#!/usr/bin/env python3
"""run_metrics.py - GPU PSNR / SSIM / VMAF between any two videos, using stock ffmpeg + cuda_metrics.

    python scripts/run_metrics.py [-s WxH] [-p PIXFMT] [cuda_metrics options] REFERENCE DISTORTED
    python scripts/run_metrics.py -m psnr,ssim,vmaf -o out.csv reference.mov encoded.mp4
    python scripts/run_metrics.py -p yuv420p10le -m vmaf -O vmaf.model=vmaf_v0.6.1neg ref.mov enc.mp4

Works on Windows, Linux and macOS (no named pipes needed). ffmpeg decodes both inputs, scales them to
one size, converts them to one pixel format and writes them side by side as one raw stream (hstack,
pairing frames by index); that stream goes to `cuda_metrics --sbs` through a pipe.

Options consumed here:
  -s WxH             frame size (default: the reference's size, via ffprobe)
  -p PIXFMT          pixel format (default yuv420p; the width must be even for 4:2:0 / 4:2:2)
  --ref-args ARGS    extra ffmpeg input options for REFERENCE, e.g. "-f rawvideo -pix_fmt yuv420p -s 1920x1080"
  --dist-args ARGS   the same for DISTORTED
  --ffmpeg PATH, --ffprobe PATH, --cuda-metrics PATH   program locations
                     (or the environment variables FFMPEG, FFPROBE, VMC_CUDA_METRICS)
Everything else (-m, -O, -o, -n, -d, --cpu, --verify, -q) is passed to cuda_metrics.
"""
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_cuda_metrics(explicit=None):
    exe = "cuda_metrics.exe" if os.name == "nt" else "cuda_metrics"
    cands = [explicit, os.environ.get("VMC_CUDA_METRICS")]
    for d in (ROOT, ROOT / "build", ROOT / "build" / "Release", ROOT / "build" / "Debug", ROOT / "build-cpu"):
        cands.append(d / exe)
    for c in cands:
        if c and Path(c).is_file():
            return str(c)
    raise SystemExit("cuda_metrics not found: build it (see README), or pass --cuda-metrics / set VMC_CUDA_METRICS")


def split_args(s):
    return shlex.split(s, posix=(os.name != "nt")) if s else []


def parse(argv):
    opts = {"size": None, "pix": "yuv420p", "ref_args": [], "dist_args": [], "ffmpeg": os.environ.get("FFMPEG", "ffmpeg"),
            "ffprobe": os.environ.get("FFPROBE", "ffprobe"), "cm": None}
    passthrough, i = [], 0
    value_opts = {"-s": "size", "-p": "pix", "--ffmpeg": "ffmpeg", "--ffprobe": "ffprobe", "--cuda-metrics": "cm"}
    while i < len(argv) - 2:                     # the last two arguments are REFERENCE and DISTORTED
        a = argv[i]
        if a in value_opts:
            opts[value_opts[a]] = argv[i + 1]
            i += 2
        elif a in ("--ref-args", "--dist-args"):
            opts[a[2:].replace("-", "_")] = split_args(argv[i + 1])
            i += 2
        else:
            passthrough.append(a)
            i += 1
    if len(argv) - i != 2:
        print(__doc__, file=sys.stderr)
        raise SystemExit(1)
    return opts, passthrough, argv[-2], argv[-1]


def main(argv):
    opts, passthrough, ref, dist = parse(argv)
    size = opts["size"]
    if not size:
        if opts["ref_args"]:
            raise SystemExit("-s WxH is required together with --ref-args")
        out = subprocess.run([opts["ffprobe"], "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=width,height", "-of", "csv=s=x:p=0", ref], capture_output=True, text=True)
        size = out.stdout.strip()
        if out.returncode != 0 or "x" not in size:
            raise SystemExit("could not read the reference size with ffprobe; pass -s WxH\n" + out.stderr)
    w, h = size.split("x")
    pix = opts["pix"]

    # same synthetic timestamps on both sides, so frames pair up by index and not by pts
    chain = lambda i: f"[{i}:v]scale={w}:{h}:flags=bicubic,format={pix},setpts=N/(30*TB)[v{i}]"
    graph = f"{chain(0)};{chain(1)};[v0][v1]hstack=inputs=2:shortest=1"
    ffmpeg_cmd = ([opts["ffmpeg"], "-nostdin", "-v", "error"] + opts["ref_args"] + ["-i", ref] + opts["dist_args"] +
                  ["-i", dist, "-filter_complex", graph, "-an", "-sn", "-dn", "-fps_mode", "passthrough",
                   "-pix_fmt", pix, "-f", "rawvideo", "pipe:1"])
    cm_cmd = [find_cuda_metrics(opts["cm"]), "-s", f"{w}x{h}", "-p", pix, "--sbs"] + passthrough + ["-"]

    ff = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE)
    cm = subprocess.Popen(cm_cmd, stdin=ff.stdout)
    ff.stdout.close()                            # so ffmpeg gets SIGPIPE / EPIPE if cuda_metrics stops early
    rc = cm.wait()
    if ff.poll() is None and "-n" in passthrough:
        ff.terminate()
    ff_rc = ff.wait()
    if rc == 0 and ff_rc != 0 and "-n" not in passthrough:
        print(f"ffmpeg failed ({ff_rc}): {' '.join(ffmpeg_cmd)}", file=sys.stderr)
        return ff_rc
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
