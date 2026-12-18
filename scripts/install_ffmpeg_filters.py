#!/usr/bin/env python3
"""Install the psnr_cuda / ssim_cuda filters into an FFmpeg 9.1 source tree (any OS).

    python scripts/install_ffmpeg_filters.py C:\\src\\FFmpeg        (or /path/to/FFmpeg)

Applies ffmpeg/patches/*.patch (registration in libavfilter/Makefile, allfilters.c and configure) and copies
ffmpeg/libavfilter/vf_{psnr,ssim}_cuda.{c,cu} into libavfilter/. Needs git on PATH."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv):
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 1
    src = Path(argv[0])
    if not (src / "libavfilter" / "allfilters.c").is_file():
        print(f"{src} does not look like an FFmpeg source tree", file=sys.stderr)
        return 1
    for patch in sorted((ROOT / "ffmpeg" / "patches").glob("*.patch")):
        applied = subprocess.run(["git", "apply", "--check", "-R", str(patch)], cwd=src, capture_output=True).returncode == 0
        if applied:
            print(f"{patch.name}: already applied")
            continue
        r = subprocess.run(["git", "apply", str(patch)], cwd=src)
        if r.returncode != 0:
            print(f"could not apply {patch.name} (use a clean FFmpeg n9.1 tree)", file=sys.stderr)
            return r.returncode
        print(f"applied {patch.name}")
    for f in sorted((ROOT / "ffmpeg" / "libavfilter").iterdir()):
        shutil.copyfile(f, src / "libavfilter" / f.name)
        print(f"copied {f.name}")
    print("now configure FFmpeg with --enable-ffnvcodec and --enable-cuda-nvcc (or --enable-cuda-llvm); see README")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
