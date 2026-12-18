#!/usr/bin/env python3
"""Fetch Netflix/vmaf and build libvmaf (any OS), into ./libvmaf-install.

    python scripts/build_libvmaf.py                                  # CUDA build
    python scripts/build_libvmaf.py --cpu                            # CPU-only libvmaf (no nvcc needed)
    python scripts/build_libvmaf.py --nv-codec-headers C:\\src\\nv-codec-headers\\include
    python scripts/build_libvmaf.py --ref v3.2.1 --prefix D:\\libvmaf

Needs git, meson, ninja and a C compiler (on Windows run it from the "x64 Native Tools Command Prompt for VS");
the CUDA build also needs the CUDA toolkit (nvcc) and nv-codec-headers
(https://github.com/FFmpeg/nv-codec-headers; on Windows just clone it and pass its include directory).
Then configure this project with -DVMAF_ROOT=<prefix> (or `make` on Linux)."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTED_COMMIT = "3e3ccd9c690d70903e6427601882bce78efd785d"      # the libvmaf commit this was tested against


def run(cmd, cwd=None):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default=os.environ.get("VMAF_URL", "https://github.com/Netflix/vmaf.git"))
    ap.add_argument("--ref", default=os.environ.get("VMAF_REF", TESTED_COMMIT), help="tag, branch or commit")
    ap.add_argument("--prefix", default=os.environ.get("PREFIX", str(ROOT / "libvmaf-install")))
    ap.add_argument("--cpu", action="store_true", help="build libvmaf without CUDA")
    ap.add_argument("--nv-codec-headers", help="directory containing ffnvcodec/dynlink_loader.h")
    a = ap.parse_args()
    if os.environ.get("CUDA", "").lower() == "false":
        a.cpu = True

    src = ROOT / "vmaf-src"
    if not (src / ".git").is_dir():
        run(["git", "init", "-q", src])
        run(["git", "remote", "add", "origin", a.url], cwd=src)
    run(["git", "fetch", "-q", "--depth", "1", "origin", a.ref], cwd=src)
    run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=src)

    build = src / "libvmaf" / "build"
    cmd = ["meson", "setup", build, src / "libvmaf", "--buildtype=release", "-Denable_tests=false", "-Denable_docs=false",
           f"-Denable_cuda={'false' if a.cpu else 'true'}",
           f"-Denable_asm={'true' if shutil.which('nasm') else 'false'}",       # x86 assembly needs nasm
           "--prefix", a.prefix, "--libdir", "lib"]
    if build.exists():
        cmd.append("--reconfigure")
    if a.nv_codec_headers:
        inc = Path(a.nv_codec_headers).resolve().as_posix()
        cmd += [f"-Dc_args=-I{inc}", f"-Dcpp_args=-I{inc}"]
    run(cmd)
    run(["ninja", "-C", build, "install"])
    print(f"\nlibvmaf installed in {a.prefix}\nnext: cmake -S . -B build -DVMAF_ROOT={a.prefix}   (Linux: make)")


if __name__ == "__main__":
    sys.exit(main())
