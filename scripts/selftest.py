#!/usr/bin/env python3
"""Self test for cuda_metrics (works on Windows, Linux and macOS): runs it on small synthetic clips and
cross-checks the GPU results against the built-in CPU implementations (--verify), and checks that the
--sbs input mode gives the same numbers as the two-file mode.

    python scripts/selftest.py [--binary PATH]
"""
import argparse
import array
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W, H = 176, 144


def find_binary(explicit):
    exe = "cuda_metrics.exe" if os.name == "nt" else "cuda_metrics"
    for c in [explicit, os.environ.get("VMC_CUDA_METRICS")] + [ROOT / d / exe for d in
              (".", "build", "build/Release", "build/Debug", "build-cpu")]:
        if c and Path(c).is_file():
            return str(c)
    raise SystemExit("cuda_metrics not found; pass --binary")


def clip8(n):
    ref = os.urandom(n)
    noise = os.urandom(n)
    return ref, bytes(min(255, (d & 0xFC) + (x & 0x07)) for d, x in zip(ref, noise))


def clip10(n):
    ref = array.array("H", (v & 0x3FF for v in array.array("H", os.urandom(2 * n))))
    noise = array.array("H", os.urandom(2 * n))
    dist = array.array("H", (min(1023, (r & 0x3FC) + (x & 0x1F)) for r, x in zip(ref, noise)))
    if sys.byteorder == "big":
        ref.byteswap(); dist.byteswap()
    return ref.tobytes(), dist.tobytes()


def sbs(ref, dist, shapes, bytes_per_sample, frames):
    """[(rows, cols)] plane shapes -> frames with the reference left and the distorted video right."""
    out, off = bytearray(), 0
    frame_bytes = sum(r * c for r, c in shapes) * bytes_per_sample
    for f in range(frames):
        base, off = f * frame_bytes, 0
        for rows, cols in shapes:
            row = cols * bytes_per_sample
            for y in range(rows):
                s = base + off + y * row
                out += ref[s:s + row] + dist[s:s + row]
            off += rows * row
    return bytes(out)


def run(binary, args, check=True):
    p = subprocess.run([binary] + args, capture_output=True, text=True)
    sys.stdout.write(p.stderr)
    if check and p.returncode != 0:
        raise SystemExit(f"FAILED ({p.returncode}): {binary} {' '.join(args)}\n{p.stdout}")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary")
    binary = find_binary(ap.parse_args().binary)
    with tempfile.TemporaryDirectory() as tmp:
        def write(name, data):
            path = os.path.join(tmp, name)
            with open(path, "wb") as f:
                f.write(data)
            return path

        frames = 3
        n420 = W * H * 3 // 2 * frames
        ref, dist = clip8(n420)
        r, d = write("ref.yuv", ref), write("dist.yuv", dist)

        metrics = "psnr,ssim"
        if run(binary, ["-s", f"{W}x{H}", "-m", "vmaf", "-n", "1", "--cpu", "-q", r, d], check=False).returncode == 0:
            metrics = "psnr,ssim,vmaf"
        print(f"== 8-bit 4:2:0 ({metrics}), GPU vs CPU reference")
        run(binary, ["-s", f"{W}x{H}", "-p", "yuv420p", "-m", metrics.replace(",vmaf", ""), "--verify", str(frames), "-q", r, d])

        print("== --sbs input gives the same numbers as the two-file mode")
        shapes = [(H, W), (H // 2, W // 2), (H // 2, W // 2)]
        s = write("sbs.yuv", sbs(ref, dist, shapes, 1, frames))
        a = run(binary, ["-s", f"{W}x{H}", "-m", "psnr,ssim", r, d]).stdout
        b = run(binary, ["-s", f"{W}x{H}", "-m", "psnr,ssim", "--sbs", s]).stdout
        if a != b:
            raise SystemExit("--sbs output differs from the two-file mode")

        print("== yuv444p")
        r4, d4 = clip8(W * H * 3 * 2)
        run(binary, ["-s", f"{W}x{H}", "-p", "yuv444p", "--verify", "2", "-q", write("r4.yuv", r4), write("d4.yuv", d4)])
        print("== gray")
        rg, dg = clip8(W * H * 2)
        run(binary, ["-s", f"{W}x{H}", "-p", "gray", "--verify", "2", "-q", write("rg.yuv", rg), write("dg.yuv", dg)])
        print("== 10-bit")
        r10, d10 = clip10(W * H * 3 // 2 * 2)
        run(binary, ["-s", f"{W}x{H}", "-p", "yuv420p10le", "--verify", "2", "-q", write("r10.yuv", r10), write("d10.yuv", d10)])
    print("self test passed")


if __name__ == "__main__":
    main()
