#!/usr/bin/env bash
# Quick self test: runs cuda_metrics on two small synthetic clips and cross-checks the GPU
# results against the built-in CPU implementations (--verify). Run it after building.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
BIN=$HERE/${OUT:-cuda_metrics}
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

W=176 H=144 FRAMES=3
SIZE=$((W * H * 3 / 2 * FRAMES))
head -c "$SIZE" /dev/urandom > "$TMP/ref.yuv"
# distorted = reference with its low bits scrambled
python3 - "$TMP/ref.yuv" "$TMP/dist.yuv" <<'PY'
import os, sys
data = bytearray(open(sys.argv[1], "rb").read())
noise = os.urandom(len(data))
open(sys.argv[2], "wb").write(bytes(min(255, (d & 0xFC) + (n & 0x07)) for d, n in zip(data, noise)))
PY

METRICS=psnr,ssim
"$BIN" -h 2>&1 | grep -q vmaf && "$BIN" -s ${W}x${H} -m vmaf -n 1 --cpu -q "$TMP/ref.yuv" "$TMP/dist.yuv" >/dev/null 2>&1 && METRICS=psnr,ssim,vmaf

echo "== 8-bit ($METRICS), GPU vs CPU reference"
"$BIN" -s ${W}x${H} -p yuv420p -m "${METRICS/,vmaf/}" --verify "$FRAMES" -q "$TMP/ref.yuv" "$TMP/dist.yuv"
echo "== all planes sizes / formats: yuv444p, gray"
head -c $((W * H * 3 * 2)) /dev/urandom > "$TMP/r444.yuv"; head -c $((W * H * 3 * 2)) /dev/urandom > "$TMP/d444.yuv"
"$BIN" -s ${W}x${H} -p yuv444p -m psnr,ssim --verify 2 -q "$TMP/r444.yuv" "$TMP/d444.yuv"
head -c $((W * H * 2)) /dev/urandom > "$TMP/rg.yuv"; head -c $((W * H * 2)) /dev/urandom > "$TMP/dg.yuv"
"$BIN" -s ${W}x${H} -p gray -m psnr,ssim --verify 2 -q "$TMP/rg.yuv" "$TMP/dg.yuv"
echo "== 10-bit"
python3 - "$TMP/r10.yuv" "$TMP/d10.yuv" $((W * H * 3 / 2 * 2)) <<'PY'
import os, sys, struct
n = int(sys.argv[3])
ref = [x & 0x3FF for x in struct.unpack("<%dH" % n, os.urandom(2 * n))]
dist = [min(1023, (r & 0x3FC) + (x & 0x1F)) for r, x in zip(ref, struct.unpack("<%dH" % n, os.urandom(2 * n)))]
open(sys.argv[1], "wb").write(struct.pack("<%dH" % n, *ref))
open(sys.argv[2], "wb").write(struct.pack("<%dH" % n, *dist))
PY
"$BIN" -s ${W}x${H} -p yuv420p10le -m psnr,ssim --verify 2 -q "$TMP/r10.yuv" "$TMP/d10.yuv"
echo "self test passed"
