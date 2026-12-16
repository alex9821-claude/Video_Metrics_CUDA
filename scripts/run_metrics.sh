#!/usr/bin/env bash
# run_metrics.sh - GPU PSNR / SSIM / VMAF between any two videos, using stock ffmpeg + cuda_metrics.
#
#   ./run_metrics.sh [-s WxH] [-p PIXFMT] [cuda_metrics options] REFERENCE DISTORTED
#
# ffmpeg decodes both inputs (any codec/container), scales them to the same size
# and converts them to PIXFMT; the raw frames reach cuda_metrics through named
# pipes, so nothing is written to disk. WxH defaults to the reference's size
# (needs ffprobe); PIXFMT defaults to yuv420p. Extra options go to cuda_metrics:
#   ./run_metrics.sh -p yuv420p10le -m psnr,ssim,vmaf -o out.csv ref.mkv enc.mp4
#
# Environment: FFMPEG, FFPROBE, CUDA_METRICS override the program paths.
set -euo pipefail

FFMPEG=${FFMPEG:-ffmpeg}
FFPROBE=${FFPROBE:-ffprobe}
CM=${CUDA_METRICS:-"$(dirname "$0")/../cuda_metrics"}
SIZE="" PIX=yuv420p
PASS=()

while [ $# -gt 2 ]; do
    case "$1" in
        -s) SIZE=$2; shift 2 ;;
        -p) PIX=$2;  shift 2 ;;
        *)  PASS+=("$1"); shift ;;
    esac
done
[ $# -eq 2 ] || { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
REF=$1 DIST=$2

if [ -z "$SIZE" ]; then
    SIZE=$("$FFPROBE" -v error -select_streams v:0 -show_entries stream=width,height \
           -of csv=s=x:p=0 "$REF")
fi
W=${SIZE%x*} H=${SIZE#*x}

TMP=$(mktemp -d)
PIDS=()
cleanup() {
    for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null || true; done
    rm -rf "$TMP"
}
trap cleanup EXIT
mkfifo "$TMP/ref" "$TMP/dist"

decode() {   # decode INPUT FIFO
    "$FFMPEG" -nostdin -v error -i "$1" -an -sn -dn \
        -vf "scale=${W}:${H}:flags=bicubic" -pix_fmt "$PIX" \
        -fps_mode passthrough -f rawvideo -y "$2"
}
decode "$REF"  "$TMP/ref"  & PIDS+=($!)
decode "$DIST" "$TMP/dist" & PIDS+=($!)

"$CM" -s "${W}x${H}" -p "$PIX" "${PASS[@]}" "$TMP/ref" "$TMP/dist"
