"""Pixel formats and packing of frames into the raw planar layout the library reads."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PixFmt:
    name: str
    nplanes: int
    log2cw: int
    log2ch: int
    depth: int

    @property
    def bytes_per_sample(self):
        return 2 if self.depth > 8 else 1

    @property
    def dtype(self):
        return np.dtype("<u2") if self.depth > 8 else np.dtype("u1")

    @property
    def peak(self):
        return float((1 << self.depth) - 1)

    def plane_shapes(self, width, height):
        """[(rows, cols)] of each plane (chroma planes round up, like ffmpeg)."""
        shapes = [(height, width)]
        if self.nplanes == 3:
            cw = -(-width // (1 << self.log2cw))
            ch = -(-height // (1 << self.log2ch))
            shapes += [(ch, cw), (ch, cw)]
        return shapes

    def frame_bytes(self, width, height):
        return sum(r * c for r, c in self.plane_shapes(width, height)) * self.bytes_per_sample


def parse_pix_fmt(name):
    """gray / yuv420p / yuv422p / yuv440p / yuv444p, optionally with 9..16 bits (yuv420p10le)."""
    s = name
    if s.endswith("be"):
        raise ValueError(f"big endian pixel formats are not supported: {name}")
    if s.endswith("le"):
        s = s[:-2]
    depth = 8
    if s.startswith("gray"):
        nplanes, lcw, lch = 1, 0, 0
        if len(s) > 4:
            depth = int(s[4:])
    else:
        if s.startswith("yuvj"):
            s = "yuv" + s[4:]
        if not s.startswith("yuv") or len(s) < 7 or s[6] != "p":
            raise ValueError(f"unsupported pixel format: {name}")
        try:
            lcw, lch = {"420": (1, 1), "422": (1, 0), "440": (0, 1), "444": (0, 0)}[s[3:6]]
        except KeyError:
            raise ValueError(f"unsupported pixel format: {name}") from None
        nplanes = 3
        if len(s) > 7:
            depth = int(s[7:])
    if not 8 <= depth <= 16:
        raise ValueError(f"unsupported bit depth in pixel format: {name}")
    return PixFmt(name, nplanes, lcw, lch, depth)


def infer_pix_fmt(planes, depth=8):
    """Guess the pixel format from the shapes of (Y, U, V) planes; `depth` from the dtype."""
    suffix = "" if depth == 8 else f"p{depth}le"
    if len(planes) == 1:
        return f"gray{depth}le" if depth > 8 else "gray"
    (h, w), (ch, cw) = planes[0].shape, planes[1].shape
    fmt = {(1, 1): "420", (1, 0): "422", (0, 1): "440", (0, 0): "444"}
    for (sw, sh), code in fmt.items():
        if cw == -(-w // (1 << sw)) and ch == -(-h // (1 << sh)):
            return f"yuv{code}p" + (f"{depth}le" if depth > 8 else "")
    raise ValueError(f"cannot infer a pixel format from plane shapes {[p.shape for p in planes]}")


def _as_plane(p, pf, shape, what):
    a = np.asarray(p)
    if a.shape != shape:
        raise ValueError(f"{what}: expected shape {shape}, got {a.shape}")
    if a.dtype.kind not in "ui":
        raise TypeError(f"{what}: integer samples expected (got {a.dtype}); convert to uint8 / uint16 first")
    if a.dtype != pf.dtype:
        lo, hi = int(a.min()), int(a.max())
        if lo < 0 or hi > pf.peak:
            raise ValueError(f"{what}: values {lo}..{hi} do not fit {pf.depth} bits")
        a = a.astype(pf.dtype)
    elif pf.depth not in (8, 16) and a.size and int(a.max()) > pf.peak:
        raise ValueError(f"{what}: values above {int(pf.peak)} for a {pf.depth}-bit format")
    return a


def pack_frame(frame, pf, width, height):
    """Frame-like -> contiguous uint8 buffer in the raw planar layout.

    A frame is one of: a flat uint8 buffer / bytes already in that layout, a 2-D array
    (gray formats), or a sequence of planes (Y, U, V)."""
    nbytes = pf.frame_bytes(width, height)
    if isinstance(frame, (bytes, bytearray, memoryview)):
        frame = np.frombuffer(frame, dtype=np.uint8)
    if isinstance(frame, np.ndarray) and frame.ndim == 1 and frame.dtype == np.uint8 and frame.size == nbytes:
        return np.ascontiguousarray(frame)
    shapes = pf.plane_shapes(width, height)
    if isinstance(frame, np.ndarray) and frame.ndim == 2 and pf.nplanes == 1:
        planes = [frame]
    elif isinstance(frame, (list, tuple)) and len(frame) == pf.nplanes:
        planes = list(frame)
    else:
        raise ValueError(f"cannot interpret the frame for {pf.name}: pass planes (Y, U, V), a 2-D array for gray "
                         f"formats, or {nbytes} raw bytes")
    out = np.empty(nbytes, dtype=np.uint8)
    off = 0
    for i, (p, shape) in enumerate(zip(planes, shapes)):
        a = _as_plane(p, pf, shape, "YUV"[i] + " plane" if pf.nplanes == 3 else "gray plane")
        n = a.size * pf.bytes_per_sample
        out[off:off + n] = np.ascontiguousarray(a).view(np.uint8).reshape(-1)
        off += n
    return out
