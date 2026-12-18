"""Session / compute API of the Python wrapper."""
import json
import math

import numpy as np

from . import _native
from .color import rgb_to_yuv444
from .pixfmt import infer_pix_fmt, pack_frame, parse_pix_fmt


def capabilities(lib=None):
    """What the loaded library can do: {'cuda': bool, 'vmaf': bool, 'vmaf_cuda': bool, 'version': str}."""
    lib = _native.load(lib)
    caps = {k: v == "1" for k, v in (kv.split("=") for kv in lib.vmc_capabilities().decode().split())}
    caps["version"] = lib.vmc_version().decode()
    return caps


class Result:
    """Per-frame values of every metric, plus the same summary text `cuda_metrics` prints."""

    def __init__(self, frames, summary, pix_fmt):
        self.frames = frames            # list of {value name: float}
        self.summary = summary
        self.pix_fmt = pix_fmt

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, key):
        """result["psnr_y"] -> numpy column over all frames; result[3] -> the dict of frame 3."""
        if isinstance(key, str):
            return np.array([f[key] for f in self.frames], dtype=np.float64)
        return self.frames[key]

    def columns(self):
        return {k: self[k] for k in (self.frames[0] if self.frames else {})}

    def mean(self, name):
        return float(self[name].mean())

    def pooled(self):
        """Whole-clip values, defined like FFmpeg's summaries: PSNR from the mean MSE, SSIM as the mean,
        VMAF as {"mean", "min", "max", "harmonic_mean"}."""
        peak = self.pix_fmt.peak
        out = {}
        cols = self.columns()
        for name in cols:
            if name.startswith("mse_"):
                mse = float(cols[name].mean())
                out[name] = mse
                out["psnr_" + name[4:]] = math.inf if mse <= 0 else 10 * math.log10(peak * peak / mse)
            elif name.startswith("ssim_") and name != "ssim_db":
                out[name] = float(cols[name].mean())
            elif not name.startswith(("psnr_", "ssim_db")):
                v = cols[name]
                out[name] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
                             "harmonic_mean": float(1.0 / np.mean(1.0 / (v + 1.0)) - 1.0)}
        if "ssim_all" in out:
            d = 1.0 - out["ssim_all"]
            out["ssim_db"] = math.inf if abs(d) < 1e-9 else 10 * math.log10(1.0 / d)
        return out

    def to_dataframe(self):
        import pandas as pd             # optional dependency
        return pd.DataFrame(self.frames)

    def __repr__(self):
        return f"Result({len(self)} frames)\n{self.summary.rstrip()}"


class Session:
    """GPU (or CPU) metrics over a stream of frame pairs.

        with Session(1920, 1080, "yuv420p", metrics=("psnr", "ssim", "vmaf")) as s:
            for ref, dist in pairs:
                s.add_frame(ref, dist)          # returns PSNR/SSIM values of this frame
            result = s.finish()                 # VMAF and the summary arrive here

    A frame is a sequence of planes (Y, U, V) of uint8 (8 bit) or uint16 (more bits), a 2-D array for
    "gray" formats, an (H, W, 3) uint8 RGB image when color="rgb" (converted to yuv444p), or the raw
    planar bytes. `options` maps "metric.key" to a value, e.g. {"vmaf.model": "vmaf_v0.6.1neg"}
    (give a list for repeatable keys such as vmaf.model / vmaf.feature).
    """

    def __init__(self, width, height, pix_fmt="yuv420p", metrics=("psnr", "ssim"), options=None,
                 cpu=False, device=0, color=None, rgb_matrix="bt709", rgb_full_range=False, lib=None):
        self._lib = _native.load(lib)
        self.color = color
        if color == "rgb":
            if pix_fmt not in (None, "yuv444p"):
                raise ValueError("color='rgb' converts to yuv444p; leave pix_fmt unset")
            pix_fmt = "yuv444p"
        elif color not in (None, "yuv"):
            raise ValueError("color must be None, 'yuv' or 'rgb'")
        self.pix_fmt = parse_pix_fmt(pix_fmt)
        self.width, self.height = int(width), int(height)
        self.metrics = tuple([metrics] if isinstance(metrics, str) else metrics)
        self._rgb = (rgb_matrix, rgb_full_range)
        opts = []
        for key, val in (options or {}).items():
            for v in (val if isinstance(val, (list, tuple)) else [val]):
                opts.append(f"{key}={v}")
        self._h = self._lib.vmc_create(self.width, self.height, self.pix_fmt.name.encode(),
                                       ",".join(self.metrics).encode(), "\n".join(opts).encode(),
                                       1 if cpu else 0, int(device))
        if not self._h:
            raise RuntimeError(_native.last_error(self._lib))
        self.frame_bytes = int(self._lib.vmc_frame_bytes(self._h))
        self._result = None

    # -- frames -------------------------------------------------------------------------------------
    def _pack(self, frame):
        if self.color == "rgb":
            frame = rgb_to_yuv444(frame, *self._rgb)
        return pack_frame(frame, self.pix_fmt, self.width, self.height)

    def _check(self):
        if not self._h:
            raise RuntimeError("session is closed")
        if self._result is not None:
            raise RuntimeError("session already finished")

    def add_frame(self, ref, dist):
        """Add one frame pair (host memory). Returns the values of this frame that are known right away."""
        self._check()
        r, d = self._pack(ref), self._pack(dist)
        if self._lib.vmc_add_frame(self._h, r.ctypes.data, d.ctypes.data) != 0:
            raise RuntimeError(_native.last_error(self._lib))
        return json.loads(self._lib.vmc_frame_json(self._h))

    def add_frame_device(self, ref, dist):
        """Add one frame pair that is already on the GPU: objects exposing __cuda_array_interface__ (CuPy,
        PyTorch CUDA tensors, Numba) holding one contiguous buffer in the raw planar layout, or raw device
        pointers (ints). The device is synchronised before and after. GPU sessions only."""
        self._check()
        ptrs = []
        for x in (ref, dist):
            if isinstance(x, int):
                ptrs.append(x)
                continue
            iface = getattr(x, "__cuda_array_interface__", None)
            if iface is None:
                raise TypeError("expected an object with __cuda_array_interface__ or a device pointer (int)")
            if iface.get("strides") is not None:
                raise ValueError("device frames must be C-contiguous")
            nbytes = int(np.prod(iface["shape"])) * np.dtype(iface["typestr"]).itemsize
            if nbytes != self.frame_bytes:
                raise ValueError(f"device frame has {nbytes} bytes, expected {self.frame_bytes} "
                                 f"({self.pix_fmt.name} {self.width}x{self.height}, planes concatenated)")
            ptrs.append(int(iface["data"][0]))
        if self._lib.vmc_add_frame_device(self._h, ptrs[0], ptrs[1]) != 0:
            raise RuntimeError(_native.last_error(self._lib))
        return json.loads(self._lib.vmc_frame_json(self._h))

    # -- results ------------------------------------------------------------------------------------
    def finish(self):
        """Flush deferred metrics (VMAF) and return the Result. No frames can be added afterwards."""
        if self._result is None:
            if not self._h:
                raise RuntimeError("session is closed")
            if self._lib.vmc_finish(self._h) != 0:
                raise RuntimeError(_native.last_error(self._lib))
            data = json.loads(self._lib.vmc_result_json(self._h))   # accepts Infinity / NaN
            self._result = Result(data["frames"], data["summary"], self.pix_fmt)
        return self._result

    def close(self):
        if self._h:
            self._lib.vmc_destroy(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _first_frame_geometry(frame, pix_fmt, color):
    """(width, height, pix_fmt) from the first frame when the caller did not specify them."""
    if color == "rgb":
        a = np.asarray(frame)
        return a.shape[1], a.shape[0], "yuv444p"
    if isinstance(frame, np.ndarray) and frame.ndim == 2:
        planes = [frame]
    elif isinstance(frame, (list, tuple)):
        planes = [np.asarray(p) for p in frame]
    else:
        raise ValueError("width, height and pix_fmt are required for raw byte frames")
    h, w = planes[0].shape
    if pix_fmt is None:
        if planes[0].dtype == np.uint16:
            raise ValueError("pix_fmt is required for uint16 frames (e.g. 'yuv420p10le')")
        pix_fmt = infer_pix_fmt(planes)
    return w, h, pix_fmt


def compute(ref_frames, dist_frames, *, width=None, height=None, pix_fmt=None, metrics=("psnr", "ssim"),
            options=None, cpu=False, device=0, color=None, **session_kwargs):
    """Metrics between two sequences of frames (lists, generators, or arrays iterated along axis 0).

    width / height / pix_fmt are inferred from the first frame when it is given as planes or an RGB image.
    Returns a Result."""
    ref_it, dist_it = iter(ref_frames), iter(dist_frames)
    try:
        first = next(ref_it), next(dist_it)
    except StopIteration:
        raise ValueError("no frames") from None
    if width is None or height is None or (pix_fmt is None and color != "rgb"):
        w, h, pf = _first_frame_geometry(first[0], pix_fmt, color)
        width, height, pix_fmt = width or w, height or h, pix_fmt or pf
    with Session(width, height, pix_fmt, metrics, options, cpu, device, color, **session_kwargs) as s:
        s.add_frame(*first)
        for r, d in zip(ref_it, dist_it):
            s.add_frame(r, d)
        return s.finish()


def compute_frame(ref, dist, **kwargs):
    """Metrics of a single frame pair; returns {value name: float}."""
    return compute([ref], [dist], **kwargs).frames[0]
