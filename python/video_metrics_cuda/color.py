"""RGB -> YUV 4:4:4 conversion, for feeding images from RGB pipelines to the metrics."""
import numpy as np

# (Kr, Kb) of the standard matrices
_MATRICES = {"bt601": (0.299, 0.114), "bt709": (0.2126, 0.0722), "bt2020": (0.2627, 0.0593)}


def rgb_to_yuv444(rgb, matrix="bt709", full_range=False):
    """uint8 RGB image (H, W, 3) -> (Y, U, V) uint8 planes, each (H, W).

    `matrix` is bt601, bt709 (default) or bt2020; `full_range=False` gives the usual
    limited ("TV") range: Y 16..235, U/V 16..240. This matches ffmpeg's rgb24 -> yuv444p
    conversion up to rounding; for bit-exact agreement with a specific ffmpeg command,
    convert with ffmpeg and pass the YUV planes instead."""
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
        raise ValueError("expected a uint8 array of shape (H, W, 3)")
    kr, kb = _MATRICES[matrix]
    kg = 1.0 - kr - kb
    r, g, b = (a[..., i].astype(np.float64) for i in range(3))
    y = kr * r + kg * g + kb * b
    u = (b - y) / (2.0 * (1.0 - kb))
    v = (r - y) / (2.0 * (1.0 - kr))
    if full_range:
        planes = (y, u + 128.0, v + 128.0)
    else:
        planes = (16.0 + y * 219.0 / 255.0, 128.0 + u * 224.0 / 255.0, 128.0 + v * 224.0 / 255.0)
    return tuple(np.clip(np.rint(p), 0, 255).astype(np.uint8) for p in planes)
