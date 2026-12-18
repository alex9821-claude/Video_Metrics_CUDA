"""ctypes binding of libvideometrics_cuda (built by `make lib`, source: src/capi.cpp)."""
import ctypes
import os
import sys
from pathlib import Path

_LIB_NAMES = ("libvideometrics_cuda.so", "libvideometrics_cuda.dylib", "videometrics_cuda.dll")
_lib = None


def _candidates():
    env = os.environ.get("VIDEO_METRICS_CUDA_LIB")
    if env:
        yield Path(env)
    here = Path(__file__).resolve().parent
    root = here.parents[1]                      # repository root when used from a checkout
    for d in (here, root / "build", root / "build-cpu"):
        for name in _LIB_NAMES:
            yield d / name


def load(path=None):
    """Load (once) and return the shared library. Pass `path` or set VIDEO_METRICS_CUDA_LIB
    to use a specific build; otherwise ./build and ./build-cpu of the repository are searched."""
    global _lib
    if _lib is not None and path is None:
        return _lib
    tried = []
    for cand in ([Path(path)] if path else _candidates()):
        tried.append(str(cand))
        if cand.is_file():
            lib = ctypes.CDLL(str(cand))
            _declare(lib)
            _lib = lib
            return lib
    raise OSError("libvideometrics_cuda not found; build it with `make lib` (or `make CPU_ONLY=1 lib`) and set "
                  "VIDEO_METRICS_CUDA_LIB. Looked in:\n  " + "\n  ".join(tried))


def _declare(lib):
    c = ctypes
    lib.vmc_version.restype = c.c_char_p
    lib.vmc_last_error.restype = c.c_char_p
    lib.vmc_capabilities.restype = c.c_char_p
    lib.vmc_create.argtypes = [c.c_int, c.c_int, c.c_char_p, c.c_char_p, c.c_char_p, c.c_int, c.c_int]
    lib.vmc_create.restype = c.c_void_p
    lib.vmc_destroy.argtypes = [c.c_void_p]
    lib.vmc_destroy.restype = None
    lib.vmc_frame_bytes.argtypes = [c.c_void_p]
    lib.vmc_frame_bytes.restype = c.c_size_t
    for fn in (lib.vmc_add_frame, lib.vmc_add_frame_device):
        fn.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p]
        fn.restype = c.c_int
    lib.vmc_frame_json.argtypes = [c.c_void_p]
    lib.vmc_frame_json.restype = c.c_char_p
    lib.vmc_num_frames.argtypes = [c.c_void_p]
    lib.vmc_num_frames.restype = c.c_long
    lib.vmc_finish.argtypes = [c.c_void_p]
    lib.vmc_finish.restype = c.c_int
    lib.vmc_result_json.argtypes = [c.c_void_p]
    lib.vmc_result_json.restype = c.c_char_p


def last_error(lib):
    return (lib.vmc_last_error() or b"").decode("utf-8", "replace")
