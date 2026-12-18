"""ctypes binding of libvideometrics_cuda (built by `make lib`, source: src/capi.cpp)."""
import ctypes
import os
import sys
from pathlib import Path

_LIB_NAMES = ("libvideometrics_cuda.so", "libvideometrics_cuda.dylib", "videometrics_cuda.dll")
_lib = None
_dll_dir_handles = []       # os.add_dll_directory() handles (Windows); the directories stay valid while these live


def _candidates():
    env = os.environ.get("VIDEO_METRICS_CUDA_LIB")
    if env:
        yield Path(env)
    here = Path(__file__).resolve().parent
    root = here.parents[1]                      # repository root when used from a checkout
    for d in (here, root / "build", root / "build" / "Release", root / "build" / "Debug", root / "build-cpu"):
        for name in _LIB_NAMES:
            yield d / name


def _add_windows_dll_dirs(lib_path):
    """Python 3.8+ on Windows only searches directories registered with os.add_dll_directory() for the DLLs a
    library depends on (libvmaf's DLL, ...). Registers the library's own directory, the repository's
    libvmaf-install/bin, $VMAF_ROOT/bin and every directory in $VIDEO_METRICS_CUDA_DLL_DIRS."""
    if not hasattr(os, "add_dll_directory"):
        return
    dirs = [lib_path.parent, lib_path.parents[1] / "libvmaf-install" / "bin", lib_path.parents[2] / "libvmaf-install" / "bin"]
    if os.environ.get("VMAF_ROOT"):
        dirs.append(Path(os.environ["VMAF_ROOT"]) / "bin")
    dirs += [Path(p) for p in os.environ.get("VIDEO_METRICS_CUDA_DLL_DIRS", "").split(os.pathsep) if p]
    for d in dirs:
        if d.is_dir():
            _dll_dir_handles.append(os.add_dll_directory(str(d)))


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
            _add_windows_dll_dirs(cand.resolve())
            lib = ctypes.CDLL(str(cand))
            _declare(lib)
            _lib = lib
            return lib
    raise OSError("libvideometrics_cuda not found; build it (`make lib` or `cmake --build build`, see the README) and "
                  "set VIDEO_METRICS_CUDA_LIB. Looked in:\n  " + "\n  ".join(tried))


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
