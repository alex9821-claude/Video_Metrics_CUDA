"""Tests of the Python wrapper. Run with `make test-python` (builds the library first), or
VIDEO_METRICS_CUDA_LIB=/path/to/libvideometrics_cuda.so python -m unittest discover -v tests

The CPU sessions are always tested against independent numpy implementations of the metric
definitions; the GPU sessions (when the library has CUDA and a device is present) are
compared with the CPU ones. Set VMAF_CLI=/path/to/vmaf to also compare VMAF with libvmaf's tool."""
import json
import math
import os
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

import video_metrics_cuda as vmc
from video_metrics_cuda.pixfmt import parse_pix_fmt


# ---- independent reference implementations (numpy) -----------------------------------------------
def psnr_ref(a, b, peak):
    mse = np.mean((a.astype(np.int64) - b.astype(np.int64)) ** 2)
    return mse, (math.inf if mse == 0 else 10 * math.log10(peak * peak / mse))


def ssim_ref(a, b, depth):
    """4x4 block sums -> 8x8 windows with stride 4 -> mean (FFmpeg's ssim filter)."""
    a, b = a.astype(np.int64), b.astype(np.int64)
    bh, bw = a.shape[0] // 4, a.shape[1] // 4
    def blocks(x):
        return x[:bh * 4, :bw * 4].reshape(bh, 4, bw, 4).sum(axis=(1, 3))
    s1, s2 = blocks(a), blocks(b)
    ss, s12 = blocks(a * a + b * b), blocks(a * b)
    def win(x):
        return x[:-1, :-1] + x[1:, :-1] + x[:-1, 1:] + x[1:, 1:]
    s1, s2, ss, s12 = win(s1), win(s2), win(ss), win(s12)
    maxv = (1 << depth) - 1
    c1 = int(.01 * .01 * maxv * maxv * 64 + .5)
    c2 = int(.03 * .03 * maxv * maxv * 64 * 63 + .5)
    vars_, covar = ss * 64 - s1 * s1 - s2 * s2, s12 * 64 - s1 * s2
    num = (2 * s1 * s2 + c1).astype(np.float64) * (2 * covar + c2).astype(np.float64)
    den = (s1 * s1 + s2 * s2 + c1).astype(np.float64) * (vars_ + c2).astype(np.float64)
    return float(np.mean(num / den))


def make_frames(pix_fmt, w, h, n, seed):
    """(ref, dist) lists of plane tuples with smooth content plus noise."""
    pf = parse_pix_fmt(pix_fmt)
    rng = np.random.default_rng(seed)
    peak = int(pf.peak)
    refs, dists = [], []
    for f in range(n):
        rp, dp = [], []
        for (ph, pw) in pf.plane_shapes(w, h):
            yy, xx = np.mgrid[0:ph, 0:pw]
            base = (0.5 + 0.3 * np.sin(xx / 7.0 + f) + 0.2 * np.cos(yy / 5.0)) * peak
            r = np.clip(np.rint(base + rng.normal(0, 0.02 * peak, (ph, pw))), 0, peak)
            d = np.clip(np.rint(r + rng.normal(0, 0.03 * peak * (1 + f), (ph, pw))), 0, peak)
            rp.append(r.astype(pf.dtype)); dp.append(d.astype(pf.dtype))
        refs.append(tuple(rp)); dists.append(tuple(dp))
    return refs, dists


def gpu_available():
    try:
        if not vmc.capabilities()["cuda"]:
            return False
        vmc.Session(64, 64, "gray", ("psnr",), cpu=False).close()
        return True
    except Exception:
        return False


class TestPixFmt(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_pix_fmt("yuv420p10le").depth, 10)
        self.assertEqual(parse_pix_fmt("yuvj420p").depth, 8)
        self.assertEqual(parse_pix_fmt("gray12le").nplanes, 1)
        for bad in ("nv12", "rgb24", "yuv420p10be", "yuv410p", "gray4"):
            with self.assertRaises(ValueError):
                parse_pix_fmt(bad)

    def test_sizes(self):
        pf = parse_pix_fmt("yuv420p")
        self.assertEqual(pf.plane_shapes(5, 3), [(3, 5), (2, 3), (2, 3)])    # chroma rounds up
        self.assertEqual(parse_pix_fmt("yuv420p10le").frame_bytes(4, 4), (16 + 4 + 4) * 2)

    def test_pack_errors(self):
        pf = parse_pix_fmt("yuv420p")
        with self.assertRaises(ValueError):
            vmc.pack_frame((np.zeros((4, 4), np.uint8),) * 3, pf, 4, 4)         # wrong chroma shape
        with self.assertRaises(TypeError):
            vmc.pack_frame(tuple(np.zeros(s, np.float32) for s in pf.plane_shapes(4, 4)), pf, 4, 4)
        with self.assertRaises(ValueError):
            vmc.pack_frame((np.full((4, 4), 300, np.int32), np.zeros((2, 2)), np.zeros((2, 2))), pf, 4, 4)

    def test_raw_bytes_roundtrip(self):
        pf = parse_pix_fmt("yuv420p")
        refs, _ = make_frames("yuv420p", 16, 8, 1, 1)
        raw = vmc.pack_frame(refs[0], pf, 16, 8)
        self.assertEqual(raw.size, pf.frame_bytes(16, 8))
        np.testing.assert_array_equal(vmc.pack_frame(raw.tobytes(), pf, 16, 8), raw)


class TestColor(unittest.TestCase):
    def test_limited_range(self):
        white = np.full((2, 2, 3), 255, np.uint8)
        black = np.zeros((2, 2, 3), np.uint8)
        for m in ("bt601", "bt709", "bt2020"):
            y, u, v = vmc.rgb_to_yuv444(white, m)
            self.assertTrue((y == 235).all() and (u == 128).all() and (v == 128).all())
            y, u, v = vmc.rgb_to_yuv444(black, m)
            self.assertTrue((y == 16).all() and (u == 128).all() and (v == 128).all())

    def test_full_range_and_primaries(self):
        y, u, v = vmc.rgb_to_yuv444(np.full((1, 1, 3), 255, np.uint8), full_range=True)
        self.assertEqual((int(y[0, 0]), int(u[0, 0]), int(v[0, 0])), (255, 128, 128))
        y, u, v = vmc.rgb_to_yuv444(np.array([[[255, 0, 0]]], np.uint8), "bt709", full_range=True)
        self.assertEqual((int(y[0, 0]), int(v[0, 0])), (54, 255))               # Kr = 0.2126, red saturates V


class TestMetrics(unittest.TestCase):
    cpu = True

    def check(self, pix_fmt, w, h, n=3, seed=1):
        refs, dists = make_frames(pix_fmt, w, h, n, seed)
        res = vmc.compute(refs, dists, pix_fmt=pix_fmt, metrics=("psnr", "ssim"), cpu=self.cpu)
        pf = parse_pix_fmt(pix_fmt)
        self.assertEqual(len(res), n)
        names = "yuv"[:pf.nplanes]
        for i in range(n):
            f = res[i]
            tot_sse, tot_px, ssims, px = 0.0, 0, [], []
            for c, (a, b) in enumerate(zip(refs[i], dists[i])):
                mse, psnr = psnr_ref(a, b, pf.peak)
                self.assertAlmostEqual(f["mse_" + names[c]], mse, places=9)
                self.assertAlmostEqual(f["psnr_" + names[c]], psnr, places=9)
                tot_sse += mse * a.size; tot_px += a.size
                ssims.append(ssim_ref(a, b, pf.depth)); px.append(a.size)
                self.assertAlmostEqual(f["ssim_" + names[c]], ssims[-1], places=6)
            self.assertAlmostEqual(f["mse_avg"], tot_sse / tot_px, places=9)
            self.assertAlmostEqual(f["ssim_all"], sum(s * p for s, p in zip(ssims, px)) / tot_px, places=6)
        return res

    def test_yuv420p_8bit_odd_size(self):
        self.check("yuv420p", 98, 70)

    def test_yuv420p10(self):
        self.check("yuv420p10le", 96, 64)

    def test_yuv444p(self):
        self.check("yuv444p", 64, 48)

    def test_yuv422p12(self):
        self.check("yuv422p12le", 64, 48)

    def test_gray(self):
        refs, dists = make_frames("gray", 64, 48, 2, 3)
        res = vmc.compute([r[0] for r in refs], [d[0] for d in dists], metrics=("psnr", "ssim"), cpu=self.cpu)
        self.assertEqual(sorted(res.frames[0]), sorted(["mse_avg", "mse_y", "psnr_avg", "psnr_y", "ssim_y", "ssim_all", "ssim_db"]))

    def test_identical_frames(self):
        refs, _ = make_frames("yuv420p", 64, 64, 1, 4)
        f = vmc.compute_frame(refs[0], refs[0], cpu=self.cpu)
        self.assertEqual(f["mse_avg"], 0.0)
        self.assertEqual(f["psnr_y"], math.inf)
        self.assertAlmostEqual(f["ssim_all"], 1.0, places=12)

    def test_session_streaming_matches_compute(self):
        refs, dists = make_frames("yuv420p", 64, 48, 4, 5)
        batch = vmc.compute(refs, dists, cpu=self.cpu)
        with vmc.Session(64, 48, "yuv420p", cpu=self.cpu) as s:
            for i, (r, d) in enumerate(zip(refs, dists)):
                vals = s.add_frame(r, d)
                self.assertEqual(vals, batch[i])
            res = s.finish()
            with self.assertRaises(RuntimeError):
                s.add_frame(refs[0], dists[0])
        self.assertEqual(res.frames, batch.frames)

    def test_pooled_matches_summary(self):
        refs, dists = make_frames("yuv420p", 64, 48, 4, 6)
        res = vmc.compute(refs, dists, cpu=self.cpu)
        pooled = res.pooled()
        line = {l.split()[0]: l for l in res.summary.splitlines()}
        self.assertAlmostEqual(pooled["psnr_avg"], float(line["PSNR"].split("average:")[1]), places=5)
        self.assertAlmostEqual(pooled["ssim_all"], float(line["SSIM"].split("All:")[1].split()[0]), places=5)

    def test_rgb_input(self):
        rng = np.random.default_rng(7)
        a = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        b = np.clip(a.astype(int) + rng.integers(-8, 9, a.shape), 0, 255).astype(np.uint8)
        f = vmc.compute_frame(a, b, color="rgb", cpu=self.cpu)
        ya, yb = vmc.rgb_to_yuv444(a)[0], vmc.rgb_to_yuv444(b)[0]
        self.assertAlmostEqual(f["psnr_y"], psnr_ref(ya, yb, 255.0)[1], places=9)

    def test_errors(self):
        with self.assertRaises(RuntimeError):
            vmc.Session(64, 48, "yuv420p", ("nope",), cpu=self.cpu)
        with self.assertRaises(RuntimeError):
            vmc.Session(64, 48, "yuv420p", ("psnr",), options={"psnr.bogus": 1}, cpu=self.cpu)
        with self.assertRaises(ValueError):
            vmc.Session(64, 48, "nv12")
        with self.assertRaises(RuntimeError):
            vmc.Session(4, 4, "yuv420p", ("ssim",), cpu=self.cpu)             # too small for SSIM

    @unittest.skipUnless(vmc.capabilities()["vmaf"], "library built without libvmaf")
    def test_vmaf(self):
        refs, dists = make_frames("yuv420p", 176, 144, 4, 8)
        res = vmc.compute(refs, dists, metrics=("psnr", "vmaf"), cpu=self.cpu)
        v = res["vmaf"]
        self.assertTrue(((v >= 0) & (v <= 100)).all())
        self.assertGreater(res.pooled()["vmaf"]["mean"], 50)
        self.assertIn("VMAF", res.summary)
        # a second model, selected through options
        res2 = vmc.compute(refs, dists, metrics=("vmaf",), cpu=self.cpu,
                           options={"vmaf.model": ["vmaf_v0.6.1", "vmaf_v0.6.1neg"]})
        self.assertEqual(sorted(res2.frames[0]), ["vmaf_v0.6.1", "vmaf_v0.6.1neg"])
        # identical clips score higher than distorted ones (VMAF is not exactly 100 even then: its
        # motion feature depends on the content)
        same = vmc.compute(refs, refs, metrics=("vmaf",), cpu=self.cpu)
        self.assertGreater(same["vmaf"].mean(), v.mean())

    @unittest.skipUnless(os.environ.get("VMAF_CLI") and vmc.capabilities()["vmaf"], "set VMAF_CLI to compare with libvmaf's tool")
    def test_vmaf_matches_libvmaf_cli(self):
        w, h = 176, 144
        refs, dists = make_frames("yuv420p", w, h, 5, 9)
        with tempfile.TemporaryDirectory() as d:
            for name, frames in (("ref", refs), ("dist", dists)):
                with open(f"{d}/{name}.yuv", "wb") as fh:
                    for fr in frames:
                        fh.write(vmc.pack_frame(fr, parse_pix_fmt("yuv420p"), w, h).tobytes())
            subprocess.run([os.environ["VMAF_CLI"], "--reference", f"{d}/ref.yuv", "--distorted", f"{d}/dist.yuv",
                            "--width", str(w), "--height", str(h), "--pixel_format", "420", "--bitdepth", "8",
                            "--model", "version=vmaf_v0.6.1", "--output", f"{d}/o.json", "--json", "--quiet"], check=True)
            with open(f"{d}/o.json") as fh:
                expected = [f["metrics"]["vmaf"] for f in json.load(fh)["frames"]]
        got = vmc.compute(refs, dists, metrics=("vmaf",), cpu=self.cpu)["vmaf"]
        np.testing.assert_allclose(got, expected, atol=1e-9)


@unittest.skipUnless(gpu_available(), "no CUDA build / device")
class TestGpuMatchesCpu(unittest.TestCase):
    def test_all_formats(self):
        for pix_fmt, w, h in (("yuv420p", 98, 70), ("yuv420p10le", 96, 64), ("yuv444p", 64, 48), ("gray", 64, 48)):
            refs, dists = make_frames(pix_fmt, w, h, 3, 11)
            gpu = vmc.compute(refs, dists, pix_fmt=pix_fmt, cpu=False)
            cpu = vmc.compute(refs, dists, pix_fmt=pix_fmt, cpu=True)
            for g, c in zip(gpu.frames, cpu.frames):
                for k in c:
                    self.assertAlmostEqual(g[k], c[k], places=6, msg=f"{pix_fmt} {k}")

    def test_device_frames(self):
        try:
            import cupy as cp
        except ImportError:
            self.skipTest("cupy not installed")
        refs, dists = make_frames("yuv420p", 64, 48, 2, 12)
        pf = parse_pix_fmt("yuv420p")
        with vmc.Session(64, 48, "yuv420p", cpu=False) as s:
            for r, d in zip(refs, dists):
                s.add_frame_device(cp.asarray(vmc.pack_frame(r, pf, 64, 48)), cp.asarray(vmc.pack_frame(d, pf, 64, 48)))
            res = s.finish()
        ref = vmc.compute(refs, dists, cpu=True)
        for g, c in zip(res.frames, ref.frames):
            for k in c:
                self.assertAlmostEqual(g[k], c[k], places=6)


@unittest.skipUnless(shutil.which(os.environ.get("FFMPEG", "ffmpeg")) and shutil.which(os.environ.get("FFPROBE", "ffprobe"))
                     and vmc.find_cuda_metrics(), "needs ffmpeg, ffprobe and a built cuda_metrics")

class TestFiles(unittest.TestCase):
    def test_compute_files(self):
        with tempfile.TemporaryDirectory() as d:
            ff = os.environ.get("FFMPEG", "ffmpeg")
            subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=176x144:rate=5:duration=1",
                            f"{d}/a.mp4"], check=True)
            subprocess.run([ff, "-v", "error", "-i", f"{d}/a.mp4", "-b:v", "100k", f"{d}/b.mp4"], check=True)
            res = vmc.compute_files(f"{d}/a.mp4", f"{d}/b.mp4", cpu=not gpu_available())
        self.assertEqual(len(res), 5)
        self.assertIn("psnr_y", res.frames[0])


if __name__ == "__main__":
    unittest.main()
