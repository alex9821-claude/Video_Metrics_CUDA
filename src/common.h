/*
 * Shared types for cuda_metrics: pixel formats, the Metric interface every metric
 * (psnr.cu, ssim.cu, vmaf.cpp) implements, and a few helpers.
 */
#pragma once

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

/* Unrecoverable errors: the command-line program exits; when built as a library
 * (-DVMC_LIBRARY, see capi.cpp) they become C++ exceptions that the C API turns into
 * error codes, so a failure never kills the host process (e.g. Python). */
#ifdef VMC_LIBRARY
#include <stdexcept>
[[noreturn]] static inline void vmc_fatal(const std::string &msg) { throw std::runtime_error(msg); }
#else
[[noreturn]] static inline void vmc_fatal(const std::string &msg)
{
    fprintf(stderr, "%s\n", msg.c_str());
    exit(2);
}
#endif

#ifndef CPU_ONLY
#include <cuda_runtime.h>
#define CUDA_CHECK(x)                                                          \
    do {                                                                       \
        cudaError_t err_ = (x);                                                \
        if (err_ != cudaSuccess)                                               \
            vmc_fatal(std::string("CUDA error ") + __FILE__ + ":" +            \
                      std::to_string(__LINE__) + ": " + cudaGetErrorString(err_) + \
                      " (" + #x + ")");                                        \
    } while (0)
#else
typedef void *cudaStream_t;     /* CPU-only build: no CUDA at all */
#endif

#define MAX_PLANES 3

/* ---- pixel formats --------------------------------------------------------- */

/* Planar gray / yuv420p / yuv422p / yuv440p / yuv444p, 8 to 16 bit little endian,
 * tightly packed frames (what `ffmpeg -f rawvideo` writes). */
struct PixFmt {
    std::string name;
    int nplanes = 3;
    int log2cw = 1, log2ch = 1;     /* chroma subsampling */
    int depth = 8;
    int bytes = 1;
    int width = 0, height = 0;
    int w[MAX_PLANES] = {0}, h[MAX_PLANES] = {0};
    size_t plane_off[MAX_PLANES] = {0};
    size_t frame_bytes = 0;
};

static inline bool parse_pix_fmt(const std::string &in, PixFmt &f)
{
    std::string s = in;
    f.name = in;

    if (s.size() > 2 && s.compare(s.size() - 2, 2, "le") == 0)
        s.resize(s.size() - 2);
    else if (s.size() > 2 && s.compare(s.size() - 2, 2, "be") == 0)
        return false;                                   /* big endian: unsupported */

    int depth = 8;
    if (s.compare(0, 4, "gray") == 0) {
        f.nplanes = 1;
        if (s.size() > 4)
            depth = atoi(s.c_str() + 4);
    } else {
        if (s.compare(0, 4, "yuvj") == 0)
            s.erase(3, 1);
        if (s.compare(0, 3, "yuv") != 0 || s.size() < 7 || s[6] != 'p')
            return false;
        const std::string c = s.substr(3, 3);
        if      (c == "420") { f.log2cw = 1; f.log2ch = 1; }
        else if (c == "422") { f.log2cw = 1; f.log2ch = 0; }
        else if (c == "440") { f.log2cw = 0; f.log2ch = 1; }
        else if (c == "444") { f.log2cw = 0; f.log2ch = 0; }
        else return false;
        if (s.size() > 7)
            depth = atoi(s.c_str() + 7);
        f.nplanes = 3;
    }
    if (depth < 8 || depth > 16)
        return false;
    f.depth = depth;
    f.bytes = depth > 8 ? 2 : 1;
    return true;
}

static inline void set_geometry(PixFmt &f, int width, int height)
{
    f.width = width;
    f.height = height;
    size_t off = 0;
    for (int p = 0; p < f.nplanes; p++) {
        const int sw = p ? f.log2cw : 0, sh = p ? f.log2ch : 0;
        f.w[p] = (width  + (1 << sw) - 1) >> sw;
        f.h[p] = (height + (1 << sh) - 1) >> sh;
        f.plane_off[p] = off;
        off += (size_t)f.w[p] * f.h[p] * f.bytes;
    }
    f.frame_bytes = off;
}

/* ---- metric interface --------------------------------------------------------- */

/* One frame pair in flight. Host buffers are pinned; the device buffers and the
 * stream are only valid when a metric asked for them (needs_device_frames()). */
struct FrameCtx {
    int  slot;                      /* 0 .. nslots-1, for per-slot metric state */
    long index;                     /* 0-based frame number */
    const uint8_t *h_ref, *h_dist;
    uint8_t *d_ref, *d_dist;
    cudaStream_t stream;
};

struct Value { std::string name; double v; };
typedef std::vector<Value> Values;

class Metric {
public:
    virtual ~Metric() {}
    virtual const char *name() const = 0;

    /* -O name.key=value options; return false if the key is unknown */
    virtual bool configure(const std::string &key, const std::string &val) { (void)key; (void)val; return false; }

    /* cpu = run the CPU implementation instead of the GPU one */
    virtual bool init(const PixFmt &fmt, int nslots, bool cpu, std::string &err) = 0;

    virtual bool needs_device_frames() const { return true; }

    /* deferred metrics only know their per-frame values after finish() (VMAF's
     * temporal features), so the program prints all rows at the end */
    virtual bool deferred() const { return false; }

    /* enqueue the work for one frame; must not block on the GPU */
    virtual void submit(const FrameCtx &fc) = 0;

    /* called in frame order once the frame's stream has finished */
    virtual void collect(const FrameCtx &fc, Values &out) = 0;

    /* --verify: largest difference between `gpu` and a CPU reference for this frame */
    virtual double verify(const FrameCtx &fc, const Values &gpu) { (void)fc; (void)gpu; return 0.0; }
    virtual double verify_tolerance() const { return 1e-6; }

    /* after the last frame: flush; deferred metrics append their values to table[i] */
    virtual bool finish(long nframes, std::vector<Values> *table) { (void)nframes; (void)table; return true; }

    /* text printed to stderr at the end ("PSNR Y:... average:...\n"), one line per metric/model */
    virtual std::string summary(long nframes) = 0;
};

/* each defined in its own file */
Metric *make_psnr();
Metric *make_ssim();
Metric *make_vmaf();                /* returns nullptr when built without libvmaf */

/* ---- helpers --------------------------------------------------------------------- */

static inline std::string strf(const char *fmt, ...)
{
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    const int n = vsnprintf(nullptr, 0, fmt, ap);
    va_end(ap);
    std::string s((size_t)(n > 0 ? n : 0), '\0');
    if (n > 0)
        vsnprintf(&s[0], (size_t)n + 1, fmt, ap2);
    va_end(ap2);
    return s;
}

static inline double psnr_from_mse(double mse, double peak)
{
    return mse > 0.0 ? 10.0 * log10(peak * peak / mse) : INFINITY;
}

static inline double ssim_db(double ssim, double weight)
{
    return fabs(weight - ssim) > 1e-9 ? 10.0 * log10(weight / (weight - ssim)) : INFINITY;
}

static inline double max_abs_diff(const Values &a, const Values &b)
{
    if (a.size() != b.size())
        return INFINITY;
    double m = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i].v == b[i].v)           /* also true for inf == inf */
            continue;
        const double d = fabs(a[i].v - b[i].v);
        m = std::isnan(d) ? INFINITY : fmax(m, d);
    }
    return m;
}
