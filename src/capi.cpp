/*
 * C API of Video Metrics CUDA: the same Metric implementations as the cuda_metrics
 * program (psnr.cu, ssim.cu, vmaf.cpp), usable in-process from other programs through
 * a shared library. python/video_metrics_cuda is a ctypes wrapper around it, but any
 * language with a C FFI can use it.
 *
 * Typical use:
 *   s = vmc_create(1920, 1080, "yuv420p", "psnr,ssim,vmaf", "", 0, 0);
 *   for each frame pair:  vmc_add_frame(s, ref, dist);  json = vmc_frame_json(s);
 *   vmc_finish(s);        json = vmc_result_json(s);
 *   vmc_destroy(s);
 *
 * A frame is the raw packed planar layout `ffmpeg -f rawvideo` writes: all of plane Y,
 * then U, then V (just Y for "gray"); samples are 8 bit, or 16 bit little endian for
 * pix_fmts with more than 8 bits. vmc_frame_bytes() gives the size.
 *
 * Numbers in the JSON use the Python/JavaScript spellings Infinity / -Infinity / NaN.
 * A session is not thread safe; use one session per thread. Functions returning
 * `const char *` return memory owned by the session, valid until its next call.
 */
#include "common.h"

#include <string>
#include <vector>

#define VMC_EXPORT extern "C" __attribute__((visibility("default")))

struct vmc_session {
    PixFmt fmt;
    std::vector<Metric *> metrics;
    bool cpu = false, need_dev = false, any_deferred = false;
    bool finished = false;
    long n = 0;
    std::vector<Values> table;              /* all rows; deferred metrics append at finish */
    std::string frame_json, result_json, summary;
    cudaStream_t stream = nullptr;                  /* (a dummy type in CPU-only builds) */
#ifndef CPU_ONLY
    uint8_t *d_ref = nullptr, *d_dist = nullptr;    /* device staging for host input */
    uint8_t *h_ref = nullptr, *h_dist = nullptr;    /* host staging for device input */
#endif
};

static thread_local std::string g_error;
static int fail(const std::string &msg) { g_error = msg; return -1; }

static void put_number(std::string &out, double v)
{
    char buf[40];
    if (std::isnan(v))      out += "NaN";
    else if (std::isinf(v)) out += v > 0 ? "Infinity" : "-Infinity";
    else { snprintf(buf, sizeof(buf), "%.17g", v); out += buf; }
}

static std::string quote(const std::string &s)
{
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
        else o += c;
    }
    return o + "\"";
}

static void put_values(std::string &out, const Values &v)
{
    out += "{";
    for (size_t i = 0; i < v.size(); i++) {
        if (i) out += ",";
        out += quote(v[i].name) + ":";
        put_number(out, v[i].v);
    }
    out += "}";
}

static std::vector<std::string> split(const std::string &s, char sep)
{
    std::vector<std::string> out;
    for (size_t b = 0; b <= s.size();) {
        size_t e = s.find(sep, b);
        if (e == std::string::npos) e = s.size();
        if (e > b) out.push_back(s.substr(b, e - b));
        b = e + 1;
    }
    return out;
}

VMC_EXPORT const char *vmc_version(void) { return "1.0"; }

VMC_EXPORT const char *vmc_last_error(void) { return g_error.c_str(); }

/* "cuda=1 vmaf=1 vmaf_cuda=0": what this build of the library can do */
VMC_EXPORT const char *vmc_capabilities(void)
{
    static std::string caps;
    if (caps.empty()) {
        Metric *v = make_vmaf();
        const bool has_vmaf = v != nullptr;
        delete v;
#ifdef CPU_ONLY
        const bool cuda = false;
#else
        const bool cuda = true;
#endif
#if defined(WITH_VMAF) && defined(HAVE_CUDA)
        const bool vmaf_cuda = true;
#else
        const bool vmaf_cuda = false;
#endif
        caps = std::string("cuda=") + (cuda ? "1" : "0") + " vmaf=" + (has_vmaf ? "1" : "0") +
               " vmaf_cuda=" + (vmaf_cuda ? "1" : "0");
    }
    return caps.c_str();
}

/* metrics: comma separated names ("psnr,ssim,vmaf"); options: newline separated
 * "metric.key=value" (e.g. "vmaf.model=vmaf_v0.6.1neg"); cpu != 0 selects the CPU
 * implementations; device is the CUDA device index. Returns NULL on error. */
VMC_EXPORT vmc_session *vmc_create(int width, int height, const char *pix_fmt, const char *metrics,
                                   const char *options, int cpu, int device)
{
    vmc_session *s = nullptr;
    try {
        s = new vmc_session();
        if (width <= 0 || height <= 0 || !pix_fmt || !parse_pix_fmt(pix_fmt, s->fmt)) {
            fail(std::string("unsupported pixel format or size: ") + (pix_fmt ? pix_fmt : "(null)"));
            delete s;
            return nullptr;
        }
        set_geometry(s->fmt, width, height);
        s->cpu = cpu != 0;
#ifdef CPU_ONLY
        if (!s->cpu) {
            fail("this build has no CUDA support; pass cpu=True");
            delete s;
            return nullptr;
        }
#endif
        const std::vector<std::string> names = split(metrics ? metrics : "psnr,ssim", ',');
        if (names.empty()) { fail("no metrics selected"); delete s; return nullptr; }
        for (const std::string &name : names) {
            Metric *m = name == "psnr" ? make_psnr() : name == "ssim" ? make_ssim() : name == "vmaf" ? make_vmaf() : nullptr;
            if (!m) {
                fail(name == "vmaf" ? "metric 'vmaf' is not available: this build has no libvmaf"
                                    : "unknown metric '" + name + "'");
                for (Metric *x : s->metrics) delete x;
                delete s;
                return nullptr;
            }
            s->metrics.push_back(m);
        }
        for (const std::string &opt : split(options ? options : "", '\n')) {
            const size_t dot = opt.find('.'), eq = opt.find('=');
            Metric *target = nullptr;
            if (dot != std::string::npos && eq != std::string::npos && dot < eq)
                for (Metric *m : s->metrics)
                    if (opt.substr(0, dot) == m->name()) target = m;
            if (!target || !target->configure(opt.substr(dot + 1, eq - dot - 1), opt.substr(eq + 1))) {
                fail("bad option '" + opt + "' (metric not selected, or unknown key)");
                for (Metric *x : s->metrics) delete x;
                delete s;
                return nullptr;
            }
        }
        for (Metric *m : s->metrics) {
            s->need_dev |= m->needs_device_frames();
            s->any_deferred |= m->deferred();
        }
        s->need_dev = s->need_dev && !s->cpu;

#ifndef CPU_ONLY
        if (s->need_dev) {
            CUDA_CHECK(cudaSetDevice(device));
            CUDA_CHECK(cudaMalloc((void **)&s->d_ref,  s->fmt.frame_bytes));
            CUDA_CHECK(cudaMalloc((void **)&s->d_dist, s->fmt.frame_bytes));
            CUDA_CHECK(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking));
        }
#else
        (void)device;
#endif
        for (Metric *m : s->metrics) {
            std::string err;
            if (!m->init(s->fmt, 1, s->cpu, err)) {
                fail(std::string(m->name()) + ": " + err);
                for (Metric *x : s->metrics) delete x;
                delete s;
                return nullptr;
            }
        }
        return s;
    } catch (const std::exception &e) {
        fail(e.what());
        if (s) {
            for (Metric *x : s->metrics) delete x;
            delete s;
        }
        return nullptr;
    }
}

VMC_EXPORT void vmc_destroy(vmc_session *s)
{
    if (!s) return;
    for (Metric *m : s->metrics) delete m;
#ifndef CPU_ONLY
    if (s->d_ref)  cudaFree(s->d_ref);
    if (s->d_dist) cudaFree(s->d_dist);
    if (s->h_ref)  cudaFreeHost(s->h_ref);
    if (s->h_dist) cudaFreeHost(s->h_dist);
    if (s->stream) cudaStreamDestroy(s->stream);
#endif
    delete s;
}

VMC_EXPORT size_t vmc_frame_bytes(const vmc_session *s) { return s ? s->fmt.frame_bytes : 0; }

static int run_frame(vmc_session *s, const uint8_t *h_ref, const uint8_t *h_dist,
                     uint8_t *d_ref, uint8_t *d_dist)
{
    if (s->finished)
        return fail("session already finished");

    FrameCtx fc = { 0, s->n, h_ref, h_dist, d_ref, d_dist, s->stream };
    for (Metric *m : s->metrics)
        m->submit(fc);
#ifndef CPU_ONLY
    if (s->need_dev)
        CUDA_CHECK(cudaStreamSynchronize(s->stream));
#endif
    Values all;
    for (Metric *m : s->metrics) {
        Values v;
        m->collect(fc, v);
        all.insert(all.end(), v.begin(), v.end());
    }
    s->frame_json.clear();
    put_values(s->frame_json, all);
    s->table.push_back(std::move(all));
    s->n++;
    return 0;
}

/* Frames in host memory (numpy arrays, ...). Returns 0, or -1 (see vmc_last_error). */
VMC_EXPORT int vmc_add_frame(vmc_session *s, const void *ref, const void *dist)
{
    if (!s || !ref || !dist) return fail("null argument");
    try {
#ifndef CPU_ONLY
        if (s->need_dev) {
            CUDA_CHECK(cudaMemcpyAsync(s->d_ref,  ref,  s->fmt.frame_bytes, cudaMemcpyHostToDevice, s->stream));
            CUDA_CHECK(cudaMemcpyAsync(s->d_dist, dist, s->fmt.frame_bytes, cudaMemcpyHostToDevice, s->stream));
        }
        return run_frame(s, (const uint8_t *)ref, (const uint8_t *)dist, s->d_ref, s->d_dist);
#else
        return run_frame(s, (const uint8_t *)ref, (const uint8_t *)dist, nullptr, nullptr);
#endif
    } catch (const std::exception &e) {
        return fail(e.what());
    }
}

/* Frames already on the GPU (CuPy / PyTorch / Numba arrays): device pointers to the same
 * packed planar layout. The device is synchronised before and after, so work queued on
 * any stream (e.g. PyTorch's) is complete when the frames are read. GPU sessions only. */
VMC_EXPORT int vmc_add_frame_device(vmc_session *s, const void *d_ref, const void *d_dist)
{
    if (!s || !d_ref || !d_dist) return fail("null argument");
#ifdef CPU_ONLY
    return fail("this build has no CUDA support");
#else
    try {
        if (s->cpu)
            return fail("device frames need a GPU session (cpu=False)");
        bool host_needed = false;
        for (Metric *m : s->metrics) host_needed |= !m->needs_device_frames();
        CUDA_CHECK(cudaDeviceSynchronize());

        uint8_t *dr = (uint8_t *)d_ref, *dd = (uint8_t *)d_dist;
        if (!s->need_dev) {         /* only host metrics (vmaf): nothing to run on the device */
            dr = dd = nullptr;
        }
        const uint8_t *hr = nullptr, *hd = nullptr;
        if (host_needed) {          /* libvmaf takes host pictures: stage the frames */
            if (!s->h_ref) {
                CUDA_CHECK(cudaHostAlloc((void **)&s->h_ref,  s->fmt.frame_bytes, cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc((void **)&s->h_dist, s->fmt.frame_bytes, cudaHostAllocDefault));
            }
            CUDA_CHECK(cudaMemcpy(s->h_ref,  d_ref,  s->fmt.frame_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(s->h_dist, d_dist, s->fmt.frame_bytes, cudaMemcpyDeviceToHost));
            hr = s->h_ref;
            hd = s->h_dist;
        }
        return run_frame(s, hr, hd, dr, dd);
    } catch (const std::exception &e) {
        return fail(e.what());
    }
#endif
}

/* JSON object with the values of the last added frame, from all metrics whose per-frame
 * values are known immediately (psnr, ssim). VMAF's scores come with vmc_finish(). */
VMC_EXPORT const char *vmc_frame_json(vmc_session *s) { return s ? s->frame_json.c_str() : ""; }

VMC_EXPORT long vmc_num_frames(const vmc_session *s) { return s ? s->n : 0; }

/* Flush deferred metrics (VMAF). After this no frames can be added. */
VMC_EXPORT int vmc_finish(vmc_session *s)
{
    if (!s) return fail("null session");
    if (s->finished) return 0;
    try {
        if (s->n == 0)
            return fail("no frames were added");
        for (Metric *m : s->metrics)
            if (!m->finish(s->n, &s->table))
                return fail(std::string(m->name()) + ": finishing failed");

        /* the same summary text cuda_metrics prints */
        char *buf = nullptr;
        size_t len = 0;
        FILE *f = open_memstream(&buf, &len);
        if (f) {
            for (Metric *m : s->metrics)
                m->summary(f, s->n);
            fclose(f);
            s->summary.assign(buf, len);
            free(buf);
        }
        s->result_json = "{\"frames\":[";
        for (size_t i = 0; i < s->table.size(); i++) {
            if (i) s->result_json += ",";
            put_values(s->result_json, s->table[i]);
        }
        s->result_json += "],\"summary\":" + quote(s->summary) + "}";
        s->finished = true;
        return 0;
    } catch (const std::exception &e) {
        return fail(e.what());
    }
}

/* {"frames":[{...per frame values...}], "summary":"PSNR ...\nSSIM ...\n"}; after vmc_finish() */
VMC_EXPORT const char *vmc_result_json(vmc_session *s) { return s ? s->result_json.c_str() : ""; }
