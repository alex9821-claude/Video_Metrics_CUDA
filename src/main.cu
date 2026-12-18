/*
 * cuda_metrics - GPU video quality metrics (PSNR, SSIM, VMAF) for raw frames.
 *
 * Any stock ffmpeg decodes (and scales / converts) the two videos; this program reads
 * the raw planar frames, runs the selected metrics and prints per-frame values and a
 * summary. Each metric lives in its own file (psnr.cu, ssim.cu, vmaf.cpp) behind the
 * Metric interface in common.h; this file is only the frame pipeline and the CLI.
 *
 *   cuda_metrics -s 1920x1080 -p yuv420p -m psnr,ssim,vmaf ref.yuv dist.yuv
 */
#include "common.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <map>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#define NSLOTS 3                        /* frames in flight: file I/O overlaps GPU work */

struct Slot {
    uint8_t *h_ref = nullptr, *h_dist = nullptr;
    uint8_t *d_ref = nullptr, *d_dist = nullptr;
    cudaStream_t stream = nullptr;
    bool busy = false;
    long frame = 0;
};

struct Options {
    int width = 0, height = 0;
    std::string pix_fmt = "yuv420p";
    std::vector<std::string> metrics;
    std::vector<std::pair<std::string, std::string>> metric_opts;   /* metric, "key=value" */
    std::string csv;
    long max_frames = -1;
    int device = 0;
    int verify = 0;
    bool cpu = false, quiet = false, sbs = false;
    const char *ref = nullptr, *dist = nullptr;
};

static void usage(const char *argv0)
{
    fprintf(stderr,
        "Usage: %s -s WxH [-p PIXFMT] [options] REF.yuv DIST.yuv\n"
        "       %s -s WxH [-p PIXFMT] [options] --sbs BOTH.yuv\n"
        "\n"
        "  -s WxH        frame size (required)\n"
        "  -p PIXFMT     gray, yuv420p, yuv422p, yuv440p, yuv444p, optionally with 9/10/12/14/16\n"
        "                bits as in yuv420p10le                       (default yuv420p)\n"
        "  -m LIST       metrics, comma separated: psnr,ssim,vmaf     (default psnr,ssim)\n"
        "  -O M.K=V      option for metric M, e.g. -O vmaf.model=vmaf_v0.6.1neg\n"
        "                (vmaf: model, feature, output, threads, subsample)\n"
        "  -o FILE       also write per-frame CSV\n"
        "  -n N          stop after N frames\n"
        "  -d N          CUDA device                                  (default 0)\n"
        "  --cpu         use the CPU implementations instead of the GPU\n"
        "  --verify N    compare the first N frames with the CPU implementation\n"
        "  -q            no per-frame output\n"
        "  --sbs         one input of side-by-side frames (2*W x H): reference left, distorted right,\n"
        "                as written by ffmpeg's hstack filter (what scripts/run_metrics.py uses)\n"
        "\n"
        "REF and DIST are raw frames, e.g. from `ffmpeg -i in.mp4 -pix_fmt yuv420p -f rawvideo out.yuv`\n"
        "('-' reads stdin for one of them). scripts/run_metrics.sh / run_metrics.py do the ffmpeg part for you.\n",
        argv0, argv0);
}

static bool parse_args(int argc, char **argv, Options &o)
{
    std::vector<const char *> files;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto need = [&](const char *name) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", name); exit(1); }
            return argv[++i];
        };

        if (a == "-s") {
            if (sscanf(need("-s"), "%dx%d", &o.width, &o.height) != 2)
                return false;
        } else if (a == "-p")        o.pix_fmt = need("-p");
        else if (a == "-m") {
            std::string list = need("-m"), item;
            o.metrics.clear();
            for (size_t s = 0; s <= list.size();) {
                size_t e = list.find(',', s);
                if (e == std::string::npos) e = list.size();
                item = list.substr(s, e - s);
                if (!item.empty()) o.metrics.push_back(item);
                s = e + 1;
            }
        } else if (a == "-O") {
            const std::string kv = need("-O");
            const size_t dot = kv.find('.');
            if (dot == std::string::npos || kv.find('=') == std::string::npos) {
                fprintf(stderr, "-O expects METRIC.KEY=VALUE, got '%s'\n", kv.c_str());
                return false;
            }
            o.metric_opts.push_back({kv.substr(0, dot), kv.substr(dot + 1)});
        } else if (a == "-o")        o.csv = need("-o");
        else if (a == "-n")          o.max_frames = atol(need("-n"));
        else if (a == "-d")          o.device = atoi(need("-d"));
        else if (a == "--cpu")       o.cpu = true;
        else if (a == "--verify")    o.verify = atoi(need("--verify"));
        else if (a == "-q")          o.quiet = true;
        else if (a == "--sbs")       o.sbs = true;
        else if (a == "-h" || a == "--help") return false;
        else if (a.size() > 1 && a[0] == '-') {
            fprintf(stderr, "unknown option %s\n", a.c_str());
            return false;
        } else
            files.push_back(argv[i]);
    }

    if (o.metrics.empty())
        o.metrics = {"psnr", "ssim"};
    if (o.width <= 0 || o.height <= 0)
        return false;
    if (o.sbs) {
        if (files.size() != 1)
            return false;
        o.ref = files[0];
        return true;
    }
    if (files.size() != 2)
        return false;
    o.ref = files[0];
    o.dist = files[1];
    return !(std::string(o.ref) == "-" && std::string(o.dist) == "-");
}

static FILE *open_input(const char *path)
{
    if (!strcmp(path, "-"))
        return stdin;
    FILE *f = fopen(path, "rb");
    if (!f)
        perror(path);
    return f;
}

/* 1 = full frame, 0 = clean EOF, -1 = truncated */
static int read_frame(FILE *f, uint8_t *dst, size_t bytes)
{
    const size_t n = fread(dst, 1, bytes, f);
    return n == bytes ? 1 : (n == 0 ? 0 : -1);
}

int main(int argc, char **argv)
{
    Options o;
    PixFmt fmt;

#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);        /* raw frames must not go through CRLF translation */
#endif

    if (!parse_args(argc, argv, o)) {
        usage(argv[0]);
        return 1;
    }
    if (!parse_pix_fmt(o.pix_fmt, fmt)) {
        fprintf(stderr, "unsupported pixel format '%s'\n", o.pix_fmt.c_str());
        return 1;
    }
    set_geometry(fmt, o.width, o.height);

    bool cpu = o.cpu;
#ifdef CPU_ONLY
    cpu = true;
#endif

    /* ---- create and configure the metrics ---- */
    std::vector<Metric *> metrics;
    for (const std::string &name : o.metrics) {
        Metric *m = name == "psnr" ? make_psnr() : name == "ssim" ? make_ssim() : name == "vmaf" ? make_vmaf() : nullptr;
        if (!m) {
            fprintf(stderr, name == "vmaf" ? "metric 'vmaf' is not available: built without libvmaf (see README)\n"
                                           : "unknown metric '%s'\n", name.c_str());
            return 1;
        }
        metrics.push_back(m);
    }
    for (const auto &mo : o.metric_opts) {
        Metric *target = nullptr;
        for (Metric *m : metrics)
            if (mo.first == m->name()) target = m;
        const size_t eq = mo.second.find('=');
        if (!target || !target->configure(mo.second.substr(0, eq), mo.second.substr(eq + 1))) {
            fprintf(stderr, "bad option -O %s.%s (metric not selected, or unknown key)\n",
                    mo.first.c_str(), mo.second.c_str());
            return 1;
        }
    }

    bool need_dev = false, any_deferred = false;
    for (Metric *m : metrics) {
        need_dev |= m->needs_device_frames();
        any_deferred |= m->deferred();
    }
    need_dev = need_dev && !cpu;

#ifndef CPU_ONLY
    if (need_dev) {
        CUDA_CHECK(cudaSetDevice(o.device));
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, o.device));
        fprintf(stderr, "cuda_metrics: %s, %dx%d %s\n", prop.name, o.width, o.height, fmt.name.c_str());
    }
#endif
    if (!need_dev)
        fprintf(stderr, "cuda_metrics: %s, %dx%d %s\n", cpu ? "CPU" : "libvmaf backend", o.width, o.height, fmt.name.c_str());

    for (Metric *m : metrics) {
        std::string err;
        if (!m->init(fmt, NSLOTS, cpu, err)) {
            fprintf(stderr, "%s: %s\n", m->name(), err.c_str());
            return 1;
        }
    }

    FILE *fref = open_input(o.ref), *fdist = o.sbs ? nullptr : open_input(o.dist);
    if (!fref || (!o.sbs && !fdist))
        return 1;

    /* --sbs: frames arrive as one 2W x H picture; split it into the two frames */
    PixFmt sbs_fmt = fmt;
    std::vector<uint8_t> sbs_buf;
    if (o.sbs) {
        if (fmt.nplanes == 3 && ((fmt.log2cw && (fmt.width & 1)) || (fmt.log2ch && (fmt.height & 1)))) {
            fprintf(stderr, "--sbs needs even dimensions for %s\n", fmt.name.c_str());
            return 1;
        }
        set_geometry(sbs_fmt, fmt.width * 2, fmt.height);
        sbs_buf.resize(sbs_fmt.frame_bytes);
    }
    /* 1 = a frame pair was read into the slot, 0 = clean end of input, -1 = truncated */
    auto read_pair = [&](Slot &s) -> int {
        if (!o.sbs) {
            const int a = read_frame(fref, s.h_ref, fmt.frame_bytes);
            const int b = a > 0 ? read_frame(fdist, s.h_dist, fmt.frame_bytes) : 0;
            return (a < 0 || b < 0) ? -1 : (a == 0 || b == 0) ? 0 : 1;
        }
        const int a = read_frame(fref, sbs_buf.data(), sbs_fmt.frame_bytes);
        if (a <= 0)
            return a;
        for (int p = 0; p < fmt.nplanes; p++) {
            const size_t half = (size_t)fmt.w[p] * fmt.bytes;           /* bytes of one plane row of one video */
            for (int y = 0; y < fmt.h[p]; y++) {
                const uint8_t *row = sbs_buf.data() + sbs_fmt.plane_off[p] + (size_t)y * sbs_fmt.w[p] * fmt.bytes;
                memcpy(s.h_ref  + fmt.plane_off[p] + (size_t)y * half, row,        half);
                memcpy(s.h_dist + fmt.plane_off[p] + (size_t)y * half, row + half, half);
            }
        }
        return 1;
    };
    FILE *csv = nullptr;
    if (!o.csv.empty() && !(csv = fopen(o.csv.c_str(), "w"))) {
        perror(o.csv.c_str());
        return 1;
    }

    /* ---- frame slots ---- */
    Slot slots[NSLOTS];
    for (Slot &s : slots) {
#ifndef CPU_ONLY
        if (need_dev) {
            CUDA_CHECK(cudaHostAlloc((void **)&s.h_ref,  fmt.frame_bytes, cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc((void **)&s.h_dist, fmt.frame_bytes, cudaHostAllocDefault));
            CUDA_CHECK(cudaMalloc((void **)&s.d_ref,  fmt.frame_bytes));
            CUDA_CHECK(cudaMalloc((void **)&s.d_dist, fmt.frame_bytes));
            CUDA_CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
            continue;
        }
#endif
        s.h_ref  = (uint8_t *)malloc(fmt.frame_bytes);
        s.h_dist = (uint8_t *)malloc(fmt.frame_bytes);
    }

    /* ---- output ---- */
    std::vector<Values> table;                  /* only when a metric is deferred */
    bool csv_header = false;
    auto write_row = [&](long idx, const Values &v) {
        if (!o.quiet) {
            printf("n:%ld", idx + 1);
            for (const Value &x : v) printf(" %s:%.6f", x.name.c_str(), x.v);
            printf("\n");
        }
        if (csv) {
            if (!csv_header) {
                fprintf(csv, "frame");
                for (const Value &x : v) fprintf(csv, ",%s", x.name.c_str());
                fprintf(csv, "\n");
                csv_header = true;
            }
            fprintf(csv, "%ld", idx + 1);
            for (const Value &x : v) fprintf(csv, ",%.8f", x.v);
            fprintf(csv, "\n");
        }
    };

    double worst_verify = 0;
    bool verify_fail = false;
    int verified = 0;
    if (o.verify > 0 && cpu)
        fprintf(stderr, "note: --verify compares GPU results with the CPU, ignored with --cpu\n"), o.verify = 0;

    auto emit = [&](Slot &s) {
#ifndef CPU_ONLY
        if (need_dev)
            CUDA_CHECK(cudaStreamSynchronize(s.stream));
#endif
        s.busy = false;
        FrameCtx fc = { (int)(&s - slots), s.frame, s.h_ref, s.h_dist, s.d_ref, s.d_dist, s.stream };
        Values all;
        for (Metric *m : metrics) {
            Values v;
            m->collect(fc, v);
            if (s.frame < o.verify) {
                const double d = m->verify(fc, v);
                worst_verify = std::max(worst_verify, d);
                if (d > m->verify_tolerance()) {
                    verify_fail = true;
                    fprintf(stderr, "verify: %s differs from the CPU by %.3g at frame %ld\n", m->name(), d, s.frame + 1);
                }
            }
            all.insert(all.end(), v.begin(), v.end());
        }
        if (s.frame < o.verify)
            verified++;
        if (any_deferred)
            table.push_back(std::move(all));
        else
            write_row(s.frame, all);
    };

    /* ---- main loop ---- */
    const auto w0 = std::chrono::steady_clock::now();

    long n = 0;
    int rc = 0;
    while (o.max_frames < 0 || n < o.max_frames) {
        Slot &s = slots[n % NSLOTS];
        if (s.busy)
            emit(s);

        const int got = read_pair(s);
        if (got < 0) {
            fprintf(stderr, "warning: truncated frame %ld, stopping\n", n + 1);
            rc = 3;
            break;
        }
        if (got == 0)
            break;

#ifndef CPU_ONLY
        if (need_dev) {
            CUDA_CHECK(cudaMemcpyAsync(s.d_ref,  s.h_ref,  fmt.frame_bytes, cudaMemcpyHostToDevice, s.stream));
            CUDA_CHECK(cudaMemcpyAsync(s.d_dist, s.h_dist, fmt.frame_bytes, cudaMemcpyHostToDevice, s.stream));
        }
#endif
        FrameCtx fc = { (int)(&s - slots), n, s.h_ref, s.h_dist, s.d_ref, s.d_dist, s.stream };
        for (Metric *m : metrics)
            m->submit(fc);

        s.busy = true;
        s.frame = n;
        n++;
    }
    /* drain in frame order: the slot for frame n holds the oldest frame */
    for (int i = 0; i < NSLOTS; i++) {
        Slot &s = slots[(n + i) % NSLOTS];
        if (s.busy)
            emit(s);
    }

    if (n == 0) {
        fprintf(stderr, "no frames processed\n");
        return rc ? rc : 1;
    }

    for (Metric *m : metrics)
        if (!m->finish(n, any_deferred ? &table : nullptr))
            rc = 2;
    if (any_deferred)
        for (long i = 0; i < (long)table.size(); i++)
            write_row(i, table[i]);

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();

    for (Metric *m : metrics)
        fputs(m->summary(n).c_str(), stderr);
    fprintf(stderr, "%ld frames in %.2f s (%.1f fps)\n", n, secs, n / secs);

    if (verified > 0) {
        fprintf(stderr, "verify (%d frames vs CPU): max difference %.3g -> %s\n", verified, worst_verify,
                verify_fail ? "MISMATCH" : "OK");
        if (verify_fail)
            rc = 4;
    }

    if (csv)
        fclose(csv);
    for (Metric *m : metrics)
        delete m;
    return rc;
}
