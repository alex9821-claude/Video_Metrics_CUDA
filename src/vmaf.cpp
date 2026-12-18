/*
 * VMAF metric, built on Netflix's libvmaf (https://github.com/Netflix/vmaf).
 *
 * The CUDA kernels are libvmaf's own (VIF, ADM and motion feature extractors in
 * libvmaf/src/feature/cuda); this file only feeds them: every frame pair is copied
 * into libvmaf pictures (pinned host memory when the CUDA backend is active, which
 * libvmaf uploads asynchronously) and handed to vmaf_read_pictures(). The final SVM
 * prediction runs on the CPU, as in libvmaf.
 *
 * Options (cuda_metrics -O vmaf.KEY=VALUE):
 *   model=NAME       built-in model (vmaf_v0.6.1, vmaf_v0.6.1neg, vmaf_4k_v0.6.1) or a .json path; repeatable
 *   feature=NAME     extra libvmaf feature (psnr, ciede, ...); repeatable; ends up in the output file
 *   output=FILE      write every score to FILE (.json, .xml, .csv or .sub)
 *   threads=N        libvmaf worker threads (default 1)
 *   subsample=N      compute only every Nth frame
 *
 * Built only when libvmaf is available (-DWITH_VMAF); -DHAVE_CUDA enables its CUDA backend.
 *
 * License of this file: BSD+Patent, matching libvmaf.
 */
#include "common.h"

#ifndef WITH_VMAF

Metric *make_vmaf() { return nullptr; }

#else

extern "C" {
#include <libvmaf/libvmaf.h>
#include <libvmaf/feature.h>
#include <libvmaf/model.h>
#include <libvmaf/picture.h>
#ifdef HAVE_CUDA
#include <libvmaf/libvmaf_cuda.h>
#endif
}

namespace {

class VmafMetric : public Metric {
public:
    ~VmafMetric() override
    {
        for (VmafModel *m : models)
            if (m) vmaf_model_destroy(m);
        if (vmaf)
            vmaf_close(vmaf);
    }

    const char *name() const override { return "vmaf"; }
    bool needs_device_frames() const override { return false; }    /* libvmaf does its own uploads */
    bool deferred() const override { return true; }                /* scores known after the flush */

    bool configure(const std::string &key, const std::string &val) override
    {
        if      (key == "model")     model_names.push_back(val);
        else if (key == "feature")   features.push_back(val);
        else if (key == "output")    output = val;
        else if (key == "threads")   threads = (unsigned)atoi(val.c_str());
        else if (key == "subsample") subsample = (unsigned)atoi(val.c_str());
        else return false;
        return true;
    }

    bool init(const PixFmt &fmt, int nslots, bool cpu, std::string &err) override
    {
        (void)nslots;
        f = fmt;

        if      (f.nplanes == 1)                     pix_fmt = VMAF_PIX_FMT_YUV400P;
        else if (f.log2cw == 1 && f.log2ch == 1)     pix_fmt = VMAF_PIX_FMT_YUV420P;
        else if (f.log2cw == 1 && f.log2ch == 0)     pix_fmt = VMAF_PIX_FMT_YUV422P;
        else if (f.log2cw == 0 && f.log2ch == 0)     pix_fmt = VMAF_PIX_FMT_YUV444P;
        else { err = "vmaf does not support " + f.name; return false; }
        if (f.depth != 8 && f.depth != 10 && f.depth != 12 && f.depth != 16) {
            err = "vmaf supports 8, 10, 12 and 16 bits per component";
            return false;
        }
        /* libvmaf derives chroma sizes by shifting, ffmpeg's raw planes round up */
        if ((f.log2cw && (f.width & 1)) || (f.log2ch && f.nplanes == 3 && (f.height & 1))) {
            err = "vmaf needs even dimensions for subsampled formats";
            return false;
        }
        if (model_names.empty())
            model_names.push_back("vmaf_v0.6.1");

        VmafConfiguration cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.log_level = VMAF_LOG_LEVEL_WARNING;
        cfg.n_threads = threads;
        cfg.n_subsample = subsample;
        int e = vmaf_init(&vmaf, cfg);
        if (e) { err = "vmaf_init failed (" + std::to_string(e) + ")"; return false; }

        cuda = false;
#ifdef HAVE_CUDA
        if (!cpu) {
            VmafCudaConfiguration cu_cfg;
            memset(&cu_cfg, 0, sizeof(cu_cfg));
            if (vmaf_cuda_state_init(&cu_state, cu_cfg)) {
                fprintf(stderr, "warning: libvmaf CUDA initialisation failed, using its CPU backend\n");
            } else if ((e = vmaf_cuda_import_state(vmaf, cu_state))) {
                err = "vmaf_cuda_import_state failed (" + std::to_string(e) + ")";
                return false;
            } else {
                VmafCudaPictureConfiguration pc;
                memset(&pc, 0, sizeof(pc));
                pc.pic_params.w = (unsigned)f.width;
                pc.pic_params.h = (unsigned)f.height;
                pc.pic_params.bpc = (unsigned)f.depth;
                pc.pic_params.pix_fmt = pix_fmt;
                pc.pic_prealloc_method = VMAF_CUDA_PICTURE_PREALLOCATION_METHOD_HOST_PINNED;
                if ((e = vmaf_cuda_preallocate_pictures(vmaf, pc))) {
                    err = "vmaf_cuda_preallocate_pictures failed (" + std::to_string(e) + ")";
                    return false;
                }
                cuda = true;
            }
        }
#else
        (void)cpu;
#endif
        if (!cuda) {
            VmafPictureConfiguration pc;
            memset(&pc, 0, sizeof(pc));
            pc.pic_params.w = (unsigned)f.width;
            pc.pic_params.h = (unsigned)f.height;
            pc.pic_params.bpc = (unsigned)f.depth;
            pc.pic_params.pix_fmt = pix_fmt;
            pc.pic_cnt = threads * 2 + 4;
            if ((e = vmaf_preallocate_pictures(vmaf, pc))) {
                err = "vmaf_preallocate_pictures failed (" + std::to_string(e) + ")";
                return false;
            }
        }

        for (const std::string &n : model_names) {
            VmafModel *m = nullptr;
            VmafModelConfig mc;
            memset(&mc, 0, sizeof(mc));
            /* a single model is called "vmaf" in the output, like the libvmaf CLI does */
            mc.name = model_names.size() == 1 ? "vmaf" : n.c_str();
            mc.flags = VMAF_MODEL_FLAGS_DEFAULT;
            if (n.find('/') != std::string::npos || n.find(".json") != std::string::npos)
                e = vmaf_model_load_from_path(&m, &mc, n.c_str());
            else
                e = vmaf_model_load(&m, &mc, n.c_str());
            if (e) { err = "could not load model '" + n + "' (" + std::to_string(e) + ")"; return false; }
            models.push_back(m);
            if ((e = vmaf_use_features_from_model(vmaf, m))) {
                err = "could not register the features of '" + n + "' (" + std::to_string(e) + ")";
                return false;
            }
        }
        for (const std::string &n : features)
            if ((e = vmaf_use_feature(vmaf, n.c_str(), nullptr))) {
                err = "unknown or unavailable libvmaf feature '" + n + "' (" + std::to_string(e) + ")";
                return false;
            }

#ifdef VMC_LIBRARY      /* quiet in-process use; VMC_VERBOSE=1 shows which backend libvmaf picked */
        if (getenv("VMC_VERBOSE"))
#endif
        fprintf(stderr, "vmaf: libvmaf %s, %s backend\n", vmaf_version(), cuda ? "CUDA" : "CPU");
        return true;
    }

    void submit(const FrameCtx &fc) override
    {
        VmafPicture pr, pd;
        if (fetch(pr)) vmc_fatal("vmaf: picture allocation failed");
        if (fetch(pd)) { vmaf_picture_unref(&pr); vmc_fatal("vmaf: picture allocation failed"); }
        copy_in(pr, fc.h_ref);
        copy_in(pd, fc.h_dist);
        const int e = vmaf_read_pictures(vmaf, &pr, &pd, (unsigned)fc.index);   /* takes ownership */
        if (e) vmc_fatal("vmaf_read_pictures failed at frame " + std::to_string(fc.index + 1) + " (" + std::to_string(e) + ")");
    }

    void collect(const FrameCtx &, Values &) override {}

    bool finish(long n, std::vector<Values> *table) override
    {
        if (vmaf_read_pictures(vmaf, nullptr, nullptr, 0)) {
            fprintf(stderr, "vmaf: flushing failed\n");
            return false;
        }
        for (long i = 0; i < n && table; i++)
            for (size_t m = 0; m < models.size(); m++) {
                double s;
                if (vmaf_score_at_index(vmaf, models[m], &s, (unsigned)i) == 0)
                    (*table)[i].push_back({models.size() == 1 ? "vmaf" : model_names[m], s});
            }
        last = n;
        if (!output.empty() && vmaf_write_output(vmaf, output.c_str(), output_format()))
            fprintf(stderr, "warning: could not write %s\n", output.c_str());
        return true;
    }

    std::string summary(long n) override
    {
        std::string out;
        static const struct { VmafPoolingMethod m; const char *name; } pools[] = {
            { VMAF_POOL_METHOD_MEAN, "mean" }, { VMAF_POOL_METHOD_MIN, "min" },
            { VMAF_POOL_METHOD_MAX, "max" },   { VMAF_POOL_METHOD_HARMONIC_MEAN, "harmonic_mean" },
        };
        if (n < 1 || last < 1)
            return out;
        for (size_t m = 0; m < models.size(); m++) {
            out += "VMAF " + model_names[m] + ":";
            for (const auto &p : pools) {
                double s;
                if (vmaf_score_pooled(vmaf, models[m], p.m, &s, 0, (unsigned)(n - 1)) == 0)
                    out += strf(" %s=%.6f", p.name, s);
            }
            out += "\n";
        }
        return out;
    }

private:
    PixFmt f;
    VmafContext *vmaf = nullptr;
    VmafPixelFormat pix_fmt = VMAF_PIX_FMT_YUV420P;
    std::vector<VmafModel *> models;
    std::vector<std::string> model_names, features;
    std::string output;
    unsigned threads = 1, subsample = 1;
    bool cuda = false;
    long last = 0;
#ifdef HAVE_CUDA
    VmafCudaState *cu_state = nullptr;
#endif

    int fetch(VmafPicture &pic)
    {
#ifdef HAVE_CUDA
        if (cuda)
            return vmaf_cuda_fetch_preallocated_picture(vmaf, &pic);
#endif
        return vmaf_fetch_preallocated_picture(vmaf, &pic);
    }

    void copy_in(VmafPicture &pic, const uint8_t *src) const
    {
        for (int p = 0; p < f.nplanes; p++) {
            const size_t row = (size_t)f.w[p] * f.bytes;
            const uint8_t *s = src + f.plane_off[p];
            for (int y = 0; y < f.h[p]; y++)
                memcpy((uint8_t *)pic.data[p] + (ptrdiff_t)y * pic.stride[p], s + (size_t)y * row, row);
        }
    }

    VmafOutputFormat output_format() const
    {
        const size_t dot = output.rfind('.');
        if (dot != std::string::npos) {
            const std::string e = output.substr(dot);
            if (e == ".xml") return VMAF_OUTPUT_FORMAT_XML;
            if (e == ".csv") return VMAF_OUTPUT_FORMAT_CSV;
            if (e == ".sub") return VMAF_OUTPUT_FORMAT_SUB;
        }
        return VMAF_OUTPUT_FORMAT_JSON;
    }
};

} /* namespace */

Metric *make_vmaf() { return new VmafMetric(); }

#endif /* WITH_VMAF */
