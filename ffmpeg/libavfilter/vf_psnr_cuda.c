/*
 * Copyright (c) 2026
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

/**
 * @file
 * PSNR / MSE between two CUDA video streams, computed on the GPU.
 * Behaves like the software psnr filter: the main input is passed through,
 * per-frame stats go to metadata and optionally a stats file, and a summary
 * is logged at the end.
 *
 * Written against FFmpeg 9.1 (FFFilter / FilterLink APIs).
 */

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "libavutil/avstring.h"
#include "libavutil/common.h"
#include "libavutil/cuda_check.h"
#include "libavutil/file_open.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_cuda_internal.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "avfilter.h"
#include "filters.h"
#include "formats.h"
#include "framesync.h"
#include "video.h"
#include "cuda/load_helper.h"

#define MAX_COMPS 4
#define BLOCK_X   32
#define BLOCK_Y   8
#define MAX_GRID  16    /* blocks per dimension; kernels are grid-stride */
#define DIV_UP(a, b) (((a) + (b) - 1) / (b))

#define CHECK_CU(x) FF_CUDA_CHECK_DL(ctx, cu, x)

extern const unsigned char ff_vf_psnr_cuda_ptx_data[];
extern const unsigned int  ff_vf_psnr_cuda_ptx_len;

typedef struct CompInfo {
    int plane;
    int offset;     /* byte offset of the first sample inside the plane */
    int step;       /* bytes between horizontally adjacent samples */
    int bytes;      /* sample width in bytes: 1 or 2 */
    int w, h;
    int depth;
    int shift;
} CompInfo;

typedef struct PSNRCUDAContext {
    const AVClass *class;
    FFFrameSync fs;

    char *stats_file_str;
    FILE *stats_file;

    AVCUDADeviceContext *hwctx;
    CUmodule     cu_module;
    CUfunction   cu_func;
    CUdeviceptr  d_acc;             /* MAX_COMPS x uint64 SSE accumulators */

    int nb_comps;
    CompInfo comp[MAX_COMPS];
    char comp_name[MAX_COMPS + 1];

    double   mse_sum[MAX_COMPS];    /* sum over frames of per-component MSE */
    double   mse_avg_sum;           /* sum over frames of all-component MSE */
    uint64_t nb_frames;
} PSNRCUDAContext;

#define OFFSET(x) offsetof(PSNRCUDAContext, x)
#define FLAGS (AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM)

static const AVOption psnr_cuda_options[] = {
    { "stats_file", "Set file where to store per-frame difference information",
      OFFSET(stats_file_str), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, FLAGS },
    { "f",          "Set file where to store per-frame difference information",
      OFFSET(stats_file_str), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, FLAGS },
    { NULL }
};

FRAMESYNC_DEFINE_CLASS(psnr_cuda, PSNRCUDAContext, fs);

/* ---- metric helpers --------------------------------------------------- */

static double get_psnr(double mse, double max_val)
{
    if (mse <= 0.0)
        return INFINITY;
    return 10.0 * log10(max_val * max_val / mse);
}

static void set_meta(AVDictionary **md, const char *key, char c, double d)
{
    char name[128], val[64];

    if (c)
        snprintf(name, sizeof(name), "lavfi.psnr.%s.%c", key, c);
    else
        snprintf(name, sizeof(name), "lavfi.psnr.%s", key);
    snprintf(val, sizeof(val), "%0.2f", d);
    av_dict_set(md, name, val, 0);
}

/* ---- GPU work --------------------------------------------------------- */

static int compute_sse(AVFilterContext *ctx, const AVFrame *dist,
                       const AVFrame *ref, uint64_t sse[MAX_COMPS])
{
    PSNRCUDAContext *s = ctx->priv;
    CudaFunctions *cu  = s->hwctx->internal->cuda_dl;
    static const uint64_t zeros[MAX_COMPS] = { 0 };
    CUcontext dummy;
    int ret, c;

    ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (ret < 0)
        return ret;

    ret = CHECK_CU(cu->cuMemcpyHtoD(s->d_acc, zeros, sizeof(zeros)));
    if (ret < 0)
        goto fail;

    for (c = 0; c < s->nb_comps; c++) {
        const CompInfo *ci = &s->comp[c];
        CUdeviceptr rp = (CUdeviceptr)(uintptr_t)ref->data[ci->plane]  + ci->offset;
        CUdeviceptr dp = (CUdeviceptr)(uintptr_t)dist->data[ci->plane] + ci->offset;
        CUdeviceptr out = s->d_acc + (CUdeviceptr)c * sizeof(uint64_t);
        int pitch_r = ref->linesize[ci->plane];
        int pitch_d = dist->linesize[ci->plane];
        int w = ci->w, h = ci->h;
        int step = ci->step, bytes = ci->bytes, shift = ci->shift;
        int gx = FFMIN(DIV_UP(w, BLOCK_X), MAX_GRID);
        int gy = FFMIN(DIV_UP(h, BLOCK_Y), MAX_GRID);
        int stride_x = gx * BLOCK_X, stride_y = gy * BLOCK_Y;
        void *args[] = { &rp, &dp, &pitch_r, &pitch_d, &w, &h,
                         &step, &bytes, &shift, &stride_x, &stride_y, &out };

        ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func, gx, gy, 1,
                                          BLOCK_X, BLOCK_Y, 1, 0,
                                          s->hwctx->stream, args, NULL));
        if (ret < 0)
            goto fail;
    }

    ret = CHECK_CU(cu->cuStreamSynchronize(s->hwctx->stream));
    if (ret < 0)
        goto fail;

    ret = CHECK_CU(cu->cuMemcpyDtoH(sse, s->d_acc, sizeof(zeros)));

fail:
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    return ret;
}

static int do_psnr(FFFrameSync *fs)
{
    AVFilterContext *ctx = fs->parent;
    PSNRCUDAContext *s   = ctx->priv;
    AVFrame *main, *ref;
    uint64_t sse[MAX_COMPS] = { 0 };
    double mse[MAX_COMPS], mse_avg, psnr_avg;
    uint64_t total_sse = 0, total_px = 0;
    int ret, c;

    ret = ff_framesync_dualinput_get(fs, &main, &ref);
    if (ret < 0)
        return ret;
    if (ctx->is_disabled || !ref)
        return ff_filter_frame(ctx->outputs[0], main);

    ret = compute_sse(ctx, main, ref, sse);
    if (ret < 0) {
        av_frame_free(&main);
        return ret;
    }

    for (c = 0; c < s->nb_comps; c++) {
        uint64_t px = (uint64_t)s->comp[c].w * s->comp[c].h;
        mse[c] = (double)sse[c] / (double)px;
        total_sse += sse[c];
        total_px  += px;
        s->mse_sum[c] += mse[c];
    }
    mse_avg  = (double)total_sse / (double)total_px;
    psnr_avg = get_psnr(mse_avg, (double)((1 << s->comp[0].depth) - 1));
    s->mse_avg_sum += mse_avg;
    s->nb_frames++;

    /* metadata */
    set_meta(&main->metadata, "mse_avg",  0, mse_avg);
    set_meta(&main->metadata, "psnr_avg", 0, psnr_avg);
    for (c = 0; c < s->nb_comps; c++) {
        double max_val = (double)((1 << s->comp[c].depth) - 1);
        set_meta(&main->metadata, "mse",  s->comp_name[c], mse[c]);
        set_meta(&main->metadata, "psnr", s->comp_name[c], get_psnr(mse[c], max_val));
    }

    /* stats file */
    if (s->stats_file) {
        fprintf(s->stats_file, "n:%"PRId64" mse_avg:%0.2f ",
                (int64_t)s->nb_frames, mse_avg);
        for (c = 0; c < s->nb_comps; c++)
            fprintf(s->stats_file, "mse_%c:%0.2f ", s->comp_name[c], mse[c]);
        fprintf(s->stats_file, "psnr_avg:%0.2f ", psnr_avg);
        for (c = 0; c < s->nb_comps; c++) {
            double max_val = (double)((1 << s->comp[c].depth) - 1);
            fprintf(s->stats_file, "psnr_%c:%0.2f ", s->comp_name[c],
                    get_psnr(mse[c], max_val));
        }
        fprintf(s->stats_file, "\n");
    }

    return ff_filter_frame(ctx->outputs[0], main);
}

/* ---- filter plumbing -------------------------------------------------- */

static av_cold int init(AVFilterContext *ctx)
{
    PSNRCUDAContext *s = ctx->priv;

    if (s->stats_file_str) {
        if (!strcmp(s->stats_file_str, "-")) {
            s->stats_file = stdout;
        } else {
            s->stats_file = avpriv_fopen_utf8(s->stats_file_str, "w");
            if (!s->stats_file) {
                int err = AVERROR(errno);
                av_log(ctx, AV_LOG_ERROR, "Could not open stats file %s: %s\n",
                       s->stats_file_str, av_err2str(err));
                return err;
            }
        }
    }
    return 0;
}

static int config_output(AVFilterLink *outlink)
{
    AVFilterContext *ctx  = outlink->src;
    PSNRCUDAContext *s    = ctx->priv;
    AVFilterLink *mainlnk = ctx->inputs[0];
    AVFilterLink *reflnk  = ctx->inputs[1];
    FilterLink *mainl     = ff_filter_link(mainlnk);
    FilterLink *refl      = ff_filter_link(reflnk);
    FilterLink *outl      = ff_filter_link(outlink);
    AVBufferRef *main_ref = mainl->hw_frames_ctx;
    AVBufferRef *ref_ref  = refl->hw_frames_ctx;
    AVHWFramesContext *mfc, *rfc;
    const AVPixFmtDescriptor *desc;
    CudaFunctions *cu;
    CUcontext dummy;
    int ret, c;

    if (!main_ref || !ref_ref) {
        av_log(ctx, AV_LOG_ERROR, "Both inputs must be CUDA hardware frames.\n");
        return AVERROR(EINVAL);
    }
    mfc = (AVHWFramesContext *)main_ref->data;
    rfc = (AVHWFramesContext *)ref_ref->data;

    if (mfc->sw_format != rfc->sw_format) {
        av_log(ctx, AV_LOG_ERROR,
               "Input pixel formats differ (%s vs %s); convert one with scale_cuda.\n",
               av_get_pix_fmt_name(mfc->sw_format),
               av_get_pix_fmt_name(rfc->sw_format));
        return AVERROR(EINVAL);
    }
    if (mainlnk->w != reflnk->w || mainlnk->h != reflnk->h) {
        av_log(ctx, AV_LOG_ERROR,
               "Input sizes differ (%dx%d vs %dx%d).\n",
               mainlnk->w, mainlnk->h, reflnk->w, reflnk->h);
        return AVERROR(EINVAL);
    }

    s->hwctx = mfc->device_ctx->hwctx;
    if (((AVCUDADeviceContext *)rfc->device_ctx->hwctx)->cuda_ctx != s->hwctx->cuda_ctx) {
        av_log(ctx, AV_LOG_ERROR, "Inputs live on different CUDA contexts.\n");
        return AVERROR(EINVAL);
    }

    desc = av_pix_fmt_desc_get(mfc->sw_format);
    if (!desc || desc->nb_components > MAX_COMPS ||
        (desc->flags & (AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_FLOAT))) {
        av_log(ctx, AV_LOG_ERROR, "Unsupported pixel format %s.\n",
               av_get_pix_fmt_name(mfc->sw_format));
        return AVERROR(EINVAL);
    }

    s->nb_comps = desc->nb_components;
    snprintf(s->comp_name, sizeof(s->comp_name), "%s",
             (desc->flags & AV_PIX_FMT_FLAG_RGB) ? "rgba" : "yuva");
    s->comp_name[s->nb_comps] = '\0';

    for (c = 0; c < s->nb_comps; c++) {
        const AVComponentDescriptor *cd = &desc->comp[c];
        CompInfo *ci = &s->comp[c];
        int chroma = (c == 1 || c == 2);

        ci->plane  = cd->plane;
        ci->offset = cd->offset;
        ci->step   = cd->step;
        ci->depth  = cd->depth;
        ci->shift  = cd->shift;
        ci->bytes  = (cd->depth + cd->shift > 8) ? 2 : 1;
        ci->w      = chroma ? AV_CEIL_RSHIFT(mainlnk->w, desc->log2_chroma_w) : mainlnk->w;
        ci->h      = chroma ? AV_CEIL_RSHIFT(mainlnk->h, desc->log2_chroma_h) : mainlnk->h;
    }

    /* load kernel + allocate accumulators once */
    if (!s->cu_module) {
        cu = s->hwctx->internal->cuda_dl;

        ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
        if (ret < 0)
            return ret;

        ret = ff_cuda_load_module(ctx, s->hwctx, &s->cu_module,
                                  ff_vf_psnr_cuda_ptx_data, ff_vf_psnr_cuda_ptx_len);
        if (ret >= 0)
            ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func, s->cu_module, "psnr_sse"));
        if (ret >= 0)
            ret = CHECK_CU(cu->cuMemAlloc(&s->d_acc, MAX_COMPS * sizeof(uint64_t)));

        CHECK_CU(cu->cuCtxPopCurrent(&dummy));
        if (ret < 0)
            return ret;
    }

    /* output mirrors the main input */
    outlink->w = mainlnk->w;
    outlink->h = mainlnk->h;
    outlink->sample_aspect_ratio = mainlnk->sample_aspect_ratio;
    outlink->time_base = mainlnk->time_base;
    outl->frame_rate = mainl->frame_rate;

    av_buffer_unref(&outl->hw_frames_ctx);
    outl->hw_frames_ctx = av_buffer_ref(main_ref);
    if (!outl->hw_frames_ctx)
        return AVERROR(ENOMEM);

    ret = ff_framesync_init_dualinput(&s->fs, ctx);
    if (ret < 0)
        return ret;
    s->fs.on_event = do_psnr;

    ret = ff_framesync_configure(&s->fs);
    if (ret < 0)
        return ret;

    outlink->time_base = s->fs.time_base;
    return 0;
}

static int activate(AVFilterContext *ctx)
{
    PSNRCUDAContext *s = ctx->priv;
    return ff_framesync_activate(&s->fs);
}

static av_cold void uninit(AVFilterContext *ctx)
{
    PSNRCUDAContext *s = ctx->priv;
    int c;

    if (s->nb_frames > 0) {
        char buf[256] = "";
        double n = (double)s->nb_frames;
        double max_y = (double)((1 << s->comp[0].depth) - 1);

        for (c = 0; c < s->nb_comps; c++) {
            double max_val = (double)((1 << s->comp[c].depth) - 1);
            av_strlcatf(buf, sizeof(buf), " %c:%f", s->comp_name[c],
                        get_psnr(s->mse_sum[c] / n, max_val));
        }
        av_log(ctx, AV_LOG_INFO, "PSNR%s average:%f\n", buf,
               get_psnr(s->mse_avg_sum / n, max_y));
    }

    ff_framesync_uninit(&s->fs);

    if (s->hwctx && (s->cu_module || s->d_acc)) {
        CudaFunctions *cu = s->hwctx->internal->cuda_dl;
        CUcontext dummy;

        if (CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx)) >= 0) {
            if (s->d_acc)
                CHECK_CU(cu->cuMemFree(s->d_acc));
            if (s->cu_module)
                CHECK_CU(cu->cuModuleUnload(s->cu_module));
            CHECK_CU(cu->cuCtxPopCurrent(&dummy));
        }
        s->d_acc = 0;
        s->cu_module = NULL;
    }

    if (s->stats_file && s->stats_file != stdout)
        fclose(s->stats_file);
    s->stats_file = NULL;
}

static const AVFilterPad psnr_cuda_inputs[] = {
    { .name = "main",      .type = AVMEDIA_TYPE_VIDEO },
    { .name = "reference", .type = AVMEDIA_TYPE_VIDEO },
};

static const AVFilterPad psnr_cuda_outputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO, .config_props = config_output },
};

const FFFilter ff_vf_psnr_cuda = {
    .p.name         = "psnr_cuda",
    .p.description  = NULL_IF_CONFIG_SMALL("GPU-accelerated PSNR/MSE between two CUDA video streams."),
    .p.priv_class   = &psnr_cuda_class,
    .p.flags        = AVFILTER_FLAG_METADATA_ONLY,
    .preinit        = psnr_cuda_framesync_preinit,
    .init           = init,
    .uninit         = uninit,
    .activate       = activate,
    .priv_size      = sizeof(PSNRCUDAContext),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
    FILTER_INPUTS(psnr_cuda_inputs),
    FILTER_OUTPUTS(psnr_cuda_outputs),
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_CUDA),
};
