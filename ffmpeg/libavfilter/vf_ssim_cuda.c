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
 * SSIM between two CUDA video streams, computed on the GPU with the same
 * 4x4-block / 8x8-window scheme as the software ssim filter, so results are
 * directly comparable. The main input is passed through unchanged; per-frame
 * scores go to metadata (lavfi.ssim.*) and an optional stats file.
 *
 * Written against FFmpeg 9.1.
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
#define TILE      16
#define MAX_GRID  16    /* blocks per dimension for the grid-stride window kernel */
#define SSIM_FIXED_ONE 4294967296.0     /* 2^32, matches SSIM_FIXED_BITS in the kernel */
#define DIV_UP(a, b) (((a) + (b) - 1) / (b))

#define CHECK_CU(x) FF_CUDA_CHECK_DL(ctx, cu, x)

extern const unsigned char ff_vf_ssim_cuda_ptx_data[];
extern const unsigned int  ff_vf_ssim_cuda_ptx_len;

typedef struct CompInfo {
    int plane;
    int offset;     /* byte offset of the first sample inside the plane */
    int step;       /* bytes between horizontally adjacent samples */
    int bytes;      /* sample width in bytes: 1 or 2 */
    int w, h;
    int blocks_w, blocks_h;     /* w>>2, h>>2 */
    int shift;
} CompInfo;

typedef struct SSIMCUDAContext {
    const AVClass *class;
    FFFrameSync fs;

    char *stats_file_str;
    FILE *stats_file;

    AVCUDADeviceContext *hwctx;
    CUmodule    cu_module;
    CUfunction  cu_blocks;
    CUfunction  cu_windows;
    CUdeviceptr d_sums;             /* 4 x uint64 per 4x4 block, sized for the largest component */
    CUdeviceptr d_acc;              /* MAX_COMPS x int64 fixed-point (2^-32) window-score sums */

    int nb_comps;
    CompInfo comp[MAX_COMPS];
    double coef[MAX_COMPS];         /* component weight = share of total samples */
    char comp_name[MAX_COMPS + 1];
    long long c1, c2;

    double   ssim_sum[MAX_COMPS];
    double   ssim_total;
    uint64_t nb_frames;
} SSIMCUDAContext;

#define OFFSET(x) offsetof(SSIMCUDAContext, x)
#define FLAGS (AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM)

static const AVOption ssim_cuda_options[] = {
    { "stats_file", "Set file where to store per-frame difference information",
      OFFSET(stats_file_str), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, FLAGS },
    { "f",          "Set file where to store per-frame difference information",
      OFFSET(stats_file_str), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, FLAGS },
    { NULL }
};

FRAMESYNC_DEFINE_CLASS(ssim_cuda, SSIMCUDAContext, fs);

static double ssim_db(double ssim, double weight)
{
    return (fabs(weight - ssim) > 1e-9) ? 10.0 * log10(weight / (weight - ssim)) : INFINITY;
}

static void set_meta(AVDictionary **md, const char *key, char c, double d)
{
    char name[128], val[64];

    snprintf(name, sizeof(name), "%s%c", key, c);
    if (!c)
        snprintf(name, sizeof(name), "%s", key);
    snprintf(val, sizeof(val), "%f", d);
    av_dict_set(md, name, val, 0);
}

/* ---- GPU work --------------------------------------------------------- */

static int compute_ssim(AVFilterContext *ctx, const AVFrame *dist,
                        const AVFrame *ref, double score[MAX_COMPS])
{
    SSIMCUDAContext *s = ctx->priv;
    CudaFunctions *cu  = s->hwctx->internal->cuda_dl;
    static const uint64_t zeros[MAX_COMPS] = { 0 };
    int64_t acc[MAX_COMPS];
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
        CUdeviceptr sums = s->d_sums;
        CUdeviceptr out  = s->d_acc + (CUdeviceptr)c * sizeof(uint64_t);
        int pitch_r = ref->linesize[ci->plane];
        int pitch_d = dist->linesize[ci->plane];
        int bw = ci->blocks_w, bh = ci->blocks_h;
        int step = ci->step, bytes = ci->bytes, shift = ci->shift;
        long long c1 = s->c1, c2 = s->c2;

        void *args_blocks[]  = { &rp, &dp, &pitch_r, &pitch_d, &bw, &bh,
                                 &step, &bytes, &shift, &sums };
        int wgx = FFMIN(DIV_UP(bw - 1, TILE), MAX_GRID);
        int wgy = FFMIN(DIV_UP(bh - 1, TILE), MAX_GRID);
        int stride_x = wgx * TILE, stride_y = wgy * TILE;
        void *args_windows[] = { &sums, &bw, &bh, &c1, &c2, &stride_x, &stride_y, &out };

        ret = CHECK_CU(cu->cuLaunchKernel(s->cu_blocks,
                                          DIV_UP(bw, TILE), DIV_UP(bh, TILE), 1,
                                          TILE, TILE, 1, 0,
                                          s->hwctx->stream, args_blocks, NULL));
        if (ret < 0)
            goto fail;

        ret = CHECK_CU(cu->cuLaunchKernel(s->cu_windows,
                                          wgx, wgy, 1,
                                          TILE, TILE, 1, 0,
                                          s->hwctx->stream, args_windows, NULL));
        if (ret < 0)
            goto fail;
    }

    ret = CHECK_CU(cu->cuStreamSynchronize(s->hwctx->stream));
    if (ret < 0)
        goto fail;

    ret = CHECK_CU(cu->cuMemcpyDtoH(acc, s->d_acc, sizeof(acc)));
    if (ret < 0)
        goto fail;

    for (c = 0; c < s->nb_comps; c++)
        score[c] = (double)acc[c] / SSIM_FIXED_ONE /
                   ((double)(s->comp[c].blocks_w - 1) *
                    (double)(s->comp[c].blocks_h - 1));

fail:
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    return ret;
}

static int do_ssim(FFFrameSync *fs)
{
    AVFilterContext *ctx = fs->parent;
    SSIMCUDAContext *s   = ctx->priv;
    AVFrame *main, *ref;
    double score[MAX_COMPS] = { 0 }, all = 0.0;
    int ret, c;

    ret = ff_framesync_dualinput_get(fs, &main, &ref);
    if (ret < 0)
        return ret;
    if (ctx->is_disabled || !ref)
        return ff_filter_frame(ctx->outputs[0], main);

    ret = compute_ssim(ctx, main, ref, score);
    if (ret < 0) {
        av_frame_free(&main);
        return ret;
    }

    s->nb_frames++;
    for (c = 0; c < s->nb_comps; c++) {
        all += s->coef[c] * score[c];
        s->ssim_sum[c] += score[c];
    }
    s->ssim_total += all;

    for (c = 0; c < s->nb_comps; c++)
        set_meta(&main->metadata, "lavfi.ssim.", s->comp_name[c], score[c]);
    set_meta(&main->metadata, "lavfi.ssim.All", 0, all);
    set_meta(&main->metadata, "lavfi.ssim.dB",  0, ssim_db(all, 1.0));

    if (s->stats_file) {
        fprintf(s->stats_file, "n:%"PRId64" ", (int64_t)s->nb_frames);
        for (c = 0; c < s->nb_comps; c++)
            fprintf(s->stats_file, "%c:%f ", s->comp_name[c], score[c]);
        fprintf(s->stats_file, "All:%f (%f)\n", all, ssim_db(all, 1.0));
    }

    return ff_filter_frame(ctx->outputs[0], main);
}

/* ---- filter plumbing -------------------------------------------------- */

static av_cold int init(AVFilterContext *ctx)
{
    SSIMCUDAContext *s = ctx->priv;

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
    SSIMCUDAContext *s    = ctx->priv;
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
    size_t max_blocks = 0;
    double max_val, total = 0.0;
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
        av_log(ctx, AV_LOG_ERROR, "Input sizes differ (%dx%d vs %dx%d).\n",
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
             (desc->flags & AV_PIX_FMT_FLAG_RGB) ? "RGBA" : "YUVA");
    s->comp_name[s->nb_comps] = '\0';

    for (c = 0; c < s->nb_comps; c++) {
        const AVComponentDescriptor *cd = &desc->comp[c];
        CompInfo *ci = &s->comp[c];
        int chroma = (c == 1 || c == 2);

        ci->plane  = cd->plane;
        ci->offset = cd->offset;
        ci->step   = cd->step;
        ci->shift  = cd->shift;
        ci->bytes  = (cd->depth + cd->shift > 8) ? 2 : 1;
        ci->w      = chroma ? AV_CEIL_RSHIFT(mainlnk->w, desc->log2_chroma_w) : mainlnk->w;
        ci->h      = chroma ? AV_CEIL_RSHIFT(mainlnk->h, desc->log2_chroma_h) : mainlnk->h;
        ci->blocks_w = ci->w >> 2;
        ci->blocks_h = ci->h >> 2;

        if (ci->blocks_w < 2 || ci->blocks_h < 2) {
            av_log(ctx, AV_LOG_ERROR,
                   "Component %c is too small for SSIM (%dx%d, need at least 8x8).\n",
                   s->comp_name[c], ci->w, ci->h);
            return AVERROR(EINVAL);
        }
        max_blocks = FFMAX(max_blocks, (size_t)ci->blocks_w * ci->blocks_h);
        total += (double)ci->w * ci->h;
    }
    for (c = 0; c < s->nb_comps; c++)
        s->coef[c] = (double)s->comp[c].w * s->comp[c].h / total;

    /* like the software filter, the constants come from component 0's depth */
    max_val = (double)((1 << desc->comp[0].depth) - 1);
    s->c1 = (long long)(.01 * .01 * max_val * max_val * 64 + .5);
    s->c2 = (long long)(.03 * .03 * max_val * max_val * 64 * 63 + .5);

    /* load kernels + allocate device buffers once */
    if (!s->cu_module) {
        cu = s->hwctx->internal->cuda_dl;

        ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
        if (ret < 0)
            return ret;

        ret = ff_cuda_load_module(ctx, s->hwctx, &s->cu_module,
                                  ff_vf_ssim_cuda_ptx_data, ff_vf_ssim_cuda_ptx_len);
        if (ret >= 0)
            ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_blocks, s->cu_module, "ssim_blocks"));
        if (ret >= 0)
            ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_windows, s->cu_module, "ssim_windows"));
        if (ret >= 0)
            ret = CHECK_CU(cu->cuMemAlloc(&s->d_acc, MAX_COMPS * sizeof(uint64_t)));
        if (ret >= 0)
            ret = CHECK_CU(cu->cuMemAlloc(&s->d_sums, max_blocks * 4 * sizeof(uint64_t)));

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
    s->fs.on_event = do_ssim;

    ret = ff_framesync_configure(&s->fs);
    if (ret < 0)
        return ret;

    outlink->time_base = s->fs.time_base;
    return 0;
}

static int activate(AVFilterContext *ctx)
{
    SSIMCUDAContext *s = ctx->priv;
    return ff_framesync_activate(&s->fs);
}

static av_cold void uninit(AVFilterContext *ctx)
{
    SSIMCUDAContext *s = ctx->priv;
    int c;

    if (s->nb_frames > 0) {
        char buf[256] = "";
        double n = (double)s->nb_frames;

        for (c = 0; c < s->nb_comps; c++)
            av_strlcatf(buf, sizeof(buf), " %c:%f (%f)", s->comp_name[c],
                        s->ssim_sum[c] / n, ssim_db(s->ssim_sum[c], n));
        av_log(ctx, AV_LOG_INFO, "SSIM%s All:%f (%f)\n", buf,
               s->ssim_total / n, ssim_db(s->ssim_total, n));
    }

    ff_framesync_uninit(&s->fs);

    if (s->hwctx && (s->cu_module || s->d_acc || s->d_sums)) {
        CudaFunctions *cu = s->hwctx->internal->cuda_dl;
        CUcontext dummy;

        if (CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx)) >= 0) {
            if (s->d_acc)
                CHECK_CU(cu->cuMemFree(s->d_acc));
            if (s->d_sums)
                CHECK_CU(cu->cuMemFree(s->d_sums));
            if (s->cu_module)
                CHECK_CU(cu->cuModuleUnload(s->cu_module));
            CHECK_CU(cu->cuCtxPopCurrent(&dummy));
        }
        s->d_acc = s->d_sums = 0;
        s->cu_module = NULL;
    }

    if (s->stats_file && s->stats_file != stdout)
        fclose(s->stats_file);
    s->stats_file = NULL;
}

static const AVFilterPad ssim_cuda_inputs[] = {
    { .name = "main",      .type = AVMEDIA_TYPE_VIDEO },
    { .name = "reference", .type = AVMEDIA_TYPE_VIDEO },
};

static const AVFilterPad ssim_cuda_outputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO, .config_props = config_output },
};

const FFFilter ff_vf_ssim_cuda = {
    .p.name         = "ssim_cuda",
    .p.description  = NULL_IF_CONFIG_SMALL("GPU-accelerated SSIM between two CUDA video streams."),
    .p.priv_class   = &ssim_cuda_class,
    .p.flags        = AVFILTER_FLAG_METADATA_ONLY,
    .preinit        = ssim_cuda_framesync_preinit,
    .init           = init,
    .uninit         = uninit,
    .activate       = activate,
    .priv_size      = sizeof(SSIMCUDAContext),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
    FILTER_INPUTS(ssim_cuda_inputs),
    FILTER_OUTPUTS(ssim_cuda_outputs),
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_CUDA),
};
