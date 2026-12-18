/*
 * SSIM metric, following FFmpeg's software ssim filter so results are comparable:
 *   1. each plane is cut into non-overlapping 4x4 blocks (width>>2 by height>>2) and
 *      sum(a), sum(b), sum(a^2 + b^2), sum(a*b) are computed per block;
 *   2. an SSIM window is 8x8 = 2x2 neighbouring blocks (stride 4 pixels);
 *   3. window scores are averaged per plane; planes are weighted by their size.
 */
#include "common.h"

#include <algorithm>

#ifndef CPU_ONLY
#include "reduce.cuh"
#endif

/* score of one 8x8 window from its summed block statistics */
#ifdef CPU_ONLY
#define HD
#else
#define HD __host__ __device__
#endif
static HD inline double ssim_window(long long s1, long long s2, long long ss,
                                    long long s12, long long c1, long long c2)
{
    const long long vars  = ss  * 64 - s1 * s1 - s2 * s2;
    const long long covar = s12 * 64 - s1 * s2;

    return ((double)(2 * s1 * s2 + c1) * (double)(2 * covar + c2))
         / ((double)(s1 * s1 + s2 * s2 + c1) * (double)(vars + c2));
}

#ifndef CPU_ONLY
/* One thread per 4x4 block. */
template <typename T>
__global__ void ssim_blocks_kernel(const T *__restrict__ ref, const T *__restrict__ dist,
                                   int pitch, int blocks_w, int blocks_h,
                                   unsigned long long *sums)
{
    const int bx = blockIdx.x * blockDim.x + threadIdx.x;
    const int by = blockIdx.y * blockDim.y + threadIdx.y;

    if (bx >= blocks_w || by >= blocks_h)
        return;

    unsigned long long s1 = 0, s2 = 0, ss = 0, s12 = 0;

    for (int y = 0; y < 4; y++) {
        const T *r = ref  + (size_t)(by * 4 + y) * pitch + bx * 4;
        const T *d = dist + (size_t)(by * 4 + y) * pitch + bx * 4;

        for (int x = 0; x < 4; x++) {
            unsigned long long a = r[x], b = d[x];
            s1 += a; s2 += b; ss += a * a + b * b; s12 += a * b;
        }
    }

    unsigned long long *o = sums + ((size_t)by * blocks_w + bx) * 4;
    o[0] = s1; o[1] = s2; o[2] = ss; o[3] = s12;
}

/* One thread per 8x8 window; block-reduced into *out. */
__global__ void ssim_windows_kernel(const unsigned long long *__restrict__ sums,
                                    int blocks_w, int blocks_h,
                                    long long c1, long long c2, double *out)
{
    const int wx = blockIdx.x * blockDim.x + threadIdx.x;
    const int wy = blockIdx.y * blockDim.y + threadIdx.y;
    double score = 0.0;

    if (wx < blocks_w - 1 && wy < blocks_h - 1) {
        const unsigned long long *p00 = sums + ((size_t)wy * blocks_w + wx) * 4;
        const unsigned long long *p01 = p00 + 4;
        const unsigned long long *p10 = p00 + (size_t)blocks_w * 4;
        const unsigned long long *p11 = p10 + 4;

        score = ssim_window((long long)(p00[0] + p01[0] + p10[0] + p11[0]),
                            (long long)(p00[1] + p01[1] + p10[1] + p11[1]),
                            (long long)(p00[2] + p01[2] + p10[2] + p11[2]),
                            (long long)(p00[3] + p01[3] + p10[3] + p11[3]), c1, c2);
    }

    block_reduce_atomic<double>(score, out);
}

template <typename T>
static void launch_ssim(const FrameCtx &fc, const PixFmt &f, int p, unsigned long long *sums,
                        double *out, long long c1, long long c2)
{
    const T *r = (const T *)(fc.d_ref  + f.plane_off[p]);
    const T *d = (const T *)(fc.d_dist + f.plane_off[p]);
    const int w = f.w[p], bw = w >> 2, bh = f.h[p] >> 2;
    dim3 blk(16, 16);
    dim3 g1((bw + 15) / 16, (bh + 15) / 16);
    dim3 g2((bw - 1 + 15) / 16, (bh - 1 + 15) / 16);
    ssim_blocks_kernel<T><<<g1, blk, 0, fc.stream>>>(r, d, w, bw, bh, sums);
    ssim_windows_kernel<<<g2, blk, 0, fc.stream>>>(sums, bw, bh, c1, c2, out);
}
#endif /* !CPU_ONLY */

template <typename T>
static double ssim_cpu(const T *a, const T *b, int w, int h, long long c1, long long c2)
{
    const int bw = w >> 2, bh = h >> 2;
    std::vector<long long> sums((size_t)bw * bh * 4);

    for (int by = 0; by < bh; by++)
        for (int bx = 0; bx < bw; bx++) {
            long long s1 = 0, s2 = 0, ss = 0, s12 = 0;
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 4; x++) {
                    long long p = a[(size_t)(by * 4 + y) * w + bx * 4 + x];
                    long long q = b[(size_t)(by * 4 + y) * w + bx * 4 + x];
                    s1 += p; s2 += q; ss += p * p + q * q; s12 += p * q;
                }
            long long *o = &sums[((size_t)by * bw + bx) * 4];
            o[0] = s1; o[1] = s2; o[2] = ss; o[3] = s12;
        }

    double total = 0.0;
    for (int y = 0; y < bh - 1; y++)
        for (int x = 0; x < bw - 1; x++) {
            const long long *p00 = &sums[((size_t)y * bw + x) * 4];
            const long long *p01 = p00 + 4;
            const long long *p10 = p00 + (size_t)bw * 4;
            const long long *p11 = p10 + 4;
            total += ssim_window(p00[0] + p01[0] + p10[0] + p11[0],
                                 p00[1] + p01[1] + p10[1] + p11[1],
                                 p00[2] + p01[2] + p10[2] + p11[2],
                                 p00[3] + p01[3] + p10[3] + p11[3], c1, c2);
        }
    return total / ((double)(bw - 1) * (bh - 1));
}

namespace {

class SsimMetric : public Metric {
public:
    const char *name() const override { return "ssim"; }

    bool init(const PixFmt &fmt, int nslots, bool cpu, std::string &err) override
    {
        f = fmt;
        use_cpu = cpu;
        for (int p = 0; p < f.nplanes; p++)
            if ((f.w[p] >> 2) < 2 || (f.h[p] >> 2) < 2) {
                err = "plane " + std::to_string(p) + " is " + std::to_string(f.w[p]) + "x" +
                      std::to_string(f.h[p]) + ": too small for SSIM (need at least 8x8)";
                return false;
            }
        /* constants come from the luma depth, like the software filter */
        const double maxv = (double)((1u << f.depth) - 1);
        c1 = (long long)(.01 * .01 * maxv * maxv * 64 + .5);
        c2 = (long long)(.03 * .03 * maxv * maxv * 64 * 63 + .5);
#ifdef CPU_ONLY
        if (!cpu) { err = "built without CUDA"; return false; }
#else
        if (!cpu) {
            const size_t sums_bytes = ((size_t)(f.w[0] >> 2) * (f.h[0] >> 2) + 1) * 4 * sizeof(unsigned long long);
            d_sums.resize(nslots); d_ssim.resize(nslots); h_ssim.resize(nslots);
            for (int s = 0; s < nslots; s++) {
                CUDA_CHECK(cudaMalloc((void **)&d_sums[s], sums_bytes));
                CUDA_CHECK(cudaMalloc((void **)&d_ssim[s], MAX_PLANES * sizeof(double)));
                CUDA_CHECK(cudaHostAlloc((void **)&h_ssim[s], MAX_PLANES * sizeof(double), cudaHostAllocDefault));
            }
        }
#endif
        (void)nslots;
        return true;
    }

    void submit(const FrameCtx &fc) override
    {
#ifndef CPU_ONLY
        if (use_cpu)
            return;
        CUDA_CHECK(cudaMemsetAsync(d_ssim[fc.slot], 0, MAX_PLANES * sizeof(double), fc.stream));
        for (int p = 0; p < f.nplanes; p++) {
            if (f.bytes == 1) launch_ssim<uint8_t >(fc, f, p, d_sums[fc.slot], d_ssim[fc.slot] + p, c1, c2);
            else              launch_ssim<uint16_t>(fc, f, p, d_sums[fc.slot], d_ssim[fc.slot] + p, c1, c2);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(h_ssim[fc.slot], d_ssim[fc.slot], MAX_PLANES * sizeof(double),
                                   cudaMemcpyDeviceToHost, fc.stream));
#else
        (void)fc;
#endif
    }

    void collect(const FrameCtx &fc, Values &out) override
    {
        double score[MAX_PLANES] = {0};
        if (use_cpu)
            cpu_scores(fc, score);
#ifndef CPU_ONLY
        else
            for (int p = 0; p < f.nplanes; p++)
                score[p] = h_ssim[fc.slot][p] / ((double)((f.w[p] >> 2) - 1) * ((f.h[p] >> 2) - 1));
#endif
        make_values(score, out, true);
    }

    double verify(const FrameCtx &fc, const Values &gpu) override
    {
        double score[MAX_PLANES] = {0};
        Values ref;
        cpu_scores(fc, score);
        make_values(score, ref, false);
        return max_abs_diff(gpu, ref);
    }

    std::string summary(long n) override
    {
        static const char names[] = "YUV";
        const double nf = (double)n;
        std::string s = "SSIM";
        for (int p = 0; p < f.nplanes; p++)
            s += strf(" %c:%f (%f)", names[p], ssim_sum[p] / nf, ssim_db(ssim_sum[p], nf));
        s += strf(" All:%f (%f)\n", ssim_all_sum / nf, ssim_db(ssim_all_sum, nf));
        return s;
    }

private:
    PixFmt f;
    bool use_cpu = false;
    long long c1 = 0, c2 = 0;
    double ssim_sum[MAX_PLANES] = {0}, ssim_all_sum = 0;
#ifndef CPU_ONLY
    std::vector<unsigned long long *> d_sums;
    std::vector<double *> d_ssim, h_ssim;
#endif

    void cpu_scores(const FrameCtx &fc, double score[MAX_PLANES]) const
    {
        for (int p = 0; p < f.nplanes; p++) {
            const uint8_t *a = fc.h_ref  + f.plane_off[p];
            const uint8_t *b = fc.h_dist + f.plane_off[p];
            score[p] = f.bytes == 1 ? ssim_cpu<uint8_t>(a, b, f.w[p], f.h[p], c1, c2)
                                    : ssim_cpu<uint16_t>((const uint16_t *)a, (const uint16_t *)b, f.w[p], f.h[p], c1, c2);
        }
    }

    void make_values(const double score[MAX_PLANES], Values &out, bool accumulate)
    {
        static const char names[] = "yuv";
        double total_px = 0, all = 0;

        for (int p = 0; p < f.nplanes; p++) total_px += (double)f.w[p] * f.h[p];
        for (int p = 0; p < f.nplanes; p++) {
            all += score[p] * (double)f.w[p] * f.h[p] / total_px;
            if (accumulate) ssim_sum[p] += score[p];
        }
        if (accumulate) ssim_all_sum += all;

        for (int p = 0; p < f.nplanes; p++) out.push_back({std::string("ssim_") + names[p], score[p]});
        out.push_back({"ssim_all", all});
        out.push_back({"ssim_db", ssim_db(all, 1.0)});
    }
};

} /* namespace */

Metric *make_ssim() { return new SsimMetric(); }
