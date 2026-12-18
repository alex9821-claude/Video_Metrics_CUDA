/*
 * PSNR / MSE metric: per-plane sum of squared errors on the GPU (or on the CPU with
 * --cpu). Same definition as FFmpeg's psnr filter: per-plane MSE, average = total
 * SSE / total samples, peak = 2^depth - 1.
 */
#include "common.h"

#include <algorithm>

#ifndef CPU_ONLY
#include "reduce.cuh"

/* Sum of squared errors of one plane (pitch in samples). */
template <typename T>
__global__ void sse_kernel(const T *__restrict__ ref, const T *__restrict__ dist,
                           int pitch, int w, int h, unsigned long long *out)
{
    unsigned long long local = 0;

    for (int y = blockIdx.y * blockDim.y + threadIdx.y; y < h;
         y += gridDim.y * blockDim.y) {
        const T *r = ref  + (size_t)y * pitch;
        const T *d = dist + (size_t)y * pitch;

        for (int x = blockIdx.x * blockDim.x + threadIdx.x; x < w;
             x += gridDim.x * blockDim.x) {
            long long diff = (long long)r[x] - (long long)d[x];
            local += (unsigned long long)(diff * diff);
        }
    }

    block_reduce_atomic<unsigned long long>(local, out);
}

template <typename T>
static void launch_sse(const FrameCtx &fc, const PixFmt &f, int p, unsigned long long *out)
{
    const T *r = (const T *)(fc.d_ref  + f.plane_off[p]);
    const T *d = (const T *)(fc.d_dist + f.plane_off[p]);
    const int w = f.w[p], h = f.h[p];
    dim3 blk(32, 8);
    dim3 grd(std::min((w + 31) / 32, 64), std::min((h + 7) / 8, 64));
    sse_kernel<T><<<grd, blk, 0, fc.stream>>>(r, d, w, w, h, out);
}
#endif /* !CPU_ONLY */

template <typename T>
static uint64_t sse_cpu(const T *a, const T *b, size_t n)
{
    uint64_t sse = 0;
    for (size_t i = 0; i < n; i++) {
        long long d = (long long)a[i] - (long long)b[i];
        sse += (uint64_t)(d * d);
    }
    return sse;
}

namespace {

class PsnrMetric : public Metric {
public:
    const char *name() const override { return "psnr"; }
    double verify_tolerance() const override { return 1e-9; }   /* integer SSE: exact */

    bool init(const PixFmt &fmt, int nslots, bool cpu, std::string &err) override
    {
        f = fmt;
        use_cpu = cpu;
        peak = (double)((1u << f.depth) - 1);
#ifdef CPU_ONLY
        if (!cpu) { err = "built without CUDA"; return false; }
#else
        (void)err;
        if (!cpu) {
            d_sse.resize(nslots); h_sse.resize(nslots);
            for (int s = 0; s < nslots; s++) {
                CUDA_CHECK(cudaMalloc((void **)&d_sse[s], MAX_PLANES * sizeof(unsigned long long)));
                CUDA_CHECK(cudaHostAlloc((void **)&h_sse[s], MAX_PLANES * sizeof(unsigned long long), cudaHostAllocDefault));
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
        CUDA_CHECK(cudaMemsetAsync(d_sse[fc.slot], 0, MAX_PLANES * sizeof(unsigned long long), fc.stream));
        for (int p = 0; p < f.nplanes; p++) {
            if (f.bytes == 1) launch_sse<uint8_t >(fc, f, p, d_sse[fc.slot] + p);
            else              launch_sse<uint16_t>(fc, f, p, d_sse[fc.slot] + p);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(h_sse[fc.slot], d_sse[fc.slot], MAX_PLANES * sizeof(unsigned long long),
                                   cudaMemcpyDeviceToHost, fc.stream));
#else
        (void)fc;
#endif
    }

    void collect(const FrameCtx &fc, Values &out) override
    {
        uint64_t sse[MAX_PLANES] = {0};
        if (use_cpu)
            cpu_sse(fc, sse);
#ifndef CPU_ONLY
        else
            for (int p = 0; p < f.nplanes; p++) sse[p] = h_sse[fc.slot][p];
#endif
        make_values(sse, out, true);
    }

    double verify(const FrameCtx &fc, const Values &gpu) override
    {
        uint64_t sse[MAX_PLANES] = {0};
        Values ref;
        cpu_sse(fc, sse);
        make_values(sse, ref, false);
        return max_abs_diff(gpu, ref);
    }

    std::string summary(long n) override
    {
        static const char names[] = "YUV";
        const double nf = (double)n;
        std::string s = "PSNR";
        for (int p = 0; p < f.nplanes; p++)
            s += strf(" %c:%f", names[p], psnr_from_mse(mse_sum[p] / nf, peak));
        s += strf(" average:%f\n", psnr_from_mse(mse_avg_sum / nf, peak));
        return s;
    }

private:
    PixFmt f;
    bool use_cpu = false;
    double peak = 255.0;
    double mse_sum[MAX_PLANES] = {0}, mse_avg_sum = 0;
#ifndef CPU_ONLY
    std::vector<unsigned long long *> d_sse, h_sse;
#endif

    void cpu_sse(const FrameCtx &fc, uint64_t sse[MAX_PLANES]) const
    {
        for (int p = 0; p < f.nplanes; p++) {
            const uint8_t *a = fc.h_ref  + f.plane_off[p];
            const uint8_t *b = fc.h_dist + f.plane_off[p];
            const size_t n = (size_t)f.w[p] * f.h[p];
            sse[p] = f.bytes == 1 ? sse_cpu<uint8_t>(a, b, n)
                                  : sse_cpu<uint16_t>((const uint16_t *)a, (const uint16_t *)b, n);
        }
    }

    void make_values(const uint64_t sse[MAX_PLANES], Values &out, bool accumulate)
    {
        static const char names[] = "yuv";
        double mse[MAX_PLANES] = {0}, total_sse = 0, total_px = 0;

        for (int p = 0; p < f.nplanes; p++) {
            const double px = (double)f.w[p] * f.h[p];
            mse[p] = (double)sse[p] / px;
            total_sse += (double)sse[p];
            total_px  += px;
            if (accumulate) mse_sum[p] += mse[p];
        }
        const double mse_avg = total_sse / total_px;
        if (accumulate) mse_avg_sum += mse_avg;

        out.push_back({"mse_avg", mse_avg});
        for (int p = 0; p < f.nplanes; p++) out.push_back({std::string("mse_") + names[p], mse[p]});
        out.push_back({"psnr_avg", psnr_from_mse(mse_avg, peak)});
        for (int p = 0; p < f.nplanes; p++) out.push_back({std::string("psnr_") + names[p], psnr_from_mse(mse[p], peak)});
    }
};

} /* namespace */

Metric *make_psnr() { return new PsnrMetric(); }
