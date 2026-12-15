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

/*
 * SSIM on the GPU, following the algorithm of the software `ssim` filter:
 *
 *   1. The plane is cut into non-overlapping 4x4 blocks (width>>2 by height>>2).
 *      For each block: sum(a), sum(b), sum(a*a + b*b), sum(a*b).
 *   2. Each SSIM window is an 8x8 area made of 2x2 neighbouring blocks, so
 *      windows overlap with a stride of 4 pixels.
 *   3. The per-window scores are summed; the host divides by the window count.
 *
 * Two kernels, launched once per colour component:
 *   ssim_blocks  - one thread per 4x4 block, writes 4 x uint64 to `sums`
 *   ssim_windows - one thread per window, reduces scores into *out (double)
 */

#define BLOCK_THREADS 256

extern "C" {

__global__ void ssim_blocks(const unsigned char *ref,
                            const unsigned char *dist,
                            int pitch_ref, int pitch_dist,
                            int blocks_w, int blocks_h,
                            int step, int bytes, int shift,
                            unsigned long long *sums)
{
    const int bx = blockIdx.x * blockDim.x + threadIdx.x;
    const int by = blockIdx.y * blockDim.y + threadIdx.y;

    if (bx >= blocks_w || by >= blocks_h)
        return;

    unsigned long long s1 = 0, s2 = 0, ss = 0, s12 = 0;

    for (int y = 0; y < 4; y++) {
        const unsigned char *rr = ref  + (size_t)(by * 4 + y) * (size_t)pitch_ref;
        const unsigned char *rd = dist + (size_t)(by * 4 + y) * (size_t)pitch_dist;

        for (int x = 0; x < 4; x++) {
            const int px = (bx * 4 + x) * step;
            unsigned int a, b;

            if (bytes == 1) {
                a = rr[px];
                b = rd[px];
            } else {
                a = *(const unsigned short *)(rr + px);
                b = *(const unsigned short *)(rd + px);
            }
            a >>= shift;
            b >>= shift;

            s1  += a;
            s2  += b;
            ss  += (unsigned long long)a * a + (unsigned long long)b * b;
            s12 += (unsigned long long)a * b;
        }
    }

    unsigned long long *o = sums + ((size_t)by * blocks_w + bx) * 4;
    o[0] = s1;
    o[1] = s2;
    o[2] = ss;
    o[3] = s12;
}

/* portable double atomicAdd (native version needs sm_60+) */
__device__ static void atomic_add_double(double *addr, double v)
{
    unsigned long long *a = (unsigned long long *)addr;
    unsigned long long old = *a, assumed;

    do {
        assumed = old;
        old = atomicCAS(a, assumed,
                        __double_as_longlong(v + __longlong_as_double(assumed)));
    } while (assumed != old);
}

__global__ void ssim_windows(const unsigned long long *sums,
                             int blocks_w, int blocks_h,
                             long long c1, long long c2,
                             double *out)
{
    const int wx = blockIdx.x * blockDim.x + threadIdx.x;
    const int wy = blockIdx.y * blockDim.y + threadIdx.y;
    const int nwx = blocks_w - 1;
    const int nwy = blocks_h - 1;

    double score = 0.0;

    if (wx < nwx && wy < nwy) {
        const unsigned long long *p00 = sums + ((size_t)wy * blocks_w + wx) * 4;
        const unsigned long long *p01 = p00 + 4;
        const unsigned long long *p10 = p00 + (size_t)blocks_w * 4;
        const unsigned long long *p11 = p10 + 4;

        const long long s1  = (long long)(p00[0] + p01[0] + p10[0] + p11[0]);
        const long long s2  = (long long)(p00[1] + p01[1] + p10[1] + p11[1]);
        const long long ss  = (long long)(p00[2] + p01[2] + p10[2] + p11[2]);
        const long long s12 = (long long)(p00[3] + p01[3] + p10[3] + p11[3]);

        const long long vars  = ss  * 64 - s1 * s1 - s2 * s2;
        const long long covar = s12 * 64 - s1 * s2;

        score = ((double)(2 * s1 * s2 + c1) * (double)(2 * covar + c2))
              / ((double)(s1 * s1 + s2 * s2 + c1) * (double)(vars + c2));
    }

    /* warp-level reduction */
    for (int off = 16; off > 0; off >>= 1)
        score += __shfl_down_sync(0xffffffffu, score, off);

    __shared__ double warp_sums[BLOCK_THREADS / 32];

    const int tid  = threadIdx.y * blockDim.x + threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (lane == 0)
        warp_sums[warp] = score;
    __syncthreads();

    if (warp == 0) {
        const int nwarps = (blockDim.x * blockDim.y + 31) >> 5;
        double v = lane < nwarps ? warp_sums[lane] : 0.0;

        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);

        if (lane == 0)
            atomic_add_double(out, v);
    }
}

} /* extern "C" */
