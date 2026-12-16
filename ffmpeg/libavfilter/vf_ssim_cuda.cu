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
 *   ssim_windows - grid-stride over windows, adds a fixed-point sum to *out
 *
 * Portable on purpose (see vf_psnr_cuda.cu): no __shared__, shuffles, gridDim,
 * size_t or double atomics, so it builds with nvcc and with FFmpeg's clang
 * (--enable-cuda-llvm). Window scores are accumulated as signed fixed point
 * with SSIM_FIXED_BITS fractional bits (2^-32 resolution) in an unsigned
 * 64-bit counter; two's complement wrap-around handles negative scores.
 */

#define SSIM_FIXED_BITS 32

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
        const unsigned char *rr = ref  + (long long)(by * 4 + y) * pitch_ref;
        const unsigned char *rd = dist + (long long)(by * 4 + y) * pitch_dist;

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

    unsigned long long *o = sums + ((long long)by * blocks_w + bx) * 4;
    o[0] = s1;
    o[1] = s2;
    o[2] = ss;
    o[3] = s12;
}

__global__ void ssim_windows(const unsigned long long *sums,
                             int blocks_w, int blocks_h,
                             long long c1, long long c2,
                             int stride_x, int stride_y,
                             unsigned long long *out)
{
    const int nwx = blocks_w - 1;
    const int nwy = blocks_h - 1;
    const int x0  = blockIdx.x * blockDim.x + threadIdx.x;
    const int y0  = blockIdx.y * blockDim.y + threadIdx.y;

    long long acc = 0;

    for (int wy = y0; wy < nwy; wy += stride_y) {
        for (int wx = x0; wx < nwx; wx += stride_x) {
            const unsigned long long *p00 = sums + ((long long)wy * blocks_w + wx) * 4;
            const unsigned long long *p01 = p00 + 4;
            const unsigned long long *p10 = p00 + (long long)blocks_w * 4;
            const unsigned long long *p11 = p10 + 4;

            const long long s1  = (long long)(p00[0] + p01[0] + p10[0] + p11[0]);
            const long long s2  = (long long)(p00[1] + p01[1] + p10[1] + p11[1]);
            const long long ss  = (long long)(p00[2] + p01[2] + p10[2] + p11[2]);
            const long long s12 = (long long)(p00[3] + p01[3] + p10[3] + p11[3]);

            const long long vars  = ss  * 64 - s1 * s1 - s2 * s2;
            const long long covar = s12 * 64 - s1 * s2;

            const double score = ((double)(2 * s1 * s2 + c1) * (double)(2 * covar + c2))
                               / ((double)(s1 * s1 + s2 * s2 + c1) * (double)(vars + c2));

            acc += (long long)(score * 4294967296.0);   /* 2^SSIM_FIXED_BITS */
        }
    }

    if (acc)
        atomicAdd(out, (unsigned long long)acc);
}

} /* extern "C" */
