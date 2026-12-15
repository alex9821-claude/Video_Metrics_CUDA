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
 * Sum of squared errors between two planes (one colour component).
 *
 * Launched once per component. `ref` and `dist` already point at the first
 * sample of that component (plane base + byte offset). Samples are `bytes`
 * wide (1 or 2) and `step` bytes apart horizontally, which covers planar,
 * semi-planar (NV12/P010 chroma) and packed layouts alike. `shift` removes
 * the unused low bits of MSB-aligned formats such as P010.
 *
 * Launch config: block = 32x8 (256 threads), grid-stride loop over the plane.
 * Result is accumulated into *out with one atomicAdd per block.
 */

#define BLOCK_THREADS 256

extern "C" {

__global__ void psnr_sse(const unsigned char *ref,
                         const unsigned char *dist,
                         int pitch_ref, int pitch_dist,
                         int width, int height,
                         int step, int bytes, int shift,
                         unsigned long long *out)
{
    unsigned long long local = 0;

    const int x0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int y0 = blockIdx.y * blockDim.y + threadIdx.y;
    const int sx = gridDim.x * blockDim.x;
    const int sy = gridDim.y * blockDim.y;

    for (int y = y0; y < height; y += sy) {
        const unsigned char *rr = ref  + (size_t)y * (size_t)pitch_ref;
        const unsigned char *rd = dist + (size_t)y * (size_t)pitch_dist;

        for (int x = x0; x < width; x += sx) {
            unsigned int a, b;

            if (bytes == 1) {
                a = rr[x * step];
                b = rd[x * step];
            } else {
                a = *(const unsigned short *)(rr + x * step);
                b = *(const unsigned short *)(rd + x * step);
            }

            a >>= shift;
            b >>= shift;

            long long d = (long long)a - (long long)b;
            local += (unsigned long long)(d * d);
        }
    }

    /* warp-level reduction */
    for (int off = 16; off > 0; off >>= 1)
        local += __shfl_down_sync(0xffffffffu, local, off);

    /* block-level reduction */
    __shared__ unsigned long long warp_sums[BLOCK_THREADS / 32];

    const int tid  = threadIdx.y * blockDim.x + threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (lane == 0)
        warp_sums[warp] = local;
    __syncthreads();

    if (warp == 0) {
        const int nwarps = (blockDim.x * blockDim.y + 31) >> 5;
        unsigned long long v = lane < nwarps ? warp_sums[lane] : 0ULL;

        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);

        if (lane == 0)
            atomicAdd(out, v);
    }
}

} /* extern "C" */
