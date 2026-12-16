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
 * Portable on purpose: it only uses threadIdx/blockIdx/blockDim and a global
 * atomicAdd, so it builds with both --enable-cuda-nvcc and --enable-cuda-llvm
 * (FFmpeg's clang CUDA mode has no __shared__, warp shuffles or gridDim).
 * The grid is kept small (see MAX_GRID in the host code); every thread walks
 * the plane with a grid-stride loop and does a single atomicAdd at the end.
 */

extern "C" {

__global__ void psnr_sse(const unsigned char *ref,
                         const unsigned char *dist,
                         int pitch_ref, int pitch_dist,
                         int width, int height,
                         int step, int bytes, int shift,
                         int stride_x, int stride_y,
                         unsigned long long *out)
{
    unsigned long long local = 0;

    const int x0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int y0 = blockIdx.y * blockDim.y + threadIdx.y;

    for (int y = y0; y < height; y += stride_y) {
        const unsigned char *rr = ref  + (long long)y * pitch_ref;
        const unsigned char *rd = dist + (long long)y * pitch_dist;

        for (int x = x0; x < width; x += stride_x) {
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

    if (local)
        atomicAdd(out, local);
}

} /* extern "C" */
