/* Device helpers shared by the CUDA metrics: block-wide sum + one atomic add. */
#pragma once

__device__ inline void atomic_add(unsigned long long *a, unsigned long long v)
{
    atomicAdd(a, v);
}

__device__ inline void atomic_add(double *a, double v)
{
#if __CUDA_ARCH__ >= 600
    atomicAdd(a, v);
#else
    unsigned long long *p = (unsigned long long *)a;
    unsigned long long old = *p, assumed;
    do {
        assumed = old;
        old = atomicCAS(p, assumed,
                        __double_as_longlong(v + __longlong_as_double(assumed)));
    } while (assumed != old);
#endif
}

/* Sum `v` over the whole thread block, then one atomic add into *out.
 * Every thread of the block must call this (full-warp shuffles). */
template <typename V>
__device__ void block_reduce_atomic(V v, V *out)
{
    __shared__ V sh[32];

    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);

    const int tid  = threadIdx.y * blockDim.x + threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (lane == 0)
        sh[warp] = v;
    __syncthreads();

    if (warp == 0) {
        const int nwarps = (blockDim.x * blockDim.y + 31) >> 5;
        V t = lane < nwarps ? sh[lane] : V(0);

        for (int off = 16; off > 0; off >>= 1)
            t += __shfl_down_sync(0xffffffffu, t, off);

        if (lane == 0)
            atomic_add(out, t);
    }
}
