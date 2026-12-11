// Batch-1 GEMV over Q-Volta quantized weights:  y[n] = sum_k W[n,k] x[k]  (+ residual[n])
// W[n,k] = scale[n,g] * q[n,k] + min[n,g]  ⇒  per 32-chunk c:  s * sum(q x) + m * xsum32[c]
#include "../common.cuh"
#include "gemv.h"
#include <cstdlib>

namespace qv::cuda {

// Weight index i (0..31) of a 32-weight chunk stored as BITS words of bit-planes (compile-time folded).
template <int BITS>
__device__ __forceinline__ uint32_t qval(const uint32_t* w, int i) {
    if constexpr (BITS == 2) {
        return (w[i & 1] >> (2 * (i >> 1))) & 3u;
    } else if constexpr (BITS == 3) {
        return ((w[i & 1] >> (2 * (i >> 1))) & 3u) | (((w[2] >> i) & 1u) << 2);
    } else if constexpr (BITS == 4) {
        return (w[i & 3] >> (4 * (i >> 2))) & 15u;
    } else if constexpr (BITS == 5) {
        return ((w[i & 3] >> (4 * (i >> 2))) & 15u) | (((w[4] >> i) & 1u) << 4);
    } else if constexpr (BITS == 6) {
        return ((w[i & 3] >> (4 * (i >> 2))) & 15u) | (((w[4 + (i & 1)] >> (2 * (i >> 1))) & 3u) << 4);
    } else {
        static_assert(BITS == 8, "unsupported bits");
        return ((w[i & 3] >> (4 * (i >> 2))) & 15u) | (((w[4 + (i & 3)] >> (4 * (i >> 2))) & 15u) << 4);
    }
}

// int -> float without I2F: bit pattern 2^23 + q, minus 2^23 (exact for q < 2^23).
__device__ __forceinline__ float u2f(uint32_t q) { return __uint_as_float(0x4B000000u | q) - 8388608.f; }

// Block = WARPS warps that all work on the same R rows and split the K chunks between them (split-K inside the
// block, reduced through shared memory). R rows share every x load; WARPS trades rows-per-block for parallelism.
template <int BITS, int R, int WARPS, int MODE, int NT>
__device__ __forceinline__ void gemv_q_body(QMat W, const float* __restrict__ x,
                                            const float* __restrict__ xsum32, float* __restrict__ y,
                                            const float* __restrict__ residual,
                                            const float* __restrict__ x1,
                                            const float* __restrict__ xsum1,
                                            float* __restrict__ y1,
                                            float (*red)[WARPS][R],
                                            int block_x = -1) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (block_x >= 0 ? block_x : int(blockIdx.x)) * R;
    const int C = W.K >> 5;
    constexpr int GS = 1 + (MODE & 1);  // log2(group/32)
    const int G = W.K >> (5 + GS);
    float acc[NT][R] = {};
    float rsc[R];  // meta8 per-row scale factor, hoisted out of the chunk loop (unused for MODE 0/1)
#pragma unroll
    for (int r = 0; r < R; ++r) rsc[r] = row_rsc<MODE>(W, min(row0 + r, W.N - 1));

    for (int c = warp * 32 + lane; c < C; c += WARPS * 32) {
        if constexpr (R <= 4) {
            uint32_t w[R][BITS];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                if (row < W.N) {
                    const uint32_t* wp = W.q + ((size_t)row * C + c) * BITS;
#pragma unroll
                    for (int b = 0; b < BITS; ++b) w[r][b] = __ldg(wp + b);
                }
            }
            float d[NT][R] = {};
            const float4* xp0 = reinterpret_cast<const float4*>(x + c * 32);
            const float4* xp1 = (NT > 1) ? reinterpret_cast<const float4*>(x1 + c * 32) : nullptr;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float4 t0 = __ldg(xp0 + v);
                float4 t1{};
                if constexpr (NT > 1) t1 = __ldg(xp1 + v);
                const float x0_v[4] = {t0.x, t0.y, t0.z, t0.w};
                const float x1_v[4] = {t1.x, t1.y, t1.z, t1.w};
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (row0 + r < W.N) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float quant = u2f(qval<BITS>(w[r], 4 * v + j));
                            d[0][r] = fmaf(quant, x0_v[j], d[0][r]);
                            if constexpr (NT > 1) d[1][r] = fmaf(quant, x1_v[j], d[1][r]);
                        }
                    }
                }
            }
            float xs[NT];
            xs[0] = __ldg(xsum32 + c);
            if constexpr (NT > 1) xs[1] = __ldg(xsum1 + c);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                if (row < W.N) {
                    float2 sm = load_sm_t<MODE>(W, row, G, c >> GS, rsc[r]);
#pragma unroll
                    for (int token = 0; token < NT; ++token) {
                        acc[token][r] = fmaf(sm.x, d[token][r], fmaf(sm.y, xs[token], acc[token][r]));
                    }
                }
            }
        } else {
            float xv[NT][32], xs[NT];
#pragma unroll
            for (int token = 0; token < NT; ++token) {
                const float4* xp = reinterpret_cast<const float4*>((token == 0 ? x : x1) + c * 32);
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    float4 t = __ldg(xp + v);
                    xv[token][4 * v] = t.x; xv[token][4 * v + 1] = t.y;
                    xv[token][4 * v + 2] = t.z; xv[token][4 * v + 3] = t.w;
                }
                xs[token] = __ldg((token == 0 ? xsum32 : xsum1) + c);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                if (row < W.N) {
                    uint32_t w[BITS];
                    const uint32_t* wp = W.q + ((size_t)row * C + c) * BITS;
#pragma unroll
                    for (int b = 0; b < BITS; ++b) w[b] = __ldg(wp + b);
                    float d[NT] = {};
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        const float quant = u2f(qval<BITS>(w, i));
#pragma unroll
                        for (int token = 0; token < NT; ++token) {
                            d[token] = fmaf(quant, xv[token][i], d[token]);
                        }
                    }
                    float2 sm = load_sm_t<MODE>(W, row, G, c >> GS, rsc[r]);
#pragma unroll
                    for (int token = 0; token < NT; ++token) {
                        acc[token][r] = fmaf(sm.x, d[token], fmaf(sm.y, xs[token], acc[token][r]));
                    }
                }
            }
        }
    }
#pragma unroll
    for (int token = 0; token < NT; ++token) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float v = warp_sum(acc[token][r]);
            if constexpr (WARPS == 1) {
                const int row = row0 + r;
                if (lane == 0 && row < W.N) {
                    if (token == 0) y[row] = v + (residual ? residual[row] : 0.f);
                    else y1[row] = v;
                }
            } else {
                if (lane == 0) red[token][warp][r] = v;
            }
        }
    }
    if constexpr (WARPS > 1) {
        __syncthreads();
        if (threadIdx.x < R) {
            const int r = threadIdx.x, row = row0 + r;
            if (row < W.N) {
#pragma unroll
                for (int token = 0; token < NT; ++token) {
                    float v = 0.f;
#pragma unroll
                    for (int w = 0; w < WARPS; ++w) v += red[token][w][r];
                    if (token == 0) y[row] = v + (residual ? residual[row] : 0.f);
                    else y1[row] = v;
                }
            }
        }
    }
}

template <int BITS, int R, int WARPS, int MODE, int NT = 1>
__global__ void __launch_bounds__(WARPS * 32) gemv_q_kernel(QMat W, const float* __restrict__ x,
                                                            const float* __restrict__ xsum32, float* __restrict__ y,
                                                            const float* __restrict__ residual,
                                                            const float* __restrict__ x1 = nullptr,
                                                            const float* __restrict__ xsum1 = nullptr,
                                                            float* __restrict__ y1 = nullptr) {
    __shared__ float red[NT][WARPS][R];
    gemv_q_body<BITS, R, WARPS, MODE, NT>(W, x, xsum32, y, residual, x1, xsum1, y1, red);
}

template <int BITS, int R, int WARPS, int MODE>
__global__ void __launch_bounds__(WARPS * 32) gemv_q_moe_single_kernel(
        QMat W_base, const int* __restrict__ task_indices, const int* __restrict__ task_exp,
        const int* __restrict__ task_mode,
        const float* __restrict__ x0, const float* __restrict__ sum0, float* __restrict__ y0,
        const float* __restrict__ x1, const float* __restrict__ sum1, float* __restrict__ y1,
        int x_stride_t, int sum_stride_t) {
    __shared__ float red[1][WARPS][R];
    const int t = task_indices ? task_indices[blockIdx.y] : int(blockIdx.y);
    if (t < 0) return;
    const int exp = task_exp[t];
    if (exp < 0) return;
    const bool use_t1 = (task_mode != nullptr && task_mode[t] == 1);
    QMat W = W_base;
    const size_t row_off = size_t(exp) * W.N;
    constexpr int GS = 1 + (MODE & 1);
    W.q += row_off * (W.K >> 5) * BITS;
    W.sm += row_off * (W.K >> (5 + GS));
    const float* xt = (use_t1 ? x1 : x0) + size_t(t) * x_stride_t;
    const float* st = (use_t1 ? sum1 : sum0) + size_t(t) * sum_stride_t;
    float* yt = (use_t1 ? y1 : y0) + size_t(t) * W.N;
    gemv_q_body<BITS, R, WARPS, MODE, 1>(W, xt, st, yt, nullptr, nullptr, nullptr, nullptr,
                                         WARPS == 1 ? nullptr : red);
}

template <int BITS, int R, int MODE>
__global__ void __launch_bounds__(32) gemv_q_moe_single_k512_kernel(
        QMat W_base, const int* __restrict__ task_indices, const int* __restrict__ task_exp,
        const int* __restrict__ task_mode,
        const float* __restrict__ x0, const float* __restrict__ sum0, float* __restrict__ y0,
        const float* __restrict__ x1, const float* __restrict__ sum1, float* __restrict__ y1,
        int x_stride_t, int sum_stride_t) {
    const int t = task_indices ? task_indices[blockIdx.y] : int(blockIdx.y);
    if (t < 0) return;
    const int exp = task_exp[t];
    if (exp < 0) return;
    const bool use_t1 = (task_mode != nullptr && task_mode[t] == 1);
    const int hw = threadIdx.x >> 4;
    const int sl = threadIdx.x & 15;
    const int row0 = (int(blockIdx.x) * 2 + hw) * R;
    const size_t row_off = size_t(exp) * W_base.N;
    constexpr int GS = 1 + (MODE & 1);
    constexpr int C = 16;
    constexpr int G = C >> GS;
    W_base.q += row_off * C * BITS;
    W_base.sm += row_off * G;
    const float* xt = (use_t1 ? x1 : x0) + size_t(t) * x_stride_t;
    const float* st = (use_t1 ? sum1 : sum0) + size_t(t) * sum_stride_t;
    float* yt = (use_t1 ? y1 : y0) + size_t(t) * W_base.N;

    float xv[32];
    const float4* xp = reinterpret_cast<const float4*>(xt + sl * 32);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const float4 f = __ldg(xp + v);
        xv[4 * v] = f.x;
        xv[4 * v + 1] = f.y;
        xv[4 * v + 2] = f.z;
        xv[4 * v + 3] = f.w;
    }
    const float xs = __ldg(st + sl);

    float acc[R] = {};
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < W_base.N) {
            uint32_t w[BITS];
            const uint32_t* wp = W_base.q + (size_t(row) * C + sl) * BITS;
#pragma unroll
            for (int b = 0; b < BITS; ++b) w[b] = __ldg(wp + b);
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                d = fmaf(u2f(qval<BITS>(w, i)), xv[i], d);
            }
            const float2 sm = load_sm_t<MODE>(W_base, row, G, sl >> GS, 0.f);
            acc[r] = fmaf(sm.x, d, sm.y * xs);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, o);
        }
        const int row = row0 + r;
        if (sl == 0 && row < W_base.N) yt[row] = v;
    }
}

template <int BITS, int MODE, int CHUNKS>
__global__ void __launch_bounds__(128) gemv_q_pair_smallk_kernel(
        QMat W, const float* __restrict__ x0, const float* __restrict__ sum0, float* __restrict__ y0,
        const float* __restrict__ x1, const float* __restrict__ sum1, float* __restrict__ y1) {
    __shared__ float sx0[256];
    __shared__ float sx1[256];
    __shared__ float ss0[8];
    __shared__ float ss1[8];

    const int tid = threadIdx.x;
    for (int i = tid; i < W.K; i += 128) {
        sx0[i] = x0[i];
        sx1[i] = x1[i];
    }
    if (tid < CHUNKS) {
        ss0[tid] = sum0[tid];
        ss1[tid] = sum1[tid];
    }
    __syncthreads();

    constexpr int ROWS = 128 / CHUNKS;
    const int row = blockIdx.x * ROWS + (tid / CHUNKS);
    const int c = tid & (CHUNKS - 1);
    float acc0 = 0.f, acc1 = 0.f;
    if (row < W.N) {
        constexpr int GS = 1 + (MODE & 1);
        const int G = W.K >> (5 + GS);
        const float rsc = row_rsc<MODE>(W, row);
        uint32_t w[BITS];
        const uint32_t* wp = W.q + (size_t(row) * CHUNKS + c) * BITS;
#pragma unroll
        for (int b = 0; b < BITS; ++b) w[b] = __ldg(wp + b);
        float d0 = 0.f, d1 = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float quant = u2f(qval<BITS>(w, i));
            d0 = fmaf(quant, sx0[c * 32 + i], d0);
            d1 = fmaf(quant, sx1[c * 32 + i], d1);
        }
        const float2 sm = load_sm_t<MODE>(W, row, G, c >> GS, rsc);
        acc0 = fmaf(sm.x, d0, fmaf(sm.y, ss0[c], 0.f));
        acc1 = fmaf(sm.x, d1, fmaf(sm.y, ss1[c], 0.f));
    }
#pragma unroll
    for (int o = CHUNKS >> 1; o > 0; o >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
    }
    if (c == 0 && row < W.N) {
        y0[row] = acc0;
        y1[row] = acc1;
    }
}

template <int BITS, int R, int MODE>
__global__ void __launch_bounds__(32) gemv_q_pair_k512_kernel(
        QMat W, const float* __restrict__ x0, const float* __restrict__ sum0, float* __restrict__ y0,
        const float* __restrict__ x1, const float* __restrict__ sum1, float* __restrict__ y1) {
    const int hw = threadIdx.x >> 4;
    const int sl = threadIdx.x & 15;
    const int row0 = (int(blockIdx.x) * 2 + hw) * R;
    constexpr int GS = 1 + (MODE & 1);
    constexpr int C = 16;
    constexpr int G = C >> GS;

    float xv0[32], xv1[32];
    const float4* xp0 = reinterpret_cast<const float4*>(x0 + sl * 32);
    const float4* xp1 = reinterpret_cast<const float4*>(x1 + sl * 32);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const float4 f0 = __ldg(xp0 + v);
        xv0[4 * v] = f0.x; xv0[4 * v + 1] = f0.y; xv0[4 * v + 2] = f0.z; xv0[4 * v + 3] = f0.w;
        const float4 f1 = __ldg(xp1 + v);
        xv1[4 * v] = f1.x; xv1[4 * v + 1] = f1.y; xv1[4 * v + 2] = f1.z; xv1[4 * v + 3] = f1.w;
    }
    const float xs0 = __ldg(sum0 + sl);
    const float xs1 = __ldg(sum1 + sl);

    float acc0[R] = {}, acc1[R] = {};
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < W.N) {
            const float rsc = row_rsc<MODE>(W, row);
            uint32_t w[BITS];
            const uint32_t* wp = W.q + (size_t(row) * C + sl) * BITS;
#pragma unroll
            for (int b = 0; b < BITS; ++b) w[b] = __ldg(wp + b);
            float d0 = 0.f, d1 = 0.f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float quant = u2f(qval<BITS>(w, i));
                d0 = fmaf(quant, xv0[i], d0);
                d1 = fmaf(quant, xv1[i], d1);
            }
            const float2 sm = load_sm_t<MODE>(W, row, G, sl >> GS, rsc);
            acc0[r] = fmaf(sm.x, d0, fmaf(sm.y, xs0, 0.f));
            acc1[r] = fmaf(sm.x, d1, fmaf(sm.y, xs1, 0.f));
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v0 = acc0[r], v1 = acc1[r];
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            v0 += __shfl_xor_sync(0xffffffffu, v0, o);
            v1 += __shfl_xor_sync(0xffffffffu, v1, o);
        }
        const int row = row0 + r;
        if (sl == 0 && row < W.N) {
            y0[row] = v0;
            y1[row] = v1;
        }
    }
}

template <int BITS, int R, int MODE>
__global__ void __launch_bounds__(32) gemv_q_moe_pair_k512_kernel(
        QMat W_base, const int* __restrict__ task_indices, const int* __restrict__ task_exp,
        const float* __restrict__ x0, const float* __restrict__ sum0, float* __restrict__ y0,
        const float* __restrict__ x1, const float* __restrict__ sum1, float* __restrict__ y1,
        int x_stride_t, int sum_stride_t) {
    const int t = task_indices ? task_indices[blockIdx.y] : int(blockIdx.y);
    if (t < 0) return;
    const int exp = task_exp[t];
    if (exp < 0) return;
    const int hw = threadIdx.x >> 4;
    const int sl = threadIdx.x & 15;
    const int row0 = (int(blockIdx.x) * 2 + hw) * R;
    const size_t row_off = size_t(exp) * W_base.N;
    constexpr int GS = 1 + (MODE & 1);
    constexpr int C = 16;
    constexpr int G = C >> GS;
    W_base.q += row_off * C * BITS;
    W_base.sm += row_off * G;

    const float* x0_t = x0 + size_t(t) * x_stride_t;
    const float* s0_t = sum0 + size_t(t) * sum_stride_t;
    float* y0_t = y0 + size_t(t) * W_base.N;
    const float* x1_t = x1 + size_t(t) * x_stride_t;
    const float* s1_t = sum1 + size_t(t) * sum_stride_t;
    float* y1_t = y1 + size_t(t) * W_base.N;

    float xv0[32], xv1[32];
    const float4* xp0 = reinterpret_cast<const float4*>(x0_t + sl * 32);
    const float4* xp1 = reinterpret_cast<const float4*>(x1_t + sl * 32);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const float4 f0 = __ldg(xp0 + v);
        xv0[4 * v] = f0.x; xv0[4 * v + 1] = f0.y; xv0[4 * v + 2] = f0.z; xv0[4 * v + 3] = f0.w;
        const float4 f1 = __ldg(xp1 + v);
        xv1[4 * v] = f1.x; xv1[4 * v + 1] = f1.y; xv1[4 * v + 2] = f1.z; xv1[4 * v + 3] = f1.w;
    }
    const float xs0 = __ldg(s0_t + sl);
    const float xs1 = __ldg(s1_t + sl);

    float acc0[R] = {}, acc1[R] = {};
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < W_base.N) {
            uint32_t w[BITS];
            const uint32_t* wp = W_base.q + (size_t(row) * C + sl) * BITS;
#pragma unroll
            for (int b = 0; b < BITS; ++b) w[b] = __ldg(wp + b);
            float d0 = 0.f, d1 = 0.f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float quant = u2f(qval<BITS>(w, i));
                d0 = fmaf(quant, xv0[i], d0);
                d1 = fmaf(quant, xv1[i], d1);
            }
            const float2 sm = load_sm_t<MODE>(W_base, row, G, sl >> GS, 0.f);
            acc0[r] = fmaf(sm.x, d0, fmaf(sm.y, xs0, 0.f));
            acc1[r] = fmaf(sm.x, d1, fmaf(sm.y, xs1, 0.f));
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v0 = acc0[r], v1 = acc1[r];
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            v0 += __shfl_xor_sync(0xffffffffu, v0, o);
            v1 += __shfl_xor_sync(0xffffffffu, v1, o);
        }
        const int row = row0 + r;
        if (sl == 0 && row < W_base.N) {
            y0_t[row] = v0;
            y1_t[row] = v1;
        }
    }
}

template <int BITS, int R, int WARPS, int MODE>
__global__ void __launch_bounds__(WARPS * 32) gemv_q_moe_pair_kernel(
        QMat W_base, const int* __restrict__ task_indices, const int* __restrict__ task_exp,
        const float* __restrict__ x0, const float* __restrict__ sum0, float* __restrict__ y0,
        const float* __restrict__ x1, const float* __restrict__ sum1, float* __restrict__ y1,
        int x_stride_t, int sum_stride_t) {
    __shared__ float red[2][WARPS][R];
    const int t = task_indices ? task_indices[blockIdx.y] : int(blockIdx.y);
    if (t < 0) return;
    const int exp = task_exp[t];
    if (exp < 0) return;
    QMat W = W_base;
    const size_t row_off = size_t(exp) * W.N;
    constexpr int GS = 1 + (MODE & 1);
    W.q += row_off * (W.K >> 5) * BITS;
    W.sm += row_off * (W.K >> (5 + GS));
    const float* x0_t = x0 + size_t(t) * x_stride_t;
    const float* s0_t = sum0 + size_t(t) * sum_stride_t;
    float* y0_t = y0 + size_t(t) * W.N;
    const float* x1_t = x1 + size_t(t) * x_stride_t;
    const float* s1_t = sum1 + size_t(t) * sum_stride_t;
    float* y1_t = y1 + size_t(t) * W.N;
    gemv_q_body<BITS, R, WARPS, MODE, 2>(W, x0_t, s0_t, y0_t, nullptr, x1_t, s1_t, y1_t,
                                         WARPS == 1 ? nullptr : red);
}

template <int BITS, int R, int WARPS>
static void launch_cfg(const QMat& W, const float* x, const float* xsum32, float* y, const float* res, cudaStream_t s) {
    switch (qmode(W)) {
        case 0: gemv_q_kernel<BITS, R, WARPS, 0><<<(W.N + R - 1) / R, WARPS * 32, 0, s>>>(W, x, xsum32, y, res); break;
        case 1: gemv_q_kernel<BITS, R, WARPS, 1><<<(W.N + R - 1) / R, WARPS * 32, 0, s>>>(W, x, xsum32, y, res); break;
        case 2: gemv_q_kernel<BITS, R, WARPS, 2><<<(W.N + R - 1) / R, WARPS * 32, 0, s>>>(W, x, xsum32, y, res); break;
        default: gemv_q_kernel<BITS, R, WARPS, 3><<<(W.N + R - 1) / R, WARPS * 32, 0, s>>>(W, x, xsum32, y, res); break;
    }
}

template <int BITS>
static void launch_bits(const QMat& W, const float* x, const float* xsum32, float* y, const float* res,
                        GemvCfg cfg, cudaStream_t s) {
#define QV_CFG(R_, W_) \
    if (cfg.rows == R_ && cfg.warps == W_) return launch_cfg<BITS, R_, W_>(W, x, xsum32, y, res, s);
    QV_CFG(1, 4) QV_CFG(1, 8) QV_CFG(2, 2) QV_CFG(2, 4) QV_CFG(2, 8) QV_CFG(4, 1) QV_CFG(4, 2) QV_CFG(4, 4)
    QV_CFG(4, 8) QV_CFG(8, 1) QV_CFG(8, 2) QV_CFG(8, 4) QV_CFG(16, 2) QV_CFG(16, 4)
#undef QV_CFG
    std::fprintf(stderr, "gemv_q: config rows=%d warps=%d not compiled\n", cfg.rows, cfg.warps);
    std::abort();
}

// Per-shape choice (filled from benchmarks/bench_gemv sweeps; see docs/GPU_OPTIMIZATION.md).
GemvCfg gemv_default_cfg(const QMat& W) {
    static const char* env = std::getenv("QV_GEMV_CFG");  // "R,W" override for sweeps
    if (env) {
        GemvCfg c;
        std::sscanf(env, "%d,%d", &c.rows, &c.warps);
        return c;
    }
    if (W.N <= 256 && W.K >= 4096) return GemvCfg{1, 8};
    return GemvCfg{4, 4};
}

void gemv_q(const QMat& W, const float* x, const float* xsum32, float* y, const float* residual, cudaStream_t s,
            GemvCfg cfg) {
    if (cfg.rows == 0) cfg = gemv_default_cfg(W);
    switch (W.bits) {
        case 2: launch_bits<2>(W, x, xsum32, y, residual, cfg, s); break;
        case 3: launch_bits<3>(W, x, xsum32, y, residual, cfg, s); break;
        case 4: launch_bits<4>(W, x, xsum32, y, residual, cfg, s); break;
        case 5: launch_bits<5>(W, x, xsum32, y, residual, cfg, s); break;
        case 6: launch_bits<6>(W, x, xsum32, y, residual, cfg, s); break;
        case 8: launch_bits<8>(W, x, xsum32, y, residual, cfg, s); break;
        default: std::fprintf(stderr, "gemv_q: unsupported bits %d\n", W.bits); std::abort();
    }
}

template <int BITS, int R, int WARPS, int MODE>
__global__ void __launch_bounds__(WARPS * 32) gemv_q_pair_dual_kernel(
        QMat w0, QMat w1, int blocks0,
        const float* __restrict__ x0, const float* __restrict__ sum0,
        float* __restrict__ y0_a, float* __restrict__ y0_b,
        const float* __restrict__ x1, const float* __restrict__ sum1,
        float* __restrict__ y1_a, float* __restrict__ y1_b) {
    __shared__ float red[2][WARPS][R];
    const int bx = int(blockIdx.x);
    const bool second = bx >= blocks0;
    const QMat W = second ? w1 : w0;
    float* const y0 = second ? y0_b : y0_a;
    float* const y1 = second ? y1_b : y1_a;
    gemv_q_body<BITS, R, WARPS, MODE, 2>(W, x0, sum0, y0, nullptr, x1, sum1, y1,
                                         WARPS == 1 ? nullptr : red, second ? (bx - blocks0) : bx);
}

template <int BITS, int MODE>
static void launch_pair_mode(const QMat& w, const float* x0, const float* sum0, float* y0,
                             const float* x1, const float* sum1, float* y1, GemvCfg cfg, cudaStream_t s) {
    if (cfg.rows == 1 && cfg.warps == 8) {
        gemv_q_kernel<BITS, 1, 8, MODE, 2><<<w.N, 8 * 32, 0, s>>>(w, x0, sum0, y0, nullptr, x1, sum1, y1);
        return;
    }
    if (w.K == 64 && MODE == 0) {
        gemv_q_pair_smallk_kernel<BITS, MODE, 2><<<(w.N + 63) / 64, 128, 0, s>>>(w, x0, sum0, y0, x1, sum1, y1);
        return;
    }
    if (w.K == 128) {
        gemv_q_pair_smallk_kernel<BITS, MODE, 4><<<(w.N + 31) / 32, 128, 0, s>>>(w, x0, sum0, y0, x1, sum1, y1);
        return;
    }
    if (w.K == 256) {
        gemv_q_pair_smallk_kernel<BITS, MODE, 8><<<(w.N + 15) / 16, 128, 0, s>>>(w, x0, sum0, y0, x1, sum1, y1);
        return;
    }
    if (w.K == 512) {
        gemv_q_pair_k512_kernel<BITS, 2, MODE><<<(w.N + 3) / 4, 32, 0, s>>>(w, x0, sum0, y0, x1, sum1, y1);
        return;
    }
    constexpr int R = 4;
    const int blocks = (w.N + R - 1) / R;
    if (w.K <= 1024) {
        gemv_q_kernel<BITS, R, 1, MODE, 2><<<blocks, 1 * 32, 0, s>>>(w, x0, sum0, y0, nullptr, x1, sum1, y1);
    } else if (w.K <= 2048) {
        gemv_q_kernel<BITS, R, 2, MODE, 2><<<blocks, 2 * 32, 0, s>>>(w, x0, sum0, y0, nullptr, x1, sum1, y1);
    } else {
        gemv_q_kernel<BITS, R, 4, MODE, 2><<<blocks, 4 * 32, 0, s>>>(w, x0, sum0, y0, nullptr, x1, sum1, y1);
    }
}

template <int BITS>
static void launch_pair_bits(const QMat& w, const float* x0, const float* sum0, float* y0,
                             const float* x1, const float* sum1, float* y1, GemvCfg cfg, cudaStream_t s) {
    if (qmode(w) == 0) {
        launch_pair_mode<BITS, 0>(w, x0, sum0, y0, x1, sum1, y1, cfg, s);
    } else {
        launch_pair_mode<BITS, 1>(w, x0, sum0, y0, x1, sum1, y1, cfg, s);
    }
}

void gemv_q_pair(const QMat& w, const float* x0, const float* sum0, float* y0,
                 const float* x1, const float* sum1, float* y1, cudaStream_t stream) {
    const auto cfg = gemv_default_cfg(w);
    if (((cfg.rows == 4 && cfg.warps == 4) || (cfg.rows == 1 && cfg.warps == 8)) &&
        (qmode(w) == 0 || qmode(w) == 1)) {
        switch (w.bits) {
            case 2: launch_pair_bits<2>(w, x0, sum0, y0, x1, sum1, y1, cfg, stream); return;
            case 3: launch_pair_bits<3>(w, x0, sum0, y0, x1, sum1, y1, cfg, stream); return;
            case 4: launch_pair_bits<4>(w, x0, sum0, y0, x1, sum1, y1, cfg, stream); return;
            case 5: launch_pair_bits<5>(w, x0, sum0, y0, x1, sum1, y1, cfg, stream); return;
            case 6: launch_pair_bits<6>(w, x0, sum0, y0, x1, sum1, y1, cfg, stream); return;
            case 8: launch_pair_bits<8>(w, x0, sum0, y0, x1, sum1, y1, cfg, stream); return;
            default: break;
        }
    }
    gemv_q(w, x0, sum0, y0, nullptr, stream, cfg);
    gemv_q(w, x1, sum1, y1, nullptr, stream, cfg);
}

template <int BITS, int MODE>
static void launch_pair_dual_mode(const QMat& w0, const QMat& w1,
                                  const float* x0, const float* sum0, float* y0_a, float* y0_b,
                                  const float* x1, const float* sum1, float* y1_a, float* y1_b,
                                  cudaStream_t s) {
    constexpr int R = 4;
    const int blocks0 = (w0.N + R - 1) / R;
    const int blocks = blocks0 + (w1.N + R - 1) / R;
    if (w0.K <= 1024) {
        gemv_q_pair_dual_kernel<BITS, R, 1, MODE><<<blocks, 1 * 32, 0, s>>>(
            w0, w1, blocks0, x0, sum0, y0_a, y0_b, x1, sum1, y1_a, y1_b);
    } else if (w0.K <= 2048) {
        gemv_q_pair_dual_kernel<BITS, R, 2, MODE><<<blocks, 2 * 32, 0, s>>>(
            w0, w1, blocks0, x0, sum0, y0_a, y0_b, x1, sum1, y1_a, y1_b);
    } else {
        gemv_q_pair_dual_kernel<BITS, R, 4, MODE><<<blocks, 4 * 32, 0, s>>>(
            w0, w1, blocks0, x0, sum0, y0_a, y0_b, x1, sum1, y1_a, y1_b);
    }
}

template <int BITS>
static void launch_pair_dual_bits(const QMat& w0, const QMat& w1,
                                  const float* x0, const float* sum0, float* y0_a, float* y0_b,
                                  const float* x1, const float* sum1, float* y1_a, float* y1_b,
                                  cudaStream_t s) {
    if (qmode(w0) == 0) {
        launch_pair_dual_mode<BITS, 0>(w0, w1, x0, sum0, y0_a, y0_b, x1, sum1, y1_a, y1_b, s);
    } else {
        launch_pair_dual_mode<BITS, 1>(w0, w1, x0, sum0, y0_a, y0_b, x1, sum1, y1_a, y1_b, s);
    }
}

void gemv_q_pair_dual(const QMat& w0, const QMat& w1,
                      const float* x0, const float* sum0, float* y0_a, float* y0_b,
                      const float* x1, const float* sum1, float* y1_a, float* y1_b,
                      cudaStream_t stream) {
    const auto cfg0 = gemv_default_cfg(w0), cfg1 = gemv_default_cfg(w1);
    if (w0.bits == w1.bits && qmode(w0) == qmode(w1) && (qmode(w0) == 0 || qmode(w0) == 1) &&
        cfg0.rows == 4 && cfg0.warps == 4 && cfg1.rows == 4 && cfg1.warps == 4 &&
        w0.K == w1.K && w0.K > 512) {
        switch (w0.bits) {
            case 2: launch_pair_dual_bits<2>(w0, w1, x0, sum0, y0_a, y0_b, x1, sum1, y1_a, y1_b, stream); return;
            case 3: launch_pair_dual_bits<3>(w0, w1, x0, sum0, y0_a, y0_b, x1, sum1, y1_a, y1_b, stream); return;
            case 4: launch_pair_dual_bits<4>(w0, w1, x0, sum0, y0_a, y0_b, x1, sum1, y1_a, y1_b, stream); return;
            case 5: launch_pair_dual_bits<5>(w0, w1, x0, sum0, y0_a, y0_b, x1, sum1, y1_a, y1_b, stream); return;
            case 6: launch_pair_dual_bits<6>(w0, w1, x0, sum0, y0_a, y0_b, x1, sum1, y1_a, y1_b, stream); return;
            case 8: launch_pair_dual_bits<8>(w0, w1, x0, sum0, y0_a, y0_b, x1, sum1, y1_a, y1_b, stream); return;
            default: break;
        }
    }
    gemv_q_pair(w0, x0, sum0, y0_a, x1, sum1, y1_a, stream);
    gemv_q_pair(w1, x0, sum0, y0_b, x1, sum1, y1_b, stream);
}

template <int BITS, int MODE>
static void launch_moe_single_mode(const QMat& W_base, const int* task_indices, const int* task_exp,
                                   const int* task_mode, int max_tasks,
                                   const float* x0, const float* sum0, float* y0,
                                   const float* x1, const float* sum1, float* y1,
                                   int x_stride_t, int sum_stride_t, cudaStream_t s) {
    constexpr int R = 4;
    if (W_base.K == 512) {
        const dim3 grid((W_base.N + 2 * R - 1) / (2 * R), max_tasks);
        gemv_q_moe_single_k512_kernel<BITS, R, MODE><<<grid, 32, 0, s>>>(
            W_base, task_indices, task_exp, task_mode, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t);
        return;
    }
    const dim3 grid((W_base.N + R - 1) / R, max_tasks);
    if (W_base.K <= 1024) {
        gemv_q_moe_single_kernel<BITS, R, 1, MODE><<<grid, 1 * 32, 0, s>>>(
            W_base, task_indices, task_exp, task_mode, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t);
    } else if (W_base.K <= 2048) {
        gemv_q_moe_single_kernel<BITS, R, 2, MODE><<<grid, 2 * 32, 0, s>>>(
            W_base, task_indices, task_exp, task_mode, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t);
    } else {
        gemv_q_moe_single_kernel<BITS, R, 4, MODE><<<grid, 4 * 32, 0, s>>>(
            W_base, task_indices, task_exp, task_mode, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t);
    }
}

template <int BITS>
static void launch_moe_single_bits(const QMat& W_base, const int* task_indices, const int* task_exp,
                                   const int* task_mode, int max_tasks,
                                   const float* x0, const float* sum0, float* y0,
                                   const float* x1, const float* sum1, float* y1,
                                   int x_stride_t, int sum_stride_t, cudaStream_t s) {
    if (qmode(W_base) == 0) {
        launch_moe_single_mode<BITS, 0>(W_base, task_indices, task_exp, task_mode, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, s);
    } else {
        launch_moe_single_mode<BITS, 1>(W_base, task_indices, task_exp, task_mode, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, s);
    }
}

void gemv_q_moe_single(const QMat& W_base, const int* task_indices, const int* task_exp, const int* task_mode, int max_tasks,
                       const float* x0, const float* sum0, float* y0,
                       const float* x1, const float* sum1, float* y1,
                       int x_stride_t, int sum_stride_t, cudaStream_t stream) {
    if (max_tasks <= 0) return;
    switch (W_base.bits) {
        case 2: launch_moe_single_bits<2>(W_base, task_indices, task_exp, task_mode, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, stream); return;
        case 3: launch_moe_single_bits<3>(W_base, task_indices, task_exp, task_mode, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, stream); return;
        case 4: launch_moe_single_bits<4>(W_base, task_indices, task_exp, task_mode, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, stream); return;
        case 5: launch_moe_single_bits<5>(W_base, task_indices, task_exp, task_mode, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, stream); return;
        case 6: launch_moe_single_bits<6>(W_base, task_indices, task_exp, task_mode, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, stream); return;
        case 8: launch_moe_single_bits<8>(W_base, task_indices, task_exp, task_mode, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, stream); return;
        default: std::fprintf(stderr, "gemv_q_moe_single: unsupported bits %d\n", W_base.bits); std::abort();
    }
}

template <int BITS, int MODE>
static void launch_moe_pair_mode(const QMat& W_base, const int* task_indices, const int* task_exp, int max_tasks,
                                 const float* x0, const float* sum0, float* y0,
                                 const float* x1, const float* sum1, float* y1,
                                 int x_stride_t, int sum_stride_t, cudaStream_t s) {
    if (W_base.K == 512) {
        constexpr int R2 = 2;
        const dim3 grid((W_base.N + 2 * R2 - 1) / (2 * R2), max_tasks);
        gemv_q_moe_pair_k512_kernel<BITS, R2, MODE><<<grid, 32, 0, s>>>(
            W_base, task_indices, task_exp, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t);
        return;
    }
    constexpr int R = 4;
    const dim3 grid((W_base.N + R - 1) / R, max_tasks);
    if (W_base.K <= 1024) {
        gemv_q_moe_pair_kernel<BITS, R, 1, MODE><<<grid, 1 * 32, 0, s>>>(
            W_base, task_indices, task_exp, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t);
    } else if (W_base.K <= 2048) {
        gemv_q_moe_pair_kernel<BITS, R, 2, MODE><<<grid, 2 * 32, 0, s>>>(
            W_base, task_indices, task_exp, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t);
    } else {
        gemv_q_moe_pair_kernel<BITS, R, 4, MODE><<<grid, 4 * 32, 0, s>>>(
            W_base, task_indices, task_exp, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t);
    }
}

template <int BITS>
static void launch_moe_pair_bits(const QMat& W_base, const int* task_indices, const int* task_exp, int max_tasks,
                                 const float* x0, const float* sum0, float* y0,
                                 const float* x1, const float* sum1, float* y1,
                                 int x_stride_t, int sum_stride_t, cudaStream_t s) {
    if (qmode(W_base) == 0) {
        launch_moe_pair_mode<BITS, 0>(W_base, task_indices, task_exp, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, s);
    } else {
        launch_moe_pair_mode<BITS, 1>(W_base, task_indices, task_exp, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, s);
    }
}

void gemv_q_moe_pair(const QMat& W_base, const int* task_indices, const int* task_exp, int max_tasks,
                     const float* x0, const float* sum0, float* y0,
                     const float* x1, const float* sum1, float* y1,
                     int x_stride_t, int sum_stride_t, cudaStream_t stream) {
    if (max_tasks <= 0) return;
    switch (W_base.bits) {
        case 2: launch_moe_pair_bits<2>(W_base, task_indices, task_exp, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, stream); return;
        case 3: launch_moe_pair_bits<3>(W_base, task_indices, task_exp, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, stream); return;
        case 4: launch_moe_pair_bits<4>(W_base, task_indices, task_exp, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, stream); return;
        case 5: launch_moe_pair_bits<5>(W_base, task_indices, task_exp, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, stream); return;
        case 6: launch_moe_pair_bits<6>(W_base, task_indices, task_exp, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, stream); return;
        case 8: launch_moe_pair_bits<8>(W_base, task_indices, task_exp, max_tasks, x0, sum0, y0, x1, sum1, y1, x_stride_t, sum_stride_t, stream); return;
        default: std::fprintf(stderr, "gemv_q_moe_pair: unsupported bits %d\n", W_base.bits); std::abort();
    }
}

__global__ void xsum32_kernel(const float* __restrict__ x, float* __restrict__ out, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float4* p = reinterpret_cast<const float4*>(x + c * 32);
    float s = 0.f;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        float4 t = p[v];
        s += (t.x + t.y) + (t.z + t.w);
    }
    out[c] = s;
}

void xsum32(const float* x, float* out, int K, cudaStream_t s) {
    int C = K / 32;
    xsum32_kernel<<<(C + 127) / 128, 128, 0, s>>>(x, out, C);
}

// Dense fp16-weight GEMV (tiny matrices: GDN in_proj_a / in_proj_b). Warp per row.
__global__ void gemv_f16_kernel(DMat16 W, const float* __restrict__ x, float* __restrict__ y) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= W.N) return;
    const __half2* w = reinterpret_cast<const __half2*>(W.w + (size_t)warp * W.K);
    const float2* xv = reinterpret_cast<const float2*>(x);
    float acc = 0.f;
    for (int k = lane; k < W.K / 2; k += 32) {
        float2 a = __half22float2(w[k]);
        float2 b = xv[k];
        acc = fmaf(a.x, b.x, fmaf(a.y, b.y, acc));
    }
    acc = warp_sum(acc);
    if (lane == 0) y[warp] = acc;
}

// Two small dense fp16 matrices (GDN in_proj_a / in_proj_b, N=48 rows each) in one launch: block per row, the whole
// block splits K (latency-bound shape: 96 rows only, so each row needs many threads in flight).
__global__ void __launch_bounds__(256) gemv_f16_dual_kernel(DMat16 A, DMat16 B, const float* __restrict__ x,
                                                            float* __restrict__ ya, float* __restrict__ yb) {
    __shared__ float red[32];
    const bool first = blockIdx.x < A.N;
    const DMat16& W = first ? A : B;
    const int row = first ? blockIdx.x : blockIdx.x - A.N;
    x += (size_t)blockIdx.y * A.K;  // token row (nt > 1: MTP verify); x stride = K, outputs stride = N
    ya += (size_t)blockIdx.y * A.N;
    yb += (size_t)blockIdx.y * B.N;
    const uint2* w = reinterpret_cast<const uint2*>(W.w + (size_t)row * W.K);  // 4 halves per load
    const float4* xv = reinterpret_cast<const float4*>(x);
    float acc = 0.f;
    for (int k = threadIdx.x; k < W.K / 4; k += blockDim.x) {
        uint2 p = __ldg(w + k);
        float2 a = __half22float2(*reinterpret_cast<__half2*>(&p.x));
        float2 b = __half22float2(*reinterpret_cast<__half2*>(&p.y));
        float4 xx = __ldg(xv + k);
        acc = fmaf(a.x, xx.x, fmaf(a.y, xx.y, fmaf(b.x, xx.z, fmaf(b.y, xx.w, acc))));
    }
    acc = block_sum(acc, red);
    if (threadIdx.x == 0) (first ? ya : yb)[row] = acc;
}

void gemv_f16_dual(const DMat16& A, const DMat16& B, const float* x, float* ya, float* yb, cudaStream_t s, int nt) {
    gemv_f16_dual_kernel<<<dim3(A.N + B.N, nt), 256, 0, s>>>(A, B, x, ya, yb);
}

void gemv_f16(const DMat16& W, const float* x, float* y, cudaStream_t s) {
    int threads = 128;
    int blocks = (W.N * 32 + threads - 1) / threads;
    gemv_f16_kernel<<<blocks, threads, 0, s>>>(W, x, y);
}

}  // namespace qv::cuda
