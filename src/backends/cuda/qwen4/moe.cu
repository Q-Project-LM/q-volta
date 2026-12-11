#include "moe.h"
#include "../kernels/elementwise.h"
#include "../kernels/elementwise_seq.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace qv::cuda {
namespace {

__device__ __forceinline__ float clamp_h(float x) {
    return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

__global__ void scale_rows_init(float* output, const float* input, const float* scales, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i < hidden) {
        const size_t idx = size_t(t) * hidden + i;
        output[idx] = input[idx] * scales[t];
    }
}

__global__ void gather_rows_f16(const __half* input_h, const int* tok_ids, int hidden, __half* out_h) {
    const int row = blockIdx.x;
    const int t = tok_ids[row];
    const __half* src = input_h + size_t(t) * hidden;
    __half* dst = out_h + size_t(row) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void silu_mul_split_f16(const float* gate_up, __half* act_h, int m, int inter) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = size_t(m) * inter;
    if (idx >= total) return;
    const size_t row = idx / inter;
    const size_t col = idx % inter;
    const float* row_p = gate_up + row * size_t(2 * inter);
    const float g = row_p[col];
    const float u = row_p[inter + col];
    act_h[idx] = __float2half_rn(clamp_h(silu(g) * u));
}

__global__ void scatter_add_rows(float* output, const float* down, const int* tok_ids, const float* tok_wts, int hidden) {
    const int row = blockIdx.x;
    const int t = tok_ids[row];
    const float w = tok_wts[row];
    const float* src = down + size_t(row) * hidden;
    float* dst = output + size_t(t) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] += src[i] * w;
    }
}

__global__ void moe_logits(const float* __restrict__ router, const float* __restrict__ shared,
                           const float* __restrict__ input, float* __restrict__ logits,
                           int hidden, int experts) {
    __shared__ float reduction[32];
    const int row = blockIdx.x;
    const float* weights = (row == experts) ? shared : (router + size_t(row) * hidden);
    float sum = 0.0f;
    if ((hidden & 3) == 0 && (reinterpret_cast<uintptr_t>(weights) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(input) & 15) == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(weights);
        const float4* x4 = reinterpret_cast<const float4*>(input);
        const int h4 = hidden >> 2;
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const float4 wv = __ldg(w4 + i);
            const float4 xv = __ldg(x4 + i);
            sum = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, sum))));
        }
    } else {
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            sum += __ldg(weights + i) * __ldg(input + i);
        }
    }
    const float dot = block_sum(sum, reduction);
    if (threadIdx.x == 0) {
        logits[row] = dot;
    }
}

__global__ void moe_logits_pair(const float* __restrict__ router, const float* __restrict__ shared,
                                const float* __restrict__ input, float* __restrict__ logits,
                                int hidden, int experts) {
    __shared__ float reduction[32];
    const int row = blockIdx.x;
    const float* weights = (row == experts) ? shared : (router + size_t(row) * hidden);
    const float* x0 = input;
    const float* x1 = input + hidden;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    if ((hidden & 3) == 0 && (reinterpret_cast<uintptr_t>(weights) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(x0) & 15) == 0 && (reinterpret_cast<uintptr_t>(x1) & 15) == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(weights);
        const float4* x04 = reinterpret_cast<const float4*>(x0);
        const float4* x14 = reinterpret_cast<const float4*>(x1);
        const int h4 = hidden >> 2;
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const float4 wv = __ldg(w4 + i);
            const float4 a = __ldg(x04 + i);
            const float4 b = __ldg(x14 + i);
            sum0 = fmaf(wv.x, a.x, fmaf(wv.y, a.y, fmaf(wv.z, a.z, fmaf(wv.w, a.w, sum0))));
            sum1 = fmaf(wv.x, b.x, fmaf(wv.y, b.y, fmaf(wv.z, b.z, fmaf(wv.w, b.w, sum1))));
        }
    } else {
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            const float wv = __ldg(weights + i);
            sum0 = fmaf(wv, __ldg(x0 + i), sum0);
            sum1 = fmaf(wv, __ldg(x1 + i), sum1);
        }
    }
    const float dot0 = block_sum(sum0, reduction);
    const float dot1 = block_sum(sum1, reduction);
    if (threadIdx.x == 0) {
        logits[row] = dot0;
        logits[size_t(experts + 1) + row] = dot1;
    }
}

__global__ void scaled_add(float* output, const float* input, float scale, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        output[i] += input[i] * scale;
    }
}

GemvCfg expert_gemv_cfg(const QMat& w) {
    static const char* override_cfg = std::getenv("QV_GEMV_CFG");
    if (override_cfg || w.K > 2048) return gemv_default_cfg(w);
    // Each warp covers 1024 input elements. Extra warps in the default
    // kernel contribute only zero for these expert matrix widths.
    return {4, w.K <= 1024 ? 1 : 2};
}

QMat expert_at(QMat first, int index) {
    const size_t row = size_t(index) * first.N;
    const size_t groups = row * (first.K >> first.gshift);
    first.q += row * (first.K / 32) * first.bits;
    if (first.sm8) {
        first.sm8 += groups;
        first.rs += row;
    } else {
        first.sm += groups;
    }
    return first;
}

bool expert_uses_dma(const Qwen4MoeWeights& w, const Qwen4MoeDma* dma) {
    return dma != nullptr && dma->copy_stream != nullptr &&
           !w.expert_gate_up.sm8 && !w.expert_down.sm8 &&
           (w.host_gate_up_q || w.host_gate_up_sm || w.host_down_q || w.host_down_sm);
}

void validate_dma_capacity(const Qwen4MoeWeights& w, const Qwen4MoeDma& d) {
    const size_t gu_q_bytes = size_t(w.expert_gate_up.N) * (w.expert_gate_up.K / 32) * w.expert_gate_up.bits * sizeof(uint32_t);
    const size_t gu_sm_bytes = size_t(w.expert_gate_up.N) * (w.expert_gate_up.K >> w.expert_gate_up.gshift) * sizeof(__half2);
    const size_t dn_q_bytes = size_t(w.expert_down.N) * (w.expert_down.K / 32) * w.expert_down.bits * sizeof(uint32_t);
    const size_t dn_sm_bytes = size_t(w.expert_down.N) * (w.expert_down.K >> w.expert_down.gshift) * sizeof(__half2);
    if ((w.host_gate_up_q && (gu_q_bytes > d.gate_up_q_bytes || !d.gate_up_q[0] || !d.gate_up_q[1])) ||
        (w.host_gate_up_sm && (gu_sm_bytes > d.gate_up_sm_bytes || !d.gate_up_sm[0] || !d.gate_up_sm[1])) ||
        (w.host_down_q && (dn_q_bytes > d.down_q_bytes || !d.down_q[0] || !d.down_q[1])) ||
        (w.host_down_sm && (dn_sm_bytes > d.down_sm_bytes || !d.down_sm[0] || !d.down_sm[1]))) {
        throw std::runtime_error("Qwen4 MoE DMA staging capacity is insufficient");
    }
}

void stage_expert_async(const Qwen4MoeWeights& w, const Qwen4MoeDma& d, int expert, int slot, bool wait_compute) {
    if (wait_compute) {
        QV_CUDA_CHECK(cudaStreamWaitEvent(d.copy_stream, d.compute_done[slot], 0));
    }
    const size_t gu_q_elems = size_t(w.expert_gate_up.N) * (w.expert_gate_up.K / 32) * w.expert_gate_up.bits;
    const size_t gu_sm_elems = size_t(w.expert_gate_up.N) * (w.expert_gate_up.K >> w.expert_gate_up.gshift);
    const size_t dn_q_elems = size_t(w.expert_down.N) * (w.expert_down.K / 32) * w.expert_down.bits;
    const size_t dn_sm_elems = size_t(w.expert_down.N) * (w.expert_down.K >> w.expert_down.gshift);
    if (w.host_gate_up_q) {
        QV_CUDA_CHECK(cudaMemcpyAsync(d.gate_up_q[slot], w.host_gate_up_q + size_t(expert) * gu_q_elems,
                                      gu_q_elems * sizeof(uint32_t), cudaMemcpyHostToDevice, d.copy_stream));
    }
    if (w.host_gate_up_sm) {
        QV_CUDA_CHECK(cudaMemcpyAsync(d.gate_up_sm[slot], w.host_gate_up_sm + size_t(expert) * gu_sm_elems,
                                      gu_sm_elems * sizeof(__half2), cudaMemcpyHostToDevice, d.copy_stream));
    }
    if (w.host_down_q) {
        QV_CUDA_CHECK(cudaMemcpyAsync(d.down_q[slot], w.host_down_q + size_t(expert) * dn_q_elems,
                                      dn_q_elems * sizeof(uint32_t), cudaMemcpyHostToDevice, d.copy_stream));
    }
    if (w.host_down_sm) {
        QV_CUDA_CHECK(cudaMemcpyAsync(d.down_sm[slot], w.host_down_sm + size_t(expert) * dn_sm_elems,
                                      dn_sm_elems * sizeof(__half2), cudaMemcpyHostToDevice, d.copy_stream));
    }
    QV_CUDA_CHECK(cudaEventRecord(d.copy_done[slot], d.copy_stream));
}

QMat staged_mat(QMat base, int expert, bool use_q_buf, uint32_t* q_buf, bool use_sm_buf, __half2* sm_buf) {
    QMat m = expert_at(base, expert);
    if (use_q_buf) m.q = q_buf;
    if (use_sm_buf) m.sm = sm_buf;
    return m;
}

bool can_use_gpu_moe(const Qwen4MoeWeights& w, const Qwen4MoeScratch& tmp,
                     int experts, int topk, bool is_pair) {
    static const bool env_cfg = std::getenv("QV_GEMV_CFG") != nullptr;
    if (env_cfg || expert_uses_dma(w, tmp.dma) || !tmp.gpu) return false;
    const auto* g = tmp.gpu;
    const int inter = w.expert_down.K;
    if (experts <= 0 || experts > 512 || topk <= 0 || topk > 32 || (inter & 31) != 0) return false;
    if (w.expert_gate_up.sm8 || w.expert_down.sm8) return false;
    if ((w.expert_gate_up.gshift != 6 && w.expert_gate_up.gshift != 7) ||
        (w.expert_down.gshift != 6 && w.expert_down.gshift != 7)) return false;
    if (g->max_tasks < (is_pair ? 2 * topk : topk)) return false;
    if (!g->task_exp || !g->task_w0 || !g->shared_scale || !g->gu0 || !g->act0 || !g->as0 || !g->dn0 || !g->shared_dn) {
        return false;
    }
    if (is_pair && (!g->task_mode || !g->pair_tasks || !g->single_tasks || !g->task_w1 || !g->gu1 || !g->act1 || !g->as1 || !g->dn1)) {
        return false;
    }
    return true;
}

__global__ void qwen4_route_single_kernel(const float* __restrict__ logits, int experts, int topk,
                                          bool normalize_topk, int* __restrict__ task_exp,
                                          float* __restrict__ task_w0, float* __restrict__ shared_scale) {
    __shared__ float sl[512];
    __shared__ uint8_t used[512];
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int top_e[32];
    __shared__ float top_v[32];
    __shared__ float red[32];

    const int tid = threadIdx.x;
    for (int i = tid; i < experts; i += blockDim.x) {
        sl[i] = logits[i];
        used[i] = 0;
    }
    __syncthreads();

    for (int r = 0; r < topk; ++r) {
        float bv = -INFINITY;
        int bi = -1;
        for (int i = tid; i < experts; i += blockDim.x) {
            if (!used[i]) {
                const float v = sl[i];
                if (bi < 0 || v > bv || (v == bv && i < bi)) {
                    bv = v;
                    bi = i;
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if ((tid & 31) == 0) {
            wv[tid >> 5] = bv;
            wi[tid >> 5] = bi;
        }
        __syncthreads();
        if (tid < 32) {
            const int nw = blockDim.x >> 5;
            bv = (tid < nw) ? wv[tid] : -INFINITY;
            bi = (tid < nw) ? wi[tid] : -1;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (tid == 0) {
                top_e[r] = bi;
                top_v[r] = bv;
                if (bi >= 0) used[bi] = 1;
            }
        }
        __syncthreads();
    }

    const float maximum = top_v[0];
    if (normalize_topk) {
        if (tid < 32) {
            const float e = (tid < topk) ? expf(top_v[tid] - maximum) : 0.0f;
            const float sum = warp_sum(e);
            if (tid < topk) {
                task_exp[tid] = top_e[tid];
                task_w0[tid] = e / sum;
            }
        }
    } else {
        float ls = 0.0f;
        for (int i = tid; i < experts; i += blockDim.x) {
            ls += expf(sl[i] - maximum);
        }
        const float sum = block_sum(ls, red);
        if (tid < topk) {
            task_exp[tid] = top_e[tid];
            task_w0[tid] = expf(top_v[tid] - maximum) / sum;
        }
    }
    if (tid == 0) {
        shared_scale[0] = 1.0f / (1.0f + expf(-logits[experts]));
    }
}

__global__ void qwen4_route_pair_kernel(const float* __restrict__ logits, int experts, int topk,
                                        bool normalize_topk, int* __restrict__ task_exp,
                                        int* __restrict__ task_mode, int* __restrict__ pair_tasks,
                                        int* __restrict__ single_tasks, float* __restrict__ task_w0,
                                        float* __restrict__ task_w1, float* __restrict__ shared_scale) {
    __shared__ float sl[2][512];
    __shared__ uint8_t used[2][512];
    __shared__ float wv[2][4];
    __shared__ int wi[2][4];
    __shared__ int top_e[2][32];
    __shared__ float top_v[2][32];
    __shared__ uint8_t matched1[32];
    __shared__ float red2[2][4];

    const int tid = threadIdx.x;
    const int tok = tid >> 7;
    const int ltid = tid & 127;
    const int lw = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int stride = experts + 1;
    for (int i = ltid; i < experts; i += 128) {
        sl[tok][i] = logits[size_t(tok) * stride + i];
        used[tok][i] = 0;
    }
    __syncthreads();

    for (int r = 0; r < topk; ++r) {
        float bv = -INFINITY;
        int bi = -1;
        for (int i = ltid; i < experts; i += 128) {
            if (!used[tok][i]) {
                const float v = sl[tok][i];
                if (bi < 0 || v > bv || (v == bv && i < bi)) {
                    bv = v;
                    bi = i;
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            wv[tok][lw] = bv;
            wi[tok][lw] = bi;
        }
        __syncthreads();
        if (lw == 0) {
            bv = (lane < 4) ? wv[tok][lane] : -INFINITY;
            bi = (lane < 4) ? wi[tok][lane] : -1;
#pragma unroll
            for (int o = 2; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                top_e[tok][r] = bi;
                top_v[tok][r] = bv;
                if (bi >= 0) used[tok][bi] = 1;
            }
        }
        __syncthreads();
    }

    const float maximum = top_v[tok][0];
    if (normalize_topk) {
        if (lw == 0) {
            const float e = (lane < topk) ? expf(top_v[tok][lane] - maximum) : 0.0f;
            const float sum = warp_sum(e);
            if (lane < topk) top_v[tok][lane] = e / sum;
        }
    } else {
        float ls = 0.0f;
        for (int i = ltid; i < experts; i += 128) {
            ls += expf(sl[tok][i] - maximum);
        }
        ls = warp_sum(ls);
        if (lane == 0) red2[tok][lw] = ls;
        __syncthreads();
        if (lw == 0) {
            const float ws = warp_sum((lane < 4) ? red2[tok][lane] : 0.0f);
            if (lane < topk) {
                top_v[tok][lane] = expf(top_v[tok][lane] - maximum) / ws;
            }
        }
    }
    __syncthreads();

    if (tid != 0) return;
    for (int j = 0; j < topk; ++j) matched1[j] = 0;
    int n_tasks = 0;
    int n_pair = 0;
    int n_single = 0;
    for (int i = 0; i < topk; ++i) {
        const int e = top_e[0][i];
        int match_idx = -1;
        for (int j = 0; j < topk; ++j) {
            if (!matched1[j] && top_e[1][j] == e) {
                match_idx = j;
                matched1[j] = 1;
                break;
            }
        }
        task_exp[n_tasks] = e;
        if (match_idx >= 0) {
            task_mode[n_tasks] = 2;
            task_w0[n_tasks] = top_v[0][i];
            task_w1[n_tasks] = top_v[1][match_idx];
            pair_tasks[n_pair++] = n_tasks;
        } else {
            task_mode[n_tasks] = 0;
            task_w0[n_tasks] = top_v[0][i];
            task_w1[n_tasks] = 0.0f;
            single_tasks[n_single++] = n_tasks;
        }
        ++n_tasks;
    }
    for (int j = 0; j < topk; ++j) {
        if (!matched1[j]) {
            task_exp[n_tasks] = top_e[1][j];
            task_mode[n_tasks] = 1;
            task_w0[n_tasks] = 0.0f;
            task_w1[n_tasks] = top_v[1][j];
            single_tasks[n_single++] = n_tasks;
            ++n_tasks;
        }
    }
    const int max_tasks = 2 * topk;
    for (int t = n_tasks; t < max_tasks; ++t) {
        task_exp[t] = -1;
        task_mode[t] = 0;
        task_w0[t] = 0.0f;
        task_w1[t] = 0.0f;
    }
    for (int p = n_pair; p < topk; ++p) pair_tasks[p] = -1;
    for (int s = n_single; s < max_tasks; ++s) single_tasks[s] = -1;
    shared_scale[0] = 1.0f / (1.0f + expf(-logits[experts]));
    shared_scale[1] = 1.0f / (1.0f + expf(-logits[2 * experts + 1]));
}

__global__ void silu_mul_pair_kernel(const float* __restrict__ gu0, const float* __restrict__ gu1,
                                     float* __restrict__ act0, float* __restrict__ as0,
                                     float* __restrict__ act1, float* __restrict__ as1,
                                     int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const float* gu = (blockIdx.y == 0) ? gu0 : gu1;
    float* act = (blockIdx.y == 0) ? act0 : act1;
    float* as = (blockIdx.y == 0) ? as0 : as1;
    const float v = silu(gu[i]) * gu[width + i];
    act[i] = v;
    const float s = warp_sum(v);
    if ((threadIdx.x & 31) == 0) as[i >> 5] = s;
}

__global__ void silu_mul_moe_batch_kernel(const int* __restrict__ task_exp, const int* __restrict__ task_mode,
                                          int max_tasks, int inter,
                                          const float* __restrict__ gu0, float* __restrict__ act0, float* __restrict__ as0,
                                          const float* __restrict__ gu1, float* __restrict__ act1, float* __restrict__ as1) {
    const int y = blockIdx.y;
    const int tok = y / max_tasks;
    const int t = y % max_tasks;
    if (task_exp[t] < 0) return;
    if (task_mode) {
        const int mode = task_mode[t];
        if (tok == 0 ? (mode == 1) : (mode == 0)) return;
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter) return;
    const float* gu = (tok == 0 ? gu0 : gu1) + size_t(t) * (2 * inter);
    float* act = (tok == 0 ? act0 : act1) + size_t(t) * inter;
    float* as = (tok == 0 ? as0 : as1) + size_t(t) * (inter >> 5);
    const float v = silu(gu[i]) * gu[inter + i];
    act[i] = v;
    const float s = warp_sum(v);
    if ((threadIdx.x & 31) == 0) as[i >> 5] = s;
}

__global__ void moe_reduce_add_kernel(const int* __restrict__ task_exp, const int* __restrict__ task_mode,
                                      int max_tasks, int hidden,
                                      const float* __restrict__ dn0, const float* __restrict__ w0,
                                      const float* __restrict__ dn1, const float* __restrict__ w1,
                                      const float* __restrict__ shared_dn, const float* __restrict__ shared_scale,
                                      float* __restrict__ output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const int tok = blockIdx.y;
    const float* dn = (tok == 0) ? dn0 : dn1;
    const float* w = (tok == 0) ? w0 : w1;
    float acc = 0.0f;
    for (int t = 0; t < max_tasks; ++t) {
        if (task_exp[t] < 0) break;
        if (task_mode) {
            const int mode = task_mode[t];
            if (tok == 0 ? (mode == 1) : (mode == 0)) continue;
        }
        acc += dn[size_t(t) * hidden + i] * w[t];
    }
    acc += shared_dn[size_t(tok) * hidden + i] * shared_scale[tok];
    output[size_t(tok) * hidden + i] = acc;
}

} // namespace

void qwen4_select_experts(std::span<const float> logits,
                          std::span<Qwen4ExpertRoute> route, bool normalize_topk) {
    if (route.empty() || route.size() > logits.size()) {
        throw std::invalid_argument("invalid Qwen4 expert count");
    }
    std::fill(route.begin(), route.end(), Qwen4ExpertRoute{-1, 0.0f});
    for (size_t i = 0; i < logits.size(); ++i) {
        const float logit = logits[i];
        if (!std::isfinite(logit)) {
            throw std::invalid_argument("non-finite Qwen4 router logit");
        }
        const auto place = std::find_if(route.begin(), route.end(), [logit](const auto& entry) {
            return entry.expert == -1 || logit > entry.weight;
        });
        if (place != route.end()) {
            std::move_backward(place, route.end() - 1, route.end());
            *place = {int(i), logit};
        }
    }

    const float maximum = route.front().weight;
    float sum = 0.0f;
    for (auto& entry : route) {
        entry.weight = std::exp(entry.weight - maximum);
        sum += entry.weight;
    }
    if (!normalize_topk) {
        sum = 0.0f;
        for (const float logit : logits) {
            sum += std::exp(logit - maximum);
        }
    }
    for (auto& entry : route) {
        entry.weight /= sum;
    }
}

void qwen4_moe(const Qwen4MoeWeights& w, const Qwen4MoeScratch& tmp,
               const float* input, float* output, std::span<float> host_logits,
               std::span<Qwen4ExpertRoute> routes, bool normalize_topk, cudaStream_t stream) {
    if (host_logits.size() < 2) {
        throw std::invalid_argument("Qwen4 router scratch is too small");
    }
    constexpr int threads = 256;
    const int hidden = w.expert_gate_up.K;
    const int experts = int(host_logits.size()) - 1;
    const int blocks = (hidden + threads - 1) / threads;
    moe_logits<<<experts + 1, threads, 0, stream>>>(w.router, w.shared_gate, input, tmp.logits, hidden, experts);
    if (can_use_gpu_moe(w, tmp, experts, int(routes.size()), false)) {
        const auto& g = *tmp.gpu;
        const int topk = int(routes.size());
        const int inter = w.expert_down.K;
        const int shared_width = w.shared_down_proj.K;
        qwen4_route_single_kernel<<<1, threads, 0, stream>>>(
            tmp.logits, experts, topk, normalize_topk, g.task_exp, g.task_w0, g.shared_scale);
        xsum32(input, tmp.input_sums, hidden, stream);
        gemv_q_moe_single(w.expert_gate_up, nullptr, g.task_exp, nullptr, topk,
                           input, tmp.input_sums, g.gu0,
                           nullptr, nullptr, nullptr, 0, 0, stream);
        silu_mul_moe_batch_kernel<<<dim3((inter + threads - 1) / threads, topk), threads, 0, stream>>>(
            g.task_exp, nullptr, topk, inter, g.gu0, g.act0, g.as0, nullptr, nullptr, nullptr);
        gemv_q_moe_single(w.expert_down, nullptr, g.task_exp, nullptr, topk,
                           g.act0, g.as0, g.dn0,
                           nullptr, nullptr, nullptr, inter, inter >> 5, stream);
        gemv_q(w.shared_gate_proj, input, tmp.input_sums, tmp.gate_up, nullptr, stream,
               expert_gemv_cfg(w.shared_gate_proj));
        gemv_q(w.shared_up_proj, input, tmp.input_sums, tmp.gate_up + shared_width, nullptr, stream,
               expert_gemv_cfg(w.shared_up_proj));
        silu_mul(tmp.gate_up, tmp.gate_up + shared_width, tmp.activated, tmp.act_sums, shared_width, stream);
        gemv_q(w.shared_down_proj, tmp.activated, tmp.act_sums, g.shared_dn, nullptr, stream,
               expert_gemv_cfg(w.shared_down_proj));
        moe_reduce_add_kernel<<<dim3(blocks, 1), threads, 0, stream>>>(
            g.task_exp, nullptr, topk, hidden, g.dn0, g.task_w0, nullptr, nullptr, g.shared_dn, g.shared_scale, output);
        return;
    }
    QV_CUDA_CHECK(cudaMemcpyAsync(host_logits.data(), tmp.logits, host_logits.size_bytes(), cudaMemcpyDeviceToHost, stream));
    QV_CUDA_CHECK(cudaStreamSynchronize(stream));
    qwen4_select_experts(host_logits.first(experts), routes, normalize_topk);

    xsum32(input, tmp.input_sums, hidden, stream);
    QV_CUDA_CHECK(cudaMemsetAsync(output, 0, size_t(hidden) * sizeof(float), stream));
    const auto gate_cfg = expert_gemv_cfg(w.expert_gate_up);
    const auto down_cfg = expert_gemv_cfg(w.expert_down);
    auto run_expert = [&](const QMat& gate_up, const QMat& down, float weight) {
        gemv_q(gate_up, input, tmp.input_sums, tmp.gate_up, nullptr, stream, gate_cfg);
        silu_mul(tmp.gate_up, tmp.gate_up + down.K, tmp.activated, tmp.act_sums, down.K, stream);
        gemv_q(down, tmp.activated, tmp.act_sums, tmp.down, nullptr, stream, down_cfg);
        scaled_add<<<blocks, threads, 0, stream>>>(output, tmp.down, weight, hidden);
    };
    if (expert_uses_dma(w, tmp.dma) && !routes.empty()) {
        const auto& dma = *tmp.dma;
        validate_dma_capacity(w, dma);
        bool slot_used[2] = {false, false};
        stage_expert_async(w, dma, routes[0].expert, 0, false);
        for (size_t idx = 0; idx < routes.size(); ++idx) {
            const int slot = int(idx & 1);
            if (idx + 1 < routes.size()) {
                stage_expert_async(w, dma, routes[idx + 1].expert, slot ^ 1, slot_used[slot ^ 1]);
            }
            QV_CUDA_CHECK(cudaStreamWaitEvent(stream, dma.copy_done[slot], 0));
            const QMat gate_up = staged_mat(w.expert_gate_up, routes[idx].expert,
                                            w.host_gate_up_q != nullptr, dma.gate_up_q[slot],
                                            w.host_gate_up_sm != nullptr, dma.gate_up_sm[slot]);
            const QMat down = staged_mat(w.expert_down, routes[idx].expert,
                                         w.host_down_q != nullptr, dma.down_q[slot],
                                         w.host_down_sm != nullptr, dma.down_sm[slot]);
            run_expert(gate_up, down, routes[idx].weight);
            QV_CUDA_CHECK(cudaEventRecord(dma.compute_done[slot], stream));
            slot_used[slot] = true;
        }
    } else {
        for (const auto& route : routes) {
            run_expert(expert_at(w.expert_gate_up, route.expert),
                       expert_at(w.expert_down, route.expert), route.weight);
        }
    }

    const int shared_width = w.shared_down_proj.K;
    gemv_q(w.shared_gate_proj, input, tmp.input_sums, tmp.gate_up, nullptr, stream,
           expert_gemv_cfg(w.shared_gate_proj));
    gemv_q(w.shared_up_proj, input, tmp.input_sums, tmp.gate_up + shared_width, nullptr, stream,
           expert_gemv_cfg(w.shared_up_proj));
    silu_mul(tmp.gate_up, tmp.gate_up + shared_width, tmp.activated, tmp.act_sums, shared_width, stream);
    gemv_q(w.shared_down_proj, tmp.activated, tmp.act_sums, tmp.down, nullptr, stream,
           expert_gemv_cfg(w.shared_down_proj));
    const float scale = 1.0f / (1.0f + std::exp(-host_logits.back()));
    scaled_add<<<blocks, threads, 0, stream>>>(output, tmp.down, scale, hidden);
}

void qwen4_moe_pair(const Qwen4MoeWeights& w, const Qwen4MoeScratch& tmp,
                    const float* input, float* output, std::span<float> host_logits_pair,
                    std::span<Qwen4ExpertRoute> routes0, std::span<Qwen4ExpertRoute> routes1,
                    bool normalize_topk, cudaStream_t stream,
                    const Qwen4MoeSubProf* sub_prof) {
    if (host_logits_pair.size() < 4 || (host_logits_pair.size() & 1u) != 0) {
        throw std::invalid_argument("Qwen4 router pair scratch size is invalid");
    }
    constexpr int threads = 256;
    const int hidden = w.expert_gate_up.K;
    const int inter = w.expert_down.K;
    const int shared_width = w.shared_down_proj.K;
    const int ew = std::max(inter, shared_width);
    const int experts = int(host_logits_pair.size() / 2) - 1;
    const int blocks = (hidden + threads - 1) / threads;

    moe_logits_pair<<<experts + 1, threads, 0, stream>>>(
        w.router, w.shared_gate, input, tmp.logits, hidden, experts);
    if (can_use_gpu_moe(w, tmp, experts, int(routes0.size()), true)) {
        const auto& g = *tmp.gpu;
        const int topk = int(routes0.size());
        const int max_tasks = 2 * topk;
        const float* x0 = input;
        const float* x1 = input + hidden;
        const float* s0 = tmp.input_sums;
        const float* s1 = tmp.input_sums + hidden / 32;
        qwen4_route_pair_kernel<<<1, threads, 0, stream>>>(
            tmp.logits, experts, topk, normalize_topk, g.task_exp, g.task_mode,
            g.pair_tasks, g.single_tasks, g.task_w0, g.task_w1, g.shared_scale);
        xsum32(input, tmp.input_sums, 2 * hidden, stream);
        if (sub_prof && sub_prof->e_route) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_route, stream));
        gemv_q_moe_single(w.expert_gate_up, g.single_tasks, g.task_exp, g.task_mode, max_tasks,
                          x0, s0, g.gu0, x1, s1, g.gu1, 0, 0, stream);
        gemv_q_moe_pair(w.expert_gate_up, g.pair_tasks, g.task_exp, topk,
                        x0, s0, g.gu0, x1, s1, g.gu1, 0, 0, stream);
        silu_mul_moe_batch_kernel<<<dim3((inter + threads - 1) / threads, max_tasks * 2), threads, 0, stream>>>(
            g.task_exp, g.task_mode, max_tasks, inter, g.gu0, g.act0, g.as0, g.gu1, g.act1, g.as1);
        gemv_q_moe_single(w.expert_down, g.single_tasks, g.task_exp, g.task_mode, max_tasks,
                          g.act0, g.as0, g.dn0, g.act1, g.as1, g.dn1, inter, inter >> 5, stream);
        gemv_q_moe_pair(w.expert_down, g.pair_tasks, g.task_exp, topk,
                        g.act0, g.as0, g.dn0, g.act1, g.as1, g.dn1, inter, inter >> 5, stream);
        if (sub_prof && sub_prof->e_exp) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_exp, stream));
        float* gu0 = tmp.gate_up;
        float* gu1 = tmp.gate_up + 2 * ew;
        float* act0 = tmp.activated;
        float* act1 = tmp.activated + ew;
        float* as0 = tmp.act_sums;
        float* as1 = tmp.act_sums + ew / 32;
        gemv_q_pair_dual(w.shared_gate_proj, w.shared_up_proj, x0, s0, gu0, gu0 + shared_width,
                         x1, s1, gu1, gu1 + shared_width, stream);
        silu_mul_pair_kernel<<<dim3((shared_width + threads - 1) / threads, 2), threads, 0, stream>>>(
            gu0, gu1, act0, as0, act1, as1, shared_width);
        gemv_q_pair(w.shared_down_proj, act0, as0, g.shared_dn, act1, as1, g.shared_dn + hidden, stream);
        moe_reduce_add_kernel<<<dim3(blocks, 2), threads, 0, stream>>>(
            g.task_exp, g.task_mode, max_tasks, hidden, g.dn0, g.task_w0, g.dn1, g.task_w1, g.shared_dn, g.shared_scale, output);
        return;
    }
    QV_CUDA_CHECK(cudaMemcpyAsync(host_logits_pair.data(), tmp.logits, host_logits_pair.size_bytes(),
                                  cudaMemcpyDeviceToHost, stream));
    QV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (sub_prof && sub_prof->e_route) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_route, stream));
    qwen4_select_experts(host_logits_pair.subspan(0, experts), routes0, normalize_topk);
    qwen4_select_experts(host_logits_pair.subspan(experts + 1, experts), routes1, normalize_topk);

    xsum32(input, tmp.input_sums, 2 * hidden, stream);
    QV_CUDA_CHECK(cudaMemsetAsync(output, 0, size_t(2) * hidden * sizeof(float), stream));

    const float* x0 = input;
    const float* x1 = input + hidden;
    const float* s0 = tmp.input_sums;
    const float* s1 = tmp.input_sums + hidden / 32;
    float* gu0 = tmp.gate_up;
    float* gu1 = tmp.gate_up + 2 * ew;
    float* act0 = tmp.activated;
    float* act1 = tmp.activated + ew;
    float* as0 = tmp.act_sums;
    float* as1 = tmp.act_sums + ew / 32;
    float* dn0 = tmp.down;
    float* dn1 = tmp.down + hidden;
    float* y0 = output;
    float* y1 = output + hidden;

    const auto gate_cfg = expert_gemv_cfg(w.expert_gate_up);
    const auto down_cfg = expert_gemv_cfg(w.expert_down);
    struct PairTask { int expert; float w0; float w1; int mode; }; // 0=t0, 1=t1, 2=pair
    std::vector<PairTask> tasks;
    tasks.reserve(routes0.size() + routes1.size());
    std::vector<bool> matched1(routes1.size(), false);
    for (const auto& r0 : routes0) {
        int match_idx = -1;
        for (size_t j = 0; j < routes1.size(); ++j) {
            if (!matched1[j] && routes1[j].expert == r0.expert) {
                match_idx = int(j);
                matched1[j] = true;
                break;
            }
        }
        if (match_idx >= 0) {
            tasks.push_back({r0.expert, r0.weight, routes1[size_t(match_idx)].weight, 2});
        } else {
            tasks.push_back({r0.expert, r0.weight, 0.0f, 0});
        }
    }
    for (size_t j = 0; j < routes1.size(); ++j) {
        if (!matched1[j]) {
            tasks.push_back({routes1[j].expert, 0.0f, routes1[j].weight, 1});
        }
    }

    auto run_single = [&](const QMat& gate_up, const QMat& down, float weight,
                          const float* x, const float* xs, float* y) {
        gemv_q(gate_up, x, xs, gu0, nullptr, stream, gate_cfg);
        silu_mul(gu0, gu0 + inter, act0, as0, inter, stream);
        gemv_q(down, act0, as0, dn0, nullptr, stream, down_cfg);
        scaled_add<<<blocks, threads, 0, stream>>>(y, dn0, weight, hidden);
    };
    auto run_task = [&](const PairTask& t, const QMat& gate_up, const QMat& down) {
        if (t.mode == 2) {
            gemv_q_pair(gate_up, x0, s0, gu0, x1, s1, gu1, stream);
            silu_mul(gu0, gu0 + inter, act0, as0, inter, stream);
            silu_mul(gu1, gu1 + inter, act1, as1, inter, stream);
            gemv_q_pair(down, act0, as0, dn0, act1, as1, dn1, stream);
            scaled_add<<<blocks, threads, 0, stream>>>(y0, dn0, t.w0, hidden);
            scaled_add<<<blocks, threads, 0, stream>>>(y1, dn1, t.w1, hidden);
        } else if (t.mode == 0) {
            run_single(gate_up, down, t.w0, x0, s0, y0);
        } else {
            run_single(gate_up, down, t.w1, x1, s1, y1);
        }
    };

    if (expert_uses_dma(w, tmp.dma) && !tasks.empty()) {
        const auto& dma = *tmp.dma;
        validate_dma_capacity(w, dma);
        bool slot_used[2] = {false, false};
        stage_expert_async(w, dma, tasks[0].expert, 0, false);
        for (size_t idx = 0; idx < tasks.size(); ++idx) {
            const int slot = int(idx & 1);
            if (idx + 1 < tasks.size()) {
                stage_expert_async(w, dma, tasks[idx + 1].expert, slot ^ 1, slot_used[slot ^ 1]);
            }
            QV_CUDA_CHECK(cudaStreamWaitEvent(stream, dma.copy_done[slot], 0));
            const QMat gate_up = staged_mat(w.expert_gate_up, tasks[idx].expert,
                                            w.host_gate_up_q != nullptr, dma.gate_up_q[slot],
                                            w.host_gate_up_sm != nullptr, dma.gate_up_sm[slot]);
            const QMat down = staged_mat(w.expert_down, tasks[idx].expert,
                                         w.host_down_q != nullptr, dma.down_q[slot],
                                         w.host_down_sm != nullptr, dma.down_sm[slot]);
            run_task(tasks[idx], gate_up, down);
            QV_CUDA_CHECK(cudaEventRecord(dma.compute_done[slot], stream));
            slot_used[slot] = true;
        }
    } else {
        for (const auto& t : tasks) {
            run_task(t, expert_at(w.expert_gate_up, t.expert), expert_at(w.expert_down, t.expert));
        }
    }
    if (sub_prof && sub_prof->e_exp) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_exp, stream));

    gemv_q_pair_dual(w.shared_gate_proj, w.shared_up_proj,
                     x0, s0, gu0, gu0 + shared_width,
                     x1, s1, gu1, gu1 + shared_width, stream);
    silu_mul(gu0, gu0 + shared_width, act0, as0, shared_width, stream);
    silu_mul(gu1, gu1 + shared_width, act1, as1, shared_width, stream);
    gemv_q_pair(w.shared_down_proj, act0, as0, dn0, act1, as1, dn1, stream);
    const float sc0 = 1.0f / (1.0f + std::exp(-host_logits_pair[experts]));
    const float sc1 = 1.0f / (1.0f + std::exp(-host_logits_pair[2 * experts + 1]));
    scaled_add<<<blocks, threads, 0, stream>>>(y0, dn0, sc0, hidden);
    scaled_add<<<blocks, threads, 0, stream>>>(y1, dn1, sc1, hidden);
}

void qwen4_moe_seq(LinearPrefill& lp, const Qwen4MoeWeights& w,
                   const Qwen4MoeSeqScratch& tmp,
                   const float* input_f32, const __half* input_h, float* output,
                   int T, int experts, int topk, bool normalize_topk, cudaStream_t stream) {
    if (T <= 0) return;
    if (experts <= 0 || topk <= 0 || topk > experts) {
        throw std::invalid_argument("invalid Qwen4 MoE seq configuration");
    }
    constexpr int threads = 256;
    const int hidden = w.expert_gate_up.K;
    const int inter = w.expert_down.K;
    const int shared_width = w.shared_down_proj.K;
    const int stride = experts + 1;

    const float one = 1.0f, zero = 0.0f;
    if (cublasSgemm(lp.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    experts, T, hidden,
                    &one, w.router, hidden,
                    input_f32, hidden,
                    &zero, tmp.logits, stride) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLAS router sgemm failed in qwen4_moe_seq");
    }
    if (cublasSgemm(lp.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    1, T, hidden,
                    &one, w.shared_gate, hidden,
                    input_f32, hidden,
                    &zero, tmp.logits + experts, stride) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLAS shared_gate sgemm failed in qwen4_moe_seq");
    }
    QV_CUDA_CHECK(cudaMemcpyAsync(tmp.host_logits, tmp.logits, size_t(T) * stride * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
    QV_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int> counts(experts, 0), offsets(experts + 1, 0), cursor(experts, 0);
    std::vector<Qwen4ExpertRoute> all_routes(size_t(T) * topk);
    for (int t = 0; t < T; ++t) {
        const float* row = tmp.host_logits + size_t(t) * stride;
        auto route_span = std::span<Qwen4ExpertRoute>(all_routes.data() + size_t(t) * topk, topk);
        qwen4_select_experts(std::span<const float>(row, experts), route_span, normalize_topk);
        for (int k = 0; k < topk; ++k) {
            ++counts[route_span[k].expert];
        }
        tmp.host_shared_wts[t] = 1.0f / (1.0f + std::exp(-row[experts]));
    }
    for (int e = 0; e < experts; ++e) {
        offsets[e + 1] = offsets[e] + counts[e];
        cursor[e] = offsets[e];
    }
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < topk; ++k) {
            const auto& rt = all_routes[size_t(t) * topk + k];
            const int p = cursor[rt.expert]++;
            tmp.host_tok_ids[p] = t;
            tmp.host_tok_wts[p] = rt.weight;
        }
    }

    const size_t total_routes = size_t(T) * topk;
    QV_CUDA_CHECK(cudaMemcpyAsync(tmp.tok_ids, tmp.host_tok_ids, total_routes * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
    QV_CUDA_CHECK(cudaMemcpyAsync(tmp.tok_wts, tmp.host_tok_wts, total_routes * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
    QV_CUDA_CHECK(cudaMemcpyAsync(tmp.shared_wts, tmp.host_shared_wts, size_t(T) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));

    linear_seq(lp, w.shared_gate_proj, input_h, T, tmp.gate_up, stream);
    linear_seq(lp, w.shared_up_proj, input_h, T, tmp.gate_up + size_t(T) * shared_width, stream);
    silu_mul_f16(tmp.gate_up, tmp.gate_up + size_t(T) * shared_width, tmp.act_h, size_t(T) * shared_width, stream);
    linear_seq(lp, w.shared_down_proj, tmp.act_h, T, tmp.down, stream);
    scale_rows_init<<<dim3((hidden + threads - 1) / threads, T), threads, 0, stream>>>(
        output, tmp.down, tmp.shared_wts, hidden);

    for (int e = 0; e < experts; ++e) {
        const int off = offsets[e];
        const int m = offsets[e + 1] - off;
        if (m == 0) continue;
        gather_rows_f16<<<m, threads, 0, stream>>>(input_h, tmp.tok_ids + off, hidden, tmp.x_e);
        linear_seq(lp, expert_at(w.expert_gate_up, e), tmp.x_e, m, tmp.gate_up, stream);
        const size_t act_total = size_t(m) * inter;
        silu_mul_split_f16<<<(unsigned)((act_total + threads - 1) / threads), threads, 0, stream>>>(
            tmp.gate_up, tmp.act_h, m, inter);
        linear_seq(lp, expert_at(w.expert_down, e), tmp.act_h, m, tmp.down, stream);
        scatter_add_rows<<<m, threads, 0, stream>>>(output, tmp.down, tmp.tok_ids + off, tmp.tok_wts + off, hidden);
    }
}

} // namespace qv::cuda
