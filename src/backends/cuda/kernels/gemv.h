#pragma once
#include "../common.cuh"

namespace qv::cuda {
struct GemvCfg { int rows = 0, warps = 0; };  // rows==0 -> per-shape default
GemvCfg gemv_default_cfg(const QMat& W);
// y = W x (+ residual). x must have K floats, xsum32 = per-32 chunk sums of x (see xsum32()).
void gemv_q(const QMat& W, const float* x, const float* xsum32, float* y, const float* residual, cudaStream_t s,
            GemvCfg cfg = {});
// Two independent vectors using the same matrix and projection arithmetic per vector.
void gemv_q_pair(const QMat& w, const float* x0, const float* sum0, float* y0,
                 const float* x1, const float* sum1, float* y1, cudaStream_t stream);

// Two independent matrices sharing the same T=2 input vectors (x0/sum0, x1/sum1).
void gemv_q_pair_dual(const QMat& w0, const QMat& w1,
                      const float* x0, const float* sum0, float* y0_a, float* y0_b,
                      const float* x1, const float* sum1, float* y1_a, float* y1_b,
                      cudaStream_t stream);
// MoE single-token quantized GEMV across up to max_tasks experts in a single launch.
// task_indices (optional): [max_tasks] task slots (< 0 skips); task_exp[t] < 0 skips.
// task_mode == nullptr reads x0/sum0 -> y0; otherwise task_mode[t] == 1 routes to x1/sum1 -> y1.
void gemv_q_moe_single(const QMat& W_base, const int* task_indices, const int* task_exp, const int* task_mode, int max_tasks,
                       const float* x0, const float* sum0, float* y0,
                       const float* x1, const float* sum1, float* y1,
                       int x_stride_t, int sum_stride_t, cudaStream_t stream);
// MoE dual-token (pair) quantized GEMV across up to max_tasks shared experts in a single launch.
// task_indices[t] < 0 skips; task_exp[t] < 0 skips.
void gemv_q_moe_pair(const QMat& W_base, const int* task_indices, const int* task_exp, int max_tasks,
                     const float* x0, const float* sum0, float* y0,
                     const float* x1, const float* sum1, float* y1,
                     int x_stride_t, int sum_stride_t, cudaStream_t stream);
void xsum32(const float* x, float* out, int K, cudaStream_t s);
void gemv_f16(const DMat16& W, const float* x, float* y, cudaStream_t s);
void gemv_f16_dual(const DMat16& A, const DMat16& B, const float* x, float* ya, float* yb, cudaStream_t s,
                    int nt = 1);  // nt token rows: x [nt][K], ya/yb [nt][N] (same arithmetic per row)

// int8 activation vector for gemv_q8 (canonical chunk permutation, see gemv_q8.cu)
struct Q8Vec { const int* q; const float* d; const float* sum; const int* qsum; };
struct Q8Buf {
    int* q = nullptr; float* d = nullptr; float* sum = nullptr; int* qsum = nullptr;  // q: K/4 ints, rest K/32
    operator Q8Vec() const { return Q8Vec{q, d, sum, qsum}; }
};
void quantize_q8(const float* x, int K, Q8Buf& out, cudaStream_t s);
GemvCfg gemv_q8_default_cfg(const QMat& W);
void gemv_q8(const QMat& W, const Q8Vec& x, float* y, const float* residual, cudaStream_t s, GemvCfg cfg = {});
// nt token vectors stored back to back (quantize_q8 over nt*K elements produces exactly this layout); y: [nt][N]
void gemv_q8_multi(const QMat& W, const Q8Vec& x, int nt, float* y, const float* residual, cudaStream_t s);
}  // namespace qv::cuda
