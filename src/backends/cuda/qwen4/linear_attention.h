#pragma once

#include "../kernels/gemv.h"
#include "../kernels/linear_prefill.h"

namespace qv::cuda {

struct Qwen4LinearAttentionWeights {
    QMat qkv, z, out;
    DMat16 alpha, beta;
    const float* conv;    // [qkv.N, 4], oldest tap first
    const float* a_neg;   // -exp(checkpoint A_log)
    const float* dt_bias;
    const float* norm;
};

struct Qwen4LinearAttentionScratch {
    float* qkv;      // qkv.N
    float* convolved;// qkv.N
    float* z;        // out.K
    float* alpha;    // value_heads
    float* beta;     // value_heads
    float* mixed;    // out.K
    float* sums;     // max(qkv.K, out.K) / 32
};

struct Qwen4LinearAttentionSeqScratch {
    float* qkv;      // T * qkv.N
    float* convolved;// T * qkv.N
    float* z;        // T * out.K
    float* alpha;    // T * value_heads
    float* beta;     // T * value_heads
    __half* mixed_h; // T * out.K
};

// Both states start at zero for a fresh sequence. The convolution state has
// qkv.N * 3 floats and the recurrent state has value_heads * 128 * 128 floats.
void qwen4_linear_attention(const Qwen4LinearAttentionWeights& weights,
                            const Qwen4LinearAttentionScratch& scratch,
                            const float* input, float* output, float* conv_state, float* recurrent_state,
                            int key_heads, int value_heads, float eps, cudaStream_t stream);

// Paired T=2 variant: single weight read across both tokens, snapshotting conv_state/recurrent_state after t=0.
void qwen4_linear_attention_pair(const Qwen4LinearAttentionWeights& weights,
                                 const Qwen4LinearAttentionScratch& scratch,
                                 const float* input, float* output, float* conv_state, float* recurrent_state,
                                 float* snap_conv, float* snap_rec,
                                 int key_heads, int value_heads, float eps, cudaStream_t stream);

void qwen4_linear_attention_seq(LinearPrefill& lp,
                                const Qwen4LinearAttentionWeights& weights,
                                const Qwen4LinearAttentionSeqScratch& scratch,
                                const __half* input_h, float* output,
                                float* conv_state, float* recurrent_state,
                                int T, int key_heads, int value_heads, float eps, cudaStream_t stream);

} // namespace qv::cuda
