#pragma once

#include "../kernels/gemv.h"
#include "../kernels/linear_prefill.h"

namespace qv::cuda {

struct Qwen4GatedResidualWeights {
    const float* norm_scale; // precomputed 1 + checkpoint weight
    QMat down;
    QMat up;
    const float* inject; // row-major [streams, streams * hidden], or nullptr for final mixer
};

struct Qwen4GatedResidualScratch {
    float* normalized; // streams * hidden
    float* lowrank;    // down.N
    float* mix_logits; // streams * hidden
    float* sums;       // streams * hidden / 32
};

struct Qwen4GatedResidualSeqScratch {
    float* normalized;   // T * streams * hidden
    __half* normalized_h;// T * streams * hidden
    float* lowrank;      // T * down.N
    __half* lowrank_h;   // T * down.N
    float* mix_logits;   // T * streams * hidden
};

// Output and scratch must be distinct from input. If weights.inject is set,
// injection must point to a device buffer with one float per stream.
void qwen4_mix_residual(const Qwen4GatedResidualWeights& weights,
                        const Qwen4GatedResidualScratch& scratch,
                        const float* input, float* mixed, float* injection,
                        int streams, int hidden, float eps, cudaStream_t stream);

// Paired T=2 variant (tmp holds 2x token buffers back-to-back).
void qwen4_mix_residual_pair(const Qwen4GatedResidualWeights& weights,
                             const Qwen4GatedResidualScratch& scratch,
                             const float* input, float* mixed, float* injection,
                             int streams, int hidden, float eps, cudaStream_t stream);

// Fused T=2 residual injection (from branch_output * in_injection) followed by residual mix.
void qwen4_inject_and_mix_residual_pair(const Qwen4GatedResidualWeights& weights,
                                         const Qwen4GatedResidualScratch& scratch,
                                         float* residual, const float* branch_output,
                                         const float* in_injection, float* mixed, float* out_injection,
                                         int streams, int hidden, float eps, cudaStream_t stream);

// Add a sublayer's output to each residual stream using its injection gate.
void qwen4_inject_residual(float* residual, const float* output, const float* injection,
                           int streams, int hidden, cudaStream_t stream);

void qwen4_mix_residual_seq(LinearPrefill& lp,
                            const Qwen4GatedResidualWeights& weights,
                            const Qwen4GatedResidualSeqScratch& scratch,
                            const float* input, float* mixed, __half* mixed_h,
                            float* injection, int T, int streams, int hidden,
                            float eps, cudaStream_t stream);

void qwen4_inject_residual_seq(float* residual, const float* output, const float* injection,
                               int T, int streams, int hidden, cudaStream_t stream);

} // namespace qv::cuda
