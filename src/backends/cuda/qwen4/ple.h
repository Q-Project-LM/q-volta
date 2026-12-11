#pragma once

#include "../kernels/gemv.h"
#include "../kernels/linear_prefill.h"
#include "qv/qwen4_ngram.h"

#include <cstdint>

namespace qv::cuda {

struct Qwen4PleWeights {
    QMat key, value;
    const float* key_scale;   // RMSNorm scale, already 1 + checkpoint weight
    const float* query_scale;
    const float* conv_scale;
    const float* conv_kernel; // [streams * hidden, taps], oldest tap first
    int taps, dilation;
};

struct Qwen4PleScratch {
    uint32_t* row_codes; // one packed row, up to row_width bytes
    __half2* row_meta;    // one row, up to row_width / 64 entries
    const int* zero;      // device scalar with value zero, for one-row embedding lookup
    float* embedding;    // key.K
    float* sums;         // key.K / 32
    float* key;          // streams * hidden
    float* key_norm;     // streams * hidden
    float* query;        // streams * hidden
    float* value;        // hidden
    float* gated;        // streams * hidden
    float* normalized;   // streams * hidden
    uint8_t* host_codes = nullptr;
    uint8_t* host_meta = nullptr;
    size_t codes_stride = 0;
    size_t meta_stride = 0;
    uint32_t* dev_codes = nullptr;
    __half2* dev_meta = nullptr;
    cudaEvent_t upload_done = nullptr;
};

struct Qwen4PleSeqScratch {
    uint8_t* host_codes = nullptr;
    uint8_t* host_meta = nullptr;
    size_t codes_capacity = 0;
    size_t meta_capacity = 0;
    uint32_t* dev_codes = nullptr;
    __half2* dev_meta = nullptr;
    __half* embedding_h = nullptr; // T * key.K
    float* buf_a = nullptr;        // T * streams * hidden
    float* buf_b = nullptr;        // T * streams * hidden
    float* value = nullptr;        // T * hidden
    uint32_t* row_codes = nullptr; // fallback for heterogeneous chunks
    __half2* row_meta = nullptr;
    const int* zero = nullptr;
    float* row_embedding = nullptr;
};

// Adds a token's PLE contribution to residual in place. Use consecutive positions
// starting at zero. History has (taps - 1) * dilation token rows per sequence.
void qwen4_ple(const Qwen4PleWeights& w, const Qwen4PleScratch& tmp,
               const Qwen4NgramTable& table, std::span<const int64_t> rows,
               float* residual, float* history, int streams, int hidden,
               int pos, float eps, cudaStream_t stream);

void qwen4_ple_pair(const Qwen4PleWeights& w, const Qwen4PleScratch& tmp,
                    const Qwen4NgramTable& table, std::span<const int64_t> rows0,
                    std::span<const int64_t> rows1, float* residual, float* history,
                    float* snap_history, int streams, int hidden,
                    int pos0, float eps, cudaStream_t stream);

void qwen4_ple_seq(LinearPrefill& lp, const Qwen4PleWeights& w,
                   const Qwen4PleSeqScratch& tmp,
                   const Qwen4NgramTable& table, std::span<const int64_t> rows,
                   float* residual, float* history, int T, int streams, int hidden,
                   int pos0, float eps, cudaStream_t stream);

} // namespace qv::cuda
