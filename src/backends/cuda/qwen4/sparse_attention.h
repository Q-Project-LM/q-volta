#pragma once

#include "../kernels/gemv.h"
#include "../kernels/linear_prefill.h"
#include <cstdint>

namespace qv::cuda {

struct Qwen4SparseConfig {
    int heads, kv_heads, head_dim;
    int index_heads, index_dim, group, budget;
    int rope_dim;
    float rope_theta, eps;
};

struct Qwen4SparseWeights {
    QMat q, k, v, index_qk, out;
    const float* q_scale;  // RMSNorm scale, already 1 + checkpoint weight
    const float* k_scale;
    const float* index_q_scale;
    const float* index_k_scale;
};

enum class Qwen4KvFmt : int32_t {
    Fp16 = 0,  // native __half, 2.0 B/elem
    Int8 = 1,  // asymmetric uint8 [0..255] + half2(scale, min) per 32 channels, 1.125 B/elem
    Int4 = 2,  // asymmetric uint4 [0..15]  + half2(scale, min) per 32 channels, 0.625 B/elem
};

inline size_t qwen4_kv_row_bytes(int kv_width, Qwen4KvFmt fmt) {
    switch (fmt) {
        case Qwen4KvFmt::Fp16: return size_t(kv_width) * sizeof(__half);
        case Qwen4KvFmt::Int8: return size_t(kv_width) + size_t(kv_width / 32) * sizeof(__half2);
        case Qwen4KvFmt::Int4: return size_t(kv_width / 2) + size_t(kv_width / 32) * sizeof(__half2);
    }
    return size_t(kv_width) * sizeof(__half);
}

struct Qwen4SparseState {
    uint8_t* k;            // [capacity, qwen4_kv_row_bytes(kv_heads * head_dim, k_fmt)]
    uint8_t* v;            // [capacity, qwen4_kv_row_bytes(kv_heads * head_dim, v_fmt)]
    __half* index_keys;    // [capacity / group, index_dim]
    float* index_sum;      // [index_dim], overwritten at each group start
    int capacity;
    Qwen4KvFmt k_fmt = Qwen4KvFmt::Fp16;
    Qwen4KvFmt v_fmt = Qwen4KvFmt::Fp16;
    // Optional VRAM L1 KV group cache (dequantized fp16 rows, collision-free Clock/2-Chance LRU).
    __half* l1_k = nullptr;            // [(l1_cap_groups * group + group - 1) * kv_width]
    __half* l1_v = nullptr;            // [(l1_cap_groups * group + group - 1) * kv_width]
    int* l1_group_slot = nullptr;      // [l1_max_groups], -1 when absent
    int* l1_slot_group = nullptr;      // [l1_cap_groups], -1 when free
    uint32_t* l1_slot_stamp = nullptr; // [l1_cap_groups], last-use step
    uint32_t* l1_meta = nullptr;       // [2]: [0]=clock_hand, [1]=step_counter
    int l1_cap_groups = 0;
    int l1_max_groups = 0;
};

struct Qwen4SparseScratch {
    float *q, *k, *v, *index_qk;  // projection outputs
    float* q_norm;              // heads * head_dim
    float* index_q_norm;        // index_heads * index_dim
    int* selected;              // budget + group - 1
    float* logits;              // heads * (budget + group - 1)
    float* mixed;               // heads * head_dim
    float* sums;                // max(q.K, out.K) / 32
    __half* gathered_k = nullptr;  // [budget + group - 1, kv_heads * head_dim]
    __half* gathered_v = nullptr;
    uint64_t* group_ranks = nullptr;
    uint64_t* sorted_group_ranks = nullptr;
    void* sort_workspace = nullptr;
    size_t sort_workspace_bytes = 0;
    // Optional pair KV-gather deduplication buffers (allocated when MTP + gathered KV are enabled).
    int* group_slot = nullptr;     // [max_groups], -1 when idle
    int* t1_gather_idx = nullptr;  // [budget + group - 1]
    int* miss_src_ids = nullptr;   // [budget + group - 1]
    int* miss_dst_ids = nullptr;   // [budget + group - 1]
    int* miss_count = nullptr;     // [1]
    unsigned long long* l1_stats = nullptr; // optional [2]: [0]=hit_groups, [1]=miss_groups
    int gathered_capacity = 0;     // capacity of gathered_k/v in token rows
    int max_groups = 0;
    float* flash_o = nullptr;      // [heads * flash_max_splits * head_dim]
    float* flash_m = nullptr;      // [heads * flash_max_splits]
    float* flash_l = nullptr;      // [heads * flash_max_splits]
    int flash_max_splits = 0;
};

struct Qwen4SparseSeqScratch {
    float* q;        // T * 2 * heads * head_dim
    float* k;        // T * kv_heads * head_dim
    float* v;        // T * kv_heads * head_dim
    float* index_qk; // T * (index_heads + 1) * index_dim
    float* q_norm;   // T * heads * head_dim
    __half* mixed_h; // T * heads * head_dim
};

struct Qwen4SparseSubProf {
    cudaEvent_t e_proj_in = nullptr;
    cudaEvent_t e_idx0 = nullptr;
    cudaEvent_t e_gather0 = nullptr;
    cudaEvent_t e_attn0 = nullptr;
    cudaEvent_t e_idx1 = nullptr;
    cudaEvent_t e_gather1 = nullptr;
    cudaEvent_t e_attn1 = nullptr;
};

size_t qwen4_sparse_sort_workspace_size(int groups);
void qwen4_sparse_invalidate_l1(const Qwen4SparseState& state, cudaStream_t stream);

// The cache is written at pos. Callers provide contiguous positions per sequence.
void qwen4_sparse_attention(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                            const Qwen4SparseState& state, const Qwen4SparseScratch& tmp,
                            const float* input, float* output, int pos,
                            cudaStream_t stream,
                            bool cache_only = false, int rope_offset = 0);

void qwen4_sparse_attention_seq(LinearPrefill& lp, const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                                const Qwen4SparseState& state, const Qwen4SparseScratch& single_tmp,
                                const Qwen4SparseSeqScratch& tmp, const __half* input_h, float* output,
                                int pos0, int T, cudaStream_t stream,
                                bool cache_only = false, int rope_offset = 0);

// Paired T=2 variant (single weight pass, snapshotting index_sum after t=0).
void qwen4_sparse_attention_pair(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                                 const Qwen4SparseState& state, const Qwen4SparseScratch& single_tmp,
                                 const Qwen4SparseScratch& pair_tmp, const float* input, float* output,
                                 float* snap_index_sum, int pos0, cudaStream_t stream,
                                 int rope_offset = 0, const Qwen4SparseSubProf* sub_prof = nullptr);

// Split entry points for segmented CUDA Graph capture of qwen4_sparse_attention_pair:
// proj_in (Q/K/V/idx_qk projections) and proj_out (out projection) are static-shape;
// core runs position-dependent KV/index/sort/flash-attn dynamically outside graphs.
void qwen4_sparse_attention_pair_proj_in(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                                         const Qwen4SparseScratch& pair_tmp, const float* input, cudaStream_t stream);
void qwen4_sparse_attention_pair_core(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                                      const Qwen4SparseState& state, const Qwen4SparseScratch& single_tmp,
                                      const Qwen4SparseScratch& pair_tmp, float* snap_index_sum,
                                      int pos0, cudaStream_t stream, int rope_offset = 0,
                                      const Qwen4SparseSubProf* sub_prof = nullptr);
void qwen4_sparse_attention_pair_proj_out(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                                          const Qwen4SparseScratch& pair_tmp, float* output, cudaStream_t stream);

} // namespace qv::cuda
