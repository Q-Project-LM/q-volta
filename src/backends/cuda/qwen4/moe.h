#pragma once

#include "../kernels/gemv.h"
#include "../kernels/linear_prefill.h"
#include <span>

namespace qv::cuda {

struct Qwen4MoeWeights {
    const float* router;      // [experts, hidden]
    const float* shared_gate; // [1, hidden]
    QMat expert_gate_up;      // first expert of a tightly packed stack; gate precedes up
    QMat expert_down;         // first expert of a tightly packed stack
    QMat shared_gate_proj;
    QMat shared_up_proj;
    QMat shared_down_proj;
    // Optional pinned host pointers for offloaded stacked expert weights (null when resident in VRAM).
    const uint32_t* host_gate_up_q = nullptr;
    const __half2* host_gate_up_sm = nullptr;
    const uint32_t* host_down_q = nullptr;
    const __half2* host_down_sm = nullptr;
};

struct Qwen4MoeDma {
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t copy_done[2] = {nullptr, nullptr};
    cudaEvent_t compute_done[2] = {nullptr, nullptr};
    uint32_t* gate_up_q[2] = {nullptr, nullptr};
    __half2* gate_up_sm[2] = {nullptr, nullptr};
    uint32_t* down_q[2] = {nullptr, nullptr};
    __half2* down_sm[2] = {nullptr, nullptr};
    size_t gate_up_q_bytes = 0;
    size_t gate_up_sm_bytes = 0;
    size_t down_q_bytes = 0;
    size_t down_sm_bytes = 0;
};

struct Qwen4MoeGpuRoute {
    int max_tasks = 0;            // >= topk (T=1) or 2*topk (T=2)
    int* task_exp = nullptr;      // [max_tasks]
    int* task_mode = nullptr;     // [max_tasks] (0=t0, 1=t1, 2=pair)
    int* pair_tasks = nullptr;    // [topk] task indices with mode == 2 (-1 padded)
    int* single_tasks = nullptr;  // [max_tasks] task indices with mode == 0 or 1 (-1 padded)
    float* task_w0 = nullptr;     // [max_tasks]
    float* task_w1 = nullptr;     // [max_tasks]
    float* shared_scale = nullptr;// [2]
    float* gu0 = nullptr;         // [max_tasks * 2 * inter]
    float* gu1 = nullptr;         // [max_tasks * 2 * inter] (null for T=1 only)
    float* act0 = nullptr;        // [max_tasks * inter]
    float* act1 = nullptr;        // [max_tasks * inter] (null for T=1 only)
    float* as0 = nullptr;         // [max_tasks * (inter / 32)]
    float* as1 = nullptr;         // [max_tasks * (inter / 32)] (null for T=1 only)
    float* dn0 = nullptr;         // [max_tasks * hidden]
    float* dn1 = nullptr;         // [max_tasks * hidden] (null for T=1 only)
    float* shared_dn = nullptr;   // [2 * hidden]
};

struct Qwen4MoeSubProf {
    cudaEvent_t e_route = nullptr;
    cudaEvent_t e_exp = nullptr;
};

struct Qwen4MoeScratch {
    float* logits;     // experts + 1
    float* gate_up;    // 2 * max(expert_width, shared_width)
    float* activated;  // max(expert_width, shared_width)
    float* down;       // hidden
    float* input_sums; // hidden / 32
    float* act_sums;   // max(expert_width, shared_width) / 32
    Qwen4MoeDma* dma = nullptr;
    Qwen4MoeGpuRoute* gpu = nullptr;
};

struct Qwen4MoeSeqScratch {
    float* logits = nullptr;        // T * (experts + 1)
    __half* x_e = nullptr;          // T * hidden
    float* gate_up = nullptr;       // T * 2 * max(inter, shared_width)
    __half* act_h = nullptr;        // T * max(inter, shared_width)
    float* down = nullptr;          // T * hidden
    int* tok_ids = nullptr;         // T * topk
    float* tok_wts = nullptr;       // T * topk
    float* shared_wts = nullptr;    // T
    float* host_logits = nullptr;   // pinned T * (experts + 1)
    int* host_tok_ids = nullptr;    // pinned T * topk
    float* host_tok_wts = nullptr;  // pinned T * topk
    float* host_shared_wts = nullptr; // pinned T
};

struct Qwen4ExpertRoute {
    int expert;
    float weight;
};

// Route is returned in descending score order, with smaller IDs breaking ties.
void qwen4_select_experts(std::span<const float> logits,
                          std::span<Qwen4ExpertRoute> route, bool normalize_topk);

// One token. Workspaces are private to the calling sequence. The router is
// copied to the host before dispatching individual quantized expert GEMVs.
void qwen4_moe(const Qwen4MoeWeights& w, const Qwen4MoeScratch& tmp,
               const float* input, float* output, std::span<float> host_logits,
               std::span<Qwen4ExpertRoute> routes, bool normalize_topk, cudaStream_t stream);

// Paired T=2 variant: overlaps common experts and shared expert in a single weight pass.
void qwen4_moe_pair(const Qwen4MoeWeights& w, const Qwen4MoeScratch& tmp,
                    const float* input, float* output, std::span<float> host_logits_pair,
                    std::span<Qwen4ExpertRoute> routes0, std::span<Qwen4ExpertRoute> routes1,
                    bool normalize_topk, cudaStream_t stream,
                    const Qwen4MoeSubProf* sub_prof = nullptr);

void qwen4_moe_seq(LinearPrefill& lp, const Qwen4MoeWeights& w,
                   const Qwen4MoeSeqScratch& tmp,
                   const float* input_f32, const __half* input_h, float* output,
                   int T, int experts, int topk, bool normalize_topk, cudaStream_t stream);

} // namespace qv::cuda
