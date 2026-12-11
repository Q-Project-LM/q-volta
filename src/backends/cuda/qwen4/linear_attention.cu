#include "linear_attention.h"
#include "../recurrent/gdn.h"
#include "../recurrent/gdn_seq.h"

#include <stdexcept>

namespace qv::cuda {

void qwen4_linear_attention(const Qwen4LinearAttentionWeights& w,
                            const Qwen4LinearAttentionScratch& tmp,
                            const float* input, float* output, float* conv_state, float* recurrent_state,
                            int key_heads, int value_heads, float eps, cudaStream_t stream) {
    constexpr int head_dim = 128;
    const int value_width = value_heads * head_dim;
    if (key_heads <= 0 || value_heads <= 0 || value_heads % key_heads != 0 ||
        w.qkv.N != (2 * key_heads + value_heads) * head_dim ||
        w.z.N != value_width || w.out.K != value_width ||
        w.alpha.N != value_heads || w.beta.N != value_heads ||
        w.z.K != w.qkv.K || w.alpha.K != w.qkv.K || w.beta.K != w.qkv.K) {
        throw std::invalid_argument("invalid Qwen4 linear attention dimensions");
    }

    xsum32(input, tmp.sums, w.qkv.K, stream);
    gemv_q(w.qkv, input, tmp.sums, tmp.qkv, nullptr, stream);
    gemv_q(w.z, input, tmp.sums, tmp.z, nullptr, stream);
    gemv_f16_dual(w.alpha, w.beta, input, tmp.alpha, tmp.beta, stream);
    conv_step(tmp.qkv, w.conv, conv_state, tmp.convolved, w.qkv.N, stream);

    GdnStepArgs args{tmp.convolved, tmp.alpha, tmp.beta, w.a_neg, w.dt_bias, tmp.z, w.norm,
                     recurrent_state, tmp.mixed, key_heads, value_heads, head_dim, head_dim, eps, {}};
    args.sigmoid_gate = true;
    gdn_step(args, stream);
    xsum32(tmp.mixed, tmp.sums, value_width, stream);
    gemv_q(w.out, tmp.mixed, tmp.sums, output, nullptr, stream);
}

void qwen4_linear_attention_pair(const Qwen4LinearAttentionWeights& w,
                                 const Qwen4LinearAttentionScratch& tmp,
                                 const float* input, float* output, float* conv_state, float* recurrent_state,
                                 float* snap_conv, float* snap_rec,
                                 int key_heads, int value_heads, float eps, cudaStream_t stream) {
    constexpr int head_dim = 128;
    const int hidden = w.qkv.K;
    const int value_width = value_heads * head_dim;
    if (key_heads <= 0 || value_heads <= 0 || value_heads % key_heads != 0 ||
        w.qkv.N != (2 * key_heads + value_heads) * head_dim ||
        w.z.N != value_width || w.out.K != value_width ||
        w.alpha.N != value_heads || w.beta.N != value_heads ||
        w.z.K != hidden || w.alpha.K != hidden || w.beta.K != hidden) {
        throw std::invalid_argument("invalid Qwen4 linear attention pair dimensions");
    }

    xsum32(input, tmp.sums, 2 * hidden, stream);
    gemv_q_pair_dual(w.qkv, w.z, input, tmp.sums, tmp.qkv, tmp.z,
                     input + hidden, tmp.sums + hidden / 32, tmp.qkv + w.qkv.N, tmp.z + value_width, stream);
    gemv_f16_dual(w.alpha, w.beta, input, tmp.alpha, tmp.beta, stream, 2);

    // Tokens 0 & 1 fused in registers (snapshot after t=0 written to snap_conv / snap_rec)
    conv_step_multi(tmp.qkv, w.conv, conv_state, tmp.convolved, w.qkv.N, 2, snap_conv, 0, stream);
    GdnStepArgs args{tmp.convolved, tmp.alpha, tmp.beta, w.a_neg, w.dt_bias, tmp.z, w.norm,
                     recurrent_state, tmp.mixed, key_heads, value_heads, head_dim, head_dim, eps, {},
                     snap_rec, 2, 0, w.qkv.N, value_width, true};
    gdn_step(args, stream);

    xsum32(tmp.mixed, tmp.sums, 2 * value_width, stream);
    gemv_q_pair(w.out, tmp.mixed, tmp.sums, output,
                tmp.mixed + value_width, tmp.sums + value_width / 32, output + hidden, stream);
}

void qwen4_linear_attention_seq(LinearPrefill& lp,
                                const Qwen4LinearAttentionWeights& w,
                                const Qwen4LinearAttentionSeqScratch& tmp,
                                const __half* input_h, float* output,
                                float* conv_state, float* recurrent_state,
                                int T, int key_heads, int value_heads, float eps, cudaStream_t stream) {
    if (T <= 0) return;
    constexpr int head_dim = 128;
    const int value_width = value_heads * head_dim;
    if (key_heads <= 0 || value_heads <= 0 || value_heads % key_heads != 0 ||
        w.qkv.N != (2 * key_heads + value_heads) * head_dim ||
        w.z.N != value_width || w.out.K != value_width ||
        w.alpha.N != value_heads || w.beta.N != value_heads ||
        w.z.K != w.qkv.K || w.alpha.K != w.qkv.K || w.beta.K != w.qkv.K) {
        throw std::invalid_argument("invalid Qwen4 linear attention dimensions");
    }

    linear_seq(lp, w.qkv, input_h, T, tmp.qkv, stream);
    linear_seq(lp, w.z, input_h, T, tmp.z, stream);
    linear_seq_dense(lp, w.alpha, input_h, T, tmp.alpha, stream);
    linear_seq_dense(lp, w.beta, input_h, T, tmp.beta, stream);
    conv_seq(tmp.qkv, w.conv, conv_state, tmp.convolved, w.qkv.N, T, stream);

    GdnSeqArgs args{};
    args.conv_out = tmp.convolved;
    args.alpha = tmp.alpha;
    args.beta_logit = tmp.beta;
    args.A_neg = w.a_neg;
    args.dt_bias = w.dt_bias;
    args.z = tmp.z;
    args.norm_w = w.norm;
    args.state = recurrent_state;
    args.out_h = tmp.mixed_h;
    args.out_f = nullptr;
    args.n_k_heads = key_heads;
    args.n_v_heads = value_heads;
    args.dk = head_dim;
    args.dv = head_dim;
    args.T = T;
    args.eps = eps;
    args.sigmoid_gate = true;
    gdn_seq(args, stream);

    linear_seq(lp, w.out, tmp.mixed_h, T, output, stream);
}

} // namespace qv::cuda
