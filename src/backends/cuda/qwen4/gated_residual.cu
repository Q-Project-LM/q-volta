#include "gated_residual.h"
#include "../kernels/elementwise.h"

#include <stdexcept>

namespace qv::cuda {
namespace {

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float clamp_h(float x) {
    return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

__global__ void scale_silu_xsum32(float* values, float* sums, int n, int streams) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = values[i] / streams;
    const float v = x * sigmoid(x);
    values[i] = v;
    const float sm = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sums[i >> 5] = sm;
}

__global__ void rmsnorm_streams_xsum(const float* input, const float* scale,
                                     float* out, float* sums,
                                     int streams, int hidden, float eps) {
    __shared__ float reduction[32];
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const size_t s_off = size_t(s) * hidden;
    const size_t offset = (size_t(t) * streams + s) * hidden;
    const float* x = input + offset;
    float ss = 0.0f;
    if ((hidden & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int n4 = hidden >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            const float v = x[i];
            ss += v * v;
        }
    }
    const float r = rsqrtf(block_sum(ss, reduction) / hidden + eps);
    float* yf = out + offset;
    float* sf = sums + (offset >> 5);
    const int n_chunks = hidden >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    for (int c = wid; c < n_chunks; c += n_warps) {
        const int i = (c << 5) + lane;
        const float v = x[i] * r * scale[s_off + i];
        yf[i] = v;
        const float sm = warp_sum(v);
        if (lane == 0) sf[c] = sm;
    }
}

__global__ void inject_rmsnorm_streams_xsum(float* residual, const float* output,
                                            const float* injection, const float* scale,
                                            float* out, float* sums,
                                            int streams, int hidden, float eps) {
    __shared__ float reduction[32];
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const size_t s_off = size_t(s) * hidden;
    const size_t offset = (size_t(t) * streams + s) * hidden;
    const float inj = injection[size_t(t) * streams + s];
    float* res = residual + offset;
    const float* br = output + size_t(t) * hidden;
    float ss = 0.0f;
    if ((hidden & 3) == 0) {
        float4* res4 = reinterpret_cast<float4*>(res);
        const float4* br4 = reinterpret_cast<const float4*>(br);
        const int n4 = hidden >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 r = res4[i];
            const float4 o = br4[i];
            r.x += o.x * inj;
            r.y += o.y * inj;
            r.z += o.z * inj;
            r.w += o.w * inj;
            res4[i] = r;
            ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
    } else {
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            const float r = res[i] + br[i] * inj;
            res[i] = r;
            ss += r * r;
        }
    }
    const float inv_rms = rsqrtf(block_sum(ss, reduction) / hidden + eps);
    float* yf = out + offset;
    float* sf = sums + (offset >> 5);
    const int n_chunks = hidden >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    for (int c = wid; c < n_chunks; c += n_warps) {
        const int i = (c << 5) + lane;
        const float v = res[i] * inv_rms * scale[s_off + i];
        yf[i] = v;
        const float sm = warp_sum(v);
        if (lane == 0) sf[c] = sm;
    }
}

__global__ void injection_gates_seq(const float* weights, const float* normalized, float* gates,
                                    int streams, int features) {
    __shared__ float reduction[32];
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const float* row = weights + size_t(s) * features;
    const float* x = normalized + size_t(t) * features;
    float sum = 0.0f;
    if ((features & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int n4 = features >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 a = row4[i];
            const float4 b = x4[i];
            sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (int i = threadIdx.x; i < features; i += blockDim.x) {
            sum += row[i] * x[i];
        }
    }
    const float dot = block_sum(sum, reduction);
    if (threadIdx.x == 0) {
        gates[size_t(t) * streams + s] = 2.0f * sigmoid(dot / streams);
    }
}

__global__ void injection_gates_pair(const float* __restrict__ weights, const float* __restrict__ normalized,
                                     float* __restrict__ gates, int streams, int features) {
    __shared__ float reduction[32];
    const int s = blockIdx.x;
    const float* row = weights + size_t(s) * features;
    const float* x0 = normalized;
    const float* x1 = normalized + features;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    if ((features & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const float4* x04 = reinterpret_cast<const float4*>(x0);
        const float4* x14 = reinterpret_cast<const float4*>(x1);
        const int n4 = features >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 a = row4[i];
            const float4 b0 = x04[i];
            const float4 b1 = x14[i];
            sum0 += a.x * b0.x + a.y * b0.y + a.z * b0.z + a.w * b0.w;
            sum1 += a.x * b1.x + a.y * b1.y + a.z * b1.z + a.w * b1.w;
        }
    } else {
        for (int i = threadIdx.x; i < features; i += blockDim.x) {
            const float a = row[i];
            sum0 += a * x0[i];
            sum1 += a * x1[i];
        }
    }
    const float dot0 = block_sum(sum0, reduction);
    const float dot1 = block_sum(sum1, reduction);
    if (threadIdx.x == 0) {
        gates[s] = 2.0f * sigmoid(dot0 / streams);
        gates[streams + s] = 2.0f * sigmoid(dot1 / streams);
    }
}

__global__ void scale_silu(float* values, int n, int streams) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = values[i] / streams;
        values[i] = x * sigmoid(x);
    }
}

__global__ void scale_silu_f16(const float* values, __half* out_h, int n, int streams) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = values[i] / streams;
        out_h[i] = __float2half_rn(clamp_h(x * sigmoid(x)));
    }
}

__global__ void rmsnorm_streams_seq(const float* input, const float* scale,
                                    float* out_f, __half* out_h,
                                    int streams, int hidden, float eps) {
    __shared__ float reduction[32];
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int s_off = s * hidden;
    const size_t offset = (size_t(t) * streams + s) * hidden;
    const float* x = input + offset;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = x[i];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, reduction) / hidden + eps);
    float* yf = out_f + offset;
    __half* yh = out_h + offset;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = x[i] * inv * scale[s_off + i];
        yf[i] = v;
        yh[i] = __float2half_rn(clamp_h(v));
    }
}

__global__ void mix_streams(const float* normalized, const float* logits, float* mixed,
                             int streams, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        float sum = 0.0f;
        for (int j = 0; j < streams; ++j) {
            const int index = j * hidden + i;
            sum += sigmoid(logits[index]) * normalized[index];
        }
        mixed[i] = sum / streams;
    }
}

__global__ void mix_streams_seq(const float* normalized, const float* logits,
                                float* mixed, __half* mixed_h,
                                int streams, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= hidden) return;
    const size_t base = size_t(t) * streams * hidden;
    float sum = 0.0f;
    for (int j = 0; j < streams; ++j) {
        const size_t index = base + size_t(j) * hidden + i;
        sum += sigmoid(logits[index]) * normalized[index];
    }
    const float y = sum / streams;
    if (mixed) mixed[size_t(t) * hidden + i] = y;
    if (mixed_h) mixed_h[size_t(t) * hidden + i] = __float2half_rn(clamp_h(y));
}

__global__ void apply_inject_gate(float* gates, int n, int streams) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        gates[i] = 2.0f * sigmoid(gates[i] / streams);
    }
}

__global__ void inject_output(float* residual, const float* output, const float* injection,
                              int features, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < features) {
        residual[i] += output[i % hidden] * injection[i / hidden];
    }
}

__global__ void inject_output_seq(float* residual, const float* output, const float* injection,
                                  int features, int streams, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i < features) {
        residual[size_t(t) * features + i] +=
            output[size_t(t) * hidden + (i % hidden)] * injection[size_t(t) * streams + (i / hidden)];
    }
}

} // namespace

void qwen4_mix_residual(const Qwen4GatedResidualWeights& w, const Qwen4GatedResidualScratch& tmp,
                        const float* input, float* mixed, float* injection,
                        int streams, int hidden, float eps, cudaStream_t stream) {
    constexpr int threads = 256;
    const int features = streams * hidden;
    if ((hidden & 31) == 0) {
        rmsnorm_streams_xsum<<<dim3(streams, 1), threads, 0, stream>>>(
            input, w.norm_scale, tmp.normalized, tmp.sums, streams, hidden, eps);
    } else {
        for (int i = 0; i < streams; ++i) {
            const int offset = i * hidden;
            rmsnorm(input + offset, w.norm_scale + offset, tmp.normalized + offset,
                    tmp.sums + offset / 32, hidden, eps, stream);
        }
    }
    gemv_q(w.down, tmp.normalized, tmp.sums, tmp.lowrank, nullptr, stream);
    if ((w.down.N & 31) == 0) {
        scale_silu_xsum32<<<(w.down.N + threads - 1) / threads, threads, 0, stream>>>(
            tmp.lowrank, tmp.sums, w.down.N, streams);
    } else {
        scale_silu<<<(w.down.N + threads - 1) / threads, threads, 0, stream>>>(tmp.lowrank, w.down.N, streams);
        xsum32(tmp.lowrank, tmp.sums, w.down.N, stream);
    }
    gemv_q(w.up, tmp.lowrank, tmp.sums, tmp.mix_logits, nullptr, stream);
    mix_streams<<<(hidden + threads - 1) / threads, threads, 0, stream>>>(
        tmp.normalized, tmp.mix_logits, mixed, streams, hidden);
    if (w.inject && injection) {
        injection_gates_seq<<<dim3(streams, 1), threads, 0, stream>>>(
            w.inject, tmp.normalized, injection, streams, features);
    }
}

static void finish_mix_residual_pair(const Qwen4GatedResidualWeights& w, const Qwen4GatedResidualScratch& tmp,
                                     float* mixed, float* injection, int streams, int hidden, cudaStream_t stream) {
    constexpr int threads = 256;
    const int features = streams * hidden;
    gemv_q_pair(w.down, tmp.normalized, tmp.sums, tmp.lowrank,
                tmp.normalized + features, tmp.sums + features / 32, tmp.lowrank + w.down.N, stream);
    if ((w.down.N & 31) == 0) {
        scale_silu_xsum32<<<(2 * w.down.N + threads - 1) / threads, threads, 0, stream>>>(
            tmp.lowrank, tmp.sums, 2 * w.down.N, streams);
    } else {
        scale_silu<<<(2 * w.down.N + threads - 1) / threads, threads, 0, stream>>>(tmp.lowrank, 2 * w.down.N, streams);
        xsum32(tmp.lowrank, tmp.sums, 2 * w.down.N, stream);
    }
    gemv_q_pair(w.up, tmp.lowrank, tmp.sums, tmp.mix_logits,
                tmp.lowrank + w.down.N, tmp.sums + w.down.N / 32, tmp.mix_logits + features, stream);
    mix_streams_seq<<<dim3((hidden + threads - 1) / threads, 2), threads, 0, stream>>>(
        tmp.normalized, tmp.mix_logits, mixed, nullptr, streams, hidden);
    if (w.inject && injection) {
        injection_gates_pair<<<streams, threads, 0, stream>>>(
            w.inject, tmp.normalized, injection, streams, features);
    }
}

void qwen4_mix_residual_pair(const Qwen4GatedResidualWeights& w, const Qwen4GatedResidualScratch& tmp,
                             const float* input, float* mixed, float* injection,
                             int streams, int hidden, float eps, cudaStream_t stream) {
    constexpr int threads = 256;
    const int features = streams * hidden;
    if ((hidden & 31) == 0) {
        rmsnorm_streams_xsum<<<dim3(streams, 2), threads, 0, stream>>>(
            input, w.norm_scale, tmp.normalized, tmp.sums, streams, hidden, eps);
    } else {
        for (int t = 0; t < 2; ++t) {
            for (int i = 0; i < streams; ++i) {
                const int off = t * features + i * hidden;
                rmsnorm(input + off, w.norm_scale + i * hidden, tmp.normalized + off,
                        tmp.sums + off / 32, hidden, eps, stream);
            }
        }
    }
    finish_mix_residual_pair(w, tmp, mixed, injection, streams, hidden, stream);
}

void qwen4_inject_and_mix_residual_pair(const Qwen4GatedResidualWeights& w, const Qwen4GatedResidualScratch& tmp,
                                        float* residual, const float* branch_output, const float* in_injection,
                                        float* mixed, float* out_injection,
                                        int streams, int hidden, float eps, cudaStream_t stream) {
    if (!in_injection || (hidden & 31) != 0) {
        if (in_injection) {
            qwen4_inject_residual_seq(residual, branch_output, in_injection, 2, streams, hidden, stream);
        }
        qwen4_mix_residual_pair(w, tmp, residual, mixed, out_injection, streams, hidden, eps, stream);
        return;
    }
    constexpr int threads = 256;
    inject_rmsnorm_streams_xsum<<<dim3(streams, 2), threads, 0, stream>>>(
        residual, branch_output, in_injection, w.norm_scale, tmp.normalized, tmp.sums, streams, hidden, eps);
    finish_mix_residual_pair(w, tmp, mixed, out_injection, streams, hidden, stream);
}

void qwen4_inject_residual(float* residual, const float* output, const float* injection,
                           int streams, int hidden, cudaStream_t stream) {
    constexpr int threads = 256;
    const int features = streams * hidden;
    inject_output<<<(features + threads - 1) / threads, threads, 0, stream>>>(
        residual, output, injection, features, hidden);
}

void qwen4_mix_residual_seq(LinearPrefill& lp, const Qwen4GatedResidualWeights& w,
                            const Qwen4GatedResidualSeqScratch& tmp,
                            const float* input, float* mixed, __half* mixed_h,
                            float* injection, int T, int streams, int hidden,
                            float eps, cudaStream_t stream) {
    if (T <= 0) return;
    constexpr int threads = 256;
    const int features = streams * hidden;
    rmsnorm_streams_seq<<<dim3(streams, T), threads, 0, stream>>>(
        input, w.norm_scale, tmp.normalized, tmp.normalized_h, streams, hidden, eps);
    linear_seq(lp, w.down, tmp.normalized_h, T, tmp.lowrank, stream);
    const int n_low = T * w.down.N;
    scale_silu_f16<<<(n_low + threads - 1) / threads, threads, 0, stream>>>(
        tmp.lowrank, tmp.lowrank_h, n_low, streams);
    linear_seq(lp, w.up, tmp.lowrank_h, T, tmp.mix_logits, stream);
    mix_streams_seq<<<dim3((hidden + threads - 1) / threads, T), threads, 0, stream>>>(
        tmp.normalized, tmp.mix_logits, mixed, mixed_h, streams, hidden);
    if (w.inject) {
        const float one = 1.0f, zero = 0.0f;
        const cublasStatus_t st = cublasSgemm(
            lp.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            streams, T, features,
            &one, w.inject, features,
            tmp.normalized, features,
            &zero, injection, streams);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("cuBLAS sgemm failed in qwen4_mix_residual_seq");
        }
        const int n_gates = T * streams;
        apply_inject_gate<<<(n_gates + threads - 1) / threads, threads, 0, stream>>>(
            injection, n_gates, streams);
    }
}

void qwen4_inject_residual_seq(float* residual, const float* output, const float* injection,
                               int T, int streams, int hidden, cudaStream_t stream) {
    if (T <= 0) return;
    constexpr int threads = 256;
    const int features = streams * hidden;
    inject_output_seq<<<dim3((features + threads - 1) / threads, T), threads, 0, stream>>>(
        residual, output, injection, features, streams, hidden);
}

} // namespace qv::cuda
