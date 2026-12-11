#include "ple.h"
#include "../kernels/elementwise.h"

#include <cstring>
#include <stdexcept>

namespace qv::cuda {
namespace {

template <bool TO_HALF>
__global__ void dequant_ple_kernel(const uint32_t* __restrict__ codes,
                                   const __half2* __restrict__ meta,
                                   void* __restrict__ out_raw,
                                   int width, int bits, int gshift) {
    const int row = blockIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= width) return;
    const int C = width >> 5, G = width >> gshift, GS = gshift - 5;
    const int c = k >> 5, i = k & 31;
    const uint32_t* w = codes + ((size_t)row * C + c) * bits;
    uint32_t q;
    switch (bits) {
        case 2: q = (w[i & 1] >> (2 * (i >> 1))) & 3u; break;
        case 3: q = ((w[i & 1] >> (2 * (i >> 1))) & 3u) | (((w[2] >> i) & 1u) << 2); break;
        case 4: q = (w[i & 3] >> (4 * (i >> 2))) & 15u; break;
        case 5: q = ((w[i & 3] >> (4 * (i >> 2))) & 15u) | (((w[4] >> i) & 1u) << 4); break;
        case 6: q = ((w[i & 3] >> (4 * (i >> 2))) & 15u) | (((w[4 + (i & 1)] >> (2 * (i >> 1))) & 3u) << 4); break;
        default: q = ((w[i & 3] >> (4 * (i >> 2))) & 15u) | (((w[4 + (i & 3)] >> (4 * (i >> 2))) & 15u) << 4);
    }
    const float2 sm = __half22float2(meta[(size_t)row * G + (c >> GS)]);
    const float val = sm.x * (float)q + sm.y;
    const size_t dst = (size_t)row * width + k;
    if constexpr (TO_HALF) {
        reinterpret_cast<__half*>(out_raw)[dst] = __float2half_rn(fminf(fmaxf(val, -65504.0f), 65504.0f));
    } else {
        reinterpret_cast<float*>(out_raw)[dst] = val;
    }
}

__global__ void float_to_half_clamped(const float* __restrict__ in, __half* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(fminf(fmaxf(in[i], -65504.0f), 65504.0f));
}

__global__ void rmsnorm_streams_f32(const float* __restrict__ input, const float* __restrict__ scale,
                                    float* __restrict__ output, int streams, int hidden, float eps) {
    __shared__ float reduction[32];
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const size_t offset = (size_t(t) * streams + s) * hidden;
    const float* x = input + offset;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = x[i];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, reduction) / hidden + eps);
    float* y = output + offset;
    const float* sc = scale + size_t(s) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        y[i] = x[i] * inv * sc[i];
    }
}

__global__ void gate_values(const float* key, const float* query, const float* value,
                            float* gated, int hidden) {
    __shared__ float reduction[32];
    const int offset = blockIdx.x * hidden;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        sum += key[offset + i] * query[offset + i];
    }
    const float dot = block_sum(sum, reduction) * rsqrtf(float(hidden));
    const float transformed = dot == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    const float gate = 1.0f / (1.0f + expf(-transformed));
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        gated[offset + i] = gate * value[i];
    }
}

__global__ void gate_values_seq(const float* key, const float* query, const float* value,
                                float* gated, int streams, int hidden) {
    __shared__ float reduction[32];
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const size_t offset = (size_t(t) * streams + s) * hidden;
    const float* val = value + size_t(t) * hidden;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        sum += key[offset + i] * query[offset + i];
    }
    const float dot = block_sum(sum, reduction) * rsqrtf(float(hidden));
    const float transformed = dot == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    const float gate = 1.0f / (1.0f + expf(-transformed));
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        gated[offset + i] = gate * val[i];
    }
}

__global__ void apply_conv(float* residual, const float* gated, const float* normalized,
                           float* history, const float* kernel, int features,
                           int taps, int dilation, int pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= features) {
        return;
    }
    const int length = (taps - 1) * dilation;
    const float* weights = kernel + size_t(i) * taps;
    float sum = 0.0f;
    for (int tap = 0; tap < taps - 1; ++tap) {
        const int position = pos - (taps - 1 - tap) * dilation;
        if (position >= 0) {
            sum += weights[tap] * history[size_t(position % length) * features + i];
        }
    }
    sum += weights[taps - 1] * normalized[i];
    residual[i] += gated[i] + sum / (1.0f + expf(-sum));
    if (length > 0) {
        history[size_t(pos % length) * features + i] = normalized[i];
    }
}

__global__ void apply_conv_seq(float* residual, const float* gated, const float* normalized,
                               const float* history, const float* kernel, int features,
                               int taps, int dilation, int pos0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= features) return;
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    const int length = (taps - 1) * dilation;
    const float* weights = kernel + size_t(i) * taps;
    float sum = 0.0f;
    for (int tap = 0; tap < taps - 1; ++tap) {
        const int src_pos = pos - (taps - 1 - tap) * dilation;
        if (src_pos >= pos0) {
            sum += weights[tap] * normalized[size_t(src_pos - pos0) * features + i];
        } else if (src_pos >= 0) {
            sum += weights[tap] * history[size_t(src_pos % length) * features + i];
        }
    }
    sum += weights[taps - 1] * normalized[size_t(t) * features + i];
    const size_t out_idx = size_t(t) * features + i;
    residual[out_idx] += gated[out_idx] + sum / (1.0f + expf(-sum));
}

__global__ void update_ple_history_seq(const float* normalized, float* history,
                                       int features, int length, int pos0, int first_pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= features) return;
    const int j = first_pos + blockIdx.y;
    history[size_t(j % length) * features + i] = normalized[size_t(j - pos0) * features + i];
}

} // namespace

void qwen4_ple(const Qwen4PleWeights& w, const Qwen4PleScratch& tmp,
               const Qwen4NgramTable& table, std::span<const int64_t> rows,
               float* residual, float* history, int streams, int hidden,
               int pos, float eps, cudaStream_t stream) {
    constexpr int threads = 256;
    const int width = table.row_width();
    if (pos < 0 || w.taps <= 0 || w.dilation <= 0 || rows.size() * width != size_t(w.key.K) ||
        w.key.K != w.value.K || w.key.N != streams * hidden || w.value.N != hidden) {
        throw std::invalid_argument("invalid Qwen4 PLE dimensions or position");
    }

    table.prefetch_rows(rows);
    bool staged = tmp.host_codes && tmp.host_meta && tmp.dev_codes && tmp.dev_meta && !rows.empty();
    int uniform_bits = 0, uniform_group = 0;
    size_t codes_stride = 0, meta_stride = 0;
    if (staged) {
        const auto first = table.row(rows[0]);
        uniform_bits = first.bits;
        uniform_group = first.group;
        codes_stride = first.codes.size();
        meta_stride = first.scale_min.size();
        if (codes_stride > tmp.codes_stride || meta_stride > tmp.meta_stride) {
            staged = false;
        } else {
            if (tmp.upload_done) QV_CUDA_CHECK(cudaEventSynchronize(tmp.upload_done));
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto row = table.row(rows[i]);
                if (row.bits != uniform_bits || row.group != uniform_group ||
                    row.codes.size() != codes_stride || row.scale_min.size() != meta_stride) {
                    staged = false;
                    break;
                }
                std::memcpy(tmp.host_codes + i * codes_stride, row.codes.data(), codes_stride);
                std::memcpy(tmp.host_meta + i * meta_stride, row.scale_min.data(), meta_stride);
            }
        }
    }
    if (staged) {
        QV_CUDA_CHECK(cudaMemcpyAsync(tmp.dev_codes, tmp.host_codes, rows.size() * codes_stride,
                                      cudaMemcpyHostToDevice, stream));
        QV_CUDA_CHECK(cudaMemcpyAsync(tmp.dev_meta, tmp.host_meta, rows.size() * meta_stride,
                                      cudaMemcpyHostToDevice, stream));
        if (tmp.upload_done) QV_CUDA_CHECK(cudaEventRecord(tmp.upload_done, stream));
        dequant_ple_kernel<false><<<dim3((width + threads - 1) / threads, unsigned(rows.size())), threads, 0, stream>>>(
            tmp.dev_codes, tmp.dev_meta, tmp.embedding, width, uniform_bits, uniform_group == 128 ? 7 : 6);
    } else {
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto row = table.row(rows[i]);
            QV_CUDA_CHECK(cudaMemcpyAsync(tmp.row_codes, row.codes.data(), row.codes.size(),
                                          cudaMemcpyHostToDevice, stream));
            QV_CUDA_CHECK(cudaMemcpyAsync(tmp.row_meta, row.scale_min.data(), row.scale_min.size(),
                                          cudaMemcpyHostToDevice, stream));
            const QMat matrix{tmp.row_codes, tmp.row_meta, 1, width, row.bits, row.group == 128 ? 7 : 6};
            embed(matrix, tmp.zero, tmp.embedding + i * width, stream);
        }
    }
    xsum32(tmp.embedding, tmp.sums, w.key.K, stream);
    gemv_q(w.key, tmp.embedding, tmp.sums, tmp.key, nullptr, stream);
    gemv_q(w.value, tmp.embedding, tmp.sums, tmp.value, nullptr, stream);

    for (int j = 0; j < streams; ++j) {
        const int offset = j * hidden;
        rmsnorm(tmp.key + offset, w.key_scale + offset, tmp.key_norm + offset, nullptr, hidden, eps, stream);
        rmsnorm(residual + offset, w.query_scale + offset, tmp.query + offset, nullptr, hidden, eps, stream);
    }
    gate_values<<<streams, threads, 0, stream>>>(tmp.key_norm, tmp.query, tmp.value, tmp.gated, hidden);
    for (int j = 0; j < streams; ++j) {
        const int offset = j * hidden;
        rmsnorm(tmp.gated + offset, w.conv_scale + offset, tmp.normalized + offset, nullptr, hidden, eps, stream);
    }
    const int features = streams * hidden;
    apply_conv<<<(features + threads - 1) / threads, threads, 0, stream>>>(
        residual, tmp.gated, tmp.normalized, history, w.conv_kernel, features, w.taps, w.dilation, pos);
}

void qwen4_ple_pair(const Qwen4PleWeights& w, const Qwen4PleScratch& tmp,
                    const Qwen4NgramTable& table, std::span<const int64_t> rows0,
                    std::span<const int64_t> rows1, float* residual, float* history,
                    float* snap_history, int streams, int hidden,
                    int pos0, float eps, cudaStream_t stream) {
    constexpr int threads = 256;
    const int width = table.row_width();
    const size_t heads = rows0.size();
    if (pos0 < 0 || w.taps <= 0 || w.dilation <= 0 || rows1.size() != heads ||
        heads * width != size_t(w.key.K) || w.key.K != w.value.K ||
        w.key.N != streams * hidden || w.value.N != hidden) {
        throw std::invalid_argument("invalid Qwen4 PLE pair dimensions or position");
    }

    if (!table.preloaded() && heads > 0) {
        std::vector<int64_t> both;
        both.reserve(heads * 2);
        both.insert(both.end(), rows0.begin(), rows0.end());
        both.insert(both.end(), rows1.begin(), rows1.end());
        table.prefetch_rows(both);
    }

    const size_t total_rows = heads * 2;
    bool staged = tmp.host_codes && tmp.host_meta && tmp.dev_codes && tmp.dev_meta && total_rows > 0;
    int uniform_bits = 0, uniform_group = 0;
    size_t codes_stride = 0, meta_stride = 0;
    if (staged) {
        const auto first = table.row(rows0[0]);
        uniform_bits = first.bits;
        uniform_group = first.group;
        codes_stride = first.codes.size();
        meta_stride = first.scale_min.size();
        if (codes_stride > tmp.codes_stride || meta_stride > tmp.meta_stride) {
            staged = false;
        } else {
            if (tmp.upload_done) QV_CUDA_CHECK(cudaEventSynchronize(tmp.upload_done));
            for (size_t i = 0; i < total_rows; ++i) {
                const int64_t row_id = (i < heads) ? rows0[i] : rows1[i - heads];
                const auto row = table.row(row_id);
                if (row.bits != uniform_bits || row.group != uniform_group ||
                    row.codes.size() != codes_stride || row.scale_min.size() != meta_stride) {
                    staged = false;
                    break;
                }
                std::memcpy(tmp.host_codes + i * codes_stride, row.codes.data(), codes_stride);
                std::memcpy(tmp.host_meta + i * meta_stride, row.scale_min.data(), meta_stride);
            }
        }
    }
    if (staged) {
        QV_CUDA_CHECK(cudaMemcpyAsync(tmp.dev_codes, tmp.host_codes, total_rows * codes_stride,
                                      cudaMemcpyHostToDevice, stream));
        QV_CUDA_CHECK(cudaMemcpyAsync(tmp.dev_meta, tmp.host_meta, total_rows * meta_stride,
                                      cudaMemcpyHostToDevice, stream));
        if (tmp.upload_done) QV_CUDA_CHECK(cudaEventRecord(tmp.upload_done, stream));
        dequant_ple_kernel<false><<<dim3((width + threads - 1) / threads, unsigned(total_rows)), threads, 0, stream>>>(
            tmp.dev_codes, tmp.dev_meta, tmp.embedding, width, uniform_bits, uniform_group == 128 ? 7 : 6);
    } else {
        for (size_t i = 0; i < total_rows; ++i) {
            const int64_t row_id = (i < heads) ? rows0[i] : rows1[i - heads];
            const auto row = table.row(row_id);
            QV_CUDA_CHECK(cudaMemcpyAsync(tmp.row_codes, row.codes.data(), row.codes.size(),
                                          cudaMemcpyHostToDevice, stream));
            QV_CUDA_CHECK(cudaMemcpyAsync(tmp.row_meta, row.scale_min.data(), row.scale_min.size(),
                                          cudaMemcpyHostToDevice, stream));
            const QMat matrix{tmp.row_codes, tmp.row_meta, 1, width, row.bits, row.group == 128 ? 7 : 6};
            embed(matrix, tmp.zero, tmp.embedding + i * width, stream);
        }
    }

    const int emb_k = w.key.K;
    const int features = streams * hidden;
    xsum32(tmp.embedding, tmp.sums, 2 * emb_k, stream);
    gemv_q_pair(w.key, tmp.embedding, tmp.sums, tmp.key,
                tmp.embedding + emb_k, tmp.sums + emb_k / 32, tmp.key + features, stream);
    gemv_q_pair(w.value, tmp.embedding, tmp.sums, tmp.value,
                tmp.embedding + emb_k, tmp.sums + emb_k / 32, tmp.value + hidden, stream);

    const int length = (w.taps - 1) * w.dilation;
    for (int t = 0; t < 2; ++t) {
        float* res_t = residual + size_t(t) * features;
        const float* key_t = tmp.key + size_t(t) * features;
        float* kn_t = tmp.key_norm + size_t(t) * features;
        float* q_t = tmp.query + size_t(t) * features;
        const float* val_t = tmp.value + size_t(t) * hidden;
        float* gated_t = tmp.gated + size_t(t) * features;
        float* norm_t = tmp.normalized + size_t(t) * features;
        for (int j = 0; j < streams; ++j) {
            const int offset = j * hidden;
            rmsnorm(key_t + offset, w.key_scale + offset, kn_t + offset, nullptr, hidden, eps, stream);
            rmsnorm(res_t + offset, w.query_scale + offset, q_t + offset, nullptr, hidden, eps, stream);
        }
        gate_values<<<streams, threads, 0, stream>>>(kn_t, q_t, val_t, gated_t, hidden);
        for (int j = 0; j < streams; ++j) {
            const int offset = j * hidden;
            rmsnorm(gated_t + offset, w.conv_scale + offset, norm_t + offset, nullptr, hidden, eps, stream);
        }
        apply_conv<<<(features + threads - 1) / threads, threads, 0, stream>>>(
            res_t, gated_t, norm_t, history, w.conv_kernel, features, w.taps, w.dilation, pos0 + t);
        if (t == 0 && snap_history && length > 0) {
            QV_CUDA_CHECK(cudaMemcpyAsync(snap_history, history, size_t(length) * features * sizeof(float),
                                          cudaMemcpyDeviceToDevice, stream));
        }
    }
}

void qwen4_ple_seq(LinearPrefill& lp, const Qwen4PleWeights& w,
                   const Qwen4PleSeqScratch& tmp,
                   const Qwen4NgramTable& table, std::span<const int64_t> rows,
                   float* residual, float* history, int T, int streams, int hidden,
                   int pos0, float eps, cudaStream_t stream) {
    if (T <= 0) return;
    constexpr int threads = 256;
    const int width = table.row_width();
    if (pos0 < 0 || w.taps <= 0 || w.dilation <= 0 || rows.size() % size_t(T) != 0) {
        throw std::invalid_argument("invalid Qwen4 PLE seq arguments");
    }
    const size_t heads = rows.size() / size_t(T);
    if (heads * width != size_t(w.key.K) || w.key.K != w.value.K ||
        w.key.N != streams * hidden || w.value.N != hidden) {
        throw std::invalid_argument("invalid Qwen4 PLE seq dimensions");
    }

    table.prefetch_rows(rows);
    bool uniform = tmp.host_codes && tmp.host_meta && tmp.dev_codes && tmp.dev_meta;
    int uniform_bits = 0, uniform_group = 0;
    size_t codes_stride = 0, meta_stride = 0;
    if (uniform) {
        const auto first = table.row(rows[0]);
        uniform_bits = first.bits;
        uniform_group = first.group;
        codes_stride = first.codes.size();
        meta_stride = first.scale_min.size();
        if (rows.size() * codes_stride > tmp.codes_capacity ||
            rows.size() * meta_stride > tmp.meta_capacity) {
            uniform = false;
        } else {
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto row = table.row(rows[i]);
                if (row.bits != uniform_bits || row.group != uniform_group ||
                    row.codes.size() != codes_stride || row.scale_min.size() != meta_stride) {
                    uniform = false;
                    break;
                }
                std::memcpy(tmp.host_codes + i * codes_stride, row.codes.data(), codes_stride);
                std::memcpy(tmp.host_meta + i * meta_stride, row.scale_min.data(), meta_stride);
            }
        }
    }

    if (uniform) {
        QV_CUDA_CHECK(cudaMemcpyAsync(tmp.dev_codes, tmp.host_codes, rows.size() * codes_stride,
                                      cudaMemcpyHostToDevice, stream));
        QV_CUDA_CHECK(cudaMemcpyAsync(tmp.dev_meta, tmp.host_meta, rows.size() * meta_stride,
                                      cudaMemcpyHostToDevice, stream));
        dequant_ple_kernel<true><<<dim3((width + threads - 1) / threads, unsigned(rows.size())), threads, 0, stream>>>(
            tmp.dev_codes, tmp.dev_meta, tmp.embedding_h, width, uniform_bits, uniform_group == 128 ? 7 : 6);
    } else {
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto row = table.row(rows[i]);
            QV_CUDA_CHECK(cudaMemcpyAsync(tmp.row_codes, row.codes.data(), row.codes.size(),
                                          cudaMemcpyHostToDevice, stream));
            QV_CUDA_CHECK(cudaMemcpyAsync(tmp.row_meta, row.scale_min.data(), row.scale_min.size(),
                                          cudaMemcpyHostToDevice, stream));
            const QMat matrix{tmp.row_codes, tmp.row_meta, 1, width, row.bits, row.group == 128 ? 7 : 6};
            embed(matrix, tmp.zero, tmp.row_embedding, stream);
            float_to_half_clamped<<<(width + threads - 1) / threads, threads, 0, stream>>>(
                tmp.row_embedding, tmp.embedding_h + i * width, width);
        }
    }

    linear_seq(lp, w.key, tmp.embedding_h, T, tmp.buf_a, stream);
    linear_seq(lp, w.value, tmp.embedding_h, T, tmp.value, stream);

    rmsnorm_streams_f32<<<dim3(streams, T), threads, 0, stream>>>(
        tmp.buf_a, w.key_scale, tmp.buf_a, streams, hidden, eps);
    rmsnorm_streams_f32<<<dim3(streams, T), threads, 0, stream>>>(
        residual, w.query_scale, tmp.buf_b, streams, hidden, eps);
    gate_values_seq<<<dim3(streams, T), threads, 0, stream>>>(
        tmp.buf_a, tmp.buf_b, tmp.value, tmp.buf_b, streams, hidden);
    rmsnorm_streams_f32<<<dim3(streams, T), threads, 0, stream>>>(
        tmp.buf_b, w.conv_scale, tmp.buf_a, streams, hidden, eps);

    const int features = streams * hidden;
    apply_conv_seq<<<dim3((features + threads - 1) / threads, T), threads, 0, stream>>>(
        residual, tmp.buf_b, tmp.buf_a, history, w.conv_kernel, features, w.taps, w.dilation, pos0);
    const int length = (w.taps - 1) * w.dilation;
    if (length > 0) {
        const int keep = T < length ? T : length;
        const int first_pos = pos0 + T - keep;
        update_ple_history_seq<<<dim3((features + threads - 1) / threads, keep), threads, 0, stream>>>(
            tmp.buf_a, history, features, length, pos0, first_pos);
    }
}

} // namespace qv::cuda
