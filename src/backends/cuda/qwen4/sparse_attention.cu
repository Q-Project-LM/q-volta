#include "sparse_attention.h"

#include <algorithm>
#include <cub/device/device_radix_sort.cuh>
#include <stdexcept>

namespace qv::cuda {
namespace {

__device__ float rotate_component(const float* x, int i, int dim, int pos, float theta) {
    if (i >= dim) {
        return x[i];
    }
    const int half = dim / 2;
    const int pair = i % half;
    const float angle = pos * powf(theta, -2.0f * pair / dim);
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    return x[i] * cosine + (i < half ? -x[i + half] : x[i - half]) * sine;
}

__global__ void normalize_projected(const float* x, const float* scale, int stride,
                                    int width, Qwen4SparseConfig c, int pos,
                                    float* output, __half* cache) {
    __shared__ float normalized[256];
    __shared__ float reduction[32];
    const int i = threadIdx.x;
    const float* input = x + size_t(blockIdx.x) * stride;
    const float value = i < width ? input[i] : 0.0f;
    const float sum = block_sum(value * value, reduction);
    if (i < width) {
        normalized[i] = value * rsqrtf(sum / width + c.eps) * scale[i];
    }
    __syncthreads();
    if (i < width) {
        const float result = rotate_component(normalized, i, c.rope_dim, pos, c.rope_theta);
        const size_t offset = size_t(blockIdx.x) * width + i;
        if (cache) {
            cache[offset] = __float2half(result);
        } else {
            output[offset] = result;
        }
    }
}

template <Qwen4KvFmt FMT>
__device__ __forceinline__ void store_quant_group(float val, uint8_t* row, int kv_width, int g, int lane) {
    const float clamped = fminf(fmaxf(val, -65504.0f), 65504.0f);
    float mn = clamped, mx = clamped;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, mask));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, mask));
    }
    constexpr int qmax_i = (FMT == Qwen4KvFmt::Int8) ? 255 : 15;
    const float qmax = float(qmax_i);
    const __half s16 = __float2half_rn((mx - mn) / qmax);
    const __half z16 = __float2half_rn(mn);
    const float sf = __half2float(s16);
    const float zf = __half2float(z16);
    const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
    int q = __float2int_rn((clamped - zf) * inv);
    q = max(0, min(qmax_i, q));
    if constexpr (FMT == Qwen4KvFmt::Int8) {
        row[size_t(g) * 32 + lane] = static_cast<uint8_t>(q);
        if (lane == 0) {
            reinterpret_cast<__half2*>(row + kv_width)[g] = __halves2half2(s16, z16);
        }
    } else {
        const int q_hi = __shfl_down_sync(0xffffffffu, q, 16);
        if (lane < 16) {
            row[size_t(g) * 16 + lane] = static_cast<uint8_t>(q | (q_hi << 4));
        }
        if (lane == 0) {
            reinterpret_cast<__half2*>(row + kv_width / 2)[g] = __halves2half2(s16, z16);
        }
    }
}

template <Qwen4KvFmt FMT>
__device__ __forceinline__ __half load_quant_elem_sm(const uint8_t* row, int kv_width, int g, int lane, __half2 sm) {
    if constexpr (FMT == Qwen4KvFmt::Fp16) {
        return reinterpret_cast<const __half*>(row)[size_t(g) * 32 + lane];
    } else if constexpr (FMT == Qwen4KvFmt::Int8) {
        const float q = float(row[size_t(g) * 32 + lane]);
        return __float2half_rn(q * __low2float(sm) + __high2float(sm));
    } else {
        uint8_t b = 0;
        if (lane < 16) b = row[size_t(g) * 16 + lane];
        b = static_cast<uint8_t>(__shfl_sync(0xffffffffu, int(b), lane & 15));
        const float q = float((lane < 16) ? (b & 0x0Fu) : (b >> 4));
        return __float2half_rn(q * __low2float(sm) + __high2float(sm));
    }
}

template <Qwen4KvFmt FMT>
__device__ __forceinline__ __half load_quant_elem(const uint8_t* row, int kv_width, int g, int lane) {
    if constexpr (FMT == Qwen4KvFmt::Fp16) {
        return reinterpret_cast<const __half*>(row)[size_t(g) * 32 + lane];
    } else if constexpr (FMT == Qwen4KvFmt::Int8) {
        const __half2 sm = reinterpret_cast<const __half2*>(row + kv_width)[g];
        return load_quant_elem_sm<FMT>(row, kv_width, g, lane, sm);
    } else {
        const __half2 sm = reinterpret_cast<const __half2*>(row + kv_width / 2)[g];
        return load_quant_elem_sm<FMT>(row, kv_width, g, lane, sm);
    }
}

template <Qwen4KvFmt FMT>
__global__ void normalize_projected_k(const float* x, const float* scale, int stride,
                                      int width, int kv_width, Qwen4SparseConfig c, int pos,
                                      uint8_t* cache_row) {
    __shared__ float normalized[256];
    __shared__ float reduction[32];
    const int i = threadIdx.x;
    const float* input = x + size_t(blockIdx.x) * stride;
    const float value = i < width ? input[i] : 0.0f;
    const float sum = block_sum(value * value, reduction);
    if (i < width) {
        normalized[i] = value * rsqrtf(sum / width + c.eps) * scale[i];
    }
    __syncthreads();
    if (i < width) {
        const float result = rotate_component(normalized, i, c.rope_dim, pos, c.rope_theta);
        if constexpr (FMT == Qwen4KvFmt::Fp16) {
            reinterpret_cast<__half*>(cache_row)[size_t(blockIdx.x) * width + i] = __float2half(result);
        } else {
            store_quant_group<FMT>(result, cache_row, kv_width,
                                   blockIdx.x * (width / 32) + (i >> 5), i & 31);
        }
    }
}

__global__ void append_values(const float* v, __half* cache, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        cache[i] = __float2half(v[i]);
    }
}

template <Qwen4KvFmt FMT>
__global__ void normalize_projected_k_seq(const float* x, const float* scale,
                                          int num_heads, int head_stride, int width,
                                          Qwen4SparseConfig c, int pos0, int rope_offset,
                                          uint8_t* cache, size_t row_bytes, int cache_offset) {
    __shared__ float normalized[256];
    __shared__ float reduction[32];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int i = threadIdx.x;
    const size_t token_stride = size_t(num_heads) * head_stride;
    const float* input = x + size_t(t) * token_stride + size_t(h) * head_stride;
    const float value = i < width ? input[i] : 0.0f;
    const float sum = block_sum(value * value, reduction);
    if (i < width) {
        normalized[i] = value * rsqrtf(sum / width + c.eps) * scale[i];
    }
    __syncthreads();
    if (i < width) {
        const float result = rotate_component(normalized, i, c.rope_dim, pos0 + t + rope_offset, c.rope_theta);
        uint8_t* row = cache + size_t(cache_offset + t) * row_bytes;
        if constexpr (FMT == Qwen4KvFmt::Fp16) {
            reinterpret_cast<__half*>(row)[size_t(h) * width + i] = __float2half(result);
        } else {
            const int kv_width = num_heads * width;
            store_quant_group<FMT>(result, row, kv_width, h * (width / 32) + (i >> 5), i & 31);
        }
    }
}

template <Qwen4KvFmt FMT>
__global__ void append_values_quant_seq(const float* v, uint8_t* cache, size_t row_bytes,
                                        int kv_width, int pos0) {
    const int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int t = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int n_groups = kv_width / 32;
    if (g >= n_groups) return;
    const float val = v[size_t(t) * kv_width + size_t(g) * 32 + lane];
    store_quant_group<FMT>(val, cache + size_t(pos0 + t) * row_bytes, kv_width, g, lane);
}

__global__ void normalize_projected_seq(const float* x, const float* scale,
                                        int num_heads, int head_stride, int width,
                                        Qwen4SparseConfig c, int pos0, int rope_offset,
                                        float* output, __half* cache, int cache_offset) {
    __shared__ float normalized[256];
    __shared__ float reduction[32];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int i = threadIdx.x;
    const size_t token_stride = size_t(num_heads) * head_stride;
    const float* input = x + size_t(t) * token_stride + size_t(h) * head_stride;
    const float value = i < width ? input[i] : 0.0f;
    const float sum = block_sum(value * value, reduction);
    if (i < width) {
        normalized[i] = value * rsqrtf(sum / width + c.eps) * scale[i];
    }
    __syncthreads();
    if (i < width) {
        const float result = rotate_component(normalized, i, c.rope_dim, pos0 + t + rope_offset, c.rope_theta);
        if (cache) {
            const size_t dst = (size_t(cache_offset + t) * num_heads + h) * width + i;
            cache[dst] = __float2half(result);
        } else {
            const size_t dst = (size_t(t) * num_heads + h) * width + i;
            output[dst] = result;
        }
    }
}

__global__ void append_values_seq(const float* v, __half* cache, int width, int pos0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i < width) {
        cache[size_t(pos0 + t) * width + i] = __float2half(v[size_t(t) * width + i]);
    }
}

__global__ void append_index_key_seq(const float* index_qk, int index_qk_stride, int index_k_offset,
                                     const float* scale, float* accumulator, __half* compressed,
                                     Qwen4SparseConfig c, int pos0, int T, int rope_offset) {
    __shared__ float normalized[256];
    __shared__ float reduction[32];
    const int i = threadIdx.x;
    float acc = (i < c.index_dim) ? accumulator[i] : 0.0f;
    for (int t = 0; t < T; ++t) {
        const int pos = pos0 + t;
        const int slot = pos % c.group;
        const float* key = index_qk + size_t(t) * index_qk_stride + index_k_offset;
        float mean = 0.0f;
        if (i < c.index_dim) {
            acc = key[i] + (slot != 0 ? acc : 0.0f);
            mean = acc / c.group;
        }
        if (slot != c.group - 1) {
            continue;
        }
        const float sum = block_sum(mean * mean, reduction);
        if (i < c.index_dim) {
            normalized[i] = mean * rsqrtf(sum / c.index_dim + c.eps) * scale[i];
        }
        __syncthreads();
        if (i < c.index_dim) {
            compressed[size_t(pos / c.group) * c.index_dim + i] =
                __float2half_rn(rotate_component(normalized, i, c.rope_dim, pos - slot + rope_offset, c.rope_theta));
        }
        __syncthreads();
    }
    if (i < c.index_dim) {
        accumulator[i] = acc;
    }
}

__global__ void append_index_key(const float* key, const float* scale, float* accumulator,
                                 __half* compressed, Qwen4SparseConfig c, int pos, int rope_offset) {
    __shared__ float normalized[256];
    __shared__ float reduction[32];
    const int i = threadIdx.x;
    const int slot = pos % c.group;
    float mean = 0.0f;
    if (i < c.index_dim) {
        const float value = key[i] + (slot != 0 ? accumulator[i] : 0.0f);
        accumulator[i] = value;
        mean = value / c.group;
    }
    if (slot != c.group - 1) {
        return;
    }
    const float sum = block_sum(mean * mean, reduction);
    if (i < c.index_dim) {
        normalized[i] = mean * rsqrtf(sum / c.index_dim + c.eps) * scale[i];
    }
    __syncthreads();
    if (i < c.index_dim) {
        compressed[size_t(pos / c.group) * c.index_dim + i] =
            __float2half_rn(rotate_component(normalized, i, c.rope_dim, pos - slot + rope_offset, c.rope_theta));
    }
}

constexpr int index_warps = 4;
constexpr int index_threads = index_warps * 32;

__global__ void score_groups(const float* query, const __half* keys, uint64_t* ranks,
                             Qwen4SparseConfig c, int groups) {
    const int group = blockIdx.x * index_warps + threadIdx.x / 32;
    if (group >= groups) return;
    const int lane = threadIdx.x % 32;
    const __half* key = keys + size_t(group) * c.index_dim;

    // One warp handles a group, with no block barriers between index heads.
    float combined = 0.0f;
    if (c.index_dim == 128) {
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(key) + lane);
        const float2 ka = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
        const float2 kb = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        for (int h = 0; h < c.index_heads; ++h) {
            const float4 qv = __ldg(reinterpret_cast<const float4*>(query + h * 128) + lane);
            const float dot = ka.x * qv.x + ka.y * qv.y + kb.x * qv.z + kb.y * qv.w;
            combined += fmaxf(warp_sum(dot), 0.0f);
        }
    } else {
        for (int h = 0; h < c.index_heads; ++h) {
            float dot = 0.0f;
            for (int i = lane; i < c.index_dim; i += 32) {
                dot += query[h * c.index_dim + i] * __half2float(key[i]);
            }
            combined += fmaxf(warp_sum(dot), 0.0f);
        }
    }
    if (lane == 0) {
        const float score = combined * rsqrtf(float(c.index_dim));
        // Scores are nonnegative. Descending ranks break ties by ascending group.
        ranks[group] = (uint64_t(__float_as_uint(score)) << 32) | (UINT32_MAX - uint32_t(group));
    }
}

__global__ void score_groups_pair(const float* query0, const float* query1, const __half* keys,
                                  uint64_t* ranks0, uint64_t* ranks1, Qwen4SparseConfig c,
                                  int groups0, int groups1) {
    const int group = blockIdx.x * index_warps + threadIdx.x / 32;
    if (group >= groups1) return;
    const int lane = threadIdx.x % 32;
    const __half* key = keys + size_t(group) * c.index_dim;
    const bool need0 = group < groups0;

    float combined0 = 0.0f;
    float combined1 = 0.0f;
    if (c.index_dim == 128) {
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(key) + lane);
        const float2 ka = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
        const float2 kb = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        for (int h = 0; h < c.index_heads; ++h) {
            const float4 q1v = __ldg(reinterpret_cast<const float4*>(query1 + h * 128) + lane);
            const float dot1 = ka.x * q1v.x + ka.y * q1v.y + kb.x * q1v.z + kb.y * q1v.w;
            combined1 += fmaxf(warp_sum(dot1), 0.0f);
            if (need0) {
                const float4 q0v = __ldg(reinterpret_cast<const float4*>(query0 + h * 128) + lane);
                const float dot0 = ka.x * q0v.x + ka.y * q0v.y + kb.x * q0v.z + kb.y * q0v.w;
                combined0 += fmaxf(warp_sum(dot0), 0.0f);
            }
        }
    } else {
        for (int h = 0; h < c.index_heads; ++h) {
            float dot0 = 0.0f;
            float dot1 = 0.0f;
            for (int i = lane; i < c.index_dim; i += 32) {
                const float kv = __half2float(key[i]);
                dot1 += query1[h * c.index_dim + i] * kv;
                if (need0) dot0 += query0[h * c.index_dim + i] * kv;
            }
            combined1 += fmaxf(warp_sum(dot1), 0.0f);
            if (need0) combined0 += fmaxf(warp_sum(dot0), 0.0f);
        }
    }
    if (lane == 0) {
        const float inv_sq = rsqrtf(float(c.index_dim));
        const uint32_t tie = UINT32_MAX - uint32_t(group);
        ranks1[group] = (uint64_t(__float_as_uint(combined1 * inv_sq)) << 32) | tie;
        if (need0) {
            ranks0[group] = (uint64_t(__float_as_uint(combined0 * inv_sq)) << 32) | tie;
        }
    }
}

__global__ void expand_selected(const uint64_t* ranks, int* selected, int full_count,
                                int count, int group_size, int groups) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (i < full_count) {
        const int group = int(UINT32_MAX - uint32_t(ranks[i / group_size]));
        selected[i] = group * group_size + i % group_size;
    } else {
        selected[i] = groups * group_size + i - full_count;
    }
}

__global__ void mark_selected_groups_from_ids(const int* selected, int* group_slot, int keep, int group_size) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < keep) {
        const int g = selected[size_t(k) * group_size] / group_size;
        group_slot[g] = k;
    }
}

__global__ void unmark_selected_groups_from_ids(const int* selected, int* group_slot, int keep, int group_size) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < keep) {
        const int g = selected[size_t(k) * group_size] / group_size;
        group_slot[g] = -1;
    }
}

__global__ void diff_selected_t1(const uint64_t* sorted_ranks_t1, const int* group_slot,
                                 int* t1_gather_idx, int* miss_src_ids, int* miss_count,
                                 int keep, int group_size, int count0) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= keep) return;
    const int g = int(UINT32_MAX - uint32_t(sorted_ranks_t1[k]));
    const int old_k = group_slot[g];
    const int dst_off = k * group_size;
    if (old_k >= 0) {
        const int old_off = old_k * group_size;
        for (int r = 0; r < group_size; ++r) {
            t1_gather_idx[dst_off + r] = old_off + r;
        }
    } else {
        const int base = atomicAdd(miss_count, group_size);
        const int src_off = g * group_size;
        for (int r = 0; r < group_size; ++r) {
            miss_src_ids[base + r] = src_off + r;
            t1_gather_idx[dst_off + r] = count0 + base + r;
        }
    }
}

__global__ void append_tail_t1(int* t1_gather_idx, int* miss_src_ids, int* miss_count,
                               int full_count, int count1, int tail_src_base, int count0) {
    if (threadIdx.x != 0) return;
    const int rem = count1 - full_count;
    if (rem <= 0) return;
    const int base = atomicAdd(miss_count, rem);
    for (int r = 0; r < rem; ++r) {
        miss_src_ids[base + r] = tail_src_base + r;
        t1_gather_idx[full_count + r] = count0 + base + r;
    }
}

// Copy each selected host row once, dequantizing quantized K/V on the fly.
// All query heads then reuse the GPU-resident fp16 row.
__global__ void gather_kv(const __half* keys, const __half* values, const int* ids,
                          __half* gathered_k, __half* gathered_v, int width,
                          const int* miss_count = nullptr, int dst_offset = 0,
                          const int* dst_ids = nullptr) {
    if (miss_count && blockIdx.x >= *miss_count) return;
    const size_t source = size_t(ids ? ids[blockIdx.x] : blockIdx.x) * width;
    const int dst_tok = dst_ids ? dst_ids[blockIdx.x] : (dst_offset + blockIdx.x);
    const size_t target = size_t(dst_tok) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        gathered_k[target + i] = keys[source + i];
        gathered_v[target + i] = values[source + i];
    }
}

template <Qwen4KvFmt KF, Qwen4KvFmt VF>
__global__ void gather_kv_quant(const uint8_t* keys, const uint8_t* values, const int* ids,
                                __half* gathered_k, __half* gathered_v, int kv_width,
                                size_t k_row_bytes, size_t v_row_bytes,
                                const int* miss_count = nullptr, int dst_offset = 0,
                                const int* dst_ids = nullptr) {
    if (miss_count && blockIdx.x >= *miss_count) return;
    __shared__ __half2 sm_k[64];
    __shared__ __half2 sm_v[64];
    const int tok = blockIdx.x;
    const int src_tok = ids ? ids[tok] : tok;
    const int dst_tok = dst_ids ? dst_ids[tok] : (dst_offset + tok);
    const uint8_t* k_row = keys + size_t(src_tok) * k_row_bytes;
    const uint8_t* v_row = values + size_t(src_tok) * v_row_bytes;
    const int n_groups = kv_width / 32;
    const bool use_smem = (n_groups <= 64);
    if (use_smem) {
        if constexpr (KF == Qwen4KvFmt::Int8) {
            if (threadIdx.x < n_groups) sm_k[threadIdx.x] = reinterpret_cast<const __half2*>(k_row + kv_width)[threadIdx.x];
        } else if constexpr (KF == Qwen4KvFmt::Int4) {
            if (threadIdx.x < n_groups) sm_k[threadIdx.x] = reinterpret_cast<const __half2*>(k_row + kv_width / 2)[threadIdx.x];
        }
        if constexpr (VF == Qwen4KvFmt::Int8) {
            if (threadIdx.x < n_groups) sm_v[threadIdx.x] = reinterpret_cast<const __half2*>(v_row + kv_width)[threadIdx.x];
        } else if constexpr (VF == Qwen4KvFmt::Int4) {
            if (threadIdx.x < n_groups) sm_v[threadIdx.x] = reinterpret_cast<const __half2*>(v_row + kv_width / 2)[threadIdx.x];
        }
        __syncthreads();
    }
    __half* gk_row = gathered_k + size_t(dst_tok) * kv_width;
    __half* gv_row = gathered_v + size_t(dst_tok) * kv_width;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    for (int g = warp; g < n_groups; g += num_warps) {
        if (use_smem) {
            gk_row[size_t(g) * 32 + lane] = load_quant_elem_sm<KF>(k_row, kv_width, g, lane, sm_k[g]);
            gv_row[size_t(g) * 32 + lane] = load_quant_elem_sm<VF>(v_row, kv_width, g, lane, sm_v[g]);
        } else {
            gk_row[size_t(g) * 32 + lane] = load_quant_elem<KF>(k_row, kv_width, g, lane);
            gv_row[size_t(g) * 32 + lane] = load_quant_elem<VF>(v_row, kv_width, g, lane);
        }
    }
}

template <Qwen4KvFmt FMT>
__device__ __forceinline__ __half2 dequant_pair_smem(const uint8_t* s, int kv_width, int p) {
    if constexpr (FMT == Qwen4KvFmt::Fp16) {
        return reinterpret_cast<const __half2*>(s)[p];
    } else {
        const int i0 = 2 * p;
        const int g = i0 >> 5;
        const int l0 = i0 & 31;
        const int l1 = l0 + 1;
        if constexpr (FMT == Qwen4KvFmt::Int8) {
            const __half2 sm = reinterpret_cast<const __half2*>(s + kv_width)[g];
            const float sc = __low2float(sm);
            const float mn = __high2float(sm);
            const float v0 = float(s[i0]) * sc + mn;
            const float v1 = float(s[i0 + 1]) * sc + mn;
            return __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
        } else {
            const __half2 sm = reinterpret_cast<const __half2*>(s + kv_width / 2)[g];
            const float sc = __low2float(sm);
            const float mn = __high2float(sm);
            const uint8_t b0 = s[g * 16 + (l0 & 15)];
            const uint8_t b1 = s[g * 16 + (l1 & 15)];
            const float q0 = float((l0 < 16) ? (b0 & 0x0Fu) : (b0 >> 4));
            const float q1 = float((l1 < 16) ? (b1 & 0x0Fu) : (b1 >> 4));
            return __halves2half2(__float2half_rn(q0 * sc + mn), __float2half_rn(q1 * sc + mn));
        }
    }
}

template <Qwen4KvFmt KF, Qwen4KvFmt VF>
__global__ void gather_kv_quant_vec(const uint8_t* keys, const uint8_t* values, const int* ids,
                                    __half* gathered_k, __half* gathered_v, int kv_width,
                                    size_t k_row_bytes, size_t v_row_bytes,
                                    const int* miss_count = nullptr, int dst_offset = 0,
                                    const int* dst_ids = nullptr) {
    if (miss_count && blockIdx.x >= *miss_count) return;
    extern __shared__ uint4 s_u4[];
    const int tok = blockIdx.x;
    const int src_tok = ids ? ids[tok] : tok;
    const int dst_tok = dst_ids ? dst_ids[tok] : (dst_offset + tok);
    const uint4* k_u4 = reinterpret_cast<const uint4*>(keys + size_t(src_tok) * k_row_bytes);
    const uint4* v_u4 = reinterpret_cast<const uint4*>(values + size_t(src_tok) * v_row_bytes);
    const int nk = int(k_row_bytes >> 4);
    const int nv = int(v_row_bytes >> 4);
    for (int i = threadIdx.x; i < nk; i += blockDim.x) {
        s_u4[i] = k_u4[i];
    }
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
        s_u4[nk + i] = v_u4[i];
    }
    __syncthreads();

    const uint8_t* sk = reinterpret_cast<const uint8_t*>(s_u4);
    const uint8_t* sv = sk + k_row_bytes;
    __half2* gk2 = reinterpret_cast<__half2*>(gathered_k + size_t(dst_tok) * kv_width);
    __half2* gv2 = reinterpret_cast<__half2*>(gathered_v + size_t(dst_tok) * kv_width);
    const int npairs = kv_width >> 1;
    for (int p = threadIdx.x; p < npairs; p += blockDim.x) {
        gk2[p] = dequant_pair_smem<KF>(sk, kv_width, p);
        gv2[p] = dequant_pair_smem<VF>(sv, kv_width, p);
    }
}

template <Qwen4KvFmt KF>
void launch_gather_kv_v(const uint8_t* keys, const uint8_t* values, const int* ids,
                        __half* gathered_k, __half* gathered_v, int count, int kv_width,
                        size_t k_row_bytes, size_t v_row_bytes, Qwen4KvFmt v_fmt,
                        cudaStream_t stream, const int* miss_count, int dst_offset,
                        const int* dst_ids) {
    const size_t smem_bytes = k_row_bytes + v_row_bytes;
    const bool use_vec = (k_row_bytes & 15) == 0 && (v_row_bytes & 15) == 0 &&
                         smem_bytes <= 4096 && (kv_width & 31) == 0 &&
                         (reinterpret_cast<uintptr_t>(keys) & 15) == 0 &&
                         (reinterpret_cast<uintptr_t>(values) & 15) == 0;
    if (use_vec) {
        constexpr int vec_threads = 64;
        switch (v_fmt) {
            case Qwen4KvFmt::Fp16:
                gather_kv_quant_vec<KF, Qwen4KvFmt::Fp16><<<count, vec_threads, smem_bytes, stream>>>(
                    keys, values, ids, gathered_k, gathered_v, kv_width, k_row_bytes, v_row_bytes, miss_count, dst_offset, dst_ids);
                return;
            case Qwen4KvFmt::Int8:
                gather_kv_quant_vec<KF, Qwen4KvFmt::Int8><<<count, vec_threads, smem_bytes, stream>>>(
                    keys, values, ids, gathered_k, gathered_v, kv_width, k_row_bytes, v_row_bytes, miss_count, dst_offset, dst_ids);
                return;
            case Qwen4KvFmt::Int4:
                gather_kv_quant_vec<KF, Qwen4KvFmt::Int4><<<count, vec_threads, smem_bytes, stream>>>(
                    keys, values, ids, gathered_k, gathered_v, kv_width, k_row_bytes, v_row_bytes, miss_count, dst_offset, dst_ids);
                return;
        }
    }
    constexpr int threads = 256;
    switch (v_fmt) {
        case Qwen4KvFmt::Fp16:
            gather_kv_quant<KF, Qwen4KvFmt::Fp16><<<count, threads, 0, stream>>>(
                keys, values, ids, gathered_k, gathered_v, kv_width, k_row_bytes, v_row_bytes, miss_count, dst_offset, dst_ids);
            return;
        case Qwen4KvFmt::Int8:
            gather_kv_quant<KF, Qwen4KvFmt::Int8><<<count, threads, 0, stream>>>(
                keys, values, ids, gathered_k, gathered_v, kv_width, k_row_bytes, v_row_bytes, miss_count, dst_offset, dst_ids);
            return;
        case Qwen4KvFmt::Int4:
            gather_kv_quant<KF, Qwen4KvFmt::Int4><<<count, threads, 0, stream>>>(
                keys, values, ids, gathered_k, gathered_v, kv_width, k_row_bytes, v_row_bytes, miss_count, dst_offset, dst_ids);
            return;
    }
}

void launch_gather_kv(const uint8_t* keys, const uint8_t* values, const int* ids,
                      __half* gathered_k, __half* gathered_v, int count, int kv_width,
                      Qwen4KvFmt k_fmt, Qwen4KvFmt v_fmt, cudaStream_t stream,
                      const int* miss_count = nullptr, int dst_offset = 0,
                      const int* dst_ids = nullptr) {
    constexpr int threads = 256;
    if (count <= 0) return;
    if (k_fmt == Qwen4KvFmt::Fp16 && v_fmt == Qwen4KvFmt::Fp16) {
        gather_kv<<<count, threads, 0, stream>>>(
            reinterpret_cast<const __half*>(keys), reinterpret_cast<const __half*>(values),
            ids, gathered_k, gathered_v, kv_width, miss_count, dst_offset, dst_ids);
        return;
    }
    const size_t k_row_bytes = qwen4_kv_row_bytes(kv_width, k_fmt);
    const size_t v_row_bytes = qwen4_kv_row_bytes(kv_width, v_fmt);
    switch (k_fmt) {
        case Qwen4KvFmt::Fp16:
            launch_gather_kv_v<Qwen4KvFmt::Fp16>(keys, values, ids, gathered_k, gathered_v, count, kv_width, k_row_bytes, v_row_bytes, v_fmt, stream, miss_count, dst_offset, dst_ids);
            return;
        case Qwen4KvFmt::Int8:
            launch_gather_kv_v<Qwen4KvFmt::Int8>(keys, values, ids, gathered_k, gathered_v, count, kv_width, k_row_bytes, v_row_bytes, v_fmt, stream, miss_count, dst_offset, dst_ids);
            return;
        case Qwen4KvFmt::Int4:
            launch_gather_kv_v<Qwen4KvFmt::Int4>(keys, values, ids, gathered_k, gathered_v, count, kv_width, k_row_bytes, v_row_bytes, v_fmt, stream, miss_count, dst_offset, dst_ids);
            return;
    }
}

__global__ void l1_invalidate_group_kernel(int* l1_group_slot, int* l1_slot_group,
                                           int group, int max_groups) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (group < 0 || group >= max_groups) return;
    const int slot = l1_group_slot[group];
    if (slot >= 0) {
        l1_group_slot[group] = -1;
        l1_slot_group[slot] = -1;
    }
}

__global__ void l1_invalidate_range_kernel(int* l1_group_slot, int* l1_slot_group,
                                           int g0, int count, int max_groups) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const int g = g0 + idx;
    if (g < 0 || g >= max_groups) return;
    const int slot = l1_group_slot[g];
    if (slot >= 0) {
        l1_group_slot[g] = -1;
        l1_slot_group[slot] = -1;
    }
}

__global__ void l1_lookup_and_alloc_kernel(
    const uint64_t* __restrict__ sorted_ranks,
    int* __restrict__ l1_group_slot,
    int* __restrict__ l1_slot_group,
    uint32_t* __restrict__ l1_slot_stamp,
    uint32_t* __restrict__ l1_meta,
    int* __restrict__ gather_idx,
    int* __restrict__ miss_src_ids,
    int* __restrict__ miss_dst_ids,
    int* __restrict__ miss_count,
    unsigned long long* __restrict__ l1_stats,
    int n_groups, int groups, int count, int group_size, int cap_groups) {
    extern __shared__ int smem[];
    int* s_miss_k = smem;
    int* s_miss_g = smem + n_groups;
    int* s_victims = smem + 2 * n_groups;
    __shared__ int s_n_miss;
    __shared__ int s_n_vic;
    __shared__ int s_hand;
    __shared__ uint32_t s_step;

    const int tid = threadIdx.x;
    if (tid == 0) {
        s_n_miss = 0;
        s_n_vic = 0;
        s_hand = int(l1_meta[0]);
        if (s_hand < 0 || s_hand >= cap_groups) s_hand = 0;
        uint32_t st = l1_meta[1] + 1u;
        if (st == 0u) st = 1u;
        l1_meta[1] = st;
        s_step = st;
    }
    __syncthreads();

    const uint32_t cur_step = s_step;
    for (int k = tid; k < n_groups; k += blockDim.x) {
        const int g = sorted_ranks ? int(UINT32_MAX - uint32_t(sorted_ranks[k])) : k;
        const int slot = l1_group_slot[g];
        if (slot >= 0) {
            l1_slot_stamp[slot] = cur_step;
            const int dst_off = k * group_size;
            const int slot_off = slot * group_size;
            for (int r = 0; r < group_size; ++r) {
                gather_idx[dst_off + r] = slot_off + r;
            }
        } else {
            const int m = atomicAdd(&s_n_miss, 1);
            s_miss_k[m] = k;
            s_miss_g[m] = g;
        }
    }
    __syncthreads();

    const int n_miss = s_n_miss;
    if (n_miss > 0) {
        const uint32_t prev_step = (cur_step > 1u) ? (cur_step - 1u) : 0u;
        for (int pass = 0; pass < 2 && s_n_vic < n_miss; ++pass) {
            const int start_hand = s_hand;
            for (int off = 0; off < cap_groups && s_n_vic < n_miss; off += blockDim.x) {
                const int rel = off + tid;
                bool ok = false;
                int slot = 0;
                if (rel < cap_groups) {
                    slot = start_hand + rel;
                    if (slot >= cap_groups) slot -= cap_groups;
                    const int old_g = l1_slot_group[slot];
                    const uint32_t st = l1_slot_stamp[slot];
                    if (pass == 0) {
                        ok = (old_g < 0) || (st != cur_step && st != prev_step);
                    } else {
                        ok = (st != cur_step);
                    }
                }
                if (ok) {
                    const int idx = atomicAdd(&s_n_vic, 1);
                    if (idx < n_miss) {
                        s_victims[idx] = slot;
                        l1_slot_stamp[slot] = cur_step;
                    }
                }
                __syncthreads();
                if (s_n_vic >= n_miss) {
                    if (tid == 0) {
                        const int step_span = (off + int(blockDim.x) < cap_groups) ? (off + int(blockDim.x)) : cap_groups;
                        s_hand = (start_hand + step_span) % cap_groups;
                    }
                    __syncthreads();
                    break;
                }
            }
        }
    }

    for (int m = tid; m < n_miss; m += blockDim.x) {
        const int k = s_miss_k[m];
        const int g = s_miss_g[m];
        const int slot = s_victims[m];
        const int old_g = l1_slot_group[slot];
        if (old_g >= 0) {
            l1_group_slot[old_g] = -1;
        }
        l1_slot_group[slot] = g;
        l1_group_slot[g] = slot;
        const int src_off = g * group_size;
        const int slot_off = slot * group_size;
        const int dst_off = k * group_size;
        const int miss_tok_base = m * group_size;
        for (int r = 0; r < group_size; ++r) {
            miss_src_ids[miss_tok_base + r] = src_off + r;
            miss_dst_ids[miss_tok_base + r] = slot_off + r;
            gather_idx[dst_off + r] = slot_off + r;
        }
    }
    __syncthreads();

    if (tid == 0) {
        l1_meta[0] = uint32_t(s_hand);
        const int full_count = n_groups * group_size;
        const int rem = count - full_count;
        const int miss_toks = n_miss * group_size;
        const int tail_dst_base = cap_groups * group_size;
        const int tail_src_base = groups * group_size;
        for (int r = 0; r < rem; ++r) {
            miss_src_ids[miss_toks + r] = tail_src_base + r;
            miss_dst_ids[miss_toks + r] = tail_dst_base + r;
            gather_idx[full_count + r] = tail_dst_base + r;
        }
        *miss_count = miss_toks + rem;
        if (l1_stats && n_groups > 0) {
            atomicAdd(&l1_stats[0], static_cast<unsigned long long>(n_groups - n_miss));
            atomicAdd(&l1_stats[1], static_cast<unsigned long long>(n_miss));
        }
    }
}

bool can_use_kv_l1(const Qwen4SparseState& state, const Qwen4SparseScratch& tmp,
                   int n_groups, int groups) {
    return state.l1_k && state.l1_v && state.l1_group_slot && state.l1_slot_group &&
           state.l1_slot_stamp && state.l1_meta &&
           tmp.t1_gather_idx && tmp.miss_src_ids && tmp.miss_dst_ids && tmp.miss_count &&
           n_groups <= 3072 && state.l1_cap_groups >= n_groups && groups <= state.l1_max_groups;
}

void launch_l1_lookup(const Qwen4SparseState& state, const Qwen4SparseScratch& tmp,
                      const uint64_t* sorted_ranks, int n_groups, int groups,
                      int count, int group_size, cudaStream_t stream) {
    const size_t smem_bytes = std::max<size_t>(1, size_t(n_groups)) * 3 * sizeof(int);
    l1_lookup_and_alloc_kernel<<<1, 256, smem_bytes, stream>>>(
        sorted_ranks, state.l1_group_slot, state.l1_slot_group, state.l1_slot_stamp,
        state.l1_meta, tmp.t1_gather_idx, tmp.miss_src_ids, tmp.miss_dst_ids,
        tmp.miss_count, tmp.l1_stats, n_groups, groups, count, group_size, state.l1_cap_groups);
}

void launch_store_kv_step(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                          const Qwen4SparseState& state, const float* k_in, const float* v_in,
                          int pos, int rope_offset, cudaStream_t stream) {
    constexpr int threads = 256;
    const int kv_width = c.kv_heads * c.head_dim;
    const size_t k_row_bytes = qwen4_kv_row_bytes(kv_width, state.k_fmt);
    const size_t v_row_bytes = qwen4_kv_row_bytes(kv_width, state.v_fmt);
    uint8_t* k_row = state.k + size_t(pos) * k_row_bytes;
    switch (state.k_fmt) {
        case Qwen4KvFmt::Fp16:
            normalize_projected_k<Qwen4KvFmt::Fp16><<<c.kv_heads, threads, 0, stream>>>(
                k_in, w.k_scale, c.head_dim, c.head_dim, kv_width, c, pos + rope_offset, k_row);
            break;
        case Qwen4KvFmt::Int8:
            normalize_projected_k<Qwen4KvFmt::Int8><<<c.kv_heads, threads, 0, stream>>>(
                k_in, w.k_scale, c.head_dim, c.head_dim, kv_width, c, pos + rope_offset, k_row);
            break;
        case Qwen4KvFmt::Int4:
            normalize_projected_k<Qwen4KvFmt::Int4><<<c.kv_heads, threads, 0, stream>>>(
                k_in, w.k_scale, c.head_dim, c.head_dim, kv_width, c, pos + rope_offset, k_row);
            break;
    }
    const int n_groups = kv_width / 32;
    const int warps = threads >> 5;
    switch (state.v_fmt) {
        case Qwen4KvFmt::Fp16:
            append_values<<<(kv_width + threads - 1) / threads, threads, 0, stream>>>(
                v_in, reinterpret_cast<__half*>(state.v + size_t(pos) * v_row_bytes), kv_width);
            break;
        case Qwen4KvFmt::Int8:
            append_values_quant_seq<Qwen4KvFmt::Int8><<<dim3((n_groups + warps - 1) / warps, 1), threads, 0, stream>>>(
                v_in, state.v, v_row_bytes, kv_width, pos);
            break;
        case Qwen4KvFmt::Int4:
            append_values_quant_seq<Qwen4KvFmt::Int4><<<dim3((n_groups + warps - 1) / warps, 1), threads, 0, stream>>>(
                v_in, state.v, v_row_bytes, kv_width, pos);
            break;
    }
    if (state.l1_k && state.l1_group_slot && state.l1_slot_group) {
        l1_invalidate_group_kernel<<<1, 1, 0, stream>>>(
            state.l1_group_slot, state.l1_slot_group, pos / c.group, state.l1_max_groups);
    }
}

void launch_store_kv_seq(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                         const Qwen4SparseState& state, const Qwen4SparseSeqScratch& tmp,
                         int pos0, int T, int rope_offset, cudaStream_t stream) {
    constexpr int threads = 256;
    const int kv_width = c.kv_heads * c.head_dim;
    const size_t k_row_bytes = qwen4_kv_row_bytes(kv_width, state.k_fmt);
    const size_t v_row_bytes = qwen4_kv_row_bytes(kv_width, state.v_fmt);
    switch (state.k_fmt) {
        case Qwen4KvFmt::Fp16:
            normalize_projected_k_seq<Qwen4KvFmt::Fp16><<<dim3(c.kv_heads, T), threads, 0, stream>>>(
                tmp.k, w.k_scale, c.kv_heads, c.head_dim, c.head_dim, c, pos0, rope_offset, state.k, k_row_bytes, pos0);
            break;
        case Qwen4KvFmt::Int8:
            normalize_projected_k_seq<Qwen4KvFmt::Int8><<<dim3(c.kv_heads, T), threads, 0, stream>>>(
                tmp.k, w.k_scale, c.kv_heads, c.head_dim, c.head_dim, c, pos0, rope_offset, state.k, k_row_bytes, pos0);
            break;
        case Qwen4KvFmt::Int4:
            normalize_projected_k_seq<Qwen4KvFmt::Int4><<<dim3(c.kv_heads, T), threads, 0, stream>>>(
                tmp.k, w.k_scale, c.kv_heads, c.head_dim, c.head_dim, c, pos0, rope_offset, state.k, k_row_bytes, pos0);
            break;
    }
    const int n_groups = kv_width / 32;
    const int warps = threads >> 5;
    switch (state.v_fmt) {
        case Qwen4KvFmt::Fp16:
            append_values_seq<<<dim3((kv_width + threads - 1) / threads, T), threads, 0, stream>>>(
                tmp.v, reinterpret_cast<__half*>(state.v), kv_width, pos0);
            break;
        case Qwen4KvFmt::Int8:
            append_values_quant_seq<Qwen4KvFmt::Int8><<<dim3((n_groups + warps - 1) / warps, T), threads, 0, stream>>>(
                tmp.v, state.v, v_row_bytes, kv_width, pos0);
            break;
        case Qwen4KvFmt::Int4:
            append_values_quant_seq<Qwen4KvFmt::Int4><<<dim3((n_groups + warps - 1) / warps, T), threads, 0, stream>>>(
                tmp.v, state.v, v_row_bytes, kv_width, pos0);
            break;
    }
    if (state.l1_k && state.l1_group_slot && state.l1_slot_group && T > 0) {
        const int g0 = pos0 / c.group;
        const int g1 = (pos0 + T - 1) / c.group;
        const int ng = g1 - g0 + 1;
        l1_invalidate_range_kernel<<<(ng + threads - 1) / threads, threads, 0, stream>>>(
            state.l1_group_slot, state.l1_slot_group, g0, ng, state.l1_max_groups);
    }
}

__global__ void score_tokens_fast(const float* q, const __half* keys, const int* ids,
                                   float* scores, Qwen4SparseConfig c, int count) {
    __shared__ float sq[256];
    const int head = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (threadIdx.x < c.head_dim) {
        sq[threadIdx.x] = q[size_t(head) * c.head_dim + threadIdx.x];
    }
    __syncthreads();
    const int idx = blockIdx.x * 8 + warp;
    if (idx >= count) return;
    const int token = ids ? ids[idx] : idx;
    const int kv = head / (c.heads / c.kv_heads);
    const __half* key = keys + (size_t(token) * c.kv_heads + kv) * c.head_dim;
    float dot = 0.0f;
    for (int i = lane; i < c.head_dim; i += 32) {
        dot += sq[i] * __half2float(__ldg(key + i));
    }
    dot = warp_sum(dot);
    if (lane == 0) {
        scores[size_t(head) * count + idx] = dot * rsqrtf(float(c.head_dim));
    }
}

__global__ void score_tokens(const float* q, const __half* keys, const int* ids,
                             float* scores, Qwen4SparseConfig c, int count) {
    __shared__ float reduction[32];
    const int token = ids ? ids[blockIdx.x] : blockIdx.x;
    const int head = blockIdx.y;
    const int kv = head / (c.heads / c.kv_heads);
    const int i = threadIdx.x;
    const __half* key = keys + (size_t(token) * c.kv_heads + kv) * c.head_dim;
    const float dot = block_sum(i < c.head_dim ? q[head * c.head_dim + i] * __half2float(key[i]) : 0.0f,
                                reduction);
    if (i == 0) {
        scores[head * count + blockIdx.x] = dot * rsqrtf(float(c.head_dim));
    }
}

void launch_score_tokens(const float* q_norm, const __half* keys, const int* ids,
                         float* logits, Qwen4SparseConfig c, int count, cudaStream_t stream) {
    if (c.head_dim <= 256) {
        score_tokens_fast<<<dim3((count + 7) / 8, c.heads), 256, 0, stream>>>(
            q_norm, keys, ids, logits, c, count);
    } else {
        score_tokens<<<dim3(count, c.heads), 256, 0, stream>>>(
            q_norm, keys, ids, logits, c, count);
    }
}

template <bool TO_HALF>
__global__ void combine_tokens_impl(float* scores, const __half* values, const int* ids,
                                    const float* projected_q, void* mixed_raw, Qwen4SparseConfig c, int count) {
    __shared__ float reduction[32];
    __shared__ float factors[2];
    const int head = blockIdx.x;
    float* row = scores + size_t(head) * count;
    float local_max = -INFINITY;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        local_max = fmaxf(local_max, row[i]);
    }
    for (int o = 16; o > 0; o >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    }
    if ((threadIdx.x & 31) == 0) {
        reduction[threadIdx.x >> 5] = local_max;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float maximum = -INFINITY;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) {
            maximum = fmaxf(maximum, reduction[w]);
        }
        factors[0] = maximum;
    }
    __syncthreads();
    float partial = 0.0f;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const float e = expf(row[i] - factors[0]);
        row[i] = e;
        partial += e;
    }
    const float sum = block_sum(partial, reduction);
    if (threadIdx.x == 0) {
        factors[1] = 1.0f / sum;
    }
    __syncthreads();
    const int d = threadIdx.x;
    if (d < c.head_dim) {
        const int kv = head / (c.heads / c.kv_heads);
        float result = 0.0f;
        for (int i = 0; i < count; ++i) {
            const int token = ids ? ids[i] : i;
            result += row[i] * __half2float(__ldg(&values[(size_t(token) * c.kv_heads + kv) * c.head_dim + d]));
        }
        const float gate = projected_q[(2 * head + 1) * c.head_dim + d];
        const float val = result * factors[1] / (1.0f + expf(-gate));
        const size_t dst = size_t(head) * c.head_dim + d;
        if constexpr (TO_HALF) {
            reinterpret_cast<__half*>(mixed_raw)[dst] = __float2half_rn(fminf(fmaxf(val, -65504.0f), 65504.0f));
        } else {
            reinterpret_cast<float*>(mixed_raw)[dst] = val;
        }
    }
}

void combine_tokens_f(float* scores, const __half* values, const int* ids,
                      const float* projected_q, float* mixed, Qwen4SparseConfig c, int count, cudaStream_t stream) {
    combine_tokens_impl<false><<<c.heads, 256, 0, stream>>>(scores, values, ids, projected_q, mixed, c, count);
}

void combine_tokens_h(float* scores, const __half* values, const int* ids,
                      const float* projected_q, __half* mixed_h, Qwen4SparseConfig c, int count, cudaStream_t stream) {
    combine_tokens_impl<true><<<c.heads, 256, 0, stream>>>(scores, values, ids, projected_q, mixed_h, c, count);
}

__global__ void qsa_flash_split_kernel(const float* __restrict__ q, const __half* __restrict__ keys,
                                         const __half* __restrict__ values, const int* __restrict__ ids,
                                         float* __restrict__ part_o, float* __restrict__ part_m,
                                         float* __restrict__ part_l, Qwen4SparseConfig c, int count) {
    __shared__ float sq[256];
    __shared__ float tile_s[8];
    __shared__ int tile_tok[8];

    const int head = blockIdx.x;
    const int sp = blockIdx.y;
    const int splits = gridDim.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < c.head_dim) {
        sq[tid] = q[size_t(head) * c.head_dim + tid] * rsqrtf(float(c.head_dim));
    }
    __syncthreads();

    const int per = (count + splits - 1) / splits;
    const int i_beg = sp * per;
    const int i_end = min(count, i_beg + per);
    const int kv = head / (c.heads / c.kv_heads);
    const size_t kv_stride = size_t(c.kv_heads) * c.head_dim;

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;

    for (int base = i_beg; base < i_end; base += 8) {
        const int n_tile = min(8, i_end - base);
        if (warp < n_tile) {
            const int token = ids ? ids[base + warp] : (base + warp);
            const __half* key = keys + size_t(token) * kv_stride + size_t(kv) * c.head_dim;
            float dot = 0.0f;
            if ((c.head_dim & 3) == 0 && (reinterpret_cast<uintptr_t>(key) & 7) == 0) {
                const uint2* k4 = reinterpret_cast<const uint2*>(key);
                const int hd4 = c.head_dim >> 2;
                for (int i = lane; i < hd4; i += 32) {
                    const uint2 p = __ldg(k4 + i);
                    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&p.x));
                    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&p.y));
                    const int d0 = i * 4;
                    dot = fmaf(sq[d0], a.x, fmaf(sq[d0 + 1], a.y, fmaf(sq[d0 + 2], b.x, fmaf(sq[d0 + 3], b.y, dot))));
                }
            } else if ((c.head_dim & 1) == 0 && (reinterpret_cast<uintptr_t>(key) & 3) == 0) {
                const __half2* k2 = reinterpret_cast<const __half2*>(key);
                const int hd2 = c.head_dim >> 1;
                for (int i = lane; i < hd2; i += 32) {
                    const float2 a = __half22float2(__ldg(k2 + i));
                    const int d0 = i * 2;
                    dot = fmaf(sq[d0], a.x, fmaf(sq[d0 + 1], a.y, dot));
                }
            } else {
                for (int i = lane; i < c.head_dim; i += 32) {
                    dot += sq[i] * __half2float(__ldg(key + i));
                }
            }
            dot = warp_sum(dot);
            if (lane == 0) {
                tile_s[warp] = dot;
                tile_tok[warp] = token;
            }
        }
        __syncthreads();

        if (tid < c.head_dim) {
            float tile_max = m;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < n_tile) tile_max = fmaxf(tile_max, tile_s[w]);
            }
            const float scale_old = (m > -INFINITY) ? expf(m - tile_max) : 0.0f;
            acc *= scale_old;
            l *= scale_old;
            const size_t v_base = size_t(kv) * c.head_dim + tid;
            for (int w = 0; w < n_tile; ++w) {
                const float p = expf(tile_s[w] - tile_max);
                l += p;
                acc = fmaf(p, __half2float(__ldg(&values[size_t(tile_tok[w]) * kv_stride + v_base])), acc);
            }
            m = tile_max;
        }
        __syncthreads();
    }

    const size_t part_idx = size_t(head) * splits + sp;
    if (tid < c.head_dim) {
        part_o[part_idx * c.head_dim + tid] = acc;
    }
    if (tid == 0) {
        part_m[part_idx] = m;
        part_l[part_idx] = l;
    }
}

template <bool TO_HALF>
__global__ void qsa_flash_reduce_kernel(const float* __restrict__ part_o, const float* __restrict__ part_m,
                                        const float* __restrict__ part_l, const float* __restrict__ projected_q,
                                        void* __restrict__ mixed_raw, Qwen4SparseConfig c, int splits) {
    const int head = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= c.head_dim) return;
    const size_t base = size_t(head) * splits;
    float max_m = -INFINITY;
    for (int sp = 0; sp < splits; ++sp) {
        max_m = fmaxf(max_m, part_m[base + sp]);
    }
    float sum_l = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        const float ms = part_m[base + sp];
        const float w = (ms > -INFINITY) ? expf(ms - max_m) : 0.0f;
        sum_l += part_l[base + sp] * w;
        acc = fmaf(part_o[(base + sp) * c.head_dim + d], w, acc);
    }
    const float gate = projected_q[(2 * head + 1) * c.head_dim + d];
    const float val = ((sum_l > 0.0f) ? (acc / sum_l) : 0.0f) / (1.0f + expf(-gate));
    const size_t dst = size_t(head) * c.head_dim + d;
    if constexpr (TO_HALF) {
        reinterpret_cast<__half*>(mixed_raw)[dst] = __float2half_rn(fminf(fmaxf(val, -65504.0f), 65504.0f));
    } else {
        reinterpret_cast<float*>(mixed_raw)[dst] = val;
    }
}

void launch_flash_sparse_attn(const float* q_norm, const __half* keys, const __half* values,
                              const int* ids, const float* q_proj, void* mixed_out,
                              Qwen4SparseConfig c, int count, const Qwen4SparseScratch& tmp,
                              bool to_half, cudaStream_t stream) {
    if (tmp.flash_o && tmp.flash_m && tmp.flash_l && tmp.flash_max_splits > 0 && c.head_dim <= 256) {
        const int splits = (count <= 64) ? 1 : std::min(tmp.flash_max_splits, (count + 63) / 64);
        qsa_flash_split_kernel<<<dim3(c.heads, splits), 256, 0, stream>>>(
            q_norm, keys, values, ids, tmp.flash_o, tmp.flash_m, tmp.flash_l, c, count);
        if (to_half) {
            qsa_flash_reduce_kernel<true><<<c.heads, 256, 0, stream>>>(
                tmp.flash_o, tmp.flash_m, tmp.flash_l, q_proj, mixed_out, c, splits);
        } else {
            qsa_flash_reduce_kernel<false><<<c.heads, 256, 0, stream>>>(
                tmp.flash_o, tmp.flash_m, tmp.flash_l, q_proj, mixed_out, c, splits);
        }
        return;
    }
    launch_score_tokens(q_norm, keys, ids, tmp.logits, c, count, stream);
    if (to_half) {
        combine_tokens_h(tmp.logits, values, ids, q_proj, reinterpret_cast<__half*>(mixed_out), c, count, stream);
    } else {
        combine_tokens_f(tmp.logits, values, ids, q_proj, reinterpret_cast<float*>(mixed_out), c, count, stream);
    }
}

void attend_sparse_token(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                       const Qwen4SparseState& state, const Qwen4SparseScratch& tmp,
                       const float* q_proj, const float* q_norm, const float* index_qk,
                       float* mixed_out, int pos, int rope_offset, cudaStream_t stream,
                       cudaEvent_t e_idx = nullptr, cudaEvent_t e_gather = nullptr) {
    constexpr int threads = 256;
    const int kv_width = c.kv_heads * c.head_dim;
    const int groups = (pos + 1) / c.group;
    const int keep = c.budget / c.group;
    const int n_groups = (groups > keep) ? keep : groups;
    const bool use_l1 = can_use_kv_l1(state, tmp, n_groups, groups);
    const int* ids = nullptr;
    int count = pos + 1;
    if (groups > keep) {
        count = keep * c.group + (pos + 1) % c.group;
        normalize_projected<<<c.index_heads, threads, 0, stream>>>(
            index_qk, w.index_q_scale, c.index_dim, c.index_dim, c, pos + rope_offset, tmp.index_q_norm, nullptr);
        score_groups<<<(groups + index_warps - 1) / index_warps, index_threads, 0, stream>>>(
            tmp.index_q_norm, state.index_keys, tmp.group_ranks, c, groups);
        size_t workspace_bytes = tmp.sort_workspace_bytes;
        QV_CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(
            tmp.sort_workspace, workspace_bytes, tmp.group_ranks, tmp.sorted_group_ranks,
            groups, 32, 64, stream));
        if (use_l1) {
            launch_l1_lookup(state, tmp, tmp.sorted_group_ranks, n_groups, groups, count, c.group, stream);
        } else {
            expand_selected<<<(count + threads - 1) / threads, threads, 0, stream>>>(
                tmp.sorted_group_ranks, tmp.selected, keep * c.group, count, c.group, groups);
            ids = tmp.selected;
        }
    } else if (use_l1) {
        launch_l1_lookup(state, tmp, nullptr, n_groups, groups, count, c.group, stream);
    }
    if (e_idx) QV_CUDA_CHECK(cudaEventRecord(e_idx, stream));

    const __half* keys = nullptr;
    const __half* values = nullptr;
    if (use_l1) {
        launch_gather_kv(state.k, state.v, tmp.miss_src_ids, state.l1_k, state.l1_v, count, kv_width,
                         state.k_fmt, state.v_fmt, stream, tmp.miss_count, 0, tmp.miss_dst_ids);
        keys = state.l1_k;
        values = state.l1_v;
        ids = tmp.t1_gather_idx;
    } else if (tmp.gathered_k) {
        launch_gather_kv(state.k, state.v, ids, tmp.gathered_k, tmp.gathered_v, count, kv_width,
                         state.k_fmt, state.v_fmt, stream);
        keys = tmp.gathered_k;
        values = tmp.gathered_v;
        ids = nullptr;
    } else {
        keys = reinterpret_cast<const __half*>(state.k);
        values = reinterpret_cast<const __half*>(state.v);
    }
    if (e_gather) QV_CUDA_CHECK(cudaEventRecord(e_gather, stream));
    launch_flash_sparse_attn(q_norm, keys, values, ids, q_proj, mixed_out, c, count, tmp, false, stream);
}

} // namespace

size_t qwen4_sparse_sort_workspace_size(int groups) {
    size_t bytes = 0;
    const uint64_t* input = nullptr;
    uint64_t* output = nullptr;
    QV_CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(nullptr, bytes, input, output, groups, 32, 64));
    return bytes;
}

void qwen4_sparse_invalidate_l1(const Qwen4SparseState& state, cudaStream_t stream) {
    if (!state.l1_k) return;
    QV_CUDA_CHECK(cudaMemsetAsync(state.l1_group_slot, 0xFF, size_t(state.l1_max_groups) * sizeof(int), stream));
    QV_CUDA_CHECK(cudaMemsetAsync(state.l1_slot_group, 0xFF, size_t(state.l1_cap_groups) * sizeof(int), stream));
    QV_CUDA_CHECK(cudaMemsetAsync(state.l1_slot_stamp, 0, size_t(state.l1_cap_groups) * sizeof(uint32_t), stream));
    QV_CUDA_CHECK(cudaMemsetAsync(state.l1_meta, 0, 2 * sizeof(uint32_t), stream));
}

void qwen4_sparse_attention(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                            const Qwen4SparseState& state, const Qwen4SparseScratch& tmp,
                            const float* input, float* output, int pos,
                            cudaStream_t stream,
                            bool cache_only, int rope_offset) {
    constexpr int threads = 256;
    if (pos < 0 || pos >= state.capacity || c.kv_heads <= 0 || c.heads <= 0 || c.heads % c.kv_heads ||
        c.head_dim <= 0 || c.head_dim > threads || c.index_dim <= 0 || c.index_dim > threads ||
        c.index_heads <= 0 || c.group <= 0 || c.budget < c.group || c.rope_dim < 0 ||
        c.rope_dim % 2 || c.rope_dim > std::min(c.index_dim, c.head_dim)) {
        throw std::invalid_argument("invalid Qwen4 sparse attention dimensions or position");
    }
    const bool kv_quant = (state.k_fmt != Qwen4KvFmt::Fp16 || state.v_fmt != Qwen4KvFmt::Fp16);
    if (kv_quant && (c.head_dim % 32 != 0)) {
        throw std::invalid_argument("quantized Qwen4 KV cache requires head_dim divisible by 32");
    }
    if (!cache_only && kv_quant && !(tmp.gathered_k && tmp.gathered_v) && !(state.l1_k && state.l1_v)) {
        throw std::invalid_argument("quantized Qwen4 KV cache requires gathered_k/gathered_v or L1 KV buffers");
    }
    xsum32(input, tmp.sums, w.q.K, stream);
    if (!cache_only) gemv_q(w.q, input, tmp.sums, tmp.q, nullptr, stream);
    gemv_q(w.k, input, tmp.sums, tmp.k, nullptr, stream);
    gemv_q(w.v, input, tmp.sums, tmp.v, nullptr, stream);
    gemv_q(w.index_qk, input, tmp.sums, tmp.index_qk, nullptr, stream);

    if (!cache_only) {
        normalize_projected<<<c.heads, threads, 0, stream>>>(
            tmp.q, w.q_scale, 2 * c.head_dim, c.head_dim, c, pos + rope_offset, tmp.q_norm, nullptr);
    }
    launch_store_kv_step(c, w, state, tmp.k, tmp.v, pos, rope_offset, stream);
    append_index_key<<<1, threads, 0, stream>>>(
        tmp.index_qk + c.index_heads * c.index_dim, w.index_k_scale, state.index_sum, state.index_keys, c, pos, rope_offset);
    if (cache_only) return;

    attend_sparse_token(c, w, state, tmp, tmp.q, tmp.q_norm, tmp.index_qk, tmp.mixed, pos, rope_offset, stream);
    xsum32(tmp.mixed, tmp.sums, w.out.K, stream);
    gemv_q(w.out, tmp.mixed, tmp.sums, output, nullptr, stream);
}

static void validate_sparse_pair(const Qwen4SparseConfig& c, const Qwen4SparseState& state,
                                 const Qwen4SparseScratch& single_tmp, int pos0) {
    constexpr int threads = 256;
    if (pos0 < 0 || pos0 + 2 > state.capacity || c.kv_heads <= 0 || c.heads <= 0 || c.heads % c.kv_heads ||
        c.head_dim <= 0 || c.head_dim > threads || c.index_dim <= 0 || c.index_dim > threads ||
        c.index_heads <= 0 || c.group <= 0 || c.budget < c.group || c.rope_dim < 0 ||
        c.rope_dim % 2 || c.rope_dim > std::min(c.index_dim, c.head_dim)) {
        throw std::invalid_argument("invalid Qwen4 sparse attention pair dimensions or position");
    }
    const bool kv_quant = (state.k_fmt != Qwen4KvFmt::Fp16 || state.v_fmt != Qwen4KvFmt::Fp16);
    if (kv_quant && (c.head_dim % 32 != 0)) {
        throw std::invalid_argument("quantized Qwen4 KV cache requires head_dim divisible by 32");
    }
    if (kv_quant && !(single_tmp.gathered_k && single_tmp.gathered_v) && !(state.l1_k && state.l1_v)) {
        throw std::invalid_argument("quantized Qwen4 KV cache requires gathered_k/gathered_v or L1 KV buffers");
    }
}

void qwen4_sparse_attention_pair_proj_in(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                                         const Qwen4SparseScratch& pair_tmp, const float* input, cudaStream_t stream) {
    const int kv_width = c.kv_heads * c.head_dim;
    const int in_k = w.q.K;
    const int q_n = w.q.N;
    const int idx_n = w.index_qk.N;

    xsum32(input, pair_tmp.sums, 2 * in_k, stream);
    gemv_q_pair(w.q, input, pair_tmp.sums, pair_tmp.q,
                input + in_k, pair_tmp.sums + in_k / 32, pair_tmp.q + q_n, stream);
    gemv_q_pair_dual(w.k, w.v, input, pair_tmp.sums, pair_tmp.k, pair_tmp.v,
                     input + in_k, pair_tmp.sums + in_k / 32, pair_tmp.k + kv_width, pair_tmp.v + kv_width, stream);
    gemv_q_pair(w.index_qk, input, pair_tmp.sums, pair_tmp.index_qk,
                input + in_k, pair_tmp.sums + in_k / 32, pair_tmp.index_qk + idx_n, stream);
}

void qwen4_sparse_attention_pair_core(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                                      const Qwen4SparseState& state, const Qwen4SparseScratch& single_tmp,
                                      const Qwen4SparseScratch& pair_tmp, float* snap_index_sum,
                                      int pos0, cudaStream_t stream, int rope_offset,
                                      const Qwen4SparseSubProf* sub_prof) {
    constexpr int threads = 256;
    validate_sparse_pair(c, state, single_tmp, pos0);
    const int kv_width = c.kv_heads * c.head_dim;
    const int a = c.heads * c.head_dim;
    const int q_n = w.q.N;
    const int idx_n = w.index_qk.N;

    const int keep = c.budget / c.group;
    const int groups0 = (pos0 + 1) / c.group;
    const int groups1 = (pos0 + 2) / c.group;
    const int count0 = (groups0 > keep) ? (keep * c.group + (pos0 + 1) % c.group) : (pos0 + 1);
    const int count1 = (groups1 > keep) ? (keep * c.group + (pos0 + 2) % c.group) : (pos0 + 2);
    const int n_groups1 = (groups1 > keep) ? keep : groups1;
    const bool use_l1 = can_use_kv_l1(state, single_tmp, n_groups1, groups1);
    const bool short_dedup = !use_l1 && single_tmp.gathered_k && groups0 <= keep && groups1 <= keep &&
                             single_tmp.gathered_capacity >= count1;
    const bool long_dedup = !use_l1 && single_tmp.gathered_k && single_tmp.group_slot &&
                            groups0 > keep && groups1 > keep &&
                            groups1 <= single_tmp.max_groups &&
                            single_tmp.gathered_capacity >= count0 + count1;
    const bool pair_score = long_dedup && pair_tmp.index_q_norm && pair_tmp.group_ranks;
    const bool pair_score_l1 = use_l1 && groups0 > keep && groups1 > keep &&
                               pair_tmp.index_q_norm && pair_tmp.group_ranks;

    if (pair_score_l1) {
        for (int t = 0; t < 2; ++t) {
            const int pos = pos0 + t;
            const float* q_t = pair_tmp.q + size_t(t) * q_n;
            const float* k_t = pair_tmp.k + size_t(t) * kv_width;
            const float* v_t = pair_tmp.v + size_t(t) * kv_width;
            const float* iqk_t = pair_tmp.index_qk + size_t(t) * idx_n;
            float* qnorm_t = pair_tmp.q_norm + size_t(t) * a;
            float* iq_norm_t = (t == 0) ? single_tmp.index_q_norm : pair_tmp.index_q_norm;

            normalize_projected<<<c.heads, threads, 0, stream>>>(
                q_t, w.q_scale, 2 * c.head_dim, c.head_dim, c, pos + rope_offset, qnorm_t, nullptr);
            launch_store_kv_step(c, w, state, k_t, v_t, pos, rope_offset, stream);
            append_index_key<<<1, threads, 0, stream>>>(
                iqk_t + c.index_heads * c.index_dim, w.index_k_scale, state.index_sum, state.index_keys, c, pos, rope_offset);
            if (t == 0 && snap_index_sum) {
                QV_CUDA_CHECK(cudaMemcpyAsync(snap_index_sum, state.index_sum, size_t(c.index_dim) * sizeof(float),
                                              cudaMemcpyDeviceToDevice, stream));
            }
            normalize_projected<<<c.index_heads, threads, 0, stream>>>(
                iqk_t, w.index_q_scale, c.index_dim, c.index_dim, c, pos + rope_offset, iq_norm_t, nullptr);
        }
        score_groups_pair<<<(groups1 + index_warps - 1) / index_warps, index_threads, 0, stream>>>(
            single_tmp.index_q_norm, pair_tmp.index_q_norm, state.index_keys,
            single_tmp.group_ranks, pair_tmp.group_ranks, c, groups0, groups1);

        size_t workspace_bytes = single_tmp.sort_workspace_bytes;
        QV_CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(
            single_tmp.sort_workspace, workspace_bytes, single_tmp.group_ranks, single_tmp.sorted_group_ranks,
            groups0, 32, 64, stream));
        launch_l1_lookup(state, single_tmp, single_tmp.sorted_group_ranks, keep, groups0, count0, c.group, stream);
        if (sub_prof && sub_prof->e_idx0) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_idx0, stream));
        launch_gather_kv(state.k, state.v, single_tmp.miss_src_ids, state.l1_k, state.l1_v,
                         count0, kv_width, state.k_fmt, state.v_fmt, stream,
                         single_tmp.miss_count, 0, single_tmp.miss_dst_ids);
        if (sub_prof && sub_prof->e_gather0) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_gather0, stream));
        launch_flash_sparse_attn(pair_tmp.q_norm, state.l1_k, state.l1_v, single_tmp.t1_gather_idx,
                                 pair_tmp.q, pair_tmp.mixed, c, count0, single_tmp, false, stream);
        if (sub_prof && sub_prof->e_attn0) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_attn0, stream));

        workspace_bytes = single_tmp.sort_workspace_bytes;
        QV_CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(
            single_tmp.sort_workspace, workspace_bytes, pair_tmp.group_ranks, single_tmp.sorted_group_ranks,
            groups1, 32, 64, stream));
        launch_l1_lookup(state, single_tmp, single_tmp.sorted_group_ranks, keep, groups1, count1, c.group, stream);
        if (sub_prof && sub_prof->e_idx1) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_idx1, stream));
        launch_gather_kv(state.k, state.v, single_tmp.miss_src_ids, state.l1_k, state.l1_v,
                         count1, kv_width, state.k_fmt, state.v_fmt, stream,
                         single_tmp.miss_count, 0, single_tmp.miss_dst_ids);
        if (sub_prof && sub_prof->e_gather1) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_gather1, stream));
        launch_flash_sparse_attn(pair_tmp.q_norm + a, state.l1_k, state.l1_v, single_tmp.t1_gather_idx,
                                 pair_tmp.q + q_n, pair_tmp.mixed + a, c, count1, single_tmp, false, stream);
        if (sub_prof && sub_prof->e_attn1) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_attn1, stream));
    } else if (pair_score) {
        for (int t = 0; t < 2; ++t) {
            const int pos = pos0 + t;
            const float* q_t = pair_tmp.q + size_t(t) * q_n;
            const float* k_t = pair_tmp.k + size_t(t) * kv_width;
            const float* v_t = pair_tmp.v + size_t(t) * kv_width;
            const float* iqk_t = pair_tmp.index_qk + size_t(t) * idx_n;
            float* qnorm_t = pair_tmp.q_norm + size_t(t) * a;
            float* iq_norm_t = (t == 0) ? single_tmp.index_q_norm : pair_tmp.index_q_norm;

            normalize_projected<<<c.heads, threads, 0, stream>>>(
                q_t, w.q_scale, 2 * c.head_dim, c.head_dim, c, pos + rope_offset, qnorm_t, nullptr);
            launch_store_kv_step(c, w, state, k_t, v_t, pos, rope_offset, stream);
            append_index_key<<<1, threads, 0, stream>>>(
                iqk_t + c.index_heads * c.index_dim, w.index_k_scale, state.index_sum, state.index_keys, c, pos, rope_offset);
            if (t == 0 && snap_index_sum) {
                QV_CUDA_CHECK(cudaMemcpyAsync(snap_index_sum, state.index_sum, size_t(c.index_dim) * sizeof(float),
                                              cudaMemcpyDeviceToDevice, stream));
            }
            normalize_projected<<<c.index_heads, threads, 0, stream>>>(
                iqk_t, w.index_q_scale, c.index_dim, c.index_dim, c, pos + rope_offset, iq_norm_t, nullptr);
        }
        score_groups_pair<<<(groups1 + index_warps - 1) / index_warps, index_threads, 0, stream>>>(
            single_tmp.index_q_norm, pair_tmp.index_q_norm, state.index_keys,
            single_tmp.group_ranks, pair_tmp.group_ranks, c, groups0, groups1);

        size_t workspace_bytes = single_tmp.sort_workspace_bytes;
        QV_CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(
            single_tmp.sort_workspace, workspace_bytes, single_tmp.group_ranks, single_tmp.sorted_group_ranks,
            groups0, 32, 64, stream));
        expand_selected<<<(count0 + threads - 1) / threads, threads, 0, stream>>>(
            single_tmp.sorted_group_ranks, single_tmp.selected, keep * c.group, count0, c.group, groups0);
        if (sub_prof && sub_prof->e_idx0) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_idx0, stream));

        launch_gather_kv(state.k, state.v, single_tmp.selected, single_tmp.gathered_k, single_tmp.gathered_v,
                         count0, kv_width, state.k_fmt, state.v_fmt, stream);
        if (sub_prof && sub_prof->e_gather0) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_gather0, stream));
        launch_flash_sparse_attn(pair_tmp.q_norm, single_tmp.gathered_k, single_tmp.gathered_v, nullptr,
                                 pair_tmp.q, pair_tmp.mixed, c, count0, single_tmp, false, stream);
        mark_selected_groups_from_ids<<<(keep + threads - 1) / threads, threads, 0, stream>>>(
            single_tmp.selected, single_tmp.group_slot, keep, c.group);
        if (sub_prof && sub_prof->e_attn0) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_attn0, stream));

        workspace_bytes = single_tmp.sort_workspace_bytes;
        QV_CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(
            single_tmp.sort_workspace, workspace_bytes, pair_tmp.group_ranks, single_tmp.sorted_group_ranks,
            groups1, 32, 64, stream));
        QV_CUDA_CHECK(cudaMemsetAsync(single_tmp.miss_count, 0, sizeof(int), stream));
        diff_selected_t1<<<(keep + threads - 1) / threads, threads, 0, stream>>>(
            single_tmp.sorted_group_ranks, single_tmp.group_slot, single_tmp.t1_gather_idx,
            single_tmp.miss_src_ids, single_tmp.miss_count, keep, c.group, count0);
        const int full_count1 = keep * c.group;
        if (count1 > full_count1) {
            append_tail_t1<<<1, 32, 0, stream>>>(
                single_tmp.t1_gather_idx, single_tmp.miss_src_ids, single_tmp.miss_count,
                full_count1, count1, groups1 * c.group, count0);
        }
        if (sub_prof && sub_prof->e_idx1) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_idx1, stream));
        launch_gather_kv(state.k, state.v, single_tmp.miss_src_ids,
                         single_tmp.gathered_k, single_tmp.gathered_v, count1, kv_width,
                         state.k_fmt, state.v_fmt, stream, single_tmp.miss_count, count0);
        if (sub_prof && sub_prof->e_gather1) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_gather1, stream));
        launch_flash_sparse_attn(pair_tmp.q_norm + a, single_tmp.gathered_k, single_tmp.gathered_v,
                                 single_tmp.t1_gather_idx, pair_tmp.q + q_n, pair_tmp.mixed + a,
                                 c, count1, single_tmp, false, stream);
        unmark_selected_groups_from_ids<<<(keep + threads - 1) / threads, threads, 0, stream>>>(
            single_tmp.selected, single_tmp.group_slot, keep, c.group);
        if (sub_prof && sub_prof->e_attn1) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_attn1, stream));
    } else for (int t = 0; t < 2; ++t) {
        const int pos = pos0 + t;
        const float* q_t = pair_tmp.q + size_t(t) * q_n;
        const float* k_t = pair_tmp.k + size_t(t) * kv_width;
        const float* v_t = pair_tmp.v + size_t(t) * kv_width;
        const float* iqk_t = pair_tmp.index_qk + size_t(t) * idx_n;
        float* qnorm_t = pair_tmp.q_norm + size_t(t) * a;
        float* mixed_t = pair_tmp.mixed + size_t(t) * a;

        normalize_projected<<<c.heads, threads, 0, stream>>>(
            q_t, w.q_scale, 2 * c.head_dim, c.head_dim, c, pos + rope_offset, qnorm_t, nullptr);
        launch_store_kv_step(c, w, state, k_t, v_t, pos, rope_offset, stream);
        append_index_key<<<1, threads, 0, stream>>>(
            iqk_t + c.index_heads * c.index_dim, w.index_k_scale, state.index_sum, state.index_keys, c, pos, rope_offset);
        if (t == 0 && snap_index_sum) {
            QV_CUDA_CHECK(cudaMemcpyAsync(snap_index_sum, state.index_sum, size_t(c.index_dim) * sizeof(float),
                                          cudaMemcpyDeviceToDevice, stream));
        }

        if (t == 0) {
            attend_sparse_token(c, w, state, single_tmp, q_t, qnorm_t, iqk_t, mixed_t, pos, rope_offset, stream,
                                sub_prof ? sub_prof->e_idx0 : nullptr,
                                sub_prof ? sub_prof->e_gather0 : nullptr);
            if (long_dedup) {
                mark_selected_groups_from_ids<<<(keep + threads - 1) / threads, threads, 0, stream>>>(
                    single_tmp.selected, single_tmp.group_slot, keep, c.group);
            }
            if (sub_prof && sub_prof->e_attn0) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_attn0, stream));
        } else if (short_dedup) {
            if (sub_prof && sub_prof->e_idx1) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_idx1, stream));
            const size_t k_row_bytes = qwen4_kv_row_bytes(kv_width, state.k_fmt);
            const size_t v_row_bytes = qwen4_kv_row_bytes(kv_width, state.v_fmt);
            launch_gather_kv(state.k + size_t(pos) * k_row_bytes,
                             state.v + size_t(pos) * v_row_bytes,
                             nullptr,
                             single_tmp.gathered_k + size_t(pos) * kv_width,
                             single_tmp.gathered_v + size_t(pos) * kv_width,
                             1, kv_width, state.k_fmt, state.v_fmt, stream);
            if (sub_prof && sub_prof->e_gather1) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_gather1, stream));
            launch_flash_sparse_attn(qnorm_t, single_tmp.gathered_k, single_tmp.gathered_v, nullptr,
                                     q_t, mixed_t, c, count1, single_tmp, false, stream);
            if (sub_prof && sub_prof->e_attn1) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_attn1, stream));
        } else if (long_dedup) {
            normalize_projected<<<c.index_heads, threads, 0, stream>>>(
                iqk_t, w.index_q_scale, c.index_dim, c.index_dim, c, pos + rope_offset, single_tmp.index_q_norm, nullptr);
            score_groups<<<(groups1 + index_warps - 1) / index_warps, index_threads, 0, stream>>>(
                single_tmp.index_q_norm, state.index_keys, single_tmp.group_ranks, c, groups1);
            size_t workspace_bytes = single_tmp.sort_workspace_bytes;
            QV_CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(
                single_tmp.sort_workspace, workspace_bytes, single_tmp.group_ranks, single_tmp.sorted_group_ranks,
                groups1, 32, 64, stream));
            QV_CUDA_CHECK(cudaMemsetAsync(single_tmp.miss_count, 0, sizeof(int), stream));
            diff_selected_t1<<<(keep + threads - 1) / threads, threads, 0, stream>>>(
                single_tmp.sorted_group_ranks, single_tmp.group_slot, single_tmp.t1_gather_idx,
                single_tmp.miss_src_ids, single_tmp.miss_count, keep, c.group, count0);
            const int full_count1 = keep * c.group;
            if (count1 > full_count1) {
                append_tail_t1<<<1, 32, 0, stream>>>(
                    single_tmp.t1_gather_idx, single_tmp.miss_src_ids, single_tmp.miss_count,
                    full_count1, count1, groups1 * c.group, count0);
            }
            if (sub_prof && sub_prof->e_idx1) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_idx1, stream));
            launch_gather_kv(state.k, state.v, single_tmp.miss_src_ids,
                             single_tmp.gathered_k, single_tmp.gathered_v, count1, kv_width,
                             state.k_fmt, state.v_fmt, stream, single_tmp.miss_count, count0);
            if (sub_prof && sub_prof->e_gather1) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_gather1, stream));
            launch_flash_sparse_attn(qnorm_t, single_tmp.gathered_k, single_tmp.gathered_v, single_tmp.t1_gather_idx,
                                     q_t, mixed_t, c, count1, single_tmp, false, stream);
            unmark_selected_groups_from_ids<<<(keep + threads - 1) / threads, threads, 0, stream>>>(
                single_tmp.selected, single_tmp.group_slot, keep, c.group);
            if (sub_prof && sub_prof->e_attn1) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_attn1, stream));
        } else {
            attend_sparse_token(c, w, state, single_tmp, q_t, qnorm_t, iqk_t, mixed_t, pos, rope_offset, stream,
                                sub_prof ? sub_prof->e_idx1 : nullptr,
                                sub_prof ? sub_prof->e_gather1 : nullptr);
            if (sub_prof && sub_prof->e_attn1) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_attn1, stream));
        }
    }
}

void qwen4_sparse_attention_pair_proj_out(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                                          const Qwen4SparseScratch& pair_tmp, float* output, cudaStream_t stream) {
    const int a = c.heads * c.head_dim;
    xsum32(pair_tmp.mixed, pair_tmp.sums, 2 * a, stream);
    gemv_q_pair(w.out, pair_tmp.mixed, pair_tmp.sums, output,
                pair_tmp.mixed + a, pair_tmp.sums + a / 32, output + w.out.N, stream);
}

void qwen4_sparse_attention_pair(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                                 const Qwen4SparseState& state, const Qwen4SparseScratch& single_tmp,
                                 const Qwen4SparseScratch& pair_tmp, const float* input, float* output,
                                 float* snap_index_sum, int pos0, cudaStream_t stream,
                                 int rope_offset, const Qwen4SparseSubProf* sub_prof) {
    validate_sparse_pair(c, state, single_tmp, pos0);
    qwen4_sparse_attention_pair_proj_in(c, w, pair_tmp, input, stream);
    if (sub_prof && sub_prof->e_proj_in) QV_CUDA_CHECK(cudaEventRecord(sub_prof->e_proj_in, stream));
    qwen4_sparse_attention_pair_core(c, w, state, single_tmp, pair_tmp, snap_index_sum, pos0, stream,
                                     rope_offset, sub_prof);
    qwen4_sparse_attention_pair_proj_out(c, w, pair_tmp, output, stream);
}

void qwen4_sparse_attention_seq(LinearPrefill& lp, const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                                const Qwen4SparseState& state, const Qwen4SparseScratch& single_tmp,
                                const Qwen4SparseSeqScratch& tmp, const __half* input_h, float* output,
                                int pos0, int T, cudaStream_t stream,
                                bool cache_only, int rope_offset) {
    if (T <= 0) return;
    constexpr int threads = 256;
    if (pos0 < 0 || pos0 + T > state.capacity || c.kv_heads <= 0 || c.heads <= 0 || c.heads % c.kv_heads ||
        c.head_dim <= 0 || c.head_dim > threads || c.index_dim <= 0 || c.index_dim > threads ||
        c.index_heads <= 0 || c.group <= 0 || c.budget < c.group || c.rope_dim < 0 ||
        c.rope_dim % 2 || c.rope_dim > std::min(c.index_dim, c.head_dim)) {
        throw std::invalid_argument("invalid Qwen4 sparse attention seq dimensions or position");
    }

    const bool kv_quant = (state.k_fmt != Qwen4KvFmt::Fp16 || state.v_fmt != Qwen4KvFmt::Fp16);
    if (kv_quant && (c.head_dim % 32 != 0)) {
        throw std::invalid_argument("quantized Qwen4 KV cache requires head_dim divisible by 32");
    }
    if (!cache_only && kv_quant && !(single_tmp.gathered_k && single_tmp.gathered_v) && !(state.l1_k && state.l1_v)) {
        throw std::invalid_argument("quantized Qwen4 KV cache requires gathered_k/gathered_v or L1 KV buffers");
    }

    const int kv_width = c.kv_heads * c.head_dim;
    const int a = c.heads * c.head_dim;
    const int index_qk_stride = (c.index_heads + 1) * c.index_dim;

    if (!cache_only) linear_seq(lp, w.q, input_h, T, tmp.q, stream);
    linear_seq(lp, w.k, input_h, T, tmp.k, stream);
    linear_seq(lp, w.v, input_h, T, tmp.v, stream);
    linear_seq(lp, w.index_qk, input_h, T, tmp.index_qk, stream);

    if (!cache_only) {
        normalize_projected_seq<<<dim3(c.heads, T), threads, 0, stream>>>(
            tmp.q, w.q_scale, c.heads, 2 * c.head_dim, c.head_dim, c, pos0, rope_offset, tmp.q_norm, nullptr, 0);
    }
    launch_store_kv_seq(c, w, state, tmp, pos0, T, rope_offset, stream);
    append_index_key_seq<<<1, threads, 0, stream>>>(
        tmp.index_qk, index_qk_stride, c.index_heads * c.index_dim,
        w.index_k_scale, state.index_sum, state.index_keys, c, pos0, T, rope_offset);
    if (cache_only) return;

    const int keep = c.budget / c.group;
    const bool shared_gather = single_tmp.gathered_k != nullptr && ((pos0 + T) / c.group <= keep);
    if (shared_gather) {
        launch_gather_kv(state.k, state.v, nullptr, single_tmp.gathered_k, single_tmp.gathered_v,
                         pos0 + T, kv_width, state.k_fmt, state.v_fmt, stream);
    }

    for (int t = 0; t < T; ++t) {
        const int pos = pos0 + t;
        const int groups = (pos + 1) / c.group;
        const int n_groups = (groups > keep) ? keep : groups;
        const bool use_l1 = !shared_gather && can_use_kv_l1(state, single_tmp, n_groups, groups);
        const int* ids = nullptr;
        int count = pos + 1;
        if (groups > keep) {
            count = keep * c.group + (pos + 1) % c.group;
            normalize_projected<<<c.index_heads, threads, 0, stream>>>(
                tmp.index_qk + size_t(t) * index_qk_stride, w.index_q_scale,
                c.index_dim, c.index_dim, c, pos + rope_offset, single_tmp.index_q_norm, nullptr);
            score_groups<<<(groups + index_warps - 1) / index_warps, index_threads, 0, stream>>>(
                single_tmp.index_q_norm, state.index_keys, single_tmp.group_ranks, c, groups);
            size_t workspace_bytes = single_tmp.sort_workspace_bytes;
            QV_CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(
                single_tmp.sort_workspace, workspace_bytes, single_tmp.group_ranks, single_tmp.sorted_group_ranks,
                groups, 32, 64, stream));
            if (use_l1) {
                launch_l1_lookup(state, single_tmp, single_tmp.sorted_group_ranks, n_groups, groups, count, c.group, stream);
            } else {
                expand_selected<<<(count + threads - 1) / threads, threads, 0, stream>>>(
                    single_tmp.sorted_group_ranks, single_tmp.selected, keep * c.group, count, c.group, groups);
                ids = single_tmp.selected;
            }
        } else if (use_l1) {
            launch_l1_lookup(state, single_tmp, nullptr, n_groups, groups, count, c.group, stream);
        }
        const __half* keys = nullptr;
        const __half* values = nullptr;
        if (shared_gather) {
            keys = single_tmp.gathered_k;
            values = single_tmp.gathered_v;
            ids = nullptr;
        } else if (use_l1) {
            launch_gather_kv(state.k, state.v, single_tmp.miss_src_ids, state.l1_k, state.l1_v,
                             count, kv_width, state.k_fmt, state.v_fmt, stream,
                             single_tmp.miss_count, 0, single_tmp.miss_dst_ids);
            keys = state.l1_k;
            values = state.l1_v;
            ids = single_tmp.t1_gather_idx;
        } else if (single_tmp.gathered_k) {
            launch_gather_kv(state.k, state.v, ids, single_tmp.gathered_k, single_tmp.gathered_v,
                             count, kv_width, state.k_fmt, state.v_fmt, stream);
            keys = single_tmp.gathered_k;
            values = single_tmp.gathered_v;
            ids = nullptr;
        } else {
            keys = reinterpret_cast<const __half*>(state.k);
            values = reinterpret_cast<const __half*>(state.v);
        }
        launch_flash_sparse_attn(tmp.q_norm + size_t(t) * a, keys, values, ids,
                                 tmp.q + size_t(t) * 2 * a, tmp.mixed_h + size_t(t) * a,
                                 c, count, single_tmp, true, stream);
    }

    linear_seq(lp, w.out, tmp.mixed_h, T, output, stream);
}

} // namespace qv::cuda
