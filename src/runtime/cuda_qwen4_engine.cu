#include "qv/engine.h"

#include "../backends/cuda/kernels/elementwise.h"
#include "../backends/cuda/kernels/elementwise_seq.h"
#include "../backends/cuda/kernels/linear_prefill.h"
#include "../backends/cuda/qwen4/gated_residual.h"
#include "../backends/cuda/qwen4/linear_attention.h"
#include "../backends/cuda/qwen4/moe.h"
#include "../backends/cuda/qwen4/ple.h"
#include "../backends/cuda/qwen4/sparse_attention.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string_view>
#include <utility>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace qv {
namespace {

using namespace cuda;
constexpr auto lm = "model.language_model.";

void check(cudaError_t result) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string("Qwen4 CUDA: ") + cudaGetErrorString(result));
    }
}

class CudaStorage {
public:
    ~CudaStorage() {
        for (auto* p : allocations_) cudaFree(p);
    }

    template<class T>
    T* alloc(size_t count) {
        if (count == 0) return nullptr;
        T* p = nullptr;
        check(cudaMalloc(&p, count * sizeof(T)));
        try {
            check(cudaMemset(p, 0, count * sizeof(T)));
            check(cudaStreamSynchronize(0));
            allocations_.push_back(p);
        } catch (...) {
            cudaFree(p);
            throw;
        }
        bytes_ += count * sizeof(T);
        return p;
    }

    size_t bytes() const { return bytes_; }

private:
    size_t bytes_ = 0;
    std::vector<void*> allocations_;
};

class MappedHostStorage {
public:
    ~MappedHostStorage() {
        for (auto* p : allocations_) cudaFreeHost(p);
    }

    template<class T>
    T* alloc(size_t count, T** host_address = nullptr) {
        if (!count) return nullptr;
        T* host = nullptr;
        check(cudaHostAlloc(&host, count * sizeof(T), cudaHostAllocMapped));
        try {
            T* device = nullptr;
            check(cudaHostGetDevicePointer(&device, host, 0));
            allocations_.push_back(host);
            if (host_address) *host_address = host;
            return device;
        } catch (...) {
            cudaFreeHost(host);
            throw;
        }
    }

private:
    std::vector<void*> allocations_;
};

struct CudaStream {
    CudaStream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~CudaStream() { cudaStreamDestroy(value); }
    cudaStream_t value = nullptr;
};

__global__ void transform_weights(float* x, int n, bool log_decay) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = log_decay ? -expf(x[i]) : 1.0f + x[i];
}

__global__ void add_embedding(float* residual, const float* embedding, int features, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < features) residual[i] += embedding[i % hidden];
}

__global__ void broadcast_streams_seq(const float* src, float* dst, int streams, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= hidden) return;
    const float v = src[size_t(t) * hidden + i];
    float* out = dst + size_t(t) * streams * hidden;
    for (int s = 0; s < streams; ++s) {
        out[size_t(s) * hidden + i] = v;
    }
}

__global__ void gather_stream_slice(const float* prev_hidden, const float* pf_residual,
                                    float* out_stream, int stream_idx, int streams,
                                    int hidden, int pos0, int count_m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (i >= hidden || m >= count_m) return;
    const int features = streams * hidden;
    const float* src = (pos0 > 0 && m == 0)
        ? (prev_hidden + size_t(stream_idx) * hidden)
        : (pf_residual + size_t(pos0 > 0 ? m - 1 : m) * features + size_t(stream_idx) * hidden);
    out_stream[size_t(m) * hidden + i] = src[i];
}

__global__ void scatter_add_mtp_stream(const float* stream_in, const float* emb_in,
                                       float* res_out, int stream_idx, int streams, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (i >= hidden) return;
    const int features = streams * hidden;
    res_out[size_t(m) * features + size_t(stream_idx) * hidden + i] =
        stream_in[size_t(m) * hidden + i] + emb_in[size_t(m) * hidden + i];
}

struct SparseHostView {
    uint8_t* k = nullptr;
    uint8_t* v = nullptr;
    __half* index_keys = nullptr;
};

struct Layer {
    bool sparse = false;
    bool ple = false;
    Qwen4GatedResidualWeights attn_mix{}, mlp_mix{};
    Qwen4MoeWeights mlp{};
    Qwen4LinearAttentionWeights linear{};
    Qwen4SparseWeights qsa{};
    Qwen4PleWeights ple_weights{};
};

struct LayerState {
    float *conv = nullptr, *recurrent = nullptr, *ple_history = nullptr;
    Qwen4SparseState qsa{};
    SparseHostView qsa_host{};
};

struct Sequence {
    explicit Sequence(const Qwen4NgramTable* table) {
        if (table) index = std::make_unique<Qwen4NgramIndex>(table->make_index());
    }

    int position = 0;
    std::unique_ptr<Qwen4NgramIndex> index;
    float* logits = nullptr;
    float* last_hidden = nullptr;
    Qwen4SparseState mtp_cache{};
    SparseHostView mtp_host{};
    std::vector<LayerState> layers;
    std::vector<cudaGraphExec_t> v_graphs;
    cudaGraphExec_t mtp_pre_propose_graph = nullptr;
    cudaGraphExec_t mtp_pre_commit_graph = nullptr;
    cudaGraphExec_t mtp_post_propose_graph = nullptr;
};

class CudaQwen4Engine final : public Engine {
public:
    CudaQwen4Engine(const ModelFile& model, const EngineOptions& options)
        : opt_(options) {
        cfg_ = model.cfg;
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        if (options.mtp && options.mtp_depth != 1) throw std::runtime_error("Qwen4 MTP supports depth 1");
        if (opt_.max_ctx <= 0 || opt_.n_seq <= 0 || c.hidden <= 0 || c.vocab <= 0 ||
            q.streams <= 0 || q.mix_rank <= 0 || q.experts <= 0 || q.topk <= 0 || q.topk > q.experts ||
            c.inter <= 0 || q.shared_width <= 0 || q.ple_layers.size() > 1 ||
            q.index_group <= 0 || q.index_budget < q.index_group || q.index_heads <= 0 ||
            q.index_dim <= 0 || q.index_kv_heads != 1 || c.n_kv_heads <= 0 || c.n_heads <= 0 ||
            c.head_dim <= 0 || c.conv_k != 4 || c.lin_k_dim != 128 || c.lin_v_dim != 128 ||
            c.lin_k_heads <= 0 || c.lin_v_heads <= 0 || c.lin_v_heads % c.lin_k_heads != 0) {
            throw std::runtime_error("unsupported Qwen4 model dimensions");
        }

        switch (opt_.kv_mode) {
            case 0:  // fp32 (default in EngineOptions; Qwen4 native KV is fp16)
            case 2:
                k_fmt_ = Qwen4KvFmt::Fp16;
                v_fmt_ = Qwen4KvFmt::Fp16;
                break;
            case 1:
                k_fmt_ = Qwen4KvFmt::Int4;
                v_fmt_ = Qwen4KvFmt::Int4;
                break;
            case 3:
                k_fmt_ = Qwen4KvFmt::Int8;
                v_fmt_ = Qwen4KvFmt::Int8;
                break;
            case 4:
                k_fmt_ = Qwen4KvFmt::Int8;
                v_fmt_ = Qwen4KvFmt::Int4;
                break;
            default:
                throw std::runtime_error("unsupported Qwen4 kv_mode");
        }
        if ((k_fmt_ != Qwen4KvFmt::Fp16 || v_fmt_ != Qwen4KvFmt::Fp16) && (c.head_dim % 32 != 0)) {
            throw std::runtime_error("quantized Qwen4 KV cache requires head_dim divisible by 32");
        }

        const char* prof_env = std::getenv("QV_QWEN4_PROFILE");
        prof_enabled_ = prof_env && *prof_env && !(prof_env[0] == '0' && prof_env[1] == '\0');
        const char* graph_env = std::getenv("QV_QWEN4_GRAPH");
        graph_enabled_ = !(graph_env && graph_env[0] == '0' && graph_env[1] == '\0');

        sparse_ = {c.n_heads, c.n_kv_heads, c.head_dim, q.index_heads, q.index_dim,
                   q.index_group, q.index_budget, c.rope_dim, float(c.rope_theta), c.eps};
        const size_t total_weight_limit = weight_vram_limit();
        upload_weights(model, total_weight_limit, "Qwen4 weights", total_weight_limit != std::numeric_limits<size_t>::max());
        const size_t main_dev_bytes = file_.device_bytes;
        bind(model);
        if (options.mtp) {
            size_t mtp_limit = std::numeric_limits<size_t>::max();
            if (total_weight_limit != std::numeric_limits<size_t>::max()) {
                mtp_limit = total_weight_limit > main_dev_bytes ? (total_weight_limit - main_dev_bytes) : 0;
            }
            bind_mtp(model, mtp_limit);
        }
        if (!q.ple_layers.empty()) {
            auto path = std::filesystem::path(model.bin_path);
            path.replace_extension();
            ngrams_ = std::make_unique<Qwen4NgramTable>(path.string() + "-ngram.qv",
                                                        ngram_preload_mode(), ngram_mlock_enabled());
            rows_.resize(ngrams_->make_index().head_count());
            if (rows_.size() * ngrams_->row_width() != size_t(q.ple_width)) {
                throw std::runtime_error("Qwen4 model and n-gram sidecar widths differ");
            }
        }
        for (auto& layer : layers_) {
            if (layer.sparse) ++n_sparse_;
            else ++n_linear_;
            if (layer.ple) ++n_ple_;
        }
        ngram_len_ = ngrams_ ? int(ngrams_->make_index().state().size()) : 0;

        allocate_workspaces();
        if (!opt_.logit_ban_mask.empty()) {
            const size_t words = (size_t(cfg_.vocab) + 31) / 32;
            d_ban_mask_ = state_.alloc<uint32_t>(words);
            const size_t copy_words = std::min(words, opt_.logit_ban_mask.size());
            check(cudaMemcpy(d_ban_mask_, opt_.logit_ban_mask.data(), copy_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        if (opt_.mtp) build_verify_plan();

        if (opt_.max_ctx >= 32768) {
            const size_t sparse_layers = std::count_if(layers_.begin(), layers_.end(),
                [](const Layer& layer) { return layer.sparse; }) + size_t(opt_.mtp);
            size_t free_bytes = 0, total_bytes = 0;
            check(cudaMemGetInfo(&free_bytes, &total_bytes));
            const size_t index_bytes = size_t(opt_.max_ctx / q.index_group) * q.index_dim * sizeof(__half);
            const size_t index_copies = sparse_layers * opt_.n_seq;
            // Keep the frequently scanned index on GPU when there is room
            // for all layers plus recurrent state and CUDA allocations.
            constexpr size_t reserve = 128u << 20;
            const size_t recurrent_bytes = size_t(layers_.size() - (sparse_layers - size_t(opt_.mtp))) *
                opt_.n_seq * (size_t(c.lin_v_heads) * c.lin_k_dim * c.lin_v_dim + size_t(linear_width()) * 3) * sizeof(float);
            if (free_bytes > reserve + recurrent_bytes && index_copies != 0) {
                keep_index_on_device_ = index_bytes <= (free_bytes - reserve - recurrent_bytes) / index_copies;
            }
        }

        for (int i = 0; i < opt_.n_seq; ++i) {
            sequences_.emplace_back(ngrams_.get());
            allocate_sequence(sequences_.back());
            active_ = i;
            reset();
        }
        active_ = 0;
        sync();
        allocate_kv_l1();
        {
            const char* fmt_name = "fp16";
            if (k_fmt_ == Qwen4KvFmt::Int8 && v_fmt_ == Qwen4KvFmt::Int8) fmt_name = "int8";
            else if (k_fmt_ == Qwen4KvFmt::Int8 && v_fmt_ == Qwen4KvFmt::Int4) fmt_name = "int8_4";
            else if (k_fmt_ == Qwen4KvFmt::Int4 && v_fmt_ == Qwen4KvFmt::Int4) fmt_name = "int4";
            const int kv_width = c.n_kv_heads * c.head_dim;
            const size_t total_kv_layers = size_t(n_sparse_) + (opt_.mtp ? 1 : 0);
            const size_t row_bytes = qwen4_kv_row_bytes(kv_width, k_fmt_) + qwen4_kv_row_bytes(kv_width, v_fmt_);
            const size_t total_bytes = size_t(opt_.n_seq) * total_kv_layers * size_t(opt_.max_ctx) * row_bytes;
            std::fprintf(stderr, "Qwen4 KV cache: %s (%s, %.1f MiB for %d ctx x %d seq)\n",
                         fmt_name, opt_.max_ctx >= 32768 ? "host RAM" : "VRAM",
                         double(total_bytes) / (1024.0 * 1024.0), opt_.max_ctx, opt_.n_seq);
            size_t free_vram = 0, total_vram = 0;
            check(cudaMemGetInfo(&free_vram, &total_vram));
            const size_t idx_bytes = size_t(opt_.n_seq) * total_kv_layers *
                                     size_t(opt_.max_ctx / q.index_group) * q.index_dim * sizeof(__half);
            std::fprintf(stderr, "Qwen4 VRAM: %.1f MiB free / %.1f MiB total (index_keys=%s fp16 %.1f MiB)\n",
                         double(free_vram) / (1024.0 * 1024.0), double(total_vram) / (1024.0 * 1024.0),
                         (opt_.max_ctx < 32768 || keep_index_on_device_) ? "VRAM" : "host RAM",
                         double(idx_bytes) / (1024.0 * 1024.0));
        }
        if (prof_enabled_) {
            const int mix_rank = layers_.empty() ? 0 : layers_[0].attn_mix.down.N;
            std::fprintf(stderr,
                         "Qwen4 dims: layers=%zu (sparse=%d lin=%zu) hidden=%d streams=%d mix_rank=%d "
                         "lin_heads=%d/%d sparse_kv=%dx%d idx=%dx%d budget=%d graph=%s\n",
                         layers_.size(), n_sparse_, layers_.size() - size_t(n_sparse_),
                         c.hidden, q.streams, mix_rank, c.lin_k_heads, c.lin_v_heads,
                         c.n_kv_heads, c.head_dim, q.index_heads, q.index_dim, q.index_budget,
                         graph_enabled_ ? "on" : "off");
            const size_t need_events = layers_.size() * 16 + 32;
            prof_events_.resize(need_events, nullptr);
            for (auto& ev : prof_events_) check(cudaEventCreate(&ev));
        }
    }

    ~CudaQwen4Engine() override {
        flush_profile(true);
        cudaStreamSynchronize(stream_.value);
        for (auto& seq : sequences_) {
            for (auto g : seq.v_graphs) {
                if (g) cudaGraphExecDestroy(g);
            }
            if (seq.mtp_pre_propose_graph) cudaGraphExecDestroy(seq.mtp_pre_propose_graph);
            if (seq.mtp_pre_commit_graph) cudaGraphExecDestroy(seq.mtp_pre_commit_graph);
            if (seq.mtp_post_propose_graph) cudaGraphExecDestroy(seq.mtp_post_propose_graph);
        }
        if (moe_dma_.copy_stream) {
            cudaStreamSynchronize(moe_dma_.copy_stream);
            for (int s = 0; s < 2; ++s) {
                if (moe_dma_.copy_done[s]) cudaEventDestroy(moe_dma_.copy_done[s]);
                if (moe_dma_.compute_done[s]) cudaEventDestroy(moe_dma_.compute_done[s]);
            }
            cudaStreamDestroy(moe_dma_.copy_stream);
        }
        for (auto ev : prof_events_) {
            if (ev) cudaEventDestroy(ev);
        }
        if (ple_tmp_.upload_done) cudaEventDestroy(ple_tmp_.upload_done);
        if (v_ple_tmp_.upload_done) cudaEventDestroy(v_ple_tmp_.upload_done);
        lp_.destroy();
    }

    int n_seq() const override { return opt_.n_seq; }

    void select_seq(int i) override {
        if (i < 0 || i >= n_seq()) throw std::out_of_range("Qwen4 sequence index");
        active_ = i;
    }

    void step(int token, int pos) override { forward(token, pos, true); }

    void prefill(const int* tokens, int count, int pos) override {
        if (count < 0 || pos < 0 || pos > opt_.max_ctx || count > opt_.max_ctx - pos) {
            throw std::out_of_range("Qwen4 prefill exceeds context");
        }
        host_prefill_logits_.clear();
        if (count == 0) return;

        const bool single_step = count == 1 || opt_.dump_hidden || bool(opt_.row_logits) || !batch_prefill_enabled();
        if (!single_step) ensure_prefill_buffers();
        if (single_step || pf_chunk_ < 2) {
            for (int i = 0; i < count; ++i) {
                const bool dump = opt_.dump_hidden || bool(opt_.row_logits);
                forward(tokens[i], pos + i, dump || i + 1 == count);
                if (dump) {
                    logits(host_logits_);
                    if (opt_.row_logits) opt_.row_logits(pos + i, host_logits_.data());
                    if (opt_.dump_hidden) {
                        host_prefill_logits_.insert(host_prefill_logits_.end(), host_logits_.begin(), host_logits_.end());
                    }
                }
            }
            return;
        }

        for (int off = 0; off < count;) {
            const int n = std::min(pf_chunk_, count - off);
            const bool last = (off + n == count);
            if (n == 1) {
                forward(tokens[off], pos + off, last);
            } else {
                prefill_chunk(tokens + off, n, pos + off, last);
            }
            off += n;
        }
    }

    bool has_speculative_decode() const override { return opt_.mtp; }
    bool has_speculative_dry() const override { return opt_.mtp; }
    bool has_constrained_mtp() const override { return opt_.mtp; }

    void decode_greedy(int first, int pos, int count, std::vector<int>& out, bool) override {
        decode_greedy_constrained(first, pos, count, out, nullptr);
    }

    void decode_greedy_constrained(int first, int start_pos, int count, std::vector<int>& out,
                                   TokenConstraint* tc) override {
        if (count < 0 || start_pos < 0 || start_pos > opt_.max_ctx || count > opt_.max_ctx - start_pos) {
            throw std::out_of_range("Qwen4 decode exceeds context");
        }
        out.clear();
        if (count == 0) return;
        out.reserve(count);

        const int V = cfg_.vocab;
        const int h = cfg_.hidden;
        const int f = features();
        const auto stream = stream_.value;

        if (!opt_.mtp) {
            int tok = first;
            for (int i = 0; i < count; ++i) {
                forward(tok, start_pos + i, true, false);
                int cand = argmax();
                if (tc && !tc->try_accept(cand)) {
                    cand = masked_argmax_from_gpu(sequence().logits, tc);
                    (void)tc->try_accept(cand);
                }
                out.push_back(cand);
                tok = cand;
                if (tc && (tc->is_eog(cand) || tc->is_dead())) break;
            }
            return;
        }

        auto& seq = sequence();
        int cur = first;
        int p = start_pos;
        int produced = 0;
        while (produced < count) {
            const int rem = count - produced;
            if (p == 0 || p + 2 > opt_.max_ctx || rem < 2) {
                forward(cur, p, true, false);
                int cand = argmax();
                if (tc && !tc->try_accept(cand)) {
                    cand = masked_argmax_from_gpu(seq.logits, tc);
                    (void)tc->try_accept(cand);
                }
                out.push_back(cand);
                ++produced;
                ++mtp_stats_.plain_steps;
                cur = cand;
                ++p;
                if (tc && (tc->is_eog(cand) || tc->is_dead())) break;
                continue;
            }

            using Clock = std::chrono::steady_clock;
            auto tp0 = prof_enabled_ ? Clock::now() : Clock::time_point{};
            mtp_step(seq, cur, seq.last_hidden, p - 1, true);
            cuda::argmax(mtp_logits_, V, v_arg_, stream);
            int draft = 0;
            check(cudaMemcpyAsync(&draft, v_arg_, sizeof(int), cudaMemcpyDeviceToHost, stream));
            sync();
            auto tp1 = prof_enabled_ ? Clock::now() : Clock::time_point{};

            verify_pair(cur, draft, p);
            auto tp2 = prof_enabled_ ? Clock::now() : Clock::time_point{};
            cuda::argmax(v_logits_, V, v_arg_, stream);
            cuda::argmax(v_logits_ + V, V, v_arg_ + 1, stream);
            int winners[2] = {};
            check(cudaMemcpyAsync(winners, v_arg_, sizeof(winners), cudaMemcpyDeviceToHost, stream));
            sync();

            ++mtp_stats_.cycles;
            ++mtp_stats_.drafted;

            int tok0 = winners[0];
            if (tc && !tc->try_accept(tok0)) {
                tok0 = masked_argmax_from_gpu(v_logits_, tc);
                (void)tc->try_accept(tok0);
            }
            Clock::time_point tp3, tp4;
            if (tok0 == draft) {
                ++mtp_stats_.accepted;
                out.push_back(draft);
                ++produced;
                if (tc && (tc->is_eog(draft) || tc->is_dead())) {
                    rollback_to_t0(seq, p);
                    check(cudaMemcpyAsync(seq.logits, v_logits_, size_t(V) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpyAsync(seq.last_hidden, v_residual_, size_t(f) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    if (prof_enabled_) {
                        tp3 = Clock::now();
                        record_mtp_cycle_wall(tp0, tp1, tp2, tp3, tp3);
                    }
                    break;
                }
                int bonus = winners[1];
                if (tc && !tc->try_accept(bonus)) {
                    bonus = masked_argmax_from_gpu(v_logits_ + V, tc);
                    (void)tc->try_accept(bonus);
                }
                out.push_back(bonus);
                ++produced;
                check(cudaMemcpyAsync(seq.logits, v_logits_ + V, size_t(V) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                check(cudaMemcpyAsync(seq.last_hidden, v_residual_ + f, size_t(f) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                tp3 = prof_enabled_ ? Clock::now() : Clock::time_point{};
                mtp_step(seq, draft, v_residual_, p, false);
                if (prof_enabled_) sync();
                tp4 = prof_enabled_ ? Clock::now() : Clock::time_point{};
                cur = bonus;
                p += 2;
                if (prof_enabled_) record_mtp_cycle_wall(tp0, tp1, tp2, tp3, tp4);
                if (tc && (tc->is_eog(bonus) || tc->is_dead())) break;
            } else {
                out.push_back(tok0);
                ++produced;
                rollback_to_t0(seq, p);
                check(cudaMemcpyAsync(seq.logits, v_logits_, size_t(V) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                check(cudaMemcpyAsync(seq.last_hidden, v_residual_, size_t(f) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                if (prof_enabled_) sync();
                tp3 = prof_enabled_ ? Clock::now() : Clock::time_point{};
                cur = tok0;
                p += 1;
                if (prof_enabled_) record_mtp_cycle_wall(tp0, tp1, tp2, tp3, tp3);
                if (tc && (tc->is_eog(tok0) || tc->is_dead())) break;
            }
        }
        (void)h;
        sync();
    }

    void decode_speculative(int first, int start_pos, int n, const SpecSamplingParams& sp,
                            std::vector<int>& out) override {
        decode_speculative_constrained(first, start_pos, n, sp, out, nullptr);
    }

    void decode_speculative_constrained(int first, int start_pos, int n, const SpecSamplingParams& sp,
                                        std::vector<int>& out, TokenConstraint* tc) override {
        if (n < 0 || start_pos < 0 || start_pos > opt_.max_ctx || n > opt_.max_ctx - start_pos) {
            throw std::out_of_range("Qwen4 speculative decode exceeds context");
        }
        if (sp.temperature <= 0.0f) {
            decode_greedy_constrained(first, start_pos, n, out, tc);
            return;
        }
        out.clear();
        if (n == 0) return;
        out.reserve(n);

        const int V = cfg_.vocab;
        const int f = features();
        const auto stream = stream_.value;
        std::mt19937_64 rng(sp.seed);

        const bool dry_on = sp.dry.multiplier > 0.0f && sp.dry.base >= 1.0f && sp.dry.penalty_last_n != 0;
        if (dry_on) {
            dry_hist_ = sp.dry.history;
            dry_hist_.reserve(sp.dry.history.size() + size_t(n) + 2);
        }

        if (!opt_.mtp) {
            SpecDist dist;
            int tok = first;
            for (int i = 0; i < n; ++i) {
                if (dry_on) {
                    dry_hist_.push_back(tok);
                    compute_dry_penalties(dry_hist_.data(), dry_hist_.size(),
                                          sp.dry.multiplier, sp.dry.base,
                                          sp.dry.allowed_length, sp.dry.penalty_last_n,
                                          sp.dry.breaker_ids, dry_d0_);
                }
                forward(tok, start_pos + i, true, false);
                logits(h_sfull_);
                if (dry_on) {
                    for (const auto& [tid, d] : dry_d0_) {
                        if (tid >= 0 && tid < V) h_sfull_[tid] += d;
                    }
                }
                build_dist_dense(h_sfull_.data(), V, sp, dist, tc);
                tok = sample_dist(dist, rng);
                if (tc) (void)tc->try_accept(tok);
                out.push_back(tok);
                if (tc && (tc->is_eog(tok) || tc->is_dead())) break;
            }
            return;
        }

        const float margin = spec_candidate_margin(sp);
        const bool exact_topk = use_exact_topk(sp);
        GpuDraftParams gp;
        if (sp.min_p > 0.0f && sp.min_keep <= 1) {
            gp.margin = std::max(3.5f, -std::log(sp.min_p) + 0.1f);
        } else {
            gp.margin = std::clamp(7.5f * sp.temperature, 4.0f, 9.0f);
        }
        gp.temperature = sp.temperature;
        gp.top_k = sp.top_k;
        gp.top_p = sp.top_p;
        gp.min_p = sp.min_p;
        gp.min_keep = sp.min_keep;
        gp.max_extract = SPEC_MAX_CAND;

        auto& seq = sequence();
        int cur = first;
        int p = start_pos;
        int produced = 0;
        SpecDist q_dist, p0, p1;

        while (produced < n) {
            if (dry_on) {
                dry_hist_.push_back(cur);
                compute_dry_penalties(dry_hist_.data(), dry_hist_.size(),
                                      sp.dry.multiplier, sp.dry.base,
                                      sp.dry.allowed_length, sp.dry.penalty_last_n,
                                      sp.dry.breaker_ids, dry_d0_);
            }
            const int rem = n - produced;
            if (p == 0 || p + 2 > opt_.max_ctx || rem < 2) {
                forward(cur, p, true, false);
                if (dry_on && !dry_d0_.empty()) apply_dry_gpu(seq.logits, dry_d0_, 0, stream);
                build_dists_from_gpu(seq.logits, 1, sp, &p0, tc);
                const int tok = sample_dist(p0, rng);
                if (tc) (void)tc->try_accept(tok);
                out.push_back(tok);
                ++produced;
                ++mtp_stats_.plain_steps;
                cur = tok;
                ++p;
                if (tc && (tc->is_eog(tok) || tc->is_dead())) break;
                continue;
            }

            using Clock = std::chrono::steady_clock;
            auto tp0 = prof_enabled_ ? Clock::now() : Clock::time_point{};
            mtp_step(seq, cur, seq.last_hidden, p - 1, true);
            if (dry_on && !dry_d0_.empty()) apply_dry_gpu(mtp_logits_, dry_d0_, 0, stream);
            sample_draft_gpu(mtp_logits_, V, gp, rng(), d_scand_id_, d_scand_val_, d_smeta_,
                             d_dq_id_, d_dq_prob_, d_dq_cnt_, d_draft_, stream);
            check(cudaMemcpyAsync(h_draft_, d_draft_, sizeof(int), cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(h_dq_cnt_, d_dq_cnt_, sizeof(int), cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(h_dq_id_, d_dq_id_, size_t(DRAFT_MAX_CAND) * sizeof(int), cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(h_dq_prob_, d_dq_prob_, size_t(DRAFT_MAX_CAND) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            sync();
            auto tp1 = prof_enabled_ ? Clock::now() : Clock::time_point{};

            const int draft = h_draft_[0];
            const int qc = std::clamp(h_dq_cnt_[0], 0, DRAFT_MAX_CAND);
            q_dist.dense = false;
            q_dist.dn.clear();
            q_dist.sp.resize(size_t(qc));
            for (int i = 0; i < qc; ++i) q_dist.sp[size_t(i)] = {h_dq_id_[i], h_dq_prob_[i]};
            std::sort(q_dist.sp.begin(), q_dist.sp.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });

            verify_pair(cur, draft, p);
            if (dry_on) {
                if (!dry_d0_.empty()) apply_dry_gpu(v_logits_, dry_d0_, 0, stream);
                dry_hist_.push_back(draft);
                compute_dry_penalties(dry_hist_.data(), dry_hist_.size(),
                                      sp.dry.multiplier, sp.dry.base,
                                      sp.dry.allowed_length, sp.dry.penalty_last_n,
                                      sp.dry.breaker_ids, dry_d1_);
                dry_hist_.pop_back();
                if (!dry_d1_.empty()) apply_dry_gpu(v_logits_ + V, dry_d1_, 1, stream);
            }
            auto tp2 = prof_enabled_ ? Clock::now() : Clock::time_point{};
            ProfStats* prof_ptr = prof_enabled_ ? &prof_mtp_ : nullptr;
            if (exact_topk || margin >= 0.0f) extract_gpu_rows(v_logits_, 2, margin, exact_topk, prof_ptr);
            else sync();

            ++mtp_stats_.cycles;
            ++mtp_stats_.drafted;

            Clock::time_point tp3, tp4;
            build_dist_for_row(v_logits_, 0, margin, exact_topk, sp, tc, p0, prof_ptr);
            if (spec_accept(p0, q_dist, draft, rng)) {
                ++mtp_stats_.accepted;
                out.push_back(draft);
                ++produced;
                if (tc) {
                    (void)tc->try_accept(draft);
                    if (tc->is_eog(draft) || tc->is_dead()) {
                        rollback_to_t0(seq, p);
                        check(cudaMemcpyAsync(seq.logits, v_logits_, size_t(V) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                        check(cudaMemcpyAsync(seq.last_hidden, v_residual_, size_t(f) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                        if (prof_enabled_) {
                            tp3 = Clock::now();
                            record_mtp_cycle_wall(tp0, tp1, tp2, tp3, tp3);
                        }
                        break;
                    }
                }
                if (dry_on) dry_hist_.push_back(draft);
                build_dist_for_row(v_logits_, 1, margin, exact_topk, sp, tc, p1, prof_ptr);
                const int bonus = sample_dist(p1, rng);
                if (tc) (void)tc->try_accept(bonus);
                out.push_back(bonus);
                ++produced;
                check(cudaMemcpyAsync(seq.logits, v_logits_ + V, size_t(V) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                check(cudaMemcpyAsync(seq.last_hidden, v_residual_ + f, size_t(f) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                tp3 = prof_enabled_ ? Clock::now() : Clock::time_point{};
                mtp_step(seq, draft, v_residual_, p, false);
                if (prof_enabled_) sync();
                tp4 = prof_enabled_ ? Clock::now() : Clock::time_point{};
                cur = bonus;
                p += 2;
                if (prof_enabled_) record_mtp_cycle_wall(tp0, tp1, tp2, tp3, tp4);
                if (tc && (tc->is_eog(bonus) || tc->is_dead())) break;
            } else {
                const int tok0 = sample_residual(p0, q_dist, rng);
                if (tc) (void)tc->try_accept(tok0);
                out.push_back(tok0);
                ++produced;
                rollback_to_t0(seq, p);
                check(cudaMemcpyAsync(seq.logits, v_logits_, size_t(V) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                check(cudaMemcpyAsync(seq.last_hidden, v_residual_, size_t(f) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                if (prof_enabled_) sync();
                tp3 = prof_enabled_ ? Clock::now() : Clock::time_point{};
                cur = tok0;
                p += 1;
                if (prof_enabled_) record_mtp_cycle_wall(tp0, tp1, tp2, tp3, tp3);
                if (tc && (tc->is_eog(tok0) || tc->is_dead())) break;
            }
        }
        sync();
    }

    void mtp_stats(MtpStats& out) const override { out = mtp_stats_; }

    int argmax() override {
        int result = 0;
        cuda::argmax(sequence().logits, cfg_.vocab, arg_, stream_.value);
        check(cudaMemcpyAsync(&result, arg_, sizeof(int), cudaMemcpyDeviceToHost, stream_.value));
        sync();
        return result;
    }

    void logits(std::vector<float>& out) override {
        out.resize(cfg_.vocab);
        check(cudaMemcpyAsync(out.data(), sequence().logits, out.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, stream_.value));
        sync();
    }

    void reset() override {
        auto& state = sequence();
        state.position = 0;
        if (state.index) state.index->reset();
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        for (auto& layer : state.layers) {
            if (layer.conv) clear(layer.conv, size_t(linear_width()) * 3);
            if (layer.recurrent) clear(layer.recurrent, size_t(c.lin_v_heads) * c.lin_k_dim * c.lin_v_dim);
            if (layer.ple_history) clear(layer.ple_history, size_t(q.ple_taps - 1) * q.ple_dilation * features());
            // QSA appends each cache row before it can be read. The first token
            // of each group also replaces the old index accumulator.
        }
        invalidate_kv_l1(state);
        clear(state.logits, c.vocab);
        host_hidden_.clear();
        host_prefill_logits_.clear();
    }

    const std::vector<float>& hidden_dump() const override { return host_hidden_; }
    const std::vector<float>& logits_dump() const override { return host_prefill_logits_; }
    void sync() override { check(cudaStreamSynchronize(stream_.value)); }
    size_t device_bytes_weights() const override { return weights_.bytes(); }
    size_t device_bytes_state() const override { return state_.bytes() + pf_storage_.bytes(); }

    bool has_checkpoint() const override { return true; }

    size_t checkpoint_bytes() const override {
        return sizeof(Q4CkptHdr) + l1_payload_bytes();
    }

    bool save_checkpoint(std::vector<uint8_t>& out) override {
        sync();
        const auto& seq = sequence();
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        Q4CkptHdr h{};
        h.position = seq.position;
        h.n_layers = int32_t(layers_.size());
        h.n_linear = n_linear_;
        h.n_sparse = n_sparse_;
        h.n_ple = n_ple_;
        h.has_mtp = opt_.mtp ? 1 : 0;
        h.ngram_len = ngram_len_;
        h.payload_bytes = l1_payload_bytes();

        out.resize(sizeof(Q4CkptHdr) + h.payload_bytes);
        std::memcpy(out.data(), &h, sizeof(h));
        uint8_t* p = out.data() + sizeof(h);

        if (ngrams_ && seq.index) {
            const auto st = seq.index->state();
            const size_t b = st.size() * sizeof(int32_t);
            std::memcpy(p, st.data(), b);
            p += b;
        }
        auto d2h_f = [&](const float* src, size_t elems) {
            if (!elems) return;
            const size_t b = elems * sizeof(float);
            check(cudaMemcpyAsync(p, src, b, cudaMemcpyDeviceToHost, stream_.value));
            p += b;
        };
        d2h_f(seq.logits, size_t(c.vocab));
        if (opt_.mtp) {
            d2h_f(seq.last_hidden, size_t(features()));
            d2h_f(seq.mtp_cache.index_sum, size_t(q.index_dim));
        }
        const size_t conv_elems = size_t(linear_width()) * 3;
        const size_t rec_elems = size_t(c.lin_v_heads) * c.lin_k_dim * c.lin_v_dim;
        const size_t ple_hist_elems = size_t(q.ple_taps - 1) * q.ple_dilation * features();
        for (size_t i = 0; i < layers_.size(); ++i) {
            const auto& L = layers_[i];
            const auto& ls = seq.layers[i];
            if (L.sparse) {
                d2h_f(ls.qsa.index_sum, size_t(q.index_dim));
            } else {
                d2h_f(ls.conv, conv_elems);
                d2h_f(ls.recurrent, rec_elems);
            }
            if (L.ple) {
                d2h_f(ls.ple_history, ple_hist_elems);
            }
        }
        sync();
        return true;
    }

    bool restore_checkpoint(const std::vector<uint8_t>& in) override {
        if (in.size() < sizeof(Q4CkptHdr)) return false;
        Q4CkptHdr h{};
        std::memcpy(&h, in.data(), sizeof(h));
        const uint64_t expected_payload = l1_payload_bytes();
        if (h.magic != 0x51344331u ||
            h.position < 0 || h.position > opt_.max_ctx ||
            h.n_layers != int32_t(layers_.size()) ||
            h.n_linear != n_linear_ || h.n_sparse != n_sparse_ || h.n_ple != n_ple_ ||
            h.has_mtp != (opt_.mtp ? 1 : 0) ||
            h.ngram_len != ngram_len_ ||
            h.payload_bytes != expected_payload ||
            in.size() != sizeof(Q4CkptHdr) + expected_payload) {
            return false;
        }
        sync();
        auto& seq = sequence();
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const uint8_t* p = in.data() + sizeof(Q4CkptHdr);

        if (ngrams_ && seq.index) {
            std::vector<int32_t> nst(static_cast<size_t>(ngram_len_));
            const size_t b = nst.size() * sizeof(int32_t);
            std::memcpy(nst.data(), p, b);
            seq.index->restore(nst);
            p += b;
        }
        auto h2d_f = [&](float* dst, size_t elems) {
            if (!elems) return;
            const size_t b = elems * sizeof(float);
            check(cudaMemcpyAsync(dst, p, b, cudaMemcpyHostToDevice, stream_.value));
            p += b;
        };
        h2d_f(seq.logits, size_t(c.vocab));
        if (opt_.mtp) {
            h2d_f(seq.last_hidden, size_t(features()));
            h2d_f(seq.mtp_cache.index_sum, size_t(q.index_dim));
        }
        const size_t conv_elems = size_t(linear_width()) * 3;
        const size_t rec_elems = size_t(c.lin_v_heads) * c.lin_k_dim * c.lin_v_dim;
        const size_t ple_hist_elems = size_t(q.ple_taps - 1) * q.ple_dilation * features();
        for (size_t i = 0; i < layers_.size(); ++i) {
            const auto& L = layers_[i];
            auto& ls = seq.layers[i];
            if (L.sparse) {
                h2d_f(ls.qsa.index_sum, size_t(q.index_dim));
            } else {
                h2d_f(ls.conv, conv_elems);
                h2d_f(ls.recurrent, rec_elems);
            }
            if (L.ple) {
                h2d_f(ls.ple_history, ple_hist_elems);
            }
        }
        seq.position = h.position;
        invalidate_kv_l1(seq);
        host_hidden_.clear();
        host_prefill_logits_.clear();
        sync();
        return true;
    }

    bool has_kv_checkpoint() const override { return true; }

    size_t kv_checkpoint_bytes(int n_tokens) const override {
        if (n_tokens < 0 || n_tokens > opt_.max_ctx) return 0;
        return sizeof(Q4KvHdr) + l2_payload_bytes(n_tokens);
    }

    bool save_kv_prefix(std::vector<uint8_t>& out, int n_tokens) override {
        if (n_tokens < 0 || n_tokens > opt_.max_ctx) return false;
        sync();
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int kv_width = c.n_kv_heads * c.head_dim;
        Q4KvHdr h{};
        h.n_tokens = n_tokens;
        h.n_sparse = n_sparse_;
        h.has_mtp = opt_.mtp ? 1 : 0;
        h.kv_width = kv_width;
        h.k_fmt = int32_t(k_fmt_);
        h.v_fmt = int32_t(v_fmt_);
        h.index_dim = q.index_dim;
        h.index_group = q.index_group;
        h.payload_bytes = l2_payload_bytes(n_tokens);

        out.resize(sizeof(Q4KvHdr) + h.payload_bytes);
        std::memcpy(out.data(), &h, sizeof(h));
        uint8_t* p = out.data() + sizeof(h);

        auto save_state = [&](const Qwen4SparseState& st, const SparseHostView& hv, int tokens) {
            const size_t k_bytes = size_t(tokens) * qwen4_kv_row_bytes(kv_width, k_fmt_);
            const size_t v_bytes = size_t(tokens) * qwen4_kv_row_bytes(kv_width, v_fmt_);
            const size_t idx_elems = size_t(tokens / q.index_group) * q.index_dim;
            copy_d2h(p, st.k, hv.k, k_bytes);
            p += k_bytes;
            copy_d2h(p, st.v, hv.v, v_bytes);
            p += v_bytes;
            copy_d2h<__half>(p, st.index_keys, hv.index_keys, idx_elems);
            p += idx_elems * sizeof(__half);
        };

        const auto& seq = sequence();
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (!layers_[i].sparse) continue;
            save_state(seq.layers[i].qsa, seq.layers[i].qsa_host, n_tokens);
        }
        if (opt_.mtp) {
            save_state(seq.mtp_cache, seq.mtp_host, std::max(0, n_tokens - 1));
        }
        sync();
        return true;
    }

    bool restore_kv_prefix(const std::vector<uint8_t>& in) override {
        if (in.size() < sizeof(Q4KvHdr)) return false;
        Q4KvHdr h{};
        std::memcpy(&h, in.data(), sizeof(h));
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int kv_width = c.n_kv_heads * c.head_dim;
        if (h.magic != 0x51344B33u ||
            h.n_tokens < 0 || h.n_tokens > opt_.max_ctx ||
            h.n_sparse != n_sparse_ ||
            h.has_mtp != (opt_.mtp ? 1 : 0) ||
            h.kv_width != kv_width ||
            h.k_fmt != int32_t(k_fmt_) ||
            h.v_fmt != int32_t(v_fmt_) ||
            h.index_dim != q.index_dim ||
            h.index_group != q.index_group) {
            return false;
        }
        const uint64_t expected = l2_payload_bytes(h.n_tokens);
        if (h.payload_bytes != expected || in.size() != sizeof(Q4KvHdr) + expected) return false;
        sync();

        const uint8_t* p = in.data() + sizeof(Q4KvHdr);
        auto restore_state = [&](Qwen4SparseState& st, SparseHostView& hv, int tokens) {
            const size_t k_bytes = size_t(tokens) * qwen4_kv_row_bytes(kv_width, k_fmt_);
            const size_t v_bytes = size_t(tokens) * qwen4_kv_row_bytes(kv_width, v_fmt_);
            const size_t idx_elems = size_t(tokens / q.index_group) * q.index_dim;
            copy_h2d(st.k, hv.k, p, k_bytes);
            p += k_bytes;
            copy_h2d(st.v, hv.v, p, v_bytes);
            p += v_bytes;
            copy_h2d<__half>(st.index_keys, hv.index_keys, p, idx_elems);
            p += idx_elems * sizeof(__half);
        };

        auto& seq = sequence();
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (!layers_[i].sparse) continue;
            restore_state(seq.layers[i].qsa, seq.layers[i].qsa_host, h.n_tokens);
        }
        if (opt_.mtp) {
            restore_state(seq.mtp_cache, seq.mtp_host, std::max(0, h.n_tokens - 1));
        }
        invalidate_kv_l1(seq);
        sync();
        return true;
    }

private:
    const EngineOptions opt_;
    CudaStorage weights_, state_;
    MappedHostStorage host_cache_;
    CudaStream stream_;
    struct WeightFile {
        struct Seg {
            size_t off = 0, len = 0;
            uint8_t* ptr = nullptr;       // device/mapped pointer visible to CUDA kernels
            uint8_t* host_ptr = nullptr;  // CPU pointer for pinned host segments (nullptr if VRAM)
        };
        std::vector<Seg> segs;
        size_t device_bytes = 0, host_bytes = 0;

        const Seg* find_seg(size_t offset) const {
            for (const auto& s : segs) {
                if (offset >= s.off && offset < s.off + s.len) return &s;
            }
            return nullptr;
        }

        const uint8_t* host_at(size_t offset) const {
            const Seg* s = find_seg(offset);
            return (s && s->host_ptr) ? (s->host_ptr + (offset - s->off)) : nullptr;
        }

        uint8_t* at(size_t offset) const {
            const Seg* s = find_seg(offset);
            if (!s) throw std::out_of_range("WeightFile offset out of range");
            return s->ptr + (offset - s->off);
        }
    };
    WeightFile file_;
    std::unique_ptr<Qwen4NgramTable> ngrams_;
    std::vector<int64_t> rows_;
    std::vector<Layer> layers_;
    std::vector<Sequence> sequences_;
    int active_ = 0;
    bool keep_index_on_device_ = false;
    bool graph_enabled_ = true;
    Qwen4KvFmt k_fmt_ = Qwen4KvFmt::Fp16;
    Qwen4KvFmt v_fmt_ = Qwen4KvFmt::Fp16;

    QMat embeddings_{}, lm_head_{};
    Qwen4GatedResidualWeights final_mix_{};
    Layer mtp_layer_{};
    Qwen4GatedResidualWeights mtp_mix_{};
    QMat mtp_embed_{}, mtp_hidden_{};
    float *mtp_embed_norm_ = nullptr, *mtp_hidden_norm_ = nullptr;
    Qwen4SparseConfig sparse_{}, mtp_sparse_{};
    MtpStats mtp_stats_{};
    float *mtp_embedding_ = nullptr, *mtp_logits_ = nullptr;
    float *mtp_head_input_ = nullptr, *mtp_head_sums_ = nullptr;
    Qwen4GatedResidualScratch mix_tmp_{};
    Qwen4MoeScratch moe_tmp_{};
    Qwen4LinearAttentionScratch linear_tmp_{};
    Qwen4SparseScratch sparse_tmp_{};
    Qwen4PleScratch ple_tmp_{};
    float *residual_ = nullptr, *mixed_ = nullptr, *branch_ = nullptr, *injection_ = nullptr;
    int *token_ = nullptr, *arg_ = nullptr;
    std::vector<float> router_logits_, host_hidden_, host_logits_, host_prefill_logits_, host_logits_pair_, h_sfull_;
    std::vector<Qwen4ExpertRoute> routes_, routes0_, routes1_;
    std::vector<int64_t> rows0_, rows1_;
    std::vector<int32_t> snap_ngram_;
    int n_linear_ = 0, n_sparse_ = 0, n_ple_ = 0, ngram_len_ = 0, l1_cap_groups_ = 0;
    Qwen4MoeDma moe_dma_{};
    Qwen4MoeGpuRoute moe_gpu_{};

    struct LayerProfIdx {
        size_t start = 0, ple = 0, amix = 0, attn = 0, mmix = 0, moe = 0, inj = 0;
        size_t q_proj_in = 0, q_idx0 = 0, q_gather0 = 0, q_attn0 = 0, q_idx1 = 0, q_gather1 = 0, q_attn1 = 0;
        size_t m_route = 0, m_exp = 0;
        bool sparse = false, offloaded = false;
    };
    struct ProfStats {
        int count = 0;
        double wall_ms = 0, verify_wall_ms = 0, propose_ms = 0, sample_ms = 0, commit_ms = 0;
        double embed_ms = 0, ple_ms = 0, mix_ms = 0, lin_ms = 0, sparse_ms = 0;
        double moe_vram_ms = 0, moe_off_ms = 0, lm_head_ms = 0;
        double qsa_proj_ms = 0, qsa_idx_ms = 0, qsa_gather_ms = 0, qsa_attn_ms = 0;
        double moe_route_ms = 0, moe_exp_ms = 0, moe_shared_ms = 0;
        double graph_ms = 0;
        size_t graph_launches = 0;
        size_t sample_rows = 0, sample_topk_rows = 0, sample_dense_fb = 0, sample_tail_syncs = 0;
    };
    enum class VerifyOpKind {
        EmbedBroadcast, PleDyn, AttnMix, SparseProjIn, SparseCoreDyn, SparseProjOut,
        LinearAttn, MlpMix, MoeGpu, MoeHostDyn, InjectRes, FinalHead
    };
    struct VerifyOp {
        VerifyOpKind kind;
        size_t layer_idx = 0;
        size_t sub_idx = 0;
        bool flag = false;
    };
    struct VerifyStep {
        bool is_graph = false;
        size_t begin = 0, end = 0, graph_idx = 0;
    };
    struct ProfSpan { size_t s = 0, e = 0; };
    struct SparseCoreSpan {
        size_t start = 0, idx0 = 0, gather0 = 0, attn0 = 0, idx1 = 0, gather1 = 0, attn1 = 0;
    };
    bool prof_enabled_ = false;
    std::vector<cudaEvent_t> prof_events_;
    std::vector<LayerProfIdx> prof_layers_;
    std::vector<VerifyOp> verify_ops_;
    std::vector<VerifyStep> verify_steps_;
    size_t verify_num_graphs_ = 0;
    std::vector<ProfSpan> prof_graph_spans_, prof_ple_spans_, prof_moe_off_spans_;
    std::vector<SparseCoreSpan> prof_sparse_spans_;
    ProfStats prof_plain_{}, prof_mtp_{};

    // 2-token MTP verify & speculative sampling state (allocated only when opt_.mtp)
    static constexpr int SPEC_MAX_CAND = 4096;
    static constexpr int SPEC_FAST_SLICE = 64;
    static constexpr int DRY_MAX_DELTAS = 512;
    uint32_t* d_ban_mask_ = nullptr;
    Qwen4GatedResidualScratch v_mix_tmp_{};
    Qwen4MoeScratch v_moe_tmp_{};
    Qwen4LinearAttentionScratch v_lin_tmp_{};
    Qwen4SparseScratch v_sparse_tmp_{};
    Qwen4PleScratch v_ple_tmp_{};
    float *v_residual_ = nullptr, *v_mixed_ = nullptr, *v_branch_ = nullptr, *v_inj_ = nullptr, *v_logits_ = nullptr;
    int *v_tok_ = nullptr, *v_arg_ = nullptr;
    float *snap_conv_ = nullptr, *snap_rec_ = nullptr, *snap_ple_ = nullptr, *snap_index_sum_ = nullptr;
    int *d_scand_id_ = nullptr, *d_dq_id_ = nullptr, *d_dq_cnt_ = nullptr, *d_draft_ = nullptr;
    float *d_scand_val_ = nullptr, *d_dq_prob_ = nullptr;
    CandMeta *d_smeta_ = nullptr, *h_smeta_ = nullptr;
    int *h_scand_id_ = nullptr, *h_dq_id_ = nullptr, *h_dq_cnt_ = nullptr, *h_draft_ = nullptr;
    float *h_scand_val_ = nullptr, *h_dq_prob_ = nullptr;
    int *d_dry_id_ = nullptr, *h_dry_id_ = nullptr;
    float *d_dry_val_ = nullptr, *h_dry_val_ = nullptr;
    std::vector<std::pair<int, float>> dry_d0_, dry_d1_;
    std::vector<int> dry_hist_;

    // Batched prefill state (lazily allocated)
    CudaStorage pf_storage_;
    MappedHostStorage pf_host_;
    LinearPrefill lp_{};
    int pf_chunk_ = 0;
    uint8_t* pf_pool_ = nullptr;
    size_t pf_pool_bytes_ = 0;
    float *pf_residual_ = nullptr, *pf_mixed_ = nullptr, *pf_branch_ = nullptr, *pf_inj_ = nullptr;
    float *pf_mtp_prev_h_ = nullptr;
    __half* pf_mixed_h_ = nullptr;
    int* pf_tok_ = nullptr;
    Qwen4GatedResidualSeqScratch mix_seq_{};
    Qwen4PleSeqScratch ple_seq_{};
    Qwen4LinearAttentionSeqScratch lin_seq_{};
    Qwen4SparseSeqScratch sparse_seq_{};
    Qwen4MoeSeqScratch moe_seq_{};
    float *pf_mtp_emb_ = nullptr, *pf_mtp_stream_ = nullptr, *pf_mtp_res_ = nullptr;
    __half *pf_mtp_h_ = nullptr;

    struct Q4CkptHdr {
        uint32_t magic = 0x51344331u; // "Q4C1"
        int32_t position = 0;
        int32_t n_layers = 0;
        int32_t n_linear = 0;
        int32_t n_sparse = 0;
        int32_t n_ple = 0;
        int32_t has_mtp = 0;
        int32_t ngram_len = 0;
        uint64_t payload_bytes = 0;
    };

    struct Q4KvHdr {
        uint32_t magic = 0x51344B33u; // "Q4K3" (fp16 index_keys)
        int32_t n_tokens = 0;
        int32_t n_sparse = 0;
        int32_t has_mtp = 0;
        int32_t kv_width = 0;
        int32_t k_fmt = 0;
        int32_t v_fmt = 0;
        int32_t index_dim = 0;
        int32_t index_group = 0;
        uint64_t payload_bytes = 0;
    };

    size_t l1_payload_bytes() const {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        size_t bytes = size_t(ngram_len_) * sizeof(int32_t) + size_t(c.vocab) * sizeof(float);
        if (opt_.mtp) bytes += (size_t(features()) + size_t(q.index_dim)) * sizeof(float);
        bytes += size_t(n_linear_) * (size_t(linear_width()) * 3 + size_t(c.lin_v_heads) * c.lin_k_dim * c.lin_v_dim) * sizeof(float);
        bytes += size_t(n_sparse_) * size_t(q.index_dim) * sizeof(float);
        bytes += size_t(n_ple_) * size_t(q.ple_taps - 1) * q.ple_dilation * features() * sizeof(float);
        return bytes;
    }

    size_t l2_payload_bytes(int n_tokens) const {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int kv_width = c.n_kv_heads * c.head_dim;
        const size_t kv_row_b = qwen4_kv_row_bytes(kv_width, k_fmt_) + qwen4_kv_row_bytes(kv_width, v_fmt_);
        const size_t idx_elems = size_t(n_tokens / q.index_group) * q.index_dim;
        size_t bytes = size_t(n_sparse_) * (size_t(n_tokens) * kv_row_b + idx_elems * sizeof(__half));
        if (opt_.mtp) {
            const int mtp_tokens = std::max(0, n_tokens - 1);
            const size_t m_idx = size_t(mtp_tokens / q.index_group) * q.index_dim;
            bytes += size_t(mtp_tokens) * kv_row_b + m_idx * sizeof(__half);
        }
        return bytes;
    }

    template <class T>
    void copy_d2h(void* dst, const T* src, const T* host_src, size_t count) const {
        if (!count) return;
        if (host_src) std::memcpy(dst, host_src, count * sizeof(T));
        else check(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyDeviceToHost, stream_.value));
    }

    template <class T>
    void copy_h2d(T* dst, T* host_dst, const void* src, size_t count) const {
        if (!count) return;
        if (host_dst) std::memcpy(host_dst, src, count * sizeof(T));
        else check(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyHostToDevice, stream_.value));
    }

    static bool batch_prefill_enabled() {
        const char* e = std::getenv("QV_QWEN4_BATCH_PREFILL");
        return !(e && e[0] == '0' && e[1] == '\0');
    }

    static int prefill_chunk_override() {
        const char* e = std::getenv("QV_QWEN4_PREFILL_CHUNK");
        if (!e || !*e) return 0;
        int val = 0;
        const auto [end, err] = std::from_chars(e, e + std::strlen(e), val);
        return (err == std::errc{} && end == e + std::strlen(e) && val > 0) ? val : 0;
    }

    static size_t align256(size_t x) { return (x + 255) & ~size_t(255); }

    Sequence& sequence() { return sequences_[active_]; }
    int features() const { return cfg_.hidden * cfg_.qwen4.streams; }
    int linear_width() const { return 2 * cfg_.lin_k_heads * cfg_.lin_k_dim + cfg_.lin_v_heads * cfg_.lin_v_dim; }

    template<class T> void clear(T* p, size_t count) {
        if (count) check(cudaMemsetAsync(p, 0, count * sizeof(T), stream_.value));
    }

    Qwen4NgramPreload ngram_preload_mode() const {
        if (opt_.ngram_preload == 0) return Qwen4NgramPreload::Off;
        if (opt_.ngram_preload == 1) return Qwen4NgramPreload::Force;
        if (opt_.ngram_preload == 2) return Qwen4NgramPreload::Auto;
        const char* setting = std::getenv("QV_QWEN4_NGRAM_PRELOAD");
        if (!setting || !*setting) return Qwen4NgramPreload::Auto;
        std::string v(setting);
        for (char& ch : v) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (v == "auto") return Qwen4NgramPreload::Auto;
        if (v == "0" || v == "false" || v == "off" || v == "no" || v == "disabled") return Qwen4NgramPreload::Off;
        return Qwen4NgramPreload::Force;
    }

    bool ngram_mlock_enabled() const {
        if (opt_.ngram_mlock >= 0) return opt_.ngram_mlock != 0;
        const char* setting = std::getenv("QV_QWEN4_NGRAM_MLOCK");
        if (!setting || !*setting) return true;
        std::string v(setting);
        for (char& ch : v) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return !(v == "0" || v == "false" || v == "off" || v == "no" || v == "disabled");
    }

    size_t weight_vram_limit() const {
        if (opt_.weight_vram_mb >= 0) {
            const uint64_t mib = static_cast<uint64_t>(opt_.weight_vram_mb);
            if (mib > (std::numeric_limits<size_t>::max() >> 20)) {
                throw std::runtime_error("weight_vram_mb overflows size_t");
            }
            return static_cast<size_t>(mib) << 20;
        }
        const char* setting = std::getenv("QV_QWEN4_WEIGHT_VRAM_MIB");
        if (!setting) return std::numeric_limits<size_t>::max();
        const std::string_view value(setting);
        size_t mib = 0;
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), mib);
        if (error != std::errc{} || end != value.data() + value.size() ||
            mib > (std::numeric_limits<size_t>::max() >> 20)) {
            throw std::runtime_error("QV_QWEN4_WEIGHT_VRAM_MIB must be a nonnegative MiB count");
        }
        return mib << 20;
    }

    static int embed_host_mode() {
        const char* e = std::getenv("QV_QWEN4_EMBED_HOST");
        if (!e || !*e) return 2; // auto: offload large standalone embed_tokens to mapped host RAM
        if (std::strcmp(e, "0") == 0) return 0;
        if (std::strcmp(e, "1") == 0) return 1;
        return 2;
    }

    static int kv_l1_mib_setting() {
        const char* e = std::getenv("QV_QWEN4_KV_L1_MIB");
        if (!e || !*e) return -1;
        std::string v(e);
        for (char& ch : v) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (v == "auto") return -1;
        if (v == "0" || v == "off" || v == "false" || v == "no" || v == "disabled") return 0;
        size_t mib = 0;
        const auto [end, err] = std::from_chars(v.data(), v.data() + v.size(), mib);
        if (err != std::errc{} || end != v.data() + v.size() || mib > (1u << 20)) {
            throw std::runtime_error("QV_QWEN4_KV_L1_MIB must be 'auto' or a nonnegative MiB count");
        }
        return static_cast<int>(mib);
    }

    void invalidate_kv_l1(Sequence& seq) {
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (layers_[i].sparse) {
                qwen4_sparse_invalidate_l1(seq.layers[i].qsa, stream_.value);
            }
        }
        if (opt_.mtp) {
            qwen4_sparse_invalidate_l1(seq.mtp_cache, stream_.value);
        }
    }

    void allocate_kv_l1() {
        const int setting = kv_l1_mib_setting();
        if (setting == 0) return;
        const bool forced = (setting > 0);
        if (!forced && opt_.max_ctx < 32768) return;

        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int max_groups = opt_.max_ctx / q.index_group;
        const int keep = q.index_budget / q.index_group;
        if (max_groups <= 0 || keep > 3072) return;
        const size_t total_kv_layers = size_t(n_sparse_) + (opt_.mtp ? 1 : 0);
        const size_t n_states = size_t(opt_.n_seq) * total_kv_layers;
        if (n_states == 0) return;

        size_t free_bytes = 0, total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes));

        size_t avail_bytes = 0;
        if (!forced) {
            size_t prefill_reserve = 0;
            if (batch_prefill_enabled()) {
                int p_cap = opt_.prefill_chunk > 0 ? opt_.prefill_chunk : 2048;
                if (const int ovr = prefill_chunk_override(); ovr > 0) p_cap = std::min(p_cap, ovr);
                p_cap = std::min(p_cap, 512);
                if (p_cap >= 2) {
                    constexpr size_t base_reserve = 128u << 20;
                    std::vector<int> candidates;
                    for (int tc : {512, 256, 128, 64, 32}) {
                        if (tc <= p_cap) candidates.push_back(tc);
                    }
                    if (candidates.empty()) candidates.push_back(p_cap);
                    for (size_t want_slab : {size_t(8u << 20), size_t(4u << 20)}) {
                        for (int tc : candidates) {
                            const auto b = prefill_vram_budget(tc, want_slab);
                            if (b.total + base_reserve <= free_bytes) {
                                prefill_reserve = b.total + base_reserve + (24u << 20);
                                break;
                            }
                        }
                        if (prefill_reserve > 0) break;
                    }
                }
            }
            if (prefill_reserve == 0) prefill_reserve = (128u << 20) + (24u << 20);
            avail_bytes = (free_bytes > prefill_reserve) ? (free_bytes - prefill_reserve) : 0;
        } else {
            const size_t cap_b = size_t(setting) << 20;
            const size_t safe_free = (free_bytes > (32u << 20)) ? (free_bytes - (32u << 20)) : 0;
            avail_bytes = std::min(cap_b, safe_free);
        }

        const int kv_width = c.n_kv_heads * c.head_dim;
        const size_t tail_elems = size_t(q.index_group - 1) * kv_width;
        const size_t fixed_per_state =
            align256(size_t(max_groups) * sizeof(int)) +
            2 * align256(tail_elems * sizeof(__half)) +
            256 + 1024;
        const size_t per_group_per_state =
            2 * size_t(q.index_group) * kv_width * sizeof(__half) +
            sizeof(int) + sizeof(uint32_t);
        if (avail_bytes <= n_states * fixed_per_state) return;

        const size_t raw_c = (avail_bytes - n_states * fixed_per_state) / (n_states * per_group_per_state);
        const size_t c_max = std::min<size_t>(
            size_t(max_groups),
            forced ? std::max<size_t>(4096, size_t(keep) * 8) : std::max<size_t>(2048, size_t(keep) * 4));
        const size_t c_min = std::min<size_t>(
            size_t(max_groups),
            forced ? size_t(keep) : (size_t(keep) + std::max<size_t>(64, size_t(keep) / 4)));
        size_t cap_groups = std::min(raw_c, c_max);
        if (!forced && cap_groups >= 128) cap_groups = (cap_groups / 64) * 64;
        if (cap_groups < c_min) return;

        const size_t kv_l1_elems = (cap_groups * size_t(q.index_group) + size_t(q.index_group - 1)) * size_t(kv_width);
        const size_t l1_before = state_.bytes();
        auto setup_state = [&](Qwen4SparseState& st) {
            st.l1_k = state_.alloc<__half>(kv_l1_elems);
            st.l1_v = state_.alloc<__half>(kv_l1_elems);
            st.l1_group_slot = state_.alloc<int>(size_t(max_groups));
            st.l1_slot_group = state_.alloc<int>(cap_groups);
            st.l1_slot_stamp = state_.alloc<uint32_t>(cap_groups);
            st.l1_meta = state_.alloc<uint32_t>(2);
            st.l1_cap_groups = int(cap_groups);
            st.l1_max_groups = max_groups;
            qwen4_sparse_invalidate_l1(st, stream_.value);
        };
        for (auto& seq : sequences_) {
            for (size_t i = 0; i < layers_.size(); ++i) {
                if (layers_[i].sparse) setup_state(seq.layers[i].qsa);
            }
            if (opt_.mtp) setup_state(seq.mtp_cache);
        }
        sync();
        l1_cap_groups_ = int(cap_groups);
        const size_t l1_bytes = state_.bytes() - l1_before;
        std::fprintf(stderr, "Qwen4 KV L1 cache: %.1f MiB VRAM (%d groups = %d tok/layer x %zu layers%s)\n",
                     double(l1_bytes) / (1024.0 * 1024.0), l1_cap_groups_,
                     l1_cap_groups_ * q.index_group, total_kv_layers,
                     opt_.n_seq > 1 ? " x multi-seq" : "");
    }

    void upload_weights(const ModelFile& model, size_t limit = std::numeric_limits<size_t>::max(),
                        const char* label = "Qwen4 weights", bool always_log = false) {
        std::ifstream input(model.bin_path, std::ios::binary);
        if (!input) throw std::runtime_error("cannot open Qwen4 weights: " + model.bin_path);
#if !defined(_WIN32)
        struct AdvFd {
            int fd = -1;
            explicit AdvFd(const std::string& p) : fd(::open(p.c_str(), O_RDONLY)) {
#ifdef POSIX_FADV_SEQUENTIAL
                if (fd >= 0) (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
            }
            void drop(size_t off, size_t len) const {
#ifdef POSIX_FADV_DONTNEED
                if (fd >= 0) {
                    (void)::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
                }
#else
                (void)off;
                (void)len;
#endif
            }
            ~AdvFd() {
                if (fd >= 0) {
                    drop(0, 0);
                    ::close(fd);
                }
            }
        } adv(model.bin_path);
#endif
        using Range = std::pair<size_t, size_t>;
        std::vector<Range> host_ranges;
        auto merge_ranges = [](std::vector<Range>& rs) {
            std::sort(rs.begin(), rs.end());
            std::vector<Range> out;
            for (const auto& r : rs) {
                if (r.second <= r.first) continue;
                if (!out.empty() && r.first <= out.back().second) {
                    out.back().second = std::max(out.back().second, r.second);
                } else {
                    out.push_back(r);
                }
            }
            rs.swap(out);
        };

        // Step 1: optionally offload standalone embed_tokens.weight (~273 MiB) to mapped host RAM first
        // so the remaining weight budget favors active experts and MTP sidecar weights.
        if (limit == 0) {
            host_ranges.push_back({0, model.bin_size});
        } else {
            auto it_emb = model.tensors.find(std::string(lm) + "embed_tokens.weight");
            if (it_emb != model.tensors.end()) {
                const auto& te = it_emb->second;
                auto it_lm = model.tensors.find("lm_head.weight");
                const bool tied = (it_lm != model.tensors.end()) &&
                    ((te.nbytes_q && te.off_q == it_lm->second.off_q) ||
                     (te.nbytes && te.off == it_lm->second.off));
                const size_t emb_bytes = te.nbytes + te.nbytes_q + te.nbytes_sm + te.nbytes_rs;
                const int emode = embed_host_mode();
                const bool want_emb_host = !tied && emb_bytes > 0 &&
                    (emode == 1 || (emode == 2 && emb_bytes >= (32u << 20)));
                if (want_emb_host) {
                    if (te.nbytes) host_ranges.push_back({te.off, te.off + te.nbytes});
                    if (te.nbytes_q) host_ranges.push_back({te.off_q, te.off_q + te.nbytes_q});
                    if (te.nbytes_sm) host_ranges.push_back({te.off_sm, te.off_sm + te.nbytes_sm});
                    if (te.nbytes_rs) host_ranges.push_back({te.off_rs, te.off_rs + te.nbytes_rs});
                    merge_ranges(host_ranges);
                }
            }
        }

        auto uncovered_bytes = [&](size_t a, size_t b) {
            if (b <= a) return size_t(0);
            size_t cov = 0;
            for (const auto& r : host_ranges) {
                const size_t lo = std::max(a, r.first), hi = std::min(b, r.second);
                if (hi > lo) cov += hi - lo;
            }
            return (b - a) - cov;
        };

        const size_t rem_bytes = uncovered_bytes(0, model.bin_size);
        const size_t needed = rem_bytes > limit ? (rem_bytes - limit) : 0;
        if (needed > 0) {
            size_t host_end = 0;
            for (const auto& [name, t] : model.tensors) {
                if (name.find(".experts.") == std::string::npos) continue;
                for (auto [off, sz] : {std::pair{t.off_q, t.nbytes_q}, std::pair{t.off_sm, t.nbytes_sm}}) {
                    if (sz) host_end = std::max<size_t>(host_end, off + sz);
                }
            }
            if (uncovered_bytes(0, host_end) < needed) host_end = model.bin_size;

            // Find largest host_begin <= host_end with uncovered_bytes(host_begin, host_end) >= needed.
            size_t host_begin = host_end;
            size_t acc = 0;
            size_t cursor = host_end;
            for (auto it = host_ranges.rbegin(); it != host_ranges.rend() && acc < needed; ++it) {
                if (it->second >= cursor) {
                    cursor = std::min(cursor, it->first);
                    continue;
                }
                if (it->second < cursor) {
                    const size_t gap = cursor - it->second;
                    if (acc + gap >= needed) {
                        host_begin = cursor - (needed - acc);
                        acc = needed;
                        break;
                    }
                    acc += gap;
                    cursor = it->first;
                }
            }
            if (acc < needed) host_begin = (cursor > (needed - acc)) ? (cursor - (needed - acc)) : 0;

            auto move_to_boundary = [&](size_t& boundary, bool right) {
                size_t previous;
                do {
                    previous = boundary;
                    for (const auto& [name, t] : model.tensors) {
                        for (auto [off, size] : {std::pair{t.off, t.nbytes}, std::pair{t.off_q, t.nbytes_q},
                                                std::pair{t.off_sm, t.nbytes_sm}, std::pair{t.off_rs, t.nbytes_rs}}) {
                            if (size && off < boundary && size > boundary - off) boundary = right ? off + size : off;
                        }
                    }
                } while (boundary != previous);
            };
            move_to_boundary(host_begin, false);
            move_to_boundary(host_end, true);
            host_ranges.push_back({host_begin, host_end});
            merge_ranges(host_ranges);
        }

        struct RawSeg { size_t off, len; bool is_host; };
        std::vector<RawSeg> raw;
        size_t pos = 0;
        for (const auto& r : host_ranges) {
            if (r.first > pos) raw.push_back({pos, r.first - pos, false});
            if (r.second > r.first) raw.push_back({r.first, r.second - r.first, true});
            pos = std::max(pos, r.second);
        }
        if (pos < model.bin_size) raw.push_back({pos, model.bin_size - pos, false});

        size_t dev_bytes = 0, host_bytes = 0, dev_alloc = 0, host_alloc = 0, max_dev_seg = 0;
        std::vector<size_t> buf_offs(raw.size(), 0);
        for (size_t i = 0; i < raw.size(); ++i) {
            const auto& rs = raw[i];
            if (rs.is_host) {
                host_alloc = align256(host_alloc) + (rs.off & size_t(255));
                buf_offs[i] = host_alloc;
                host_alloc += rs.len;
                host_bytes += rs.len;
            } else {
                dev_alloc = align256(dev_alloc) + (rs.off & size_t(255));
                buf_offs[i] = dev_alloc;
                dev_alloc += rs.len;
                dev_bytes += rs.len;
                max_dev_seg = std::max(max_dev_seg, rs.len);
            }
        }

        file_ = {};
        file_.device_bytes = dev_bytes;
        file_.host_bytes = host_bytes;
        uint8_t* dev_base = dev_alloc ? weights_.alloc<uint8_t>(dev_alloc) : nullptr;
        uint8_t* host_cpu = nullptr;
        uint8_t* host_dev = host_alloc ? host_cache_.alloc<uint8_t>(host_alloc, &host_cpu) : nullptr;
        file_.segs.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            const auto& rs = raw[i];
            if (rs.is_host) {
                file_.segs.push_back({rs.off, rs.len, host_dev + buf_offs[i], host_cpu + buf_offs[i]});
            } else {
                file_.segs.push_back({rs.off, rs.len, dev_base + buf_offs[i], nullptr});
            }
        }

        std::vector<char> chunk(max_dev_seg ? std::min<size_t>(max_dev_seg, 32u << 20) : 0);
        size_t file_off = 0;
        for (const auto& s : file_.segs) {
            if (s.host_ptr) {
                size_t rem = s.len;
                uint8_t* dst = s.host_ptr;
                while (rem) {
                    const size_t count = std::min<size_t>(32u << 20, rem);
                    if (!input.read(reinterpret_cast<char*>(dst), count)) {
                        throw std::runtime_error("short read on Qwen4 host weights");
                    }
#if !defined(_WIN32)
                    adv.drop(file_off, count);
#endif
                    file_off += count;
                    dst += count;
                    rem -= count;
                }
            } else {
                size_t rem = s.len;
                uint8_t* dst = s.ptr;
                while (rem) {
                    const size_t count = std::min(chunk.size(), rem);
                    if (!input.read(chunk.data(), count)) throw std::runtime_error("short read on Qwen4 weights");
                    check(cudaMemcpyAsync(dst, chunk.data(), count, cudaMemcpyHostToDevice, stream_.value));
                    sync();
#if !defined(_WIN32)
                    adv.drop(file_off, count);
#endif
                    file_off += count;
                    dst += count;
                    rem -= count;
                }
            }
        }
        if (host_bytes || always_log) {
            std::fprintf(stderr, "%s: %zu MiB VRAM, %zu MiB mapped RAM\n",
                         label, dev_bytes >> 20, host_bytes >> 20);
        }
        input.close();
    }

    QMat quant(const ModelFile& model, const std::string& name, int n, int k, int experts = 0) {
        const auto& t = model.at(name);
        const auto shape = experts ? std::vector<int64_t>{experts, n, k} : std::vector<int64_t>{n, k};
        if (t.kind != Kind::Quant || t.shape != shape || t.meta8 ||
            (t.group != 64 && t.group != 128) || k % t.group ||
            (t.bits != 2 && t.bits != 3 && t.bits != 4 && t.bits != 5 && t.bits != 6 && t.bits != 8)) {
            throw std::runtime_error("unexpected Qwen4 quant tensor: " + name);
        }
        const size_t rows = size_t(n) * std::max(1, experts);
        if (t.nbytes_q != rows * (k / 32) * t.bits * sizeof(uint32_t) ||
            t.nbytes_sm != rows * (k / t.group) * sizeof(__half2)) {
            throw std::runtime_error("invalid Qwen4 quant tensor size: " + name);
        }
        return {reinterpret_cast<uint32_t*>(file_.at(t.off_q)), reinterpret_cast<__half2*>(file_.at(t.off_sm)),
                n, k, t.bits, t.group == 128 ? 7 : 6};
    }

    float* dense(const ModelFile& model, const std::string& name, size_t count) {
        const auto& t = model.at(name);
        if (t.kind != Kind::F32 || t.nbytes != count * sizeof(float)) {
            throw std::runtime_error("unexpected Qwen4 f32 tensor: " + name);
        }
        return reinterpret_cast<float*>(file_.at(t.off));
    }

    DMat16 dense16(const ModelFile& model, const std::string& name, int n, int k) {
        const auto& t = model.at(name);
        if (t.kind != Kind::F16 || t.shape != std::vector<int64_t>{n, k} ||
            t.nbytes != size_t(n) * k * sizeof(__half)) {
            throw std::runtime_error("unexpected Qwen4 f16 matrix: " + name);
        }
        return {reinterpret_cast<__half*>(file_.at(t.off)), n, k};
    }

    float* transform(const ModelFile& model, const std::string& name, int n, bool log_decay = false) {
        auto* p = dense(model, name, n);
        transform_weights<<<(n + 255) / 256, 256, 0, stream_.value>>>(p, n, log_decay);
        return p;
    }

    Qwen4GatedResidualWeights mixer(const ModelFile& model, const std::string& prefix, bool inject) {
        const int f = features(), r = cfg_.qwen4.mix_rank;
        return {transform(model, prefix + "hc_norm.weight", f),
                quant(model, prefix + "input_mix_weight_down.weight", r, f),
                quant(model, prefix + "input_mix_weight_up.weight", f, r),
                inject ? dense(model, prefix + "block_inject_weight.weight", size_t(cfg_.qwen4.streams) * f) : nullptr};
    }

    void bind_branches(const ModelFile& model, const std::string& base, Layer& layer) {
        const int h = cfg_.hidden;
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        layer.attn_mix = mixer(model, base + "attn_hyper_connection.", true);
        layer.mlp_mix = mixer(model, base + "mlp_hyper_connection.", true);
        const auto m = base + "mlp.";
        const auto& t_gu = model.at(m + "experts.gate_up_proj");
        const auto& t_dn = model.at(m + "experts.down_proj");
        layer.mlp = {dense(model, m + "gate.weight", size_t(q.experts) * h),
                     dense(model, m + "shared_expert_gate.weight", h),
                     quant(model, m + "experts.gate_up_proj", 2 * c.inter, h, q.experts),
                     quant(model, m + "experts.down_proj", h, c.inter, q.experts),
                     quant(model, m + "shared_expert.gate_proj.weight", q.shared_width, h),
                     quant(model, m + "shared_expert.up_proj.weight", q.shared_width, h),
                     quant(model, m + "shared_expert.down_proj.weight", h, q.shared_width),
                     reinterpret_cast<const uint32_t*>(file_.host_at(t_gu.off_q)),
                     reinterpret_cast<const __half2*>(file_.host_at(t_gu.off_sm)),
                     reinterpret_cast<const uint32_t*>(file_.host_at(t_dn.off_q)),
                     reinterpret_cast<const __half2*>(file_.host_at(t_dn.off_sm))};
    }

    Qwen4SparseWeights bind_sparse(const ModelFile& model, const std::string& base) {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int h = c.hidden;
        const auto a = base + "self_attn.";
        const int hd = c.head_dim, qwidth = c.n_heads * hd, kv = c.n_kv_heads * hd;
        return {quant(model, a + "q_proj.weight", 2 * qwidth, h),
                     quant(model, a + "k_proj.weight", kv, h),
                     quant(model, a + "v_proj.weight", kv, h),
                     quant(model, a + "indexer.index_qk_proj.weight", (q.index_heads + 1) * q.index_dim, h),
                     quant(model, a + "o_proj.weight", h, qwidth),
                     transform(model, a + "q_norm.weight", hd),
                     transform(model, a + "k_norm.weight", hd),
                     transform(model, a + "indexer.q_layernorm.weight", q.index_dim),
                     transform(model, a + "indexer.k_layernorm.weight", q.index_dim)};
    }

    void bind(const ModelFile& model) {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int h = c.hidden, f = features();
        const std::string prefix = lm;
        embeddings_ = quant(model, prefix + "embed_tokens.weight", c.vocab, h);
        lm_head_ = quant(model, "lm_head.weight", c.vocab, h);
        final_mix_ = mixer(model, prefix + "hyper_connection_mixer.", false);
        for (int i = 0; i < c.n_layers; ++i) {
            const std::string base = prefix + "layers." + std::to_string(i) + ".";
            Layer layer;
            bind_branches(model, base, layer);
            layer.sparse = c.is_attn.at(i);
            if (layer.sparse) {
                layer.qsa = bind_sparse(model, base);
            } else {
                const auto a = base + "linear_attn.";
                const int v = c.lin_v_heads * c.lin_v_dim;
                layer.linear = {quant(model, a + "in_proj_qkv.weight", linear_width(), h),
                                quant(model, a + "in_proj_z.weight", v, h),
                                quant(model, a + "out_proj.weight", h, v),
                                dense16(model, a + "in_proj_a.weight", c.lin_v_heads, h),
                                dense16(model, a + "in_proj_b.weight", c.lin_v_heads, h),
                                dense(model, a + "conv1d.weight", size_t(c.conv_k) * linear_width()),
                                transform(model, a + "A_log", c.lin_v_heads, true),
                                dense(model, a + "dt_bias", c.lin_v_heads),
                                dense(model, a + "norm.weight", c.lin_v_dim)};
            }
            layer.ple = !q.ple_layers.empty() && q.ple_layers.front() == i;
            if (layer.ple) {
                const auto p = base + "ple.";
                layer.ple_weights = {quant(model, p + "key_proj.weight", f, q.ple_width),
                                     quant(model, p + "value_proj.weight", h, q.ple_width),
                                     transform(model, p + "norm_key.weight", f),
                                     transform(model, p + "norm_query.weight", f),
                                     transform(model, p + "norm_conv.weight", f),
                                     dense(model, p + "conv1d.weight", size_t(f) * q.ple_taps),
                                     q.ple_taps, q.ple_dilation};
            }
            layers_.push_back(layer);
        }
    }

    void bind_mtp(const ModelFile& main, size_t mtp_limit) {
        auto path = std::filesystem::path(main.bin_path);
        path.replace_extension();
        auto sidecar = ModelFile::open(opt_.mtp_file.empty() ? path.string() + "-mtp.qv" : opt_.mtp_file);
        if (sidecar.cfg.arch != "qwen4_mtp" || sidecar.cfg.hidden != cfg_.hidden ||
            sidecar.cfg.qwen4.streams != cfg_.qwen4.streams ||
            sidecar.cfg.qwen4.experts != cfg_.qwen4.experts) {
            throw std::runtime_error("incompatible Qwen4 MTP sidecar");
        }
        const auto main_weights = file_;
        upload_weights(sidecar, mtp_limit, "Qwen4 MTP weights", mtp_limit != std::numeric_limits<size_t>::max());
        mtp_layer_.sparse = true;
        bind_branches(sidecar, "mtp.layers.0.", mtp_layer_);
        mtp_layer_.qsa = bind_sparse(sidecar, "mtp.layers.0.");
        mtp_sparse_ = sparse_;
        mtp_mix_ = mixer(sidecar, "mtp.hyper_connection_mixer.", false);
        const int h = cfg_.hidden;
        mtp_embed_ = quant(sidecar, "mtp.fc_embedding.weight", h, h);
        mtp_hidden_ = quant(sidecar, "mtp.fc_hidden.weight", h, h);
        mtp_embed_norm_ = transform(sidecar, "mtp.pre_fc_norm_embedding.weight", h);
        mtp_hidden_norm_ = transform(sidecar, "mtp.pre_fc_norm_hidden.weight", features());
        file_ = main_weights;
    }

    void allocate_workspaces() {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int h = c.hidden, f = features(), v = c.lin_v_heads * c.lin_v_dim;
        const int k = c.n_kv_heads * c.head_dim, a = c.n_heads * c.head_dim;
        const int expert_width = std::max(c.inter, q.shared_width);
        const int groups = opt_.max_ctx / q.index_group;
        const int selected = int(std::min<int64_t>(opt_.max_ctx, int64_t(q.index_budget) + q.index_group - 1));
        auto ff = [&](size_t n) { return state_.alloc<float>(n); };
        residual_ = ff(f);
        mixed_ = ff(h);
        branch_ = ff(h);
        injection_ = ff(q.streams);
        token_ = state_.alloc<int>(1);
        arg_ = state_.alloc<int>(opt_.mtp ? 2 : 1);
        mix_tmp_ = {ff(f), ff(q.mix_rank), ff(f), ff(std::max(f, q.mix_rank) / 32)};
        moe_tmp_ = {ff(q.experts + 1), ff(2 * expert_width), ff(expert_width), ff(h),
                    ff(h / 32), ff(expert_width / 32)};
        router_logits_.resize(q.experts + 1);
        routes_.resize(q.topk);
        linear_tmp_ = {ff(linear_width()), ff(linear_width()), ff(v), ff(c.lin_v_heads),
                       ff(c.lin_v_heads), ff(v), ff(std::max(h, v) / 32)};
        sparse_tmp_ = {ff(2 * a), ff(k), ff(k), ff((q.index_heads + 1) * q.index_dim),
                       ff(a), ff(q.index_heads * q.index_dim), state_.alloc<int>(selected),
                       ff(size_t(c.n_heads) * selected), ff(a), ff(std::max(h, a) / 32)};
        constexpr int flash_max_splits = 16;
        sparse_tmp_.flash_max_splits = flash_max_splits;
        sparse_tmp_.flash_o = ff(size_t(c.n_heads) * flash_max_splits * c.head_dim);
        sparse_tmp_.flash_m = ff(size_t(c.n_heads) * flash_max_splits);
        sparse_tmp_.flash_l = ff(size_t(c.n_heads) * flash_max_splits);
        if (opt_.max_ctx >= 32768 || k_fmt_ != Qwen4KvFmt::Fp16 || v_fmt_ != Qwen4KvFmt::Fp16) {
            const int gather_rows = opt_.mtp ? (2 * selected) : selected;
            sparse_tmp_.gathered_k = state_.alloc<__half>(size_t(gather_rows) * k);
            sparse_tmp_.gathered_v = state_.alloc<__half>(size_t(gather_rows) * k);
            sparse_tmp_.gathered_capacity = gather_rows;
        }
        const int l1_setting = kv_l1_mib_setting();
        if (sparse_tmp_.gathered_k != nullptr || l1_setting > 0) {
            sparse_tmp_.t1_gather_idx = state_.alloc<int>(selected);
            sparse_tmp_.miss_src_ids = state_.alloc<int>(selected);
            sparse_tmp_.miss_dst_ids = state_.alloc<int>(selected);
            sparse_tmp_.miss_count = state_.alloc<int>(1);
            if (prof_enabled_) {
                sparse_tmp_.l1_stats = state_.alloc<unsigned long long>(2);
                clear(sparse_tmp_.l1_stats, 2);
            }
        }
        if (groups > q.index_budget / q.index_group) {
            sparse_tmp_.group_ranks = state_.alloc<uint64_t>(groups);
            sparse_tmp_.sorted_group_ranks = state_.alloc<uint64_t>(groups);
            sparse_tmp_.sort_workspace_bytes = qwen4_sparse_sort_workspace_size(groups);
            sparse_tmp_.sort_workspace = state_.alloc<unsigned char>(sparse_tmp_.sort_workspace_bytes);
            if (opt_.mtp && sparse_tmp_.gathered_k) {
                sparse_tmp_.group_slot = state_.alloc<int>(groups);
                check(cudaMemsetAsync(sparse_tmp_.group_slot, 0xFF, size_t(groups) * sizeof(int), stream_.value));
                sparse_tmp_.max_groups = groups;
            }
        }
        if (opt_.mtp) {
            mtp_embedding_ = ff(h);
            mtp_logits_ = ff(c.vocab);
            mtp_head_input_ = ff(h);
            mtp_head_sums_ = ff(h / 32);
        }

        if (ngrams_) {
            const int row = ngrams_->row_width();
            const size_t heads = rows_.size();
            const size_t max_codes_stride = size_t(row);
            const size_t max_meta_stride = size_t(row / 64) * 4;
            uint8_t *ple_h_codes = nullptr, *ple_h_meta = nullptr;
            (void)host_cache_.alloc<uint8_t>(heads * max_codes_stride, &ple_h_codes);
            (void)host_cache_.alloc<uint8_t>(heads * max_meta_stride, &ple_h_meta);
            auto* zero = state_.alloc<int>(1);
            clear(zero, 1);
            ple_tmp_ = {state_.alloc<uint32_t>(row / 4), state_.alloc<__half2>(row / 64), zero,
                        ff(q.ple_width), ff(q.ple_width / 32), ff(f), ff(f), ff(f), ff(h), ff(f), ff(f),
                        ple_h_codes, ple_h_meta, max_codes_stride, max_meta_stride,
                        state_.alloc<uint32_t>((heads * max_codes_stride + 3) / 4),
                        state_.alloc<__half2>((heads * max_meta_stride + 3) / 4)};
            check(cudaEventCreateWithFlags(&ple_tmp_.upload_done, cudaEventDisableTiming));
        }

        if (opt_.mtp) {
            v_residual_ = ff(2 * size_t(f));
            v_mixed_ = ff(2 * size_t(h));
            v_branch_ = ff(2 * size_t(h));
            v_inj_ = ff(2 * size_t(q.streams));
            v_tok_ = state_.alloc<int>(2);
            v_logits_ = ff(2 * size_t(c.vocab));
            v_arg_ = state_.alloc<int>(2);

            v_mix_tmp_ = {ff(2 * size_t(f)), ff(2 * size_t(q.mix_rank)), ff(2 * size_t(f)),
                          ff(2 * size_t(std::max(f, q.mix_rank) / 32))};
            v_moe_tmp_ = {ff(2 * size_t(q.experts + 1)), ff(2 * size_t(2 * expert_width)),
                          ff(2 * size_t(expert_width)), ff(2 * size_t(h)),
                          ff(2 * size_t(h / 32)), ff(2 * size_t(expert_width / 32))};
            host_logits_pair_.resize(2 * size_t(q.experts + 1));
            routes0_.resize(q.topk);
            routes1_.resize(q.topk);

            v_lin_tmp_ = {ff(2 * size_t(linear_width())), ff(2 * size_t(linear_width())),
                          ff(2 * size_t(v)), ff(2 * size_t(c.lin_v_heads)),
                          ff(2 * size_t(c.lin_v_heads)), ff(2 * size_t(v)),
                          ff(2 * size_t(std::max(h, v) / 32))};
            v_sparse_tmp_ = {ff(2 * size_t(2 * a)), ff(2 * size_t(k)), ff(2 * size_t(k)),
                             ff(2 * size_t((q.index_heads + 1) * q.index_dim)),
                             ff(2 * size_t(a)), ff(q.index_heads * q.index_dim), nullptr, nullptr,
                             ff(2 * size_t(a)), ff(2 * size_t(std::max(h, a) / 32))};
            if (groups > q.index_budget / q.index_group) {
                v_sparse_tmp_.group_ranks = state_.alloc<uint64_t>(groups);
            }

            if (ngrams_) {
                const int row = ngrams_->row_width();
                const size_t heads = rows_.size();
                const size_t total_rows = 2 * heads;
                const size_t max_codes_stride = size_t(row);
                const size_t max_meta_stride = size_t(row / 64) * 4;
                uint8_t *v_ple_h_codes = nullptr, *v_ple_h_meta = nullptr;
                (void)host_cache_.alloc<uint8_t>(total_rows * max_codes_stride, &v_ple_h_codes);
                (void)host_cache_.alloc<uint8_t>(total_rows * max_meta_stride, &v_ple_h_meta);
                v_ple_tmp_ = {ple_tmp_.row_codes, ple_tmp_.row_meta, ple_tmp_.zero,
                              ff(2 * size_t(q.ple_width)), ff(2 * size_t(q.ple_width) / 32),
                              ff(2 * size_t(f)), ff(2 * size_t(f)), ff(2 * size_t(f)),
                              ff(2 * size_t(h)), ff(2 * size_t(f)), ff(2 * size_t(f)),
                              v_ple_h_codes, v_ple_h_meta, max_codes_stride, max_meta_stride,
                              state_.alloc<uint32_t>((total_rows * max_codes_stride + 3) / 4),
                              state_.alloc<__half2>((total_rows * max_meta_stride + 3) / 4)};
                check(cudaEventCreateWithFlags(&v_ple_tmp_.upload_done, cudaEventDisableTiming));
                rows0_.resize(heads);
                rows1_.resize(heads);
                snap_ngram_.resize(size_t(ngram_len_));
            }

            snap_conv_ = ff(size_t(n_linear_) * size_t(linear_width()) * 3);
            snap_rec_ = ff(size_t(n_linear_) * size_t(c.lin_v_heads) * c.lin_k_dim * c.lin_v_dim);
            snap_ple_ = ff(size_t(n_ple_) * size_t(q.ple_taps - 1) * q.ple_dilation * f);
            snap_index_sum_ = ff(size_t(n_sparse_) * q.index_dim);

            d_scand_id_ = state_.alloc<int>(2 * SPEC_MAX_CAND);
            d_scand_val_ = state_.alloc<float>(2 * SPEC_MAX_CAND);
            d_smeta_ = state_.alloc<CandMeta>(2);
            d_dq_id_ = state_.alloc<int>(DRAFT_MAX_CAND);
            d_dq_prob_ = state_.alloc<float>(DRAFT_MAX_CAND);
            d_dq_cnt_ = state_.alloc<int>(1);
            d_draft_ = state_.alloc<int>(1);
            (void)host_cache_.alloc<CandMeta>(2, &h_smeta_);
            (void)host_cache_.alloc<int>(2 * SPEC_MAX_CAND, &h_scand_id_);
            (void)host_cache_.alloc<float>(2 * SPEC_MAX_CAND, &h_scand_val_);
            (void)host_cache_.alloc<int>(DRAFT_MAX_CAND, &h_dq_id_);
            (void)host_cache_.alloc<float>(DRAFT_MAX_CAND, &h_dq_prob_);
            (void)host_cache_.alloc<int>(1, &h_dq_cnt_);
            (void)host_cache_.alloc<int>(1, &h_draft_);
            d_dry_id_ = state_.alloc<int>(2 * DRY_MAX_DELTAS);
            d_dry_val_ = state_.alloc<float>(2 * DRY_MAX_DELTAS);
            (void)host_cache_.alloc<int>(2 * DRY_MAX_DELTAS, &h_dry_id_);
            (void)host_cache_.alloc<float>(2 * DRY_MAX_DELTAS, &h_dry_val_);
        }

        size_t max_gu_q = 0, max_gu_sm = 0, max_dn_q = 0, max_dn_sm = 0;
        auto consider_moe = [&](const Qwen4MoeWeights& w) {
            if (w.host_gate_up_q) {
                max_gu_q = std::max(max_gu_q, size_t(w.expert_gate_up.N) * (w.expert_gate_up.K / 32) * w.expert_gate_up.bits * sizeof(uint32_t));
            }
            if (w.host_gate_up_sm) {
                max_gu_sm = std::max(max_gu_sm, size_t(w.expert_gate_up.N) * (w.expert_gate_up.K >> w.expert_gate_up.gshift) * sizeof(__half2));
            }
            if (w.host_down_q) {
                max_dn_q = std::max(max_dn_q, size_t(w.expert_down.N) * (w.expert_down.K / 32) * w.expert_down.bits * sizeof(uint32_t));
            }
            if (w.host_down_sm) {
                max_dn_sm = std::max(max_dn_sm, size_t(w.expert_down.N) * (w.expert_down.K >> w.expert_down.gshift) * sizeof(__half2));
            }
        };
        for (const auto& l : layers_) consider_moe(l.mlp);
        if (opt_.mtp) consider_moe(mtp_layer_.mlp);
        if (max_gu_q || max_gu_sm || max_dn_q || max_dn_sm) {
            check(cudaStreamCreateWithFlags(&moe_dma_.copy_stream, cudaStreamNonBlocking));
            for (int s = 0; s < 2; ++s) {
                check(cudaEventCreateWithFlags(&moe_dma_.copy_done[s], cudaEventDisableTiming));
                check(cudaEventCreateWithFlags(&moe_dma_.compute_done[s], cudaEventDisableTiming));
                moe_dma_.gate_up_q[s] = state_.alloc<uint32_t>(max_gu_q / sizeof(uint32_t));
                moe_dma_.gate_up_sm[s] = state_.alloc<__half2>(max_gu_sm / sizeof(__half2));
                moe_dma_.down_q[s] = state_.alloc<uint32_t>(max_dn_q / sizeof(uint32_t));
                moe_dma_.down_sm[s] = state_.alloc<__half2>(max_dn_sm / sizeof(__half2));
            }
            moe_dma_.gate_up_q_bytes = max_gu_q;
            moe_dma_.gate_up_sm_bytes = max_gu_sm;
            moe_dma_.down_q_bytes = max_dn_q;
            moe_dma_.down_sm_bytes = max_dn_sm;
            moe_tmp_.dma = &moe_dma_;
            if (opt_.mtp) v_moe_tmp_.dma = &moe_dma_;
            const size_t total_dma_bytes = 2 * (max_gu_q + max_gu_sm + max_dn_q + max_dn_sm);
            std::fprintf(stderr, "Qwen4 MoE DMA staging: %.1f MiB VRAM (2 slots)\n",
                         double(total_dma_bytes) / (1024.0 * 1024.0));
        }

        if (q.experts <= 512 && q.topk <= 32 && (c.inter & 31) == 0) {
            const int max_tasks = opt_.mtp ? (2 * q.topk) : q.topk;
            moe_gpu_.max_tasks = max_tasks;
            moe_gpu_.task_exp = state_.alloc<int>(max_tasks);
            moe_gpu_.task_w0 = ff(max_tasks);
            moe_gpu_.shared_scale = ff(2);
            moe_gpu_.gu0 = ff(size_t(max_tasks) * 2 * c.inter);
            moe_gpu_.act0 = ff(size_t(max_tasks) * c.inter);
            moe_gpu_.as0 = ff(size_t(max_tasks) * (c.inter / 32));
            moe_gpu_.dn0 = ff(size_t(max_tasks) * h);
            moe_gpu_.shared_dn = ff(size_t(opt_.mtp ? 2 : 1) * h);
            if (opt_.mtp) {
                moe_gpu_.task_mode = state_.alloc<int>(max_tasks);
                moe_gpu_.pair_tasks = state_.alloc<int>(q.topk);
                moe_gpu_.single_tasks = state_.alloc<int>(max_tasks);
                moe_gpu_.task_w1 = ff(max_tasks);
                moe_gpu_.gu1 = ff(size_t(max_tasks) * 2 * c.inter);
                moe_gpu_.act1 = ff(size_t(max_tasks) * c.inter);
                moe_gpu_.as1 = ff(size_t(max_tasks) * (c.inter / 32));
                moe_gpu_.dn1 = ff(size_t(max_tasks) * h);
                v_moe_tmp_.gpu = &moe_gpu_;
            }
            moe_tmp_.gpu = &moe_gpu_;
        }
    }

    Qwen4SparseState allocate_sparse(int cap, SparseHostView& host_view) {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int kv_width = c.n_kv_heads * c.head_dim;
        const size_t k_bytes = size_t(cap) * qwen4_kv_row_bytes(kv_width, k_fmt_);
        const size_t v_bytes = size_t(cap) * qwen4_kv_row_bytes(kv_width, v_fmt_);
        const bool host = cap >= 32768;
        uint8_t* k_dev = host ? host_cache_.alloc<uint8_t>(k_bytes, &host_view.k) : state_.alloc<uint8_t>(k_bytes);
        uint8_t* v_dev = host ? host_cache_.alloc<uint8_t>(v_bytes, &host_view.v) : state_.alloc<uint8_t>(v_bytes);
        const size_t index_count = size_t(cap / q.index_group) * q.index_dim;
        __half* index = (host && !keep_index_on_device_)
            ? host_cache_.alloc<__half>(index_count, &host_view.index_keys)
            : state_.alloc<__half>(index_count);
        return {k_dev, v_dev, index, state_.alloc<float>(q.index_dim), cap, k_fmt_, v_fmt_};
    }

    void allocate_sequence(Sequence& sequence) {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int cap = opt_.max_ctx;
        auto ff = [&](size_t n) { return state_.alloc<float>(n); };
        sequence.logits = ff(c.vocab);
        if (opt_.mtp) {
            sequence.last_hidden = ff(features());
            sequence.mtp_cache = allocate_sparse(cap, sequence.mtp_host);
        }
        for (const auto& layer : layers_) {
            LayerState state;
            if (layer.sparse) {
                state.qsa = allocate_sparse(cap, state.qsa_host);
            } else {
                state.conv = ff(size_t(linear_width()) * 3);
                state.recurrent = ff(size_t(c.lin_v_heads) * c.lin_k_dim * c.lin_v_dim);
            }
            if (layer.ple) state.ple_history = ff(size_t(q.ple_taps - 1) * q.ple_dilation * features());
            sequence.layers.push_back(state);
        }
    }

    void dump(const float* ptr, int width) {
        if (!opt_.dump_hidden) return;
        const size_t begin = host_hidden_.size();
        host_hidden_.resize(begin + width);
        check(cudaMemcpyAsync(host_hidden_.data() + begin, ptr, width * sizeof(float),
                              cudaMemcpyDeviceToHost, stream_.value));
        sync();
    }

    struct PrefillBudget {
        size_t total = 0;
        size_t pool = 0;
        size_t slab = 0;
    };

    PrefillBudget prefill_vram_budget(int Tc, size_t want_slab) const {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int h = c.hidden, f = features(), v = c.lin_v_heads * c.lin_v_dim;
        const int k = c.n_kv_heads * c.head_dim, a = c.n_heads * c.head_dim;
        const int expert_width = std::max(c.inter, q.shared_width);

        const size_t min_slab = std::max<size_t>(4u << 20, size_t(f) * 256 * sizeof(__half));
        const size_t slab = std::max(want_slab, min_slab);

        size_t persistent = align256(size_t(Tc) * f * sizeof(float))
                          + align256(size_t(Tc) * h * sizeof(float))
                          + align256(size_t(Tc) * h * sizeof(__half))
                          + align256(size_t(Tc) * h * sizeof(float))
                          + align256(size_t(Tc) * q.streams * sizeof(float))
                          + align256(size_t(Tc) * sizeof(int));
        if (opt_.mtp) persistent += align256(size_t(f) * sizeof(float));

        const size_t p_mix = align256(size_t(Tc) * f * sizeof(float))
                           + align256(size_t(Tc) * f * sizeof(__half))
                           + align256(size_t(Tc) * q.mix_rank * sizeof(float))
                           + align256(size_t(Tc) * q.mix_rank * sizeof(__half))
                           + align256(size_t(Tc) * f * sizeof(float));

        size_t p_ple = 0;
        if (ngrams_) {
            const size_t heads = rows_.size();
            const int row_w = ngrams_->row_width();
            p_ple = align256(size_t(Tc) * heads * size_t(row_w))
                  + align256(size_t(Tc) * heads * size_t(row_w / 64) * 4)
                  + align256(size_t(Tc) * q.ple_width * sizeof(__half))
                  + align256(size_t(Tc) * f * sizeof(float))
                  + align256(size_t(Tc) * f * sizeof(float))
                  + align256(size_t(Tc) * h * sizeof(float))
                  + align256(size_t(q.ple_width) * sizeof(float));
        }

        const size_t p_lin = align256(size_t(Tc) * linear_width() * sizeof(float))
                           + align256(size_t(Tc) * linear_width() * sizeof(float))
                           + align256(size_t(Tc) * v * sizeof(float))
                           + align256(size_t(Tc) * c.lin_v_heads * sizeof(float))
                           + align256(size_t(Tc) * c.lin_v_heads * sizeof(float))
                           + align256(size_t(Tc) * v * sizeof(__half));

        const size_t p_sparse = align256(size_t(Tc) * 2 * a * sizeof(float))
                              + align256(size_t(Tc) * k * sizeof(float))
                              + align256(size_t(Tc) * k * sizeof(float))
                              + align256(size_t(Tc) * (q.index_heads + 1) * q.index_dim * sizeof(float))
                              + align256(size_t(Tc) * a * sizeof(float))
                              + align256(size_t(Tc) * a * sizeof(__half));

        const size_t p_moe = align256(size_t(Tc) * (q.experts + 1) * sizeof(float))
                           + align256(size_t(Tc) * h * sizeof(__half))
                           + align256(size_t(Tc) * 2 * expert_width * sizeof(float))
                           + align256(size_t(Tc) * expert_width * sizeof(__half))
                           + align256(size_t(Tc) * h * sizeof(float))
                           + align256(size_t(Tc) * q.topk * sizeof(int))
                           + align256(size_t(Tc) * q.topk * sizeof(float))
                           + align256(size_t(Tc) * sizeof(float));

        size_t p_mtp = 0;
        if (opt_.mtp) {
            p_mtp = align256(size_t(Tc) * h * sizeof(float))
                  + align256(size_t(Tc) * h * sizeof(float))
                  + align256(size_t(Tc) * h * sizeof(__half))
                  + align256(size_t(Tc) * f * sizeof(float));
        }

        const size_t pool = std::max({p_mix, p_ple, p_lin, p_sparse, p_moe, p_mtp});
        return {persistent + pool + slab, pool, slab};
    }

    void ensure_prefill_buffers() {
        if (pf_chunk_ != 0) return;
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int h = c.hidden, f = features(), v = c.lin_v_heads * c.lin_v_dim;
        const int k = c.n_kv_heads * c.head_dim, a = c.n_heads * c.head_dim;
        const int expert_width = std::max(c.inter, q.shared_width);

        int cap = opt_.prefill_chunk > 0 ? opt_.prefill_chunk : 2048;
        if (const int ovr = prefill_chunk_override(); ovr > 0) cap = std::min(cap, ovr);
        cap = std::min(cap, 512);
        if (cap < 2) {
            pf_chunk_ = 1;
            return;
        }

        size_t free_bytes = 0, total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        constexpr size_t reserve = 128u << 20;

        int chosen_tc = 0;
        PrefillBudget chosen_budget{};
        std::vector<int> candidates;
        for (int tc : {512, 256, 128, 64, 32}) {
            if (tc <= cap) candidates.push_back(tc);
        }
        if (candidates.empty()) candidates.push_back(cap);

        for (size_t want_slab : {size_t(8u << 20), size_t(4u << 20)}) {
            for (int tc : candidates) {
                const auto b = prefill_vram_budget(tc, want_slab);
                if (b.total + reserve <= free_bytes) {
                    chosen_tc = tc;
                    chosen_budget = b;
                    break;
                }
            }
            if (chosen_tc > 0) break;
        }
        if (chosen_tc < 2) {
            pf_chunk_ = 1;
            return;
        }

        pf_chunk_ = chosen_tc;
        const int Tc = pf_chunk_;
        lp_.init(stream_.value, chosen_budget.slab);

        pf_residual_ = pf_storage_.alloc<float>(size_t(Tc) * f);
        pf_mixed_ = pf_storage_.alloc<float>(size_t(Tc) * h);
        pf_mixed_h_ = pf_storage_.alloc<__half>(size_t(Tc) * h);
        pf_branch_ = pf_storage_.alloc<float>(size_t(Tc) * h);
        pf_inj_ = pf_storage_.alloc<float>(size_t(Tc) * q.streams);
        pf_tok_ = pf_storage_.alloc<int>(size_t(Tc));
        if (opt_.mtp) pf_mtp_prev_h_ = pf_storage_.alloc<float>(size_t(f));

        pf_pool_bytes_ = chosen_budget.pool;
        pf_pool_ = pf_storage_.alloc<uint8_t>(pf_pool_bytes_);

        auto carve = [&](size_t& cur, size_t bytes) -> uint8_t* {
            uint8_t* ptr = pf_pool_ + cur;
            cur += align256(bytes);
            return ptr;
        };

        // 1. Mix phase
        {
            size_t cur = 0;
            mix_seq_.normalized = reinterpret_cast<float*>(carve(cur, size_t(Tc) * f * sizeof(float)));
            mix_seq_.normalized_h = reinterpret_cast<__half*>(carve(cur, size_t(Tc) * f * sizeof(__half)));
            mix_seq_.lowrank = reinterpret_cast<float*>(carve(cur, size_t(Tc) * q.mix_rank * sizeof(float)));
            mix_seq_.lowrank_h = reinterpret_cast<__half*>(carve(cur, size_t(Tc) * q.mix_rank * sizeof(__half)));
            mix_seq_.mix_logits = reinterpret_cast<float*>(carve(cur, size_t(Tc) * f * sizeof(float)));
        }

        // 2. PLE phase
        if (ngrams_) {
            const size_t heads = rows_.size();
            const int row_w = ngrams_->row_width();
            const size_t max_codes_bytes = size_t(Tc) * heads * size_t(row_w);
            const size_t max_meta_bytes = size_t(Tc) * heads * size_t(row_w / 64) * 4;
            size_t cur = 0;
            ple_seq_.dev_codes = reinterpret_cast<uint32_t*>(carve(cur, max_codes_bytes));
            ple_seq_.dev_meta = reinterpret_cast<__half2*>(carve(cur, max_meta_bytes));
            ple_seq_.embedding_h = reinterpret_cast<__half*>(carve(cur, size_t(Tc) * q.ple_width * sizeof(__half)));
            ple_seq_.buf_a = reinterpret_cast<float*>(carve(cur, size_t(Tc) * f * sizeof(float)));
            ple_seq_.buf_b = reinterpret_cast<float*>(carve(cur, size_t(Tc) * f * sizeof(float)));
            ple_seq_.value = reinterpret_cast<float*>(carve(cur, size_t(Tc) * h * sizeof(float)));
            ple_seq_.row_embedding = reinterpret_cast<float*>(carve(cur, size_t(q.ple_width) * sizeof(float)));
            ple_seq_.row_codes = ple_tmp_.row_codes;
            ple_seq_.row_meta = ple_tmp_.row_meta;
            ple_seq_.zero = ple_tmp_.zero;
            ple_seq_.codes_capacity = max_codes_bytes;
            ple_seq_.meta_capacity = max_meta_bytes;
            (void)pf_host_.alloc<uint8_t>(max_codes_bytes, &ple_seq_.host_codes);
            (void)pf_host_.alloc<uint8_t>(max_meta_bytes, &ple_seq_.host_meta);
        }

        // 3. Linear attention phase
        {
            size_t cur = 0;
            lin_seq_.qkv = reinterpret_cast<float*>(carve(cur, size_t(Tc) * linear_width() * sizeof(float)));
            lin_seq_.convolved = reinterpret_cast<float*>(carve(cur, size_t(Tc) * linear_width() * sizeof(float)));
            lin_seq_.z = reinterpret_cast<float*>(carve(cur, size_t(Tc) * v * sizeof(float)));
            lin_seq_.alpha = reinterpret_cast<float*>(carve(cur, size_t(Tc) * c.lin_v_heads * sizeof(float)));
            lin_seq_.beta = reinterpret_cast<float*>(carve(cur, size_t(Tc) * c.lin_v_heads * sizeof(float)));
            lin_seq_.mixed_h = reinterpret_cast<__half*>(carve(cur, size_t(Tc) * v * sizeof(__half)));
        }

        // 4. Sparse attention phase
        {
            size_t cur = 0;
            sparse_seq_.q = reinterpret_cast<float*>(carve(cur, size_t(Tc) * 2 * a * sizeof(float)));
            sparse_seq_.k = reinterpret_cast<float*>(carve(cur, size_t(Tc) * k * sizeof(float)));
            sparse_seq_.v = reinterpret_cast<float*>(carve(cur, size_t(Tc) * k * sizeof(float)));
            sparse_seq_.index_qk = reinterpret_cast<float*>(carve(cur, size_t(Tc) * (q.index_heads + 1) * q.index_dim * sizeof(float)));
            sparse_seq_.q_norm = reinterpret_cast<float*>(carve(cur, size_t(Tc) * a * sizeof(float)));
            sparse_seq_.mixed_h = reinterpret_cast<__half*>(carve(cur, size_t(Tc) * a * sizeof(__half)));
        }

        // 5. MoE phase
        {
            size_t cur = 0;
            moe_seq_.logits = reinterpret_cast<float*>(carve(cur, size_t(Tc) * (q.experts + 1) * sizeof(float)));
            moe_seq_.x_e = reinterpret_cast<__half*>(carve(cur, size_t(Tc) * h * sizeof(__half)));
            moe_seq_.gate_up = reinterpret_cast<float*>(carve(cur, size_t(Tc) * 2 * expert_width * sizeof(float)));
            moe_seq_.act_h = reinterpret_cast<__half*>(carve(cur, size_t(Tc) * expert_width * sizeof(__half)));
            moe_seq_.down = reinterpret_cast<float*>(carve(cur, size_t(Tc) * h * sizeof(float)));
            moe_seq_.tok_ids = reinterpret_cast<int*>(carve(cur, size_t(Tc) * q.topk * sizeof(int)));
            moe_seq_.tok_wts = reinterpret_cast<float*>(carve(cur, size_t(Tc) * q.topk * sizeof(float)));
            moe_seq_.shared_wts = reinterpret_cast<float*>(carve(cur, size_t(Tc) * sizeof(float)));
            (void)pf_host_.alloc<float>(size_t(Tc) * (q.experts + 1), &moe_seq_.host_logits);
            (void)pf_host_.alloc<int>(size_t(Tc) * q.topk, &moe_seq_.host_tok_ids);
            (void)pf_host_.alloc<float>(size_t(Tc) * q.topk, &moe_seq_.host_tok_wts);
            (void)pf_host_.alloc<float>(size_t(Tc), &moe_seq_.host_shared_wts);
        }

        // 6. MTP prepare phase
        if (opt_.mtp) {
            size_t cur = 0;
            pf_mtp_emb_ = reinterpret_cast<float*>(carve(cur, size_t(Tc) * h * sizeof(float)));
            pf_mtp_stream_ = reinterpret_cast<float*>(carve(cur, size_t(Tc) * h * sizeof(float)));
            pf_mtp_h_ = reinterpret_cast<__half*>(carve(cur, size_t(Tc) * h * sizeof(__half)));
            pf_mtp_res_ = reinterpret_cast<float*>(carve(cur, size_t(Tc) * f * sizeof(float)));
        }
    }

    void mtp_prefill_chunk(Sequence& seq, const int* tokens, int n, int pos0) {
        if (!opt_.mtp || n <= 0) return;
        const int h = cfg_.hidden, streams = cfg_.qwen4.streams, f = features();
        const float eps = cfg_.eps;
        const auto stream = stream_.value;
        constexpr int threads = 256;

        const int count_m = (pos0 == 0) ? (n - 1) : n;
        const int tok_off = (pos0 == 0) ? 1 : 0;
        const int mtp_pos0 = (pos0 == 0) ? 0 : (pos0 - 1);

        if (count_m > 0) {
            embed_rows(embeddings_, pf_tok_ + tok_off, count_m, pf_branch_, stream);
            rmsnorm_rows_f16(pf_branch_, mtp_embed_norm_, pf_mtp_h_, h, count_m, eps, stream);
            linear_seq(lp_, mtp_embed_, pf_mtp_h_, count_m, pf_mtp_emb_, stream);

            for (int j = 0; j < streams; ++j) {
                gather_stream_slice<<<dim3((h + threads - 1) / threads, count_m), threads, 0, stream>>>(
                    pf_mtp_prev_h_, pf_residual_, pf_branch_, j, streams, h, pos0, count_m);
                rmsnorm_rows_f16(pf_branch_, mtp_hidden_norm_ + size_t(j) * h, pf_mtp_h_, h, count_m, eps, stream);
                linear_seq(lp_, mtp_hidden_, pf_mtp_h_, count_m, pf_mtp_stream_, stream);
                scatter_add_mtp_stream<<<dim3((h + threads - 1) / threads, count_m), threads, 0, stream>>>(
                    pf_mtp_stream_, pf_mtp_emb_, pf_mtp_res_, j, streams, h);
            }
            check(cudaMemcpyAsync(seq.last_hidden, pf_residual_ + size_t(n - 1) * f,
                                  size_t(f) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            check(cudaMemcpyAsync(pf_residual_, pf_mtp_res_, size_t(count_m) * f * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));

            qwen4_mix_residual_seq(lp_, mtp_layer_.attn_mix, mix_seq_, pf_residual_, nullptr, pf_mixed_h_,
                                   pf_inj_, count_m, streams, h, eps, stream);
            qwen4_sparse_attention_seq(lp_, mtp_sparse_, mtp_layer_.qsa, seq.mtp_cache, sparse_tmp_,
                                       sparse_seq_, pf_mixed_h_, pf_branch_, mtp_pos0, count_m, stream, true, 1);
        } else {
            check(cudaMemcpyAsync(seq.last_hidden, pf_residual_ + size_t(n - 1) * f,
                                  size_t(f) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        (void)tokens;
    }

    void prefill_chunk(const int* tokens, int n, int pos0, bool need_logits) {
        auto& seq = sequence();
        if (pos0 != seq.position || pos0 < 0 || n <= 0 || n > pf_chunk_ || pos0 + n > opt_.max_ctx) {
            throw std::out_of_range("Qwen4 batched prefill range error");
        }
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const auto stream = stream_.value;
        const int h = c.hidden, f = features();
        constexpr int threads = 256;

        for (int t = 0; t < n; ++t) {
            if (tokens[t] < 0 || tokens[t] >= c.vocab) {
                throw std::out_of_range("Qwen4 token out of range");
            }
        }
        host_hidden_.clear();
        if (opt_.mtp && pos0 > 0) {
            check(cudaMemcpyAsync(pf_mtp_prev_h_, seq.last_hidden, size_t(f) * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
        }
        check(cudaMemcpyAsync(pf_tok_, tokens, size_t(n) * sizeof(int), cudaMemcpyHostToDevice, stream));
        sync();
        embed_rows(embeddings_, pf_tok_, n, pf_branch_, stream);
        broadcast_streams_seq<<<dim3((h + threads - 1) / threads, n), threads, 0, stream>>>(
            pf_branch_, pf_residual_, q.streams, h);

        std::vector<int64_t> ple_rows;
        for (size_t i = 0; i < layers_.size(); ++i) {
            const auto& layer = layers_[i];
            auto& cache = seq.layers[i];
            if (layer.ple) {
                const size_t heads = rows_.size();
                ple_rows.resize(size_t(n) * heads);
                for (int t = 0; t < n; ++t) {
                    seq.index->append(tokens[t], std::span<int64_t>(ple_rows.data() + size_t(t) * heads, heads));
                }
                qwen4_ple_seq(lp_, layer.ple_weights, ple_seq_, *ngrams_, ple_rows, pf_residual_,
                              cache.ple_history, n, q.streams, h, pos0, c.eps, stream);
            }
            qwen4_mix_residual_seq(lp_, layer.attn_mix, mix_seq_, pf_residual_, nullptr, pf_mixed_h_,
                                   pf_inj_, n, q.streams, h, c.eps, stream);
            if (layer.sparse) {
                qwen4_sparse_attention_seq(lp_, sparse_, layer.qsa, cache.qsa, sparse_tmp_, sparse_seq_,
                                           pf_mixed_h_, pf_branch_, pos0, n, stream);
            } else {
                qwen4_linear_attention_seq(lp_, layer.linear, lin_seq_, pf_mixed_h_, pf_branch_,
                                           cache.conv, cache.recurrent, n, c.lin_k_heads, c.lin_v_heads, c.eps, stream);
            }
            qwen4_inject_residual_seq(pf_residual_, pf_branch_, pf_inj_, n, q.streams, h, stream);

            qwen4_mix_residual_seq(lp_, layer.mlp_mix, mix_seq_, pf_residual_, pf_mixed_, pf_mixed_h_,
                                   pf_inj_, n, q.streams, h, c.eps, stream);
            qwen4_moe_seq(lp_, layer.mlp, moe_seq_, pf_mixed_, pf_mixed_h_, pf_branch_, n,
                          q.experts, q.topk, q.normalize_topk, stream);
            qwen4_inject_residual_seq(pf_residual_, pf_branch_, pf_inj_, n, q.streams, h, stream);
        }

        if (need_logits) {
            check(cudaMemcpyAsync(residual_, pf_residual_ + size_t(n - 1) * f, size_t(f) * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
            qwen4_mix_residual(final_mix_, mix_tmp_, residual_, mixed_, nullptr, q.streams, h, c.eps, stream);
            xsum32(mixed_, mix_tmp_.sums, h, stream);
            gemv_q(lm_head_, mixed_, mix_tmp_.sums, seq.logits, nullptr, stream);
            if (d_ban_mask_) apply_logit_ban_mask(seq.logits, c.vocab, 1, d_ban_mask_, stream);
        }
        if (opt_.mtp) {
            mtp_prefill_chunk(seq, tokens, n, pos0);
        }
        seq.position += n;
    }

    int masked_argmax_from_gpu(const float* d_logits, TokenConstraint* tc) {
        const int V = cfg_.vocab;
        sync();
        if (int(h_sfull_.size()) < V) h_sfull_.resize(V);
        check(cudaMemcpyAsync(h_sfull_.data(), d_logits, size_t(V) * sizeof(float), cudaMemcpyDeviceToHost, stream_.value));
        sync();
        tc->mask_logits(h_sfull_.data(), size_t(V));
        return int(std::max_element(h_sfull_.data(), h_sfull_.data() + V) - h_sfull_.data());
    }

    static bool use_exact_topk(const SpecSamplingParams& sp) {
        const int need_k = std::max(sp.top_k, std::max(1, sp.min_keep));
        return sp.temperature > 0.0f && sp.top_k > 0 && need_k <= SPEC_FAST_SLICE;
    }

    void apply_dry_gpu(float* d_logits, const std::vector<std::pair<int, float>>& deltas, int slot, cudaStream_t stream) {
        if (deltas.empty()) return;
        for (size_t off = 0; off < deltas.size(); off += DRY_MAX_DELTAS) {
            if (off > 0) sync();
            const int cnt = int(std::min<size_t>(DRY_MAX_DELTAS, deltas.size() - off));
            int* hid = h_dry_id_ + size_t(slot) * DRY_MAX_DELTAS;
            float* hval = h_dry_val_ + size_t(slot) * DRY_MAX_DELTAS;
            for (int i = 0; i < cnt; ++i) {
                hid[i] = deltas[off + size_t(i)].first;
                hval[i] = deltas[off + size_t(i)].second;
            }
            int* did = d_dry_id_ + size_t(slot) * DRY_MAX_DELTAS;
            float* dval = d_dry_val_ + size_t(slot) * DRY_MAX_DELTAS;
            check(cudaMemcpyAsync(did, hid, size_t(cnt) * sizeof(int), cudaMemcpyHostToDevice, stream));
            check(cudaMemcpyAsync(dval, hval, size_t(cnt) * sizeof(float), cudaMemcpyHostToDevice, stream));
            apply_logit_deltas(d_logits, cfg_.vocab, did, dval, cnt, stream);
        }
    }

    void extract_gpu_rows(const float* d_logits_base, int n_rows, float margin,
                          bool exact_topk = false, ProfStats* sp_stats = nullptr) {
        const int V = cfg_.vocab;
        const auto stream = stream_.value;
        if (exact_topk) {
            extract_topk_batch(d_logits_base, V, n_rows, SPEC_FAST_SLICE, SPEC_MAX_CAND,
                               d_scand_id_, d_scand_val_, d_smeta_, stream);
        } else {
            extract_top_candidates_batch(d_logits_base, V, n_rows, margin, SPEC_MAX_CAND,
                                         d_scand_id_, d_scand_val_, d_smeta_, stream);
        }
        check(cudaMemcpyAsync(h_smeta_, d_smeta_, size_t(n_rows) * sizeof(CandMeta), cudaMemcpyDeviceToHost, stream));
        for (int t = 0; t < n_rows; ++t) {
            check(cudaMemcpyAsync(h_scand_id_ + size_t(t) * SPEC_MAX_CAND,
                                  d_scand_id_ + size_t(t) * SPEC_MAX_CAND,
                                  size_t(SPEC_FAST_SLICE) * sizeof(int), cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(h_scand_val_ + size_t(t) * SPEC_MAX_CAND,
                                  d_scand_val_ + size_t(t) * SPEC_MAX_CAND,
                                  size_t(SPEC_FAST_SLICE) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        sync();
        if (sp_stats) {
            sp_stats->sample_rows += size_t(n_rows);
            if (exact_topk) sp_stats->sample_topk_rows += size_t(n_rows);
        }
        if (exact_topk) return;
        bool any_tail = false;
        for (int t = 0; t < n_rows; ++t) {
            const int cnt = h_smeta_[t].count;
            if (cnt > SPEC_FAST_SLICE && cnt <= SPEC_MAX_CAND) {
                const int rem = cnt - SPEC_FAST_SLICE;
                check(cudaMemcpyAsync(h_scand_id_ + size_t(t) * SPEC_MAX_CAND + SPEC_FAST_SLICE,
                                      d_scand_id_ + size_t(t) * SPEC_MAX_CAND + SPEC_FAST_SLICE,
                                      size_t(rem) * sizeof(int), cudaMemcpyDeviceToHost, stream));
                check(cudaMemcpyAsync(h_scand_val_ + size_t(t) * SPEC_MAX_CAND + SPEC_FAST_SLICE,
                                      d_scand_val_ + size_t(t) * SPEC_MAX_CAND + SPEC_FAST_SLICE,
                                      size_t(rem) * sizeof(float), cudaMemcpyDeviceToHost, stream));
                any_tail = true;
            }
        }
        if (any_tail) {
            sync();
            if (sp_stats) ++sp_stats->sample_tail_syncs;
        }
    }

    void build_dist_for_row(const float* d_logits_base, int row, float margin, bool exact_topk,
                            const SpecSamplingParams& sp, TokenConstraint* tc, SpecDist& out_dist,
                            ProfStats* sp_stats = nullptr) {
        const int V = cfg_.vocab;
        bool ok = false;
        const float eff_margin = exact_topk ? 0.0f : margin;
        if (exact_topk || margin >= 0.0f) {
            const CandMeta& md = h_smeta_[row];
            ok = md.count > 0 && md.count <= SPEC_MAX_CAND &&
                 build_dist_from_candidates(h_scand_id_ + size_t(row) * SPEC_MAX_CAND,
                                            h_scand_val_ + size_t(row) * SPEC_MAX_CAND,
                                            md.count, md.mx, double(md.sum_exp), sp, out_dist, tc, eff_margin);
        }
        if (!ok) {
            if (sp_stats) ++sp_stats->sample_dense_fb;
            if (int(h_sfull_.size()) < V) h_sfull_.resize(V);
            check(cudaMemcpyAsync(h_sfull_.data(), d_logits_base + size_t(row) * V,
                                  size_t(V) * sizeof(float), cudaMemcpyDeviceToHost, stream_.value));
            sync();
            build_dist_dense(h_sfull_.data(), V, sp, out_dist, tc);
        }
    }

    void build_dists_from_gpu(const float* d_logits_base, int n_rows, const SpecSamplingParams& sp,
                              SpecDist* out_dists, TokenConstraint* tc = nullptr) {
        const float margin = spec_candidate_margin(sp);
        const bool exact_topk = use_exact_topk(sp);
        if (exact_topk || margin >= 0.0f) extract_gpu_rows(d_logits_base, n_rows, margin, exact_topk);
        else sync();
        for (int t = 0; t < n_rows; ++t) {
            build_dist_for_row(d_logits_base, t, margin, exact_topk, sp, tc, out_dists[t]);
        }
    }

    void mtp_step(Sequence& seq, int token, const float* prev_hidden, int mtp_pos, bool propose) {
        const int h = cfg_.hidden, streams = cfg_.qwen4.streams;
        const float eps = cfg_.eps;
        const auto stream = stream_.value;
        const auto& layer = mtp_layer_;
        check(cudaMemcpyAsync(token_, &token, sizeof(int), cudaMemcpyHostToDevice, stream));
        auto run_pre = [&]() {
            embed(embeddings_, token_, branch_, stream);
            rmsnorm(branch_, mtp_embed_norm_, mixed_, mix_tmp_.sums, h, eps, stream);
            gemv_q(mtp_embed_, mixed_, mix_tmp_.sums, mtp_embedding_, nullptr, stream);
            for (int j = 0; j < streams; ++j) {
                const int offset = j * h;
                rmsnorm(prev_hidden + offset, mtp_hidden_norm_ + offset,
                        mixed_, mix_tmp_.sums, h, eps, stream);
                gemv_q(mtp_hidden_, mixed_, mix_tmp_.sums, residual_ + offset, nullptr, stream);
            }
            add_embedding<<<(features() + 255) / 256, 256, 0, stream>>>(
                residual_, mtp_embedding_, features(), h);
            qwen4_mix_residual(layer.attn_mix, mix_tmp_, residual_, mixed_, injection_, streams, h, eps, stream);
        };
        if (graph_enabled_ && prev_hidden == seq.last_hidden) {
            capture_and_launch(seq.mtp_pre_propose_graph, stream, run_pre);
        } else if (graph_enabled_ && prev_hidden == v_residual_) {
            capture_and_launch(seq.mtp_pre_commit_graph, stream, run_pre);
        } else {
            run_pre();
        }
        qwen4_sparse_attention(mtp_sparse_, layer.qsa, seq.mtp_cache, sparse_tmp_, mixed_, branch_, mtp_pos,
                               stream, !propose, 1);
        if (!propose) return;
        auto run_post = [&]() {
            qwen4_inject_residual(residual_, branch_, injection_, streams, h, stream);
            qwen4_mix_residual(layer.mlp_mix, mix_tmp_, residual_, mixed_, injection_, streams, h, eps, stream);
            qwen4_moe(layer.mlp, moe_tmp_, mixed_, branch_, router_logits_, routes_, cfg_.qwen4.normalize_topk, stream);
            qwen4_inject_residual(residual_, branch_, injection_, streams, h, stream);
            qwen4_mix_residual(mtp_mix_, mix_tmp_, residual_, mtp_head_input_, nullptr, streams, h, eps, stream);
            xsum32(mtp_head_input_, mtp_head_sums_, h, stream);
            gemv_q(lm_head_, mtp_head_input_, mtp_head_sums_, mtp_logits_, nullptr, stream);
            if (d_ban_mask_) apply_logit_ban_mask(mtp_logits_, cfg_.vocab, 1, d_ban_mask_, stream);
        };
        if (graph_enabled_ && can_capture_moe(layer.mlp, false)) {
            capture_and_launch(seq.mtp_post_propose_graph, stream, run_post);
        } else {
            run_post();
        }
    }

    bool can_capture_moe(const Qwen4MoeWeights& w, bool pair) const {
        if (std::getenv("QV_GEMV_CFG") != nullptr) return false;
        if (w.host_gate_up_q || w.host_gate_up_sm || w.host_down_q || w.host_down_sm) return false;
        const auto* g = pair ? v_moe_tmp_.gpu : moe_tmp_.gpu;
        if (!g) return false;
        const int experts = cfg_.qwen4.experts, topk = cfg_.qwen4.topk, inter = w.expert_down.K;
        if (experts <= 0 || experts > 512 || topk <= 0 || topk > 32 || (inter & 31) != 0) return false;
        if (w.expert_gate_up.sm8 || w.expert_down.sm8) return false;
        if ((w.expert_gate_up.gshift != 6 && w.expert_gate_up.gshift != 7) ||
            (w.expert_down.gshift != 6 && w.expert_down.gshift != 7)) return false;
        return true;
    }

    template <class Fn>
    void capture_and_launch(cudaGraphExec_t& slot, cudaStream_t stream, Fn&& body) {
        if (!slot) {
            cudaGraph_t graph = nullptr;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            bool capturing = true;
            try {
                body();
                capturing = false;
                check(cudaStreamEndCapture(stream, &graph));
                check(cudaGraphInstantiate(&slot, graph, 0));
                cudaGraphDestroy(graph);
            } catch (...) {
                if (capturing) {
                    cudaGraph_t discard = nullptr;
                    cudaStreamEndCapture(stream, &discard);
                    if (discard) cudaGraphDestroy(discard);
                }
                if (graph) cudaGraphDestroy(graph);
                throw;
            }
        }
        check(cudaGraphLaunch(slot, stream));
    }

    void build_verify_plan() {
        verify_ops_.clear();
        verify_steps_.clear();
        verify_num_graphs_ = 0;
        verify_ops_.push_back({VerifyOpKind::EmbedBroadcast, 0, 0, false});
        size_t lin_i = 0, sp_i = 0, ple_i = 0;
        bool pending_inject = false;
        for (size_t i = 0; i < layers_.size(); ++i) {
            const auto& layer = layers_[i];
            if (layer.ple) verify_ops_.push_back({VerifyOpKind::PleDyn, i, ple_i++, false});
            verify_ops_.push_back({VerifyOpKind::AttnMix, i, 0, pending_inject});
            pending_inject = false;
            if (layer.sparse) {
                verify_ops_.push_back({VerifyOpKind::SparseProjIn, i, 0, false});
                verify_ops_.push_back({VerifyOpKind::SparseCoreDyn, i, sp_i++, false});
                verify_ops_.push_back({VerifyOpKind::SparseProjOut, i, 0, false});
            } else {
                verify_ops_.push_back({VerifyOpKind::LinearAttn, i, lin_i++, false});
            }
            verify_ops_.push_back({VerifyOpKind::MlpMix, i, 0, false});
            if (can_capture_moe(layer.mlp, true)) {
                verify_ops_.push_back({VerifyOpKind::MoeGpu, i, 0, false});
            } else {
                verify_ops_.push_back({VerifyOpKind::MoeHostDyn, i, 0, false});
            }
            if (i + 1 < layers_.size() && layers_[i + 1].ple) {
                verify_ops_.push_back({VerifyOpKind::InjectRes, i, 0, false});
            } else {
                pending_inject = true;
            }
        }
        verify_ops_.push_back({VerifyOpKind::FinalHead, 0, 0, pending_inject});

        auto is_dyn = [](VerifyOpKind k) {
            return k == VerifyOpKind::PleDyn || k == VerifyOpKind::SparseCoreDyn || k == VerifyOpKind::MoeHostDyn;
        };
        size_t i = 0;
        while (i < verify_ops_.size()) {
            if (is_dyn(verify_ops_[i].kind)) {
                verify_steps_.push_back({false, i, i + 1, 0});
                ++i;
            } else {
                const size_t start = i;
                while (i < verify_ops_.size() && !is_dyn(verify_ops_[i].kind)) ++i;
                verify_steps_.push_back({true, start, i, verify_num_graphs_++});
            }
        }
    }

    void exec_verify_static_op(Sequence& seq, const VerifyOp& op, cudaStream_t stream) {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int h = c.hidden, f = features();
        constexpr int threads = 256;
        const size_t conv_elems = size_t(linear_width()) * 3;
        const size_t rec_elems = size_t(c.lin_v_heads) * c.lin_k_dim * c.lin_v_dim;
        switch (op.kind) {
            case VerifyOpKind::EmbedBroadcast:
                embed(embeddings_, v_tok_, v_branch_, stream);
                embed(embeddings_, v_tok_ + 1, v_branch_ + h, stream);
                broadcast_streams_seq<<<dim3((h + threads - 1) / threads, 2), threads, 0, stream>>>(
                    v_branch_, v_residual_, q.streams, h);
                break;
            case VerifyOpKind::AttnMix:
                if (op.flag) {
                    qwen4_inject_and_mix_residual_pair(layers_[op.layer_idx].attn_mix, v_mix_tmp_, v_residual_,
                                                       v_branch_, v_inj_, v_mixed_, v_inj_, q.streams, h, c.eps, stream);
                } else {
                    qwen4_mix_residual_pair(layers_[op.layer_idx].attn_mix, v_mix_tmp_, v_residual_,
                                            v_mixed_, v_inj_, q.streams, h, c.eps, stream);
                }
                break;
            case VerifyOpKind::SparseProjIn:
                qwen4_sparse_attention_pair_proj_in(sparse_, layers_[op.layer_idx].qsa, v_sparse_tmp_, v_mixed_, stream);
                break;
            case VerifyOpKind::SparseProjOut:
                qwen4_sparse_attention_pair_proj_out(sparse_, layers_[op.layer_idx].qsa, v_sparse_tmp_, v_branch_, stream);
                break;
            case VerifyOpKind::LinearAttn: {
                auto& cache = seq.layers[op.layer_idx];
                qwen4_linear_attention_pair(layers_[op.layer_idx].linear, v_lin_tmp_, v_mixed_, v_branch_,
                                            cache.conv, cache.recurrent,
                                            snap_conv_ + op.sub_idx * conv_elems,
                                            snap_rec_ + op.sub_idx * rec_elems,
                                            c.lin_k_heads, c.lin_v_heads, c.eps, stream);
                break;
            }
            case VerifyOpKind::MlpMix:
                qwen4_inject_and_mix_residual_pair(layers_[op.layer_idx].mlp_mix, v_mix_tmp_, v_residual_,
                                                   v_branch_, v_inj_, v_mixed_, v_inj_, q.streams, h, c.eps, stream);
                break;
            case VerifyOpKind::MoeGpu:
                qwen4_moe_pair(layers_[op.layer_idx].mlp, v_moe_tmp_, v_mixed_, v_branch_, host_logits_pair_,
                               routes0_, routes1_, q.normalize_topk, stream, nullptr);
                break;
            case VerifyOpKind::InjectRes:
                qwen4_inject_residual_seq(v_residual_, v_branch_, v_inj_, 2, q.streams, h, stream);
                break;
            case VerifyOpKind::FinalHead:
                if (op.flag) {
                    qwen4_inject_and_mix_residual_pair(final_mix_, v_mix_tmp_, v_residual_, v_branch_, v_inj_,
                                                       v_mixed_, nullptr, q.streams, h, c.eps, stream);
                } else {
                    qwen4_mix_residual_pair(final_mix_, v_mix_tmp_, v_residual_, v_mixed_, nullptr,
                                            q.streams, h, c.eps, stream);
                }
                xsum32(v_mixed_, v_mix_tmp_.sums, 2 * h, stream);
                gemv_q_pair(lm_head_, v_mixed_, v_mix_tmp_.sums, v_logits_,
                            v_mixed_ + h, v_mix_tmp_.sums + h / 32, v_logits_ + c.vocab, stream);
                if (d_ban_mask_) apply_logit_ban_mask(v_logits_, c.vocab, 2, d_ban_mask_, stream);
                break;
            default:
                (void)f;
                break;
        }
    }

    void rollback_to_t0(Sequence& seq, int pos) {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const auto stream = stream_.value;
        const int f = features();
        if (seq.index) {
            seq.index->restore(snap_ngram_);
        }
        const size_t conv_elems = size_t(linear_width()) * 3;
        const size_t rec_elems = size_t(c.lin_v_heads) * c.lin_k_dim * c.lin_v_dim;
        const size_t ple_elems = size_t(q.ple_taps - 1) * q.ple_dilation * f;
        size_t lin_i = 0, sp_i = 0, ple_i = 0;
        for (size_t i = 0; i < layers_.size(); ++i) {
            const auto& L = layers_[i];
            auto& ls = seq.layers[i];
            if (L.ple) {
                if (ple_elems) {
                    check(cudaMemcpyAsync(ls.ple_history, snap_ple_ + ple_i * ple_elems,
                                          ple_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                }
                ++ple_i;
            }
            if (L.sparse) {
                check(cudaMemcpyAsync(ls.qsa.index_sum, snap_index_sum_ + sp_i * q.index_dim,
                                      size_t(q.index_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                ++sp_i;
            } else {
                check(cudaMemcpyAsync(ls.conv, snap_conv_ + lin_i * conv_elems,
                                      conv_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                check(cudaMemcpyAsync(ls.recurrent, snap_rec_ + lin_i * rec_elems,
                                      rec_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                ++lin_i;
            }
        }
        seq.position = pos + 1;
    }

    size_t prof_alloc(size_t& cursor) const {
        if (!prof_enabled_ || cursor >= prof_events_.size()) return 0;
        return cursor++;
    }

    size_t prof_rec(size_t& cursor) const {
        if (!prof_enabled_ || cursor >= prof_events_.size()) return 0;
        const size_t id = cursor++;
        check(cudaEventRecord(prof_events_[id], stream_.value));
        return id;
    }

    double prof_elapsed(size_t a, size_t b) const {
        if (b <= a || b >= prof_events_.size()) return 0.0;
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, prof_events_[a], prof_events_[b]));
        return double(ms);
    }

    void accumulate_gpu_prof(ProfStats& st, size_t e_start, size_t e_emb,
                             size_t e_fmix, size_t e_head, size_t last_idx, bool has_logits) {
        if (!prof_enabled_ || last_idx == 0) return;
        check(cudaEventSynchronize(prof_events_[last_idx]));
        st.embed_ms += prof_elapsed(e_start, e_emb);
        size_t tail_anchor = e_emb;
        for (const auto& lp : prof_layers_) {
            st.ple_ms += prof_elapsed(lp.start, lp.ple);
            st.mix_ms += prof_elapsed(lp.ple, lp.amix);
            if (lp.sparse) {
                st.sparse_ms += prof_elapsed(lp.amix, lp.attn);
                if (lp.q_attn1 > lp.amix) {
                    st.qsa_proj_ms += prof_elapsed(lp.amix, lp.q_proj_in) + prof_elapsed(lp.q_attn1, lp.attn);
                    st.qsa_idx_ms += prof_elapsed(lp.q_proj_in, lp.q_idx0) + prof_elapsed(lp.q_attn0, lp.q_idx1);
                    st.qsa_gather_ms += prof_elapsed(lp.q_idx0, lp.q_gather0) + prof_elapsed(lp.q_idx1, lp.q_gather1);
                    st.qsa_attn_ms += prof_elapsed(lp.q_gather0, lp.q_attn0) + prof_elapsed(lp.q_gather1, lp.q_attn1);
                }
            } else {
                st.lin_ms += prof_elapsed(lp.amix, lp.attn);
            }
            st.mix_ms += prof_elapsed(lp.attn, lp.mmix);
            if (lp.offloaded) st.moe_off_ms += prof_elapsed(lp.mmix, lp.moe);
            else st.moe_vram_ms += prof_elapsed(lp.mmix, lp.moe);
            if (lp.m_exp > lp.mmix) {
                st.moe_route_ms += prof_elapsed(lp.mmix, lp.m_route);
                st.moe_exp_ms += prof_elapsed(lp.m_route, lp.m_exp);
                st.moe_shared_ms += prof_elapsed(lp.m_exp, lp.moe);
            }
            st.mix_ms += prof_elapsed(lp.moe, lp.inj);
            tail_anchor = lp.inj;
        }
        if (has_logits) {
            st.mix_ms += prof_elapsed(tail_anchor, e_fmix);
            st.lm_head_ms += prof_elapsed(e_fmix, e_head);
        }
    }

    void record_mtp_cycle_wall(std::chrono::steady_clock::time_point tp0,
                               std::chrono::steady_clock::time_point tp1,
                               std::chrono::steady_clock::time_point tp2,
                               std::chrono::steady_clock::time_point tp3,
                               std::chrono::steady_clock::time_point tp4) {
        auto ms_diff = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        prof_mtp_.propose_ms += ms_diff(tp0, tp1);
        prof_mtp_.verify_wall_ms += ms_diff(tp1, tp2);
        prof_mtp_.sample_ms += ms_diff(tp2, tp3);
        prof_mtp_.commit_ms += ms_diff(tp3, tp4);
        prof_mtp_.wall_ms += ms_diff(tp0, tp4);
        ++prof_mtp_.count;
        if (prof_mtp_.count >= 100) flush_profile(false);
    }

    void flush_profile(bool force) {
        if (!prof_enabled_) return;
        if (prof_mtp_.count >= (force ? 1 : 100)) {
            unsigned long long h_l1[2] = {0, 0};
            if (sparse_tmp_.l1_stats && l1_cap_groups_ > 0) {
                check(cudaMemcpyAsync(h_l1, sparse_tmp_.l1_stats, sizeof(h_l1),
                                      cudaMemcpyDeviceToHost, stream_.value));
                sync();
                clear(sparse_tmp_.l1_stats, 2);
            }
            const unsigned long long l1_tot = h_l1[0] + h_l1[1];
            const double inv = 1.0 / prof_mtp_.count;
            if (prof_mtp_.graph_launches > 0) {
                const double gpu_sum = prof_mtp_.graph_ms + prof_mtp_.ple_ms +
                                       prof_mtp_.sparse_ms + prof_mtp_.moe_off_ms;
                std::fprintf(stderr,
                             "[qwen4_prof] mtp cycles=%d wall=%.2fms (propose=%.2f verify_wall=%.2f [gpu=%.2f: graph=%.2f(%zu) ple=%.2f qsa_core=%.2f moe_off=%.2f] sample=%.2f commit=%.2f)\n",
                             prof_mtp_.count, prof_mtp_.wall_ms * inv, prof_mtp_.propose_ms * inv,
                             prof_mtp_.verify_wall_ms * inv, gpu_sum * inv, prof_mtp_.graph_ms * inv,
                             prof_mtp_.graph_launches, prof_mtp_.ple_ms * inv, prof_mtp_.sparse_ms * inv,
                             prof_mtp_.moe_off_ms * inv, prof_mtp_.sample_ms * inv, prof_mtp_.commit_ms * inv);
                std::fprintf(stderr,
                             "[qwen4_prof_sub] qsa_core(idx=%.2f gather=%.2f attn=%.2f) sample(rows=%zu topk=%zu dense_fb=%zu tail_syncs=%zu)",
                             prof_mtp_.qsa_idx_ms * inv, prof_mtp_.qsa_gather_ms * inv,
                             prof_mtp_.qsa_attn_ms * inv,
                             prof_mtp_.sample_rows, prof_mtp_.sample_topk_rows,
                             prof_mtp_.sample_dense_fb, prof_mtp_.sample_tail_syncs);
                if (l1_tot > 0) {
                    std::fprintf(stderr, " l1(hit=%.1f%% miss=%llu/%llu)",
                                 100.0 * double(h_l1[0]) / double(l1_tot), h_l1[1], l1_tot);
                }
                std::fprintf(stderr, "\n");
            } else {
                const double gpu_sum = prof_mtp_.embed_ms + prof_mtp_.ple_ms + prof_mtp_.mix_ms +
                                       prof_mtp_.lin_ms + prof_mtp_.sparse_ms + prof_mtp_.moe_vram_ms +
                                       prof_mtp_.moe_off_ms + prof_mtp_.lm_head_ms;
                std::fprintf(stderr,
                             "[qwen4_prof] mtp cycles=%d wall=%.2fms (propose=%.2f verify_wall=%.2f [gpu=%.2f: emb=%.2f ple=%.2f mix=%.2f lin=%.2f qsa=%.2f moe_vram=%.2f moe_off=%.2f head=%.2f] sample=%.2f commit=%.2f)\n",
                             prof_mtp_.count, prof_mtp_.wall_ms * inv, prof_mtp_.propose_ms * inv,
                             prof_mtp_.verify_wall_ms * inv, gpu_sum * inv, prof_mtp_.embed_ms * inv,
                             prof_mtp_.ple_ms * inv, prof_mtp_.mix_ms * inv, prof_mtp_.lin_ms * inv,
                             prof_mtp_.sparse_ms * inv, prof_mtp_.moe_vram_ms * inv,
                             prof_mtp_.moe_off_ms * inv, prof_mtp_.lm_head_ms * inv,
                             prof_mtp_.sample_ms * inv, prof_mtp_.commit_ms * inv);
                std::fprintf(stderr,
                             "[qwen4_prof_sub] qsa(proj=%.2f idx=%.2f gather=%.2f attn=%.2f) moe(route=%.2f exp=%.2f shared=%.2f) "
                             "sample(rows=%zu topk=%zu dense_fb=%zu tail_syncs=%zu)",
                             prof_mtp_.qsa_proj_ms * inv, prof_mtp_.qsa_idx_ms * inv,
                             prof_mtp_.qsa_gather_ms * inv, prof_mtp_.qsa_attn_ms * inv,
                             prof_mtp_.moe_route_ms * inv, prof_mtp_.moe_exp_ms * inv,
                             prof_mtp_.moe_shared_ms * inv,
                             prof_mtp_.sample_rows, prof_mtp_.sample_topk_rows,
                             prof_mtp_.sample_dense_fb, prof_mtp_.sample_tail_syncs);
                if (l1_tot > 0) {
                    std::fprintf(stderr, " l1(hit=%.1f%% miss=%llu/%llu)",
                                 100.0 * double(h_l1[0]) / double(l1_tot), h_l1[1], l1_tot);
                }
                std::fprintf(stderr, "\n");
            }
            prof_mtp_ = {};
        }
        if (prof_plain_.count >= (force ? 1 : 100)) {
            const double inv = 1.0 / prof_plain_.count;
            const double gpu_sum = prof_plain_.embed_ms + prof_plain_.ple_ms + prof_plain_.mix_ms +
                                   prof_plain_.lin_ms + prof_plain_.sparse_ms + prof_plain_.moe_vram_ms +
                                   prof_plain_.moe_off_ms + prof_plain_.lm_head_ms;
            std::fprintf(stderr,
                         "[qwen4_prof] plain steps=%d wall=%.2fms [gpu=%.2f: emb=%.2f ple=%.2f mix=%.2f lin=%.2f qsa=%.2f moe_vram=%.2f moe_off=%.2f head=%.2f]\n",
                         prof_plain_.count, prof_plain_.wall_ms * inv, gpu_sum * inv,
                         prof_plain_.embed_ms * inv, prof_plain_.ple_ms * inv, prof_plain_.mix_ms * inv,
                         prof_plain_.lin_ms * inv, prof_plain_.sparse_ms * inv,
                         prof_plain_.moe_vram_ms * inv, prof_plain_.moe_off_ms * inv,
                         prof_plain_.lm_head_ms * inv);
            prof_plain_ = {};
        }
    }

    void verify_pair(int t0, int t1, int pos) {
        auto& seq = sequence();
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        if (pos != seq.position || pos < 0 || pos + 2 > opt_.max_ctx ||
            t0 < 0 || t0 >= c.vocab || t1 < 0 || t1 >= c.vocab) {
            throw std::out_of_range("Qwen4 verify_pair range error");
        }
        const auto stream = stream_.value;
        const int h = c.hidden, f = features();
        constexpr int threads = 256;

        host_hidden_.clear();
        const int pair[2] = {t0, t1};
        check(cudaMemcpyAsync(v_tok_, pair, sizeof(pair), cudaMemcpyHostToDevice, stream));

        if (graph_enabled_) {
            if (seq.v_graphs.size() != verify_num_graphs_) {
                seq.v_graphs.assign(verify_num_graphs_, nullptr);
            }
            size_t pc = 0, last_ev = 0;
            if (prof_enabled_) {
                prof_graph_spans_.clear();
                prof_ple_spans_.clear();
                prof_moe_off_spans_.clear();
                prof_sparse_spans_.clear();
            }
            const size_t ple_elems = size_t(q.ple_taps - 1) * q.ple_dilation * f;
            for (const auto& st : verify_steps_) {
                if (st.is_graph) {
                    const size_t gs = prof_rec(pc);
                    capture_and_launch(seq.v_graphs[st.graph_idx], stream, [&]() {
                        for (size_t k = st.begin; k < st.end; ++k) {
                            exec_verify_static_op(seq, verify_ops_[k], stream);
                        }
                    });
                    const size_t ge = prof_rec(pc);
                    if (prof_enabled_) {
                        prof_graph_spans_.push_back({gs, ge});
                        last_ev = ge;
                    }
                    ++prof_mtp_.graph_launches;
                } else {
                    const auto& op = verify_ops_[st.begin];
                    if (op.kind == VerifyOpKind::PleDyn) {
                        const size_t ps = prof_rec(pc);
                        seq.index->append(t0, rows0_);
                        const auto idx_st = seq.index->state();
                        std::copy(idx_st.begin(), idx_st.end(), snap_ngram_.begin());
                        seq.index->append(t1, rows1_);
                        qwen4_ple_pair(layers_[op.layer_idx].ple_weights, v_ple_tmp_, *ngrams_, rows0_, rows1_,
                                       v_residual_, seq.layers[op.layer_idx].ple_history,
                                       ple_elems ? (snap_ple_ + op.sub_idx * ple_elems) : nullptr,
                                       q.streams, h, pos, c.eps, stream);
                        const size_t pe = prof_rec(pc);
                        if (prof_enabled_) {
                            prof_ple_spans_.push_back({ps, pe});
                            last_ev = pe;
                        }
                    } else if (op.kind == VerifyOpKind::SparseCoreDyn) {
                        const size_t ss = prof_rec(pc);
                        cuda::Qwen4SparseSubProf q_sp{};
                        const cuda::Qwen4SparseSubProf* q_sp_ptr = nullptr;
                        size_t qi0 = 0, qg0 = 0, qa0 = 0, qi1 = 0, qg1 = 0, qa1 = 0;
                        if (prof_enabled_) {
                            qi0 = prof_alloc(pc); qg0 = prof_alloc(pc); qa0 = prof_alloc(pc);
                            qi1 = prof_alloc(pc); qg1 = prof_alloc(pc); qa1 = prof_alloc(pc);
                            if (qa1 > ss) {
                                q_sp = {nullptr, prof_events_[qi0], prof_events_[qg0], prof_events_[qa0],
                                        prof_events_[qi1], prof_events_[qg1], prof_events_[qa1]};
                                q_sp_ptr = &q_sp;
                                prof_sparse_spans_.push_back({ss, qi0, qg0, qa0, qi1, qg1, qa1});
                                last_ev = qa1;
                            }
                        }
                        qwen4_sparse_attention_pair_core(
                            sparse_, layers_[op.layer_idx].qsa, seq.layers[op.layer_idx].qsa,
                            sparse_tmp_, v_sparse_tmp_, snap_index_sum_ + op.sub_idx * q.index_dim,
                            pos, stream, 0, q_sp_ptr);
                    } else if (op.kind == VerifyOpKind::MoeHostDyn) {
                        const size_t ms = prof_rec(pc);
                        qwen4_moe_pair(layers_[op.layer_idx].mlp, v_moe_tmp_, v_mixed_, v_branch_,
                                       host_logits_pair_, routes0_, routes1_, q.normalize_topk, stream, nullptr);
                        const size_t me = prof_rec(pc);
                        if (prof_enabled_) {
                            prof_moe_off_spans_.push_back({ms, me});
                            last_ev = me;
                        }
                    }
                }
            }
            if (prof_enabled_ && last_ev > 0) {
                check(cudaEventSynchronize(prof_events_[last_ev]));
                for (const auto& sp : prof_graph_spans_) prof_mtp_.graph_ms += prof_elapsed(sp.s, sp.e);
                for (const auto& sp : prof_ple_spans_) prof_mtp_.ple_ms += prof_elapsed(sp.s, sp.e);
                for (const auto& sp : prof_moe_off_spans_) prof_mtp_.moe_off_ms += prof_elapsed(sp.s, sp.e);
                for (const auto& sp : prof_sparse_spans_) {
                    prof_mtp_.sparse_ms += prof_elapsed(sp.start, sp.attn1);
                    prof_mtp_.qsa_idx_ms += prof_elapsed(sp.start, sp.idx0) + prof_elapsed(sp.attn0, sp.idx1);
                    prof_mtp_.qsa_gather_ms += prof_elapsed(sp.idx0, sp.gather0) + prof_elapsed(sp.idx1, sp.gather1);
                    prof_mtp_.qsa_attn_ms += prof_elapsed(sp.gather0, sp.attn0) + prof_elapsed(sp.gather1, sp.attn1);
                }
            }
            seq.position += 2;
            return;
        }

        size_t pc = 0;
        if (prof_enabled_) prof_layers_.resize(layers_.size());
        const size_t e_start = prof_rec(pc);

        embed(embeddings_, v_tok_, v_branch_, stream);
        embed(embeddings_, v_tok_ + 1, v_branch_ + h, stream);
        broadcast_streams_seq<<<dim3((h + threads - 1) / threads, 2), threads, 0, stream>>>(
            v_branch_, v_residual_, q.streams, h);
        const size_t e_emb = prof_rec(pc);

        const size_t conv_elems = size_t(linear_width()) * 3;
        const size_t rec_elems = size_t(c.lin_v_heads) * c.lin_k_dim * c.lin_v_dim;
        const size_t ple_elems = size_t(q.ple_taps - 1) * q.ple_dilation * f;
        size_t lin_i = 0, sp_i = 0, ple_i = 0;
        bool pending_inject = false;

        for (size_t i = 0; i < layers_.size(); ++i) {
            const auto& layer = layers_[i];
            auto& cache = seq.layers[i];
            const size_t l_start = prof_rec(pc);
            if (layer.ple) {
                seq.index->append(t0, rows0_);
                const auto st = seq.index->state();
                std::copy(st.begin(), st.end(), snap_ngram_.begin());
                seq.index->append(t1, rows1_);
                qwen4_ple_pair(layer.ple_weights, v_ple_tmp_, *ngrams_, rows0_, rows1_,
                               v_residual_, cache.ple_history,
                               ple_elems ? (snap_ple_ + ple_i * ple_elems) : nullptr,
                               q.streams, h, pos, c.eps, stream);
                ++ple_i;
            }
            const size_t l_ple = prof_rec(pc);
            if (pending_inject) {
                qwen4_inject_and_mix_residual_pair(layer.attn_mix, v_mix_tmp_, v_residual_, v_branch_, v_inj_,
                                                   v_mixed_, v_inj_, q.streams, h, c.eps, stream);
                pending_inject = false;
            } else {
                qwen4_mix_residual_pair(layer.attn_mix, v_mix_tmp_, v_residual_, v_mixed_, v_inj_,
                                        q.streams, h, c.eps, stream);
            }
            const size_t l_amix = prof_rec(pc);
            size_t q_proj_in = 0, q_idx0 = 0, q_gather0 = 0, q_attn0 = 0, q_idx1 = 0, q_gather1 = 0, q_attn1 = 0;
            if (layer.sparse) {
                cuda::Qwen4SparseSubProf q_sp{};
                const cuda::Qwen4SparseSubProf* q_sp_ptr = nullptr;
                if (prof_enabled_) {
                    q_proj_in = prof_alloc(pc);
                    q_idx0 = prof_alloc(pc);
                    q_gather0 = prof_alloc(pc);
                    q_attn0 = prof_alloc(pc);
                    q_idx1 = prof_alloc(pc);
                    q_gather1 = prof_alloc(pc);
                    q_attn1 = prof_alloc(pc);
                    if (q_attn1 > l_amix) {
                        q_sp = {prof_events_[q_proj_in], prof_events_[q_idx0], prof_events_[q_gather0],
                                prof_events_[q_attn0], prof_events_[q_idx1], prof_events_[q_gather1],
                                prof_events_[q_attn1]};
                        q_sp_ptr = &q_sp;
                    }
                }
                qwen4_sparse_attention_pair(sparse_, layer.qsa, cache.qsa, sparse_tmp_, v_sparse_tmp_,
                                            v_mixed_, v_branch_, snap_index_sum_ + sp_i * q.index_dim,
                                            pos, stream, 0, q_sp_ptr);
                ++sp_i;
            } else {
                qwen4_linear_attention_pair(layer.linear, v_lin_tmp_, v_mixed_, v_branch_,
                                            cache.conv, cache.recurrent,
                                            snap_conv_ + lin_i * conv_elems,
                                            snap_rec_ + lin_i * rec_elems,
                                            c.lin_k_heads, c.lin_v_heads, c.eps, stream);
                ++lin_i;
            }
            const size_t l_attn = prof_rec(pc);
            qwen4_inject_and_mix_residual_pair(layer.mlp_mix, v_mix_tmp_, v_residual_, v_branch_, v_inj_,
                                               v_mixed_, v_inj_, q.streams, h, c.eps, stream);
            const size_t l_mmix = prof_rec(pc);
            size_t m_route = 0, m_exp = 0;
            cuda::Qwen4MoeSubProf m_sp{};
            const cuda::Qwen4MoeSubProf* m_sp_ptr = nullptr;
            if (prof_enabled_) {
                m_route = prof_alloc(pc);
                m_exp = prof_alloc(pc);
                if (m_exp > l_mmix) {
                    m_sp = {prof_events_[m_route], prof_events_[m_exp]};
                    m_sp_ptr = &m_sp;
                }
            }
            qwen4_moe_pair(layer.mlp, v_moe_tmp_, v_mixed_, v_branch_, host_logits_pair_,
                           routes0_, routes1_, q.normalize_topk, stream, m_sp_ptr);
            const size_t l_moe = prof_rec(pc);
            if (i + 1 < layers_.size() && layers_[i + 1].ple) {
                qwen4_inject_residual_seq(v_residual_, v_branch_, v_inj_, 2, q.streams, h, stream);
            } else {
                pending_inject = true;
            }
            const size_t l_inj = prof_rec(pc);
            if (prof_enabled_) {
                const bool off = layer.mlp.host_gate_up_q || layer.mlp.host_gate_up_sm ||
                                 layer.mlp.host_down_q || layer.mlp.host_down_sm;
                prof_layers_[i] = {l_start, l_ple, l_amix, l_attn, l_mmix, l_moe, l_inj,
                                   q_proj_in, q_idx0, q_gather0, q_attn0, q_idx1, q_gather1, q_attn1,
                                   m_route, m_exp, layer.sparse, off};
            }
        }

        if (pending_inject) {
            qwen4_inject_and_mix_residual_pair(final_mix_, v_mix_tmp_, v_residual_, v_branch_, v_inj_,
                                               v_mixed_, nullptr, q.streams, h, c.eps, stream);
        } else {
            qwen4_mix_residual_pair(final_mix_, v_mix_tmp_, v_residual_, v_mixed_, nullptr,
                                    q.streams, h, c.eps, stream);
        }
        xsum32(v_mixed_, v_mix_tmp_.sums, 2 * h, stream);
        const size_t e_fmix = prof_rec(pc);
        gemv_q_pair(lm_head_, v_mixed_, v_mix_tmp_.sums, v_logits_,
                    v_mixed_ + h, v_mix_tmp_.sums + h / 32, v_logits_ + c.vocab, stream);
        if (d_ban_mask_) apply_logit_ban_mask(v_logits_, c.vocab, 2, d_ban_mask_, stream);
        const size_t e_head = prof_rec(pc);
        if (prof_enabled_) {
            accumulate_gpu_prof(prof_mtp_, e_start, e_emb, e_fmix, e_head, e_head, true);
        }
        seq.position += 2;
    }

    bool draft(Sequence& seq, int pos, bool propose) {
        if (!opt_.mtp || pos == 0) return false;
        const int h = cfg_.hidden, streams = cfg_.qwen4.streams;
        const float eps = cfg_.eps;
        const auto stream = stream_.value;
        const auto& layer = mtp_layer_;
        embed(embeddings_, token_, branch_, stream);
        rmsnorm(branch_, mtp_embed_norm_, mixed_, mix_tmp_.sums, h, eps, stream);
        gemv_q(mtp_embed_, mixed_, mix_tmp_.sums, mtp_embedding_, nullptr, stream);
        for (int j = 0; j < streams; ++j) {
            const int offset = j * h;
            rmsnorm(seq.last_hidden + offset, mtp_hidden_norm_ + offset,
                    mixed_, mix_tmp_.sums, h, eps, stream);
            gemv_q(mtp_hidden_, mixed_, mix_tmp_.sums, residual_ + offset, nullptr, stream);
        }
        add_embedding<<<(features() + 255) / 256, 256, 0, stream>>>(
            residual_, mtp_embedding_, features(), h);
        qwen4_mix_residual(layer.attn_mix, mix_tmp_, residual_, mixed_, injection_, streams, h, eps, stream);
        // Position zero of the draft sequence pairs main hidden[0] with token[1].
        qwen4_sparse_attention(mtp_sparse_, layer.qsa, seq.mtp_cache, sparse_tmp_, mixed_, branch_, pos - 1,
                               stream, !propose, 1);
        if (!propose) return false;
        qwen4_inject_residual(residual_, branch_, injection_, streams, h, stream);
        qwen4_mix_residual(layer.mlp_mix, mix_tmp_, residual_, mixed_, injection_, streams, h, eps, stream);
        qwen4_moe(layer.mlp, moe_tmp_, mixed_, branch_, router_logits_, routes_, cfg_.qwen4.normalize_topk, stream);
        qwen4_inject_residual(residual_, branch_, injection_, streams, h, stream);
        qwen4_mix_residual(mtp_mix_, mix_tmp_, residual_, mtp_head_input_, nullptr, streams, h, eps, stream);
        xsum32(mtp_head_input_, mtp_head_sums_, h, stream);
        return true;
    }

    bool forward(int token, int pos, bool need_logits, bool propose = false) {
        auto& seq = sequence();
        if (pos != seq.position || pos < 0 || pos >= opt_.max_ctx || token < 0 || token >= cfg_.vocab) {
            throw std::out_of_range("Qwen4 token or non-contiguous position");
        }
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const auto stream = stream_.value;
        const int h = c.hidden;
        using Clock = std::chrono::steady_clock;
        const bool p_active = prof_enabled_ && need_logits;
        const auto fw0 = p_active ? Clock::now() : Clock::time_point{};
        size_t pc = 0;
        if (p_active) prof_layers_.resize(layers_.size());

        host_hidden_.clear();
        check(cudaMemcpyAsync(token_, &token, sizeof(int), cudaMemcpyHostToDevice, stream));
        const bool proposed = draft(seq, pos, propose);
        const size_t e_start = p_active ? prof_rec(pc) : 0;
        embed(embeddings_, token_, residual_, stream);
        for (int i = 1; i < q.streams; ++i) {
            check(cudaMemcpyAsync(residual_ + i * h, residual_, h * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        const size_t e_emb = p_active ? prof_rec(pc) : 0;
        dump(residual_, features());
        for (size_t i = 0; i < layers_.size(); ++i) {
            const auto& layer = layers_[i];
            auto& cache = seq.layers[i];
            const size_t l_start = p_active ? prof_rec(pc) : 0;
            if (layer.ple) {
                seq.index->append(token, rows_);
                qwen4_ple(layer.ple_weights, ple_tmp_, *ngrams_, rows_, residual_, cache.ple_history,
                          q.streams, h, pos, c.eps, stream);
            }
            const size_t l_ple = p_active ? prof_rec(pc) : 0;
            qwen4_mix_residual(layer.attn_mix, mix_tmp_, residual_, mixed_, injection_, q.streams, h, c.eps, stream);
            const size_t l_amix = p_active ? prof_rec(pc) : 0;
            if (layer.sparse) {
                qwen4_sparse_attention(sparse_, layer.qsa, cache.qsa, sparse_tmp_, mixed_, branch_, pos, stream);
            } else {
                qwen4_linear_attention(layer.linear, linear_tmp_, mixed_, branch_, cache.conv, cache.recurrent,
                                       c.lin_k_heads, c.lin_v_heads, c.eps, stream);
            }
            const size_t l_attn = p_active ? prof_rec(pc) : 0;
            qwen4_inject_residual(residual_, branch_, injection_, q.streams, h, stream);

            qwen4_mix_residual(layer.mlp_mix, mix_tmp_, residual_, mixed_, injection_, q.streams, h, c.eps, stream);
            const size_t l_mmix = p_active ? prof_rec(pc) : 0;
            qwen4_moe(layer.mlp, moe_tmp_, mixed_, branch_, router_logits_, routes_, q.normalize_topk, stream);
            const size_t l_moe = p_active ? prof_rec(pc) : 0;
            qwen4_inject_residual(residual_, branch_, injection_, q.streams, h, stream);
            const size_t l_inj = p_active ? prof_rec(pc) : 0;
            if (p_active) {
                const bool off = layer.mlp.host_gate_up_q || layer.mlp.host_gate_up_sm ||
                                 layer.mlp.host_down_q || layer.mlp.host_down_sm;
                LayerProfIdx lp{};
                lp.start = l_start; lp.ple = l_ple; lp.amix = l_amix; lp.attn = l_attn;
                lp.mmix = l_mmix; lp.moe = l_moe; lp.inj = l_inj;
                lp.sparse = layer.sparse; lp.offloaded = off;
                prof_layers_[i] = lp;
            }
            dump(residual_, features());
        }
        if (opt_.mtp) {
            check(cudaMemcpyAsync(seq.last_hidden, residual_, size_t(features()) * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
        }
        if (need_logits) {
            qwen4_mix_residual(final_mix_, mix_tmp_, residual_, mixed_, nullptr, q.streams, h, c.eps, stream);
            dump(mixed_, h);
            xsum32(mixed_, mix_tmp_.sums, h, stream);
            const size_t e_fmix = p_active ? prof_rec(pc) : 0;
            if (proposed) {
                gemv_q_pair(lm_head_, mixed_, mix_tmp_.sums, seq.logits,
                            mtp_head_input_, mtp_head_sums_, mtp_logits_, stream);
            } else {
                gemv_q(lm_head_, mixed_, mix_tmp_.sums, seq.logits, nullptr, stream);
            }
            if (d_ban_mask_) {
                apply_logit_ban_mask(seq.logits, c.vocab, 1, d_ban_mask_, stream);
                if (proposed) apply_logit_ban_mask(mtp_logits_, c.vocab, 1, d_ban_mask_, stream);
            }
            const size_t e_head = p_active ? prof_rec(pc) : 0;
            if (p_active) {
                accumulate_gpu_prof(prof_plain_, e_start, e_emb, e_fmix, e_head, e_head, true);
                const auto fw1 = Clock::now();
                prof_plain_.wall_ms += std::chrono::duration<double, std::milli>(fw1 - fw0).count();
                ++prof_plain_.count;
                if (prof_plain_.count >= 100) flush_profile(false);
            }
        }
        ++seq.position;
        return proposed;
    }
};

} // namespace

std::unique_ptr<Engine> make_cuda_qwen4_engine(const ModelFile& model, const EngineOptions& opt) {
    return std::make_unique<CudaQwen4Engine>(model, opt);
}

} // namespace qv
