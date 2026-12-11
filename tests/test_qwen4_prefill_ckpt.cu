#include "qv/engine.h"
#include "qv/spec_sampling.h"
#include "../src/backends/cuda/kernels/elementwise.h"
#include "../src/backends/cuda/qwen4/gated_residual.h"
#include "../src/backends/cuda/qwen4/moe.h"
#include "../src/backends/cuda/qwen4/sparse_attention.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value && *value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

struct QuantEntry {
    int bits = 4;
    int group = 64;
    std::vector<int64_t> shape;
    uint64_t off_q = 0, nbytes_q = 0;
    uint64_t off_sm = 0, nbytes_sm = 0;
};

struct DenseEntry {
    std::string kind;
    std::vector<int64_t> shape;
    uint64_t off = 0, nbytes = 0;
};

class SyntheticQvWriter {
public:
    explicit SyntheticQvWriter(const std::filesystem::path& path) : path_(path) {}

    void add_f32(const std::string& name, const std::vector<float>& vals, const std::vector<int64_t>& shape) {
        DenseEntry e;
        e.kind = "f32";
        e.shape = shape;
        e.off = append_bytes(vals.data(), vals.size() * sizeof(float));
        e.nbytes = vals.size() * sizeof(float);
        dense_.emplace_back(name, std::move(e));
    }

    void add_f16(const std::string& name, const std::vector<float>& vals, const std::vector<int64_t>& shape) {
        std::vector<__half> h(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) h[i] = __float2half(vals[i]);
        DenseEntry e;
        e.kind = "f16";
        e.shape = shape;
        e.off = append_bytes(h.data(), h.size() * sizeof(__half));
        e.nbytes = h.size() * sizeof(__half);
        dense_.emplace_back(name, std::move(e));
    }

    void add_quant(const std::string& name, const std::vector<float>& vals, int bits,
                   const std::vector<int64_t>& shape, int group = 64) {
        const int64_t width = shape.back();
        const int64_t rows = int64_t(vals.size()) / width;
        const int64_t chunks = width / 32;
        const int64_t groups = width / group;
        const int qmax = (1 << bits) - 1;

        std::vector<uint32_t> packed(size_t(rows) * chunks * bits, 0);
        std::vector<__half> sm(size_t(rows) * groups * 2);

        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t g = 0; g < groups; ++g) {
                const float* src = vals.data() + size_t(r) * width + g * group;
                float mn = src[0], mx = src[0];
                for (int i = 1; i < group; ++i) {
                    mn = std::min(mn, src[i]);
                    mx = std::max(mx, src[i]);
                }
                __half s16 = __float2half((mx - mn) / float(qmax));
                __half m16 = __float2half(mn);
                float sf = __half2float(s16);
                if (sf <= 0.0f) {
                    sf = 1.0f;
                    s16 = __float2half(1.0f);
                }
                const float mf = __half2float(m16);
                sm[(size_t(r) * groups + g) * 2 + 0] = s16;
                sm[(size_t(r) * groups + g) * 2 + 1] = m16;

                for (int i = 0; i < group; ++i) {
                    const int k = int(g * group + i);
                    const int c = k >> 5;
                    const int idx = k & 31;
                    int q = int(std::lround((src[i] - mf) / sf));
                    q = std::clamp(q, 0, qmax);
                    uint32_t* w = packed.data() + (size_t(r) * chunks + c) * bits;
                    if (bits == 3) {
                        w[idx & 1] |= uint32_t(q & 3) << (2 * (idx >> 1));
                        w[2] |= uint32_t((q >> 2) & 1) << idx;
                    } else if (bits == 4) {
                        w[idx & 3] |= uint32_t(q & 15) << (4 * (idx >> 2));
                    }
                }
            }
        }

        QuantEntry e;
        e.bits = bits;
        e.group = group;
        e.shape = shape;
        e.nbytes_q = packed.size() * sizeof(uint32_t);
        e.off_q = append_bytes(packed.data(), e.nbytes_q);
        e.nbytes_sm = sm.size() * sizeof(__half);
        e.off_sm = append_bytes(sm.data(), e.nbytes_sm);
        quant_.emplace_back(name, std::move(e));
    }

    void write(const std::string& config_json) {
        std::ostringstream ss;
        ss << "{\"format\":\"qvolta-v1\",\"format_version\":1,\"config\":" << config_json << ",\"tensors\":{";
        bool first = true;
        auto write_shape = [&](const std::vector<int64_t>& sh) {
            ss << "[";
            for (size_t i = 0; i < sh.size(); ++i) {
                if (i) ss << ",";
                ss << sh[i];
            }
            ss << "]";
        };
        for (const auto& [name, e] : dense_) {
            if (!first) ss << ",";
            first = false;
            ss << "\"" << name << "\":{\"kind\":\"" << e.kind << "\",\"shape\":";
            write_shape(e.shape);
            ss << ",\"off\":" << e.off << ",\"nbytes\":" << e.nbytes << "}";
        }
        for (const auto& [name, e] : quant_) {
            if (!first) ss << ",";
            first = false;
            ss << "\"" << name << "\":{\"kind\":\"q\",\"bits\":" << e.bits << ",\"group\":" << e.group << ",\"shape\":";
            write_shape(e.shape);
            ss << ",\"off_q\":" << e.off_q << ",\"nbytes_q\":" << e.nbytes_q
               << ",\"off_sm\":" << e.off_sm << ",\"nbytes_sm\":" << e.nbytes_sm << "}";
        }
        ss << "}}";
        const std::string hdr = ss.str();
        const uint64_t jl = hdr.size();
        const uint64_t doff = ((24 + jl + 4095) / 4096) * 4096;

        std::ofstream f(path_, std::ios::binary);
        if (!f) throw std::runtime_error("cannot create " + path_.string());
        const char magic[8] = {'Q', 'V', 'O', 'L', 'T', 'A', '1', '\0'};
        f.write(magic, 8);
        f.write(reinterpret_cast<const char*>(&jl), 8);
        f.write(reinterpret_cast<const char*>(&doff), 8);
        f.write(hdr.data(), hdr.size());
        std::vector<char> pad(size_t(doff - 24 - jl), 0);
        if (!pad.empty()) f.write(pad.data(), pad.size());
        if (!data_.empty()) f.write(reinterpret_cast<const char*>(data_.data()), data_.size());
    }

private:
    uint64_t append_bytes(const void* src, size_t nbytes) {
        const size_t pad = (-data_.size()) & 255;
        if (pad) data_.resize(data_.size() + pad, 0);
        const uint64_t off = data_.size();
        const auto* b = reinterpret_cast<const uint8_t*>(src);
        data_.insert(data_.end(), b, b + nbytes);
        return off;
    }

    std::filesystem::path path_;
    std::vector<uint8_t> data_;
    std::vector<std::pair<std::string, DenseEntry>> dense_;
    std::vector<std::pair<std::string, QuantEntry>> quant_;
};

struct ModelDims {
    int hidden = 128;
    int streams = 2;
    int mix_rank = 64;
    int n_layers = 4;
    int vocab = 256;
    int n_heads = 4;
    int n_kv_heads = 2;
    int head_dim = 64;
    int rope_dim = 32;
    int inter = 64;
    int shared_width = 64;
    int experts = 8;
    int topk = 2;
    int lin_k_heads = 2;
    int lin_v_heads = 4;
    int lin_k_dim = 128;
    int lin_v_dim = 128;
    int conv_k = 4;
    int ple_width = 128;
    int ple_taps = 4;
    int ngram_size = 3;
    int heads_per_ngram = 1; // (3 - 1) * 1 = 2 heads -> row_width = 64
    int row_width = 64;
    int ngram_rows = 128;
    int index_heads = 2;
    int index_dim = 64;
    int index_kv_heads = 1;
    int index_group = 4;
    int index_budget = 16;
    int eos = 255;
};

std::vector<float> rand_vec(std::mt19937& rng, size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> out(n);
    for (float& v : out) v = dist(rng);
    return out;
}

void write_mixer(SyntheticQvWriter& w, const std::string& p, const ModelDims& d, bool inject, std::mt19937& rng) {
    const int f = d.hidden * d.streams;
    w.add_f32(p + "hc_norm.weight", rand_vec(rng, f, 0.05f), {f});
    w.add_quant(p + "input_mix_weight_down.weight", rand_vec(rng, size_t(d.mix_rank) * f, 0.08f), 4, {d.mix_rank, f});
    w.add_quant(p + "input_mix_weight_up.weight", rand_vec(rng, size_t(f) * d.mix_rank, 0.08f), 4, {f, d.mix_rank});
    if (inject) {
        w.add_f32(p + "block_inject_weight.weight", rand_vec(rng, size_t(d.streams) * f, 0.05f), {d.streams, f});
    }
}

void write_moe(SyntheticQvWriter& w, const std::string& p, const ModelDims& d, std::mt19937& rng) {
    w.add_f32(p + "gate.weight", rand_vec(rng, size_t(d.experts) * d.hidden, 0.1f), {d.experts, d.hidden});
    w.add_f32(p + "shared_expert_gate.weight", rand_vec(rng, d.hidden, 0.1f), {d.hidden});
    w.add_quant(p + "experts.gate_up_proj",
                rand_vec(rng, size_t(d.experts) * 2 * d.inter * d.hidden, 0.08f),
                3, {d.experts, 2 * d.inter, d.hidden});
    w.add_quant(p + "experts.down_proj",
                rand_vec(rng, size_t(d.experts) * d.hidden * d.inter, 0.08f),
                3, {d.experts, d.hidden, d.inter});
    w.add_quant(p + "shared_expert.gate_proj.weight", rand_vec(rng, size_t(d.shared_width) * d.hidden, 0.08f),
                4, {d.shared_width, d.hidden});
    w.add_quant(p + "shared_expert.up_proj.weight", rand_vec(rng, size_t(d.shared_width) * d.hidden, 0.08f),
                4, {d.shared_width, d.hidden});
    w.add_quant(p + "shared_expert.down_proj.weight", rand_vec(rng, size_t(d.hidden) * d.shared_width, 0.08f),
                4, {d.hidden, d.shared_width});
}

void write_sparse(SyntheticQvWriter& w, const std::string& p, const ModelDims& d, std::mt19937& rng) {
    const int qwidth = d.n_heads * d.head_dim;
    const int kv = d.n_kv_heads * d.head_dim;
    w.add_quant(p + "q_proj.weight", rand_vec(rng, size_t(2 * qwidth) * d.hidden, 0.08f), 4, {2 * qwidth, d.hidden});
    w.add_quant(p + "k_proj.weight", rand_vec(rng, size_t(kv) * d.hidden, 0.08f), 4, {kv, d.hidden});
    w.add_quant(p + "v_proj.weight", rand_vec(rng, size_t(kv) * d.hidden, 0.08f), 4, {kv, d.hidden});
    w.add_quant(p + "indexer.index_qk_proj.weight",
                rand_vec(rng, size_t(d.index_heads + 1) * d.index_dim * d.hidden, 0.08f),
                4, {(d.index_heads + 1) * d.index_dim, d.hidden});
    w.add_quant(p + "o_proj.weight", rand_vec(rng, size_t(d.hidden) * qwidth, 0.08f), 4, {d.hidden, qwidth});
    w.add_f32(p + "q_norm.weight", rand_vec(rng, d.head_dim, 0.05f), {d.head_dim});
    w.add_f32(p + "k_norm.weight", rand_vec(rng, d.head_dim, 0.05f), {d.head_dim});
    w.add_f32(p + "indexer.q_layernorm.weight", rand_vec(rng, d.index_dim, 0.05f), {d.index_dim});
    w.add_f32(p + "indexer.k_layernorm.weight", rand_vec(rng, d.index_dim, 0.05f), {d.index_dim});
}

void write_synthetic_model(const std::filesystem::path& dir, const ModelDims& d) {
    std::filesystem::create_directories(dir);
    std::mt19937 rng(20261209);
    const int f = d.hidden * d.streams;
    const int lin_w = 2 * d.lin_k_heads * d.lin_k_dim + d.lin_v_heads * d.lin_v_dim;
    const int v_w = d.lin_v_heads * d.lin_v_dim;

    auto base_cfg = [&](const char* arch) {
        std::ostringstream s;
        s << "{"
          << "\"arch\":\"" << arch << "\","
          << "\"hidden_size\":" << d.hidden << ","
          << "\"num_hidden_layers\":" << d.n_layers << ","
          << "\"vocab_size\":" << d.vocab << ","
          << "\"num_attention_heads\":" << d.n_heads << ","
          << "\"num_key_value_heads\":" << d.n_kv_heads << ","
          << "\"head_dim\":" << d.head_dim << ","
          << "\"rms_norm_eps\":1e-6,"
          << "\"eos_token_id\":" << d.eos << ","
          << "\"moe_intermediate_size\":" << d.inter << ","
          << "\"rope_parameters\":{\"rope_theta\":1000000.0,\"partial_rotary_factor\":0.5},"
          << "\"linear_num_key_heads\":" << d.lin_k_heads << ","
          << "\"linear_num_value_heads\":" << d.lin_v_heads << ","
          << "\"linear_key_head_dim\":" << d.lin_k_dim << ","
          << "\"linear_value_head_dim\":" << d.lin_v_dim << ","
          << "\"linear_conv_kernel_dim\":" << d.conv_k << ","
          << "\"layer_types\":[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"],"
          << "\"hc_count\":" << d.streams << ","
          << "\"hc_lowrank\":" << d.mix_rank << ","
          << "\"num_experts\":" << d.experts << ","
          << "\"num_experts_per_tok\":" << d.topk << ","
          << "\"shared_expert_intermediate_size\":" << d.shared_width << ","
          << "\"ple_embed_dim\":" << d.ple_width << ","
          << "\"ple_conv_kernel_size\":" << d.ple_taps << ","
          << "\"ngram_size\":" << d.ngram_size << ","
          << "\"ple_layer_ids\":[3],"
          << "\"indexer_n_heads\":" << d.index_heads << ","
          << "\"indexer_kv_heads\":" << d.index_kv_heads << ","
          << "\"indexer_head_dim\":" << d.index_dim << ","
          << "\"indexer_compress_ratio\":" << d.index_group << ","
          << "\"indexer_budget\":" << d.index_budget << ","
          << "\"norm_topk_prob\":true"
          << "}";
        return s.str();
    };

    // 1. Main model
    {
        SyntheticQvWriter w(dir / "tiny-qwen4.qv");
        const std::string lm = "model.language_model.";
        w.add_quant(lm + "embed_tokens.weight", rand_vec(rng, size_t(d.vocab) * d.hidden, 0.1f), 4, {d.vocab, d.hidden});
        w.add_quant("lm_head.weight", rand_vec(rng, size_t(d.vocab) * d.hidden, 0.25f), 4, {d.vocab, d.hidden});
        write_mixer(w, lm + "hyper_connection_mixer.", d, false, rng);

        for (int i = 0; i < d.n_layers; ++i) {
            const std::string b = lm + "layers." + std::to_string(i) + ".";
            write_mixer(w, b + "attn_hyper_connection.", d, true, rng);
            write_mixer(w, b + "mlp_hyper_connection.", d, true, rng);
            write_moe(w, b + "mlp.", d, rng);
            if (i == 3) {
                write_sparse(w, b + "self_attn.", d, rng);
            } else {
                const std::string la = b + "linear_attn.";
                w.add_quant(la + "in_proj_qkv.weight", rand_vec(rng, size_t(lin_w) * d.hidden, 0.08f), 4, {lin_w, d.hidden});
                w.add_quant(la + "in_proj_z.weight", rand_vec(rng, size_t(v_w) * d.hidden, 0.08f), 4, {v_w, d.hidden});
                w.add_quant(la + "out_proj.weight", rand_vec(rng, size_t(d.hidden) * v_w, 0.08f), 4, {d.hidden, v_w});
                w.add_f16(la + "in_proj_a.weight", rand_vec(rng, size_t(d.lin_v_heads) * d.hidden, 0.08f), {d.lin_v_heads, d.hidden});
                w.add_f16(la + "in_proj_b.weight", rand_vec(rng, size_t(d.lin_v_heads) * d.hidden, 0.08f), {d.lin_v_heads, d.hidden});
                w.add_f32(la + "conv1d.weight", rand_vec(rng, size_t(lin_w) * d.conv_k, 0.1f), {lin_w, d.conv_k});
                w.add_f32(la + "A_log", rand_vec(rng, d.lin_v_heads, 0.3f), {d.lin_v_heads});
                w.add_f32(la + "dt_bias", rand_vec(rng, d.lin_v_heads, 0.1f), {d.lin_v_heads});
                w.add_f32(la + "norm.weight", rand_vec(rng, d.lin_v_dim, 0.05f), {d.lin_v_dim});
            }
            if (i == 2) {
                const std::string p = b + "ple.";
                w.add_quant(p + "key_proj.weight", rand_vec(rng, size_t(f) * d.ple_width, 0.08f), 4, {f, d.ple_width});
                w.add_quant(p + "value_proj.weight", rand_vec(rng, size_t(d.hidden) * d.ple_width, 0.08f), 4, {d.hidden, d.ple_width});
                w.add_f32(p + "norm_key.weight", rand_vec(rng, f, 0.05f), {f});
                w.add_f32(p + "norm_query.weight", rand_vec(rng, f, 0.05f), {f});
                w.add_f32(p + "norm_conv.weight", rand_vec(rng, f, 0.05f), {f});
                w.add_f32(p + "conv1d.weight", rand_vec(rng, size_t(f) * d.ple_taps, 0.1f), {f, d.ple_taps});
            }
        }
        w.write(base_cfg("qwen4_moe"));
    }

    // 2. N-gram sidecar
    {
        SyntheticQvWriter w(dir / "tiny-qwen4-ngram.qv");
        w.add_quant("ngram.0", rand_vec(rng, size_t(d.ngram_rows) * d.row_width, 0.12f), 4, {d.ngram_rows, d.row_width});
        std::ostringstream s;
        s << "{"
          << "\"arch\":\"qwen4_ngram\","
          << "\"hidden_size\":" << d.hidden << ","
          << "\"num_hidden_layers\":" << d.n_layers << ","
          << "\"vocab_size\":" << d.vocab << ","
          << "\"num_attention_heads\":" << d.n_heads << ","
          << "\"num_key_value_heads\":" << d.n_kv_heads << ","
          << "\"head_dim\":" << d.head_dim << ","
          << "\"rms_norm_eps\":1e-6,"
          << "\"eos_token_id\":" << d.eos << ","
          << "\"ngram\":{"
          << "\"multipliers\":[\"9223372036854775783\",\"433494437\",\"-3266489917\"],"
          << "\"head_sizes\":[64,64],"
          << "\"head_offsets\":[0,64],"
          << "\"row_starts\":[0],"
          << "\"total_rows\":" << d.ngram_rows << ","
          << "\"row_width\":" << d.row_width
          << "}}";
        w.write(s.str());
    }

    // 3. MTP sidecar
    {
        SyntheticQvWriter w(dir / "tiny-qwen4-mtp.qv");
        const std::string m0 = "mtp.layers.0.";
        write_mixer(w, m0 + "attn_hyper_connection.", d, true, rng);
        write_mixer(w, m0 + "mlp_hyper_connection.", d, true, rng);
        write_moe(w, m0 + "mlp.", d, rng);
        write_sparse(w, m0 + "self_attn.", d, rng);
        write_mixer(w, "mtp.hyper_connection_mixer.", d, false, rng);
        w.add_quant("mtp.fc_embedding.weight", rand_vec(rng, size_t(d.hidden) * d.hidden, 0.08f), 4, {d.hidden, d.hidden});
        w.add_quant("mtp.fc_hidden.weight", rand_vec(rng, size_t(d.hidden) * d.hidden, 0.08f), 4, {d.hidden, d.hidden});
        w.add_f32("mtp.pre_fc_norm_embedding.weight", rand_vec(rng, d.hidden, 0.05f), {d.hidden});
        w.add_f32("mtp.pre_fc_norm_hidden.weight", rand_vec(rng, f, 0.05f), {f});
        w.write(base_cfg("qwen4_mtp"));
    }
}

double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double max_b = 0.0, max_d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        max_b = std::max(max_b, double(std::fabs(b[i])));
        max_d = std::max(max_d, double(std::fabs(a[i] - b[i])));
    }
    return max_d / (max_b + 1e-12);
}

struct GenResult {
    std::vector<int> ids;
    std::vector<float> logits;
};

GenResult generate(qv::Engine& eng, int pos, int count) {
    GenResult out;
    out.ids.push_back(eng.argmax());
    std::vector<int> tail;
    eng.decode_greedy(out.ids[0], pos, count - 1, tail, false);
    out.ids.insert(out.ids.end(), tail.begin(), tail.end());
    eng.step(out.ids.back(), pos + count - 1);
    eng.logits(out.logits);
    return out;
}

int argmax_host(const std::vector<float>& v) {
    return int(std::max_element(v.begin(), v.end()) - v.begin());
}

} // namespace

int main() try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("test_qwen4_prefill_ckpt: no CUDA device, skipped\n");
        return 0;
    }

    const auto tmp_dir = std::filesystem::temp_directory_path() / "qv_test_qwen4_prefill_ckpt";
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            set_env_var("QV_QWEN4_BATCH_PREFILL", "");
            set_env_var("QV_QWEN4_PREFILL_CHUNK", "");
            set_env_var("QV_QWEN4_WEIGHT_VRAM_MIB", "");
            set_env_var("QV_QWEN4_NGRAM_PRELOAD", "");
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{tmp_dir};

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    const ModelDims dims;
    write_synthetic_model(tmp_dir, dims);
    const auto mf = qv::ModelFile::open((tmp_dir / "tiny-qwen4.qv").string());

    const std::vector<int> prompt = {
        3, 17, 42, 99, 5, 11, 200, 14, 88, 255, 6, 71, 33, 120, 4, 19, 85, 62, 7, 103, 44, 12, 91, 28, 150
    };
    const std::vector<int> other = {
        12, 55, 201, 4, 9, 17, 64, 31, 8, 199, 255, 1, 22, 49, 77, 102, 13, 66, 81, 15, 37, 94, 111, 18, 203
    };
    const int T = int(prompt.size());
    const int split = 19; // not aligned to index_group=4, > index_budget=16 after T=25

    int fails = 0;
    auto check_cond = [&](const char* name, bool ok) {
        std::printf("  %-48s %s\n", name, ok ? "PASS" : "FAIL");
        if (!ok) ++fails;
    };

    std::vector<float> prev_ref_logits;
    for (bool mtp : {false, true}) {
        std::printf("Running Qwen4 prefill+checkpoint suite (mtp=%d)\n", int(mtp));

        qv::EngineOptions opt;
        opt.max_ctx = 64;
        opt.n_seq = 1;
        opt.mtp = mtp;
        opt.mtp_depth = 1;

        // Reference: single-token forward
        set_env_var("QV_QWEN4_BATCH_PREFILL", "0");
        set_env_var("QV_QWEN4_PREFILL_CHUNK", "");
        auto ref_eng = qv::make_cuda_engine(mf, opt);
        ref_eng->reset();
        ref_eng->prefill(prompt.data(), T, 0);
        std::vector<float> ref_pf_logits;
        ref_eng->logits(ref_pf_logits);
        if (prev_ref_logits.empty()) {
            prev_ref_logits = ref_pf_logits;
        } else {
            check_cond("single-token prefill mtp=1 == mtp=0 exact", ref_pf_logits == prev_ref_logits);
        }
        const auto ref_gen = generate(*ref_eng, T, 8);

        // Test 1a: single-chunk batched prefill vs single-token
        set_env_var("QV_QWEN4_BATCH_PREFILL", "1");
        set_env_var("QV_QWEN4_PREFILL_CHUNK", "64");
        auto eng = qv::make_cuda_engine(mf, opt);
        check_cond("has_checkpoint && has_kv_checkpoint", eng->has_checkpoint() && eng->has_kv_checkpoint());
        eng->reset();
        eng->prefill(prompt.data(), T, 0);
        std::vector<float> batch_logits;
        eng->logits(batch_logits);
        const double err1 = rel_err(batch_logits, ref_pf_logits);
        std::printf("    batched(25) vs single-token relerr=%.3e argmax=%d/%d\n",
                    err1, argmax_host(batch_logits), argmax_host(ref_pf_logits));
        check_cond("batched prefill logits relerr <= 2e-2", err1 <= 2e-2);
        check_cond("batched prefill argmax match", argmax_host(batch_logits) == argmax_host(ref_pf_logits));

        // Test 1b: multi-chunk batched prefill (8 + 8 + 8 + 1)
        set_env_var("QV_QWEN4_PREFILL_CHUNK", "8");
        auto eng_chunked = qv::make_cuda_engine(mf, opt);
        eng_chunked->reset();
        eng_chunked->prefill(prompt.data(), T, 0);
        std::vector<float> chunk_logits;
        eng_chunked->logits(chunk_logits);
        const double err2 = rel_err(chunk_logits, ref_pf_logits);
        std::printf("    chunked(8+8+8+1) vs single-token relerr=%.3e argmax=%d/%d\n",
                    err2, argmax_host(chunk_logits), argmax_host(ref_pf_logits));
        check_cond("chunked prefill logits relerr <= 2e-2", err2 <= 2e-2);
        check_cond("chunked prefill greedy decode match", generate(*eng_chunked, T, 8).ids == ref_gen.ids);

        // Test 2: L1 checkpoint bit-identical resume from split=19
        eng->reset();
        eng->prefill(prompt.data(), split, 0);
        std::vector<uint8_t> ck1;
        check_cond("L1 save_checkpoint", eng->save_checkpoint(ck1) && ck1.size() == eng->checkpoint_bytes());
        eng->prefill(prompt.data() + split, T - split, split);
        std::vector<uint8_t> kv2, ck2;
        check_cond("L2 save_kv_prefix", eng->save_kv_prefix(kv2, T) && kv2.size() == eng->kv_checkpoint_bytes(T));
        check_cond("L1 save_checkpoint end", eng->save_checkpoint(ck2));
        const auto uninterrupted_gen = generate(*eng, T, 10);

        // Trash the non-KV state with more steps, then L1 restore to split=19
        check_cond("L1 restore_checkpoint", eng->restore_checkpoint(ck1));
        eng->prefill(prompt.data() + split, T - split, split);
        const auto l1_gen = generate(*eng, T, 10);
        check_cond("L1 bit-identical greedy ids", l1_gen.ids == uninterrupted_gen.ids);
        check_cond("L1 bit-identical logits", l1_gen.logits == uninterrupted_gen.logits);

        // Test 3: L2 checkpoint bit-identical resume after trashing entire engine
        eng->reset();
        eng->prefill(other.data(), int(other.size()), 0);
        (void)generate(*eng, int(other.size()), 6);
        check_cond("L2 restore_kv_prefix", eng->restore_kv_prefix(kv2));
        check_cond("L2 restore_checkpoint", eng->restore_checkpoint(ck2));
        const auto l2_gen = generate(*eng, T, 10);
        check_cond("L2 bit-identical greedy ids", l2_gen.ids == uninterrupted_gen.ids);
        check_cond("L2 bit-identical logits", l2_gen.logits == uninterrupted_gen.logits);

        // Test 4: Negative & edge cases
        std::vector<uint8_t> bad;
        check_cond("restore empty ckpt -> false", !eng->restore_checkpoint(bad));
        check_cond("restore empty kv -> false", !eng->restore_kv_prefix(bad));
        bad = ck1;
        bad[0] ^= 0xFF;
        check_cond("restore bad magic ckpt -> false", !eng->restore_checkpoint(bad));
        bad = ck1;
        bad.pop_back();
        check_cond("restore truncated ckpt -> false", !eng->restore_checkpoint(bad));
        bad = kv2;
        bad[0] ^= 0xFF;
        check_cond("restore bad magic kv -> false", !eng->restore_kv_prefix(bad));
        check_cond("kv_checkpoint_bytes(-1) == 0", eng->kv_checkpoint_bytes(-1) == 0);
        check_cond("kv_checkpoint_bytes(max+1) == 0", eng->kv_checkpoint_bytes(opt.max_ctx + 1) == 0);

        std::vector<uint8_t> kv0, kv1;
        check_cond("save_kv_prefix(0)", eng->save_kv_prefix(kv0, 0) && eng->restore_kv_prefix(kv0));
        check_cond("save_kv_prefix(1)", eng->save_kv_prefix(kv1, 1) && eng->restore_kv_prefix(kv1));
    }

    // Test 5: Weight offload to mapped host RAM (QV_QWEN4_WEIGHT_VRAM_MIB=0)
    {
        std::printf("Running Qwen4 weight-offload suite (QV_QWEN4_WEIGHT_VRAM_MIB=0, mtp=1)\n");
        set_env_var("QV_QWEN4_WEIGHT_VRAM_MIB", "0");
        set_env_var("QV_QWEN4_BATCH_PREFILL", "1");
        set_env_var("QV_QWEN4_PREFILL_CHUNK", "16");

        qv::EngineOptions opt;
        opt.max_ctx = 64;
        opt.n_seq = 1;
        opt.mtp = true;
        opt.mtp_depth = 1;
        auto off_eng = qv::make_cuda_engine(mf, opt);
        off_eng->reset();
        off_eng->prefill(prompt.data(), split, 0);
        std::vector<uint8_t> ck1;
        check_cond("offload L1 save", off_eng->save_checkpoint(ck1));
        off_eng->prefill(prompt.data() + split, T - split, split);
        std::vector<uint8_t> kv2, ck2;
        check_cond("offload L2 save", off_eng->save_kv_prefix(kv2, T) && off_eng->save_checkpoint(ck2));
        const auto ref = generate(*off_eng, T, 8);

        off_eng->reset();
        off_eng->prefill(other.data(), int(other.size()), 0);
        check_cond("offload L2 restore", off_eng->restore_kv_prefix(kv2) && off_eng->restore_checkpoint(ck2));
        const auto got = generate(*off_eng, T, 8);
        check_cond("offload L2 bit-identical ids+logits", got.ids == ref.ids && got.logits == ref.logits);
    }

    // Test 6: EngineOptions::weight_vram_mb overrides env & EngineOptions::ngram_preload=0/1/2/unset(auto) match
    {
        std::printf("Running Qwen4 EngineOptions (weight_vram_mb=0, ngram_preload=0/1/2/auto) suite\n");
        set_env_var("QV_QWEN4_WEIGHT_VRAM_MIB", "999999");
        set_env_var("QV_QWEN4_BATCH_PREFILL", "1");
        set_env_var("QV_QWEN4_PREFILL_CHUNK", "64");

        qv::EngineOptions opt_nopreload;
        opt_nopreload.max_ctx = 64;
        opt_nopreload.n_seq = 1;
        opt_nopreload.mtp = true;
        opt_nopreload.mtp_depth = 1;
        opt_nopreload.weight_vram_mb = 0;
        opt_nopreload.ngram_preload = 0;

        auto eng_a = qv::make_cuda_engine(mf, opt_nopreload);
        check_cond("EngineOptions weight_vram_mb=0 offloaded weights", eng_a->device_bytes_weights() < mf.bin_size);
        eng_a->reset();
        eng_a->prefill(prompt.data(), T, 0);
        const auto gen_a = generate(*eng_a, T, 8);

        qv::EngineOptions opt_preload = opt_nopreload;
        opt_preload.ngram_preload = 1;
        auto eng_b = qv::make_cuda_engine(mf, opt_preload);
        eng_b->reset();
        eng_b->prefill(prompt.data(), T, 0);
        const auto gen_b = generate(*eng_b, T, 8);
        check_cond("ngram_preload=1 matches ngram_preload=0 bit-identical ids+logits",
                   gen_a.ids == gen_b.ids && gen_a.logits == gen_b.logits);

        qv::EngineOptions opt_auto = opt_nopreload;
        opt_auto.ngram_preload = 2;
        auto eng_c = qv::make_cuda_engine(mf, opt_auto);
        eng_c->reset();
        eng_c->prefill(prompt.data(), T, 0);
        const auto gen_c = generate(*eng_c, T, 8);
        check_cond("ngram_preload=2 matches ngram_preload=0 bit-identical ids+logits",
                   gen_a.ids == gen_c.ids && gen_a.logits == gen_c.logits);

        set_env_var("QV_QWEN4_NGRAM_PRELOAD", "");
        qv::EngineOptions opt_unset = opt_nopreload;
        opt_unset.ngram_preload = -1;
        auto eng_d = qv::make_cuda_engine(mf, opt_unset);
        eng_d->reset();
        eng_d->prefill(prompt.data(), T, 0);
        const auto gen_d = generate(*eng_d, T, 8);
        check_cond("ngram_preload=-1 (unset) matches bit-identical ids+logits",
                   gen_a.ids == gen_d.ids && gen_a.logits == gen_d.logits);

        set_env_var("QV_QWEN4_NGRAM_PRELOAD", "auto");
        auto eng_e = qv::make_cuda_engine(mf, opt_unset);
        eng_e->reset();
        eng_e->prefill(prompt.data(), T, 0);
        const auto gen_e = generate(*eng_e, T, 8);
        check_cond("QV_QWEN4_NGRAM_PRELOAD=auto matches bit-identical ids+logits",
                   gen_a.ids == gen_e.ids && gen_a.logits == gen_e.logits);
        set_env_var("QV_QWEN4_NGRAM_PRELOAD", "");
    }

    // Test 7: Qwen4 KV cache quantization suite (fp16 vs int8, int8_4, int4)
    {
        std::printf("Running Qwen4 KV quantization suite (fp16, int8, int8_4, int4, mtp=1)\n");
        set_env_var("QV_QWEN4_WEIGHT_VRAM_MIB", "");

        auto run_ref_fp16 = [&]() {
            set_env_var("QV_QWEN4_BATCH_PREFILL", "0");
            set_env_var("QV_QWEN4_PREFILL_CHUNK", "");
            qv::EngineOptions o;
            o.max_ctx = 64;
            o.n_seq = 1;
            o.mtp = true;
            o.mtp_depth = 1;
            o.kv_mode = 2; // fp16
            auto eng = qv::make_cuda_engine(mf, o);
            eng->reset();
            eng->prefill(prompt.data(), T, 0);
            std::vector<float> logits;
            eng->logits(logits);
            return std::pair<std::vector<float>, size_t>{std::move(logits), eng->kv_checkpoint_bytes(T)};
        };
        const auto [ref_fp16_logits, fp16_kv_bytes] = run_ref_fp16();

        struct KvCase {
            const char* name;
            int mode;
            double max_vs_fp16;
        };
        const std::array<KvCase, 3> cases{{
            {"int8", 3, 3e-2},
            {"int8_4", 4, 1.2e-1},
            {"int4", 1, 2.0e-1},
        }};

        std::array<size_t, 3> kv_bytes{};
        std::array<double, 3> vs_fp16_err{};
        std::vector<uint8_t> saved_int8_kv;

        for (size_t idx = 0; idx < cases.size(); ++idx) {
            const auto& kc = cases[idx];
            qv::EngineOptions o;
            o.max_ctx = 64;
            o.n_seq = 1;
            o.mtp = true;
            o.mtp_depth = 1;
            o.kv_mode = kc.mode;

            set_env_var("QV_QWEN4_BATCH_PREFILL", "0");
            set_env_var("QV_QWEN4_PREFILL_CHUNK", "");
            auto single_eng = qv::make_cuda_engine(mf, o);
            single_eng->reset();
            single_eng->prefill(prompt.data(), T, 0);
            std::vector<float> single_logits;
            single_eng->logits(single_logits);

            set_env_var("QV_QWEN4_BATCH_PREFILL", "1");
            set_env_var("QV_QWEN4_PREFILL_CHUNK", "8");
            auto batch_eng = qv::make_cuda_engine(mf, o);
            batch_eng->reset();
            batch_eng->prefill(prompt.data(), T, 0);
            std::vector<float> batch_logits;
            batch_eng->logits(batch_logits);

            const double batch_vs_single = rel_err(batch_logits, single_logits);
            const double vs_fp16 = rel_err(single_logits, ref_fp16_logits);
            kv_bytes[idx] = batch_eng->kv_checkpoint_bytes(T);
            vs_fp16_err[idx] = vs_fp16;
            std::printf("    kv=%-6s kv_bytes=%zu batch_vs_single=%.3e vs_fp16=%.3e\n",
                        kc.name, kv_bytes[idx], batch_vs_single, vs_fp16);

            std::string label_b = std::string("kv=") + kc.name + " batched vs single <= 2e-2";
            check_cond(label_b.c_str(), batch_vs_single <= 2e-2 && argmax_host(batch_logits) == argmax_host(single_logits));
            std::string label_q = std::string("kv=") + kc.name + " vs fp16 relerr bound";
            check_cond(label_q.c_str(), vs_fp16 <= kc.max_vs_fp16);

            // L1 & L2 bit-identical resume under quantized KV
            batch_eng->reset();
            batch_eng->prefill(prompt.data(), split, 0);
            std::vector<uint8_t> ck1;
            check_cond((std::string("kv=") + kc.name + " L1 save").c_str(), batch_eng->save_checkpoint(ck1));
            batch_eng->prefill(prompt.data() + split, T - split, split);
            std::vector<uint8_t> kv2, ck2;
            check_cond((std::string("kv=") + kc.name + " L2 save").c_str(),
                       batch_eng->save_kv_prefix(kv2, T) && batch_eng->save_checkpoint(ck2));
            if (kc.mode == 3) saved_int8_kv = kv2;
            const auto uninterrupted = generate(*batch_eng, T, 8);

            check_cond((std::string("kv=") + kc.name + " L1 restore").c_str(), batch_eng->restore_checkpoint(ck1));
            batch_eng->prefill(prompt.data() + split, T - split, split);
            const auto l1_res = generate(*batch_eng, T, 8);
            check_cond((std::string("kv=") + kc.name + " L1 bit-identical").c_str(),
                       l1_res.ids == uninterrupted.ids && l1_res.logits == uninterrupted.logits);

            batch_eng->reset();
            batch_eng->prefill(other.data(), int(other.size()), 0);
            (void)generate(*batch_eng, int(other.size()), 4);
            check_cond((std::string("kv=") + kc.name + " L2 restore").c_str(),
                       batch_eng->restore_kv_prefix(kv2) && batch_eng->restore_checkpoint(ck2));
            const auto l2_res = generate(*batch_eng, T, 8);
            check_cond((std::string("kv=") + kc.name + " L2 bit-identical").c_str(),
                       l2_res.ids == uninterrupted.ids && l2_res.logits == uninterrupted.logits);
        }

        check_cond("kv size: int4 < int8_4 < int8 < fp16",
                   kv_bytes[2] < kv_bytes[1] && kv_bytes[1] < kv_bytes[0] && kv_bytes[0] < fp16_kv_bytes);
        check_cond("kv err: int8 < int4", vs_fp16_err[0] < vs_fp16_err[2]);

        // Cross-format L2 restore must fail safely
        qv::EngineOptions o_int84;
        o_int84.max_ctx = 64;
        o_int84.n_seq = 1;
        o_int84.mtp = true;
        o_int84.kv_mode = 4;
        auto eng_int84 = qv::make_cuda_engine(mf, o_int84);
        check_cond("cross-format L2 restore (int8 -> int8_4) rejected", !eng_int84->restore_kv_prefix(saved_int8_kv));

        qv::EngineOptions o_fp16 = o_int84;
        o_fp16.kv_mode = 2;
        auto eng_fp16 = qv::make_cuda_engine(mf, o_fp16);
        check_cond("cross-format L2 restore (int8 -> fp16) rejected", !eng_fp16->restore_kv_prefix(saved_int8_kv));
    }

    // Test 8: Qwen4 real 2-token MTP verify_pair (greedy, constrained, speculative, fp16 & int8_4)
    {
        std::printf("Running Qwen4 real MTP verify_pair suite\n");
        set_env_var("QV_QWEN4_BATCH_PREFILL", "1");
        set_env_var("QV_QWEN4_PREFILL_CHUNK", "64");

        struct MockConstraint final : qv::TokenConstraint {
            int ban1 = -1, ban2 = -1, eog = -1;
            MockConstraint(int b1, int b2, int e = -1) : ban1(b1), ban2(b2), eog(e) {}
            bool awaiting() const override { return false; }
            bool is_dead() const override { return false; }
            bool is_eog(int tok) const override { return eog >= 0 && tok == eog; }
            bool probe_allowed(int tok) const override { return tok != ban1 && tok != ban2; }
            bool try_accept(int tok) override { return probe_allowed(tok); }
            void mask_logits(float* logits, size_t n) override {
                if (ban1 >= 0 && size_t(ban1) < n) logits[ban1] = -std::numeric_limits<float>::infinity();
                if (ban2 >= 0 && size_t(ban2) < n) logits[ban2] = -std::numeric_limits<float>::infinity();
            }
        };

        qv::EngineOptions o_plain;
        o_plain.max_ctx = 64;
        o_plain.n_seq = 1;
        o_plain.mtp = false;
        o_plain.kv_mode = 2;

        qv::EngineOptions o_mtp = o_plain;
        o_mtp.mtp = true;
        o_mtp.mtp_depth = 1;

        auto ref_plain = qv::make_cuda_engine(mf, o_plain);
        check_cond("plain !has_speculative && !has_constrained",
                   !ref_plain->has_speculative_decode() && !ref_plain->has_constrained_mtp());

        for (int kv_m : {2, 4}) { // 2=fp16, 4=int8_4
            const char* kname = kv_m == 4 ? "int8_4" : "fp16";
            o_plain.kv_mode = kv_m;
            o_mtp.kv_mode = kv_m;

            auto eng_ref = qv::make_cuda_engine(mf, o_plain);
            auto eng_mtp = qv::make_cuda_engine(mf, o_mtp);
            check_cond((std::string("mtp(") + kname + ") has_spec && has_constrained").c_str(),
                       eng_mtp->has_speculative_decode() && eng_mtp->has_constrained_mtp());

            // 8a: Greedy exact parity (16 tokens) + post-decode step() + L2 resume
            eng_ref->reset();
            eng_ref->prefill(prompt.data(), T, 0);
            int cur_ref = eng_ref->argmax();
            std::vector<int> ref_ids{cur_ref};
            for (int i = 0; i < 15; ++i) {
                eng_ref->step(cur_ref, T + i);
                cur_ref = eng_ref->argmax();
                ref_ids.push_back(cur_ref);
            }
            eng_ref->step(cur_ref, T + 15);
            std::vector<float> ref_logits;
            eng_ref->logits(ref_logits);

            eng_mtp->reset();
            eng_mtp->prefill(prompt.data(), T, 0);
            int first_mtp = eng_mtp->argmax();
            std::vector<int> mtp_tail;
            eng_mtp->decode_greedy(first_mtp, T, 15, mtp_tail, false);
            std::vector<int> mtp_ids{first_mtp};
            mtp_ids.insert(mtp_ids.end(), mtp_tail.begin(), mtp_tail.end());
            eng_mtp->step(mtp_ids.back(), T + 15);
            std::vector<float> mtp_logits;
            eng_mtp->logits(mtp_logits);

            qv::MtpStats ms;
            eng_mtp->mtp_stats(ms);
            std::printf("    MTP(%s) greedy: cycles=%ld drafted=%ld accepted=%ld plain=%ld\n",
                        kname, ms.cycles, ms.drafted, ms.accepted, ms.plain_steps);
            check_cond((std::string("mtp(") + kname + ") greedy verify cycles > 0").c_str(),
                       ms.cycles > 0 && ms.drafted > 0);
            check_cond((std::string("mtp(") + kname + ") greedy ids == plain").c_str(),
                       mtp_ids == ref_ids);
            check_cond((std::string("mtp(") + kname + ") greedy logits == plain").c_str(),
                       mtp_logits == ref_logits);

            // L2 checkpoint after MTP decode must resume identically
            std::vector<uint8_t> ck, kv;
            check_cond((std::string("mtp(") + kname + ") L1/L2 save post-decode").c_str(),
                       eng_mtp->save_checkpoint(ck) && eng_mtp->save_kv_prefix(kv, T + 16));
            const auto after_mtp = generate(*eng_mtp, T + 16, 4);
            eng_mtp->reset();
            eng_mtp->prefill(other.data(), int(other.size()), 0);
            check_cond((std::string("mtp(") + kname + ") L1/L2 restore post-decode").c_str(),
                       eng_mtp->restore_kv_prefix(kv) && eng_mtp->restore_checkpoint(ck));
            const auto resumed = generate(*eng_mtp, T + 16, 4);
            check_cond((std::string("mtp(") + kname + ") L2 resume bit-identical").c_str(),
                       resumed.ids == after_mtp.ids && resumed.logits == after_mtp.logits);

            // 8b: Constrained greedy parity (ban 2 predicted tokens)
            MockConstraint mc_ref(ref_ids[1], ref_ids[2]);
            eng_ref->reset();
            eng_ref->prefill(prompt.data(), T, 0);
            int cur_c = eng_ref->argmax();
            std::vector<int> ref_c_tail;
            eng_ref->decode_greedy_constrained(cur_c, T, 14, ref_c_tail, &mc_ref);

            MockConstraint mc_mtp(ref_ids[1], ref_ids[2]);
            eng_mtp->reset();
            eng_mtp->prefill(prompt.data(), T, 0);
            int cur_cm = eng_mtp->argmax();
            std::vector<int> mtp_c_tail;
            eng_mtp->decode_greedy_constrained(cur_cm, T, 14, mtp_c_tail, &mc_mtp);
            eng_ref->step(ref_c_tail.back(), T + 14);
            eng_mtp->step(mtp_c_tail.back(), T + 14);
            eng_ref->logits(ref_logits);
            eng_mtp->logits(mtp_logits);
            check_cond((std::string("mtp(") + kname + ") constrained greedy == plain").c_str(),
                       cur_cm == cur_c && mtp_c_tail == ref_c_tail && mtp_logits == ref_logits);

            // EOG early-stop parity (keep the same bans so ref_c_tail[4] is reached)
            if (ref_c_tail.size() >= 6) {
                MockConstraint eog_ref(ref_ids[1], ref_ids[2], ref_c_tail[4]);
                MockConstraint eog_mtp(ref_ids[1], ref_ids[2], ref_c_tail[4]);
                eng_ref->reset();
                eng_ref->prefill(prompt.data(), T, 0);
                std::vector<int> eog_r, eog_m;
                eng_ref->decode_greedy_constrained(eng_ref->argmax(), T, 14, eog_r, &eog_ref);
                eng_mtp->reset();
                eng_mtp->prefill(prompt.data(), T, 0);
                eng_mtp->decode_greedy_constrained(eng_mtp->argmax(), T, 14, eog_m, &eog_mtp);
                check_cond((std::string("mtp(") + kname + ") constrained EOG stop").c_str(),
                           eog_r.size() == 5 && eog_m == eog_r);
            }

            // 8c: Speculative & constrained speculative sampling (temp=1.2 exercises both accept & reject)
            qv::SpecSamplingParams ssp;
            ssp.temperature = 1.2f;
            ssp.top_k = 0;
            ssp.top_p = 1.0f;
            ssp.min_p = 0.0f;
            ssp.seed = 42;

            eng_mtp->reset();
            eng_mtp->prefill(prompt.data(), T, 0);
            int s_first = eng_mtp->argmax();
            qv::MtpStats ms_before, ms_after;
            eng_mtp->mtp_stats(ms_before);
            std::vector<int> spec_out;
            eng_mtp->decode_speculative(s_first, T, 16, ssp, spec_out);
            eng_mtp->mtp_stats(ms_after);
            bool valid_spec = (spec_out.size() == 16);
            for (int id : spec_out) {
                if (id < 0 || id >= dims.vocab) valid_spec = false;
            }
            const long d_cyc = ms_after.cycles - ms_before.cycles;
            const long d_acc = ms_after.accepted - ms_before.accepted;
            std::printf("    MTP(%s) spec(T=1.2): cycles=%ld accepted=%ld\n", kname, d_cyc, d_acc);
            check_cond((std::string("mtp(") + kname + ") speculative valid & cycles & accept").c_str(),
                       valid_spec && d_cyc > 0 && d_acc > 0);

            // Constrained speculative must never emit banned tokens and keep mtp_cache valid
            MockConstraint mc_spec(ref_ids[1], spec_out[0]);
            eng_mtp->reset();
            eng_mtp->prefill(prompt.data(), T, 0);
            std::vector<int> cspec_out;
            eng_mtp->decode_speculative_constrained(eng_mtp->argmax(), T, 14, ssp, cspec_out, &mc_spec);
            bool valid_cspec = (cspec_out.size() == 14);
            for (int id : cspec_out) {
                if (!mc_spec.probe_allowed(id) || id < 0 || id >= dims.vocab) valid_cspec = false;
            }
            check_cond((std::string("mtp(") + kname + ") constrained speculative valid").c_str(),
                       valid_cspec);
            // Following step + L2 resume confirms seq.position & seq.mtp_cache remain consistent
            check_cond((std::string("mtp(") + kname + ") post-spec L2 save/restore").c_str(),
                       eng_mtp->save_checkpoint(ck) && eng_mtp->save_kv_prefix(kv, T + 14) &&
                       eng_mtp->restore_kv_prefix(kv) && eng_mtp->restore_checkpoint(ck));
            const auto post_spec = generate(*eng_mtp, T + 14, 4);
            check_cond((std::string("mtp(") + kname + ") post-spec decode valid").c_str(),
                       post_spec.ids.size() == 4);
        }
    }

    // Test 9: Qwen4 weight offload + DMA staging + shared weight_vram_mb budget parity
    {
        std::printf("Running Qwen4 MoE DMA offload & shared budget suite\n");
        set_env_var("QV_QWEN4_BATCH_PREFILL", "1");
        set_env_var("QV_QWEN4_PREFILL_CHUNK", "64");

        qv::EngineOptions o_full;
        o_full.max_ctx = 64;
        o_full.n_seq = 1;
        o_full.mtp = true;
        o_full.mtp_depth = 1;
        o_full.kv_mode = 2;
        o_full.weight_vram_mb = -1;

        qv::EngineOptions o_off = o_full;
        o_off.weight_vram_mb = 0; // offloads main + MTP weights to host RAM and activates MoE DMA staging

        auto eng_ref = qv::make_cuda_engine(mf, o_full);
        auto eng_off = qv::make_cuda_engine(mf, o_off);
        check_cond("offload weight_vram_mb=0 reduces weight VRAM",
                   eng_off->device_bytes_weights() == 0 && eng_ref->device_bytes_weights() > 0);

        auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
            if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
            double m = 0.0;
            for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(double(a[i]) - double(b[i])));
            return m;
        };

        // 9a: prefill + plain step (exercises qwen4_moe DMA path)
        eng_ref->reset();
        eng_ref->prefill(prompt.data(), T, 0);
        int first_ref = eng_ref->argmax();
        eng_ref->step(first_ref, T);
        std::vector<float> ref_step_logits;
        eng_ref->logits(ref_step_logits);

        eng_off->reset();
        eng_off->prefill(prompt.data(), T, 0);
        int first_off = eng_off->argmax();
        eng_off->step(first_off, T);
        std::vector<float> off_step_logits;
        eng_off->logits(off_step_logits);

        const double step_diff = max_abs_diff(ref_step_logits, off_step_logits);
        std::printf("    DMA plain step max_diff=%.3e\n", step_diff);
        check_cond("DMA plain step parity (ids & logits)",
                   first_off == first_ref && step_diff <= 1e-5);

        // 9b: MTP decode_greedy (exercises qwen4_moe_pair + mtp_step DMA paths)
        eng_ref->reset();
        eng_ref->prefill(prompt.data(), T, 0);
        int g_ref0 = eng_ref->argmax();
        std::vector<int> g_ref;
        eng_ref->decode_greedy(g_ref0, T, 16, g_ref, false);
        eng_ref->step(g_ref.back(), T + 16);
        std::vector<float> g_ref_logits;
        eng_ref->logits(g_ref_logits);

        eng_off->reset();
        eng_off->prefill(prompt.data(), T, 0);
        int g_off0 = eng_off->argmax();
        std::vector<int> g_off;
        eng_off->decode_greedy(g_off0, T, 16, g_off, false);
        eng_off->step(g_off.back(), T + 16);
        std::vector<float> g_off_logits;
        eng_off->logits(g_off_logits);

        const double mtp_diff = max_abs_diff(g_ref_logits, g_off_logits);
        std::printf("    DMA MTP greedy max_diff=%.3e\n", mtp_diff);
        check_cond("DMA MTP greedy parity (ids & logits)",
                   g_off0 == g_ref0 && g_off == g_ref && mtp_diff <= 5e-5);

        // 9c: MTP speculative sampling parity
        qv::SpecSamplingParams ssp;
        ssp.temperature = 1.2f;
        ssp.top_k = 0;
        ssp.top_p = 1.0f;
        ssp.min_p = 0.0f;
        ssp.seed = 42;

        eng_ref->reset();
        eng_ref->prefill(prompt.data(), T, 0);
        std::vector<int> s_ref, s_off;
        eng_ref->decode_speculative(eng_ref->argmax(), T, 16, ssp, s_ref);

        eng_off->reset();
        eng_off->prefill(prompt.data(), T, 0);
        eng_off->decode_speculative(eng_off->argmax(), T, 16, ssp, s_off);
        check_cond("DMA MTP speculative parity (T=1.2)",
                   s_off == s_ref);

        // 9d: Partial mid-file offload alignment regression (preserves offset % 256 for mapped & tail regions)
        if (mf.bin_size > (1u << 20)) {
            qv::EngineOptions o_mid = o_full;
            o_mid.weight_vram_mb = 1;
            auto eng_mid = qv::make_cuda_engine(mf, o_mid);
            eng_mid->reset();
            eng_mid->prefill(prompt.data(), T, 0);
            int g_mid0 = eng_mid->argmax();
            std::vector<int> g_mid;
            eng_mid->decode_greedy(g_mid0, T, 16, g_mid, false);
            eng_mid->step(g_mid.back(), T + 16);
            std::vector<float> g_mid_logits;
            eng_mid->logits(g_mid_logits);
            const double mid_diff = max_abs_diff(g_ref_logits, g_mid_logits);
            std::printf("    mid-file offload(1MiB) MTP max_diff=%.3e (vram=%zu)\n",
                        mid_diff, eng_mid->device_bytes_weights());
            check_cond("mid-file offload alignment & parity",
                       g_mid0 == g_ref0 && g_mid == g_ref && mid_diff <= 1e-5);
        }

        // 9d2: Offloaded embed_tokens to mapped host RAM parity
        {
            set_env_var("QV_QWEN4_EMBED_HOST", "1");
            auto eng_emb = qv::make_cuda_engine(mf, o_full);
            set_env_var("QV_QWEN4_EMBED_HOST", "");
            eng_emb->reset();
            eng_emb->prefill(prompt.data(), T, 0);
            int g_emb0 = eng_emb->argmax();
            std::vector<int> g_emb;
            eng_emb->decode_greedy(g_emb0, T, 16, g_emb, false);
            eng_emb->step(g_emb.back(), T + 16);
            std::vector<float> g_emb_logits;
            eng_emb->logits(g_emb_logits);
            const double emb_diff = max_abs_diff(g_ref_logits, g_emb_logits);
            std::printf("    embed_host offload parity max_diff=%.3e (vram=%zu vs full=%zu)\n",
                        emb_diff, eng_emb->device_bytes_weights(), eng_ref->device_bytes_weights());
            check_cond("embed_host reduces weight VRAM & bit-exact MTP parity",
                       eng_emb->device_bytes_weights() < eng_ref->device_bytes_weights() &&
                       g_emb0 == g_ref0 && g_emb == g_ref && emb_diff == 0.0);
        }

        // 9f: Segmented CUDA Graph parity vs eager (greedy, T=1.0 spec, L1/L2 checkpoint restore)
        {
            set_env_var("QV_QWEN4_GRAPH", "0");
            auto eng_eg = qv::make_cuda_engine(mf, o_full);
            set_env_var("QV_QWEN4_GRAPH", "1");
            auto eng_gr = qv::make_cuda_engine(mf, o_full);
            set_env_var("QV_QWEN4_GRAPH", "");

            eng_eg->reset();
            eng_eg->prefill(prompt.data(), T, 0);
            int g0_eg = eng_eg->argmax();
            std::vector<int> g_eg;
            eng_eg->decode_greedy(g0_eg, T, 16, g_eg, false);
            eng_eg->step(g_eg.back(), T + 16);
            std::vector<float> l_eg;
            eng_eg->logits(l_eg);

            eng_gr->reset();
            eng_gr->prefill(prompt.data(), T, 0);
            std::vector<uint8_t> ckpt_l1, ckpt_l2;
            const bool saved_l1 = eng_gr->save_checkpoint(ckpt_l1);
            const bool saved_l2 = eng_gr->save_kv_prefix(ckpt_l2, T);
            int g0_gr = eng_gr->argmax();
            std::vector<int> g_gr;
            eng_gr->decode_greedy(g0_gr, T, 16, g_gr, false);
            eng_gr->step(g_gr.back(), T + 16);
            std::vector<float> l_gr;
            eng_gr->logits(l_gr);
            const double gr_diff = max_abs_diff(l_eg, l_gr);
            std::printf("    CUDA Graph greedy max_diff=%.3e\n", gr_diff);
            check_cond("CUDA Graph greedy MTP bit-exact == eager",
                       g0_gr == g0_eg && g_gr == g_eg && gr_diff == 0.0);

            qv::SpecSamplingParams sp_g;
            sp_g.temperature = 1.0f;
            sp_g.top_k = 20;
            sp_g.top_p = 0.95f;
            sp_g.min_p = 0.0f;
            sp_g.seed = 777;
            eng_eg->reset();
            eng_eg->prefill(prompt.data(), T, 0);
            std::vector<int> sg_eg, sg_gr;
            eng_eg->decode_speculative(eng_eg->argmax(), T, 16, sp_g, sg_eg);
            eng_gr->reset();
            eng_gr->prefill(prompt.data(), T, 0);
            eng_gr->decode_speculative(eng_gr->argmax(), T, 16, sp_g, sg_gr);
            check_cond("CUDA Graph T=1.0 top_k=20 top_p=0.95 exact == eager", sg_gr == sg_eg);

            eng_gr->reset();
            const bool rest_ok = saved_l1 && saved_l2 &&
                                 eng_gr->restore_kv_prefix(ckpt_l2) &&
                                 eng_gr->restore_checkpoint(ckpt_l1);
            std::vector<int> g_gr2;
            eng_gr->decode_greedy(g0_gr, T, 16, g_gr2, false);
            eng_gr->step(g_gr2.back(), T + 16);
            std::vector<float> l_gr2;
            eng_gr->logits(l_gr2);
            const double rest_diff = max_abs_diff(l_gr, l_gr2);
            check_cond("CUDA Graph valid across L1/L2 checkpoint restore",
                       rest_ok && g_gr2 == g_gr && rest_diff == 0.0);
        }

        // 9g: End-to-end VRAM KV L1 cache parity (greedy, T=1.0 spec, L1/L2 checkpoint restore)
        {
            qv::EngineOptions o_l1 = o_full;
            o_l1.kv_mode = 4; // int8_4
            set_env_var("QV_QWEN4_GRAPH", "1");
            set_env_var("QV_QWEN4_KV_L1_MIB", "0");
            auto eng_l1_off = qv::make_cuda_engine(mf, o_l1);
            set_env_var("QV_QWEN4_KV_L1_MIB", "8");
            auto eng_l1_on = qv::make_cuda_engine(mf, o_l1);
            set_env_var("QV_QWEN4_KV_L1_MIB", "");
            set_env_var("QV_QWEN4_GRAPH", "");

            check_cond("KV L1 cache allocates device state memory",
                       eng_l1_on->device_bytes_state() > eng_l1_off->device_bytes_state());

            eng_l1_off->reset();
            eng_l1_off->prefill(prompt.data(), T, 0);
            int g0_off = eng_l1_off->argmax();
            std::vector<int> g_off_l1;
            eng_l1_off->decode_greedy(g0_off, T, 16, g_off_l1, false);
            eng_l1_off->step(g_off_l1.back(), T + 16);
            std::vector<float> l_off_l1;
            eng_l1_off->logits(l_off_l1);

            eng_l1_on->reset();
            eng_l1_on->prefill(prompt.data(), T, 0);
            std::vector<uint8_t> ckpt_l1, ckpt_l2;
            const bool saved_l1 = eng_l1_on->save_checkpoint(ckpt_l1);
            const bool saved_l2 = eng_l1_on->save_kv_prefix(ckpt_l2, T);
            int g0_on = eng_l1_on->argmax();
            std::vector<int> g_on_l1;
            eng_l1_on->decode_greedy(g0_on, T, 16, g_on_l1, false);
            eng_l1_on->step(g_on_l1.back(), T + 16);
            std::vector<float> l_on_l1;
            eng_l1_on->logits(l_on_l1);
            const double l1_gdiff = max_abs_diff(l_off_l1, l_on_l1);
            std::printf("    KV L1 E2E greedy max_diff=%.3e (state=%zu vs off=%zu)\n",
                        l1_gdiff, eng_l1_on->device_bytes_state(), eng_l1_off->device_bytes_state());
            check_cond("KV L1 E2E greedy MTP bit-exact == L1-off",
                       g0_on == g0_off && g_on_l1 == g_off_l1 && l1_gdiff == 0.0);

            qv::SpecSamplingParams sp_l1;
            sp_l1.temperature = 1.0f;
            sp_l1.top_k = 20;
            sp_l1.top_p = 0.95f;
            sp_l1.min_p = 0.0f;
            sp_l1.seed = 909;
            eng_l1_off->reset();
            eng_l1_off->prefill(prompt.data(), T, 0);
            std::vector<int> sg_off, sg_on;
            eng_l1_off->decode_speculative(eng_l1_off->argmax(), T, 16, sp_l1, sg_off);
            eng_l1_on->reset();
            eng_l1_on->prefill(prompt.data(), T, 0);
            eng_l1_on->decode_speculative(eng_l1_on->argmax(), T, 16, sp_l1, sg_on);
            check_cond("KV L1 E2E T=1.0 top_k=20 top_p=0.95 exact == L1-off", sg_on == sg_off);

            eng_l1_on->reset();
            const bool rest_ok = saved_l1 && saved_l2 &&
                                 eng_l1_on->restore_kv_prefix(ckpt_l2) &&
                                 eng_l1_on->restore_checkpoint(ckpt_l1);
            std::vector<int> g_on_l1_r;
            eng_l1_on->decode_greedy(g0_on, T, 16, g_on_l1_r, false);
            eng_l1_on->step(g_on_l1_r.back(), T + 16);
            std::vector<float> l_on_l1_r;
            eng_l1_on->logits(l_on_l1_r);
            const double rest_l1_diff = max_abs_diff(l_on_l1, l_on_l1_r);
            check_cond("KV L1 E2E valid across L1/L2 checkpoint restore",
                       rest_ok && g_on_l1_r == g_on_l1 && rest_l1_diff == 0.0);

            // 9h: StopTokenConstraint (awaiting=true, is_eog only) stops MTP greedy & speculative cleanly on EOG
            if (g_on_l1.size() >= 6 && sg_on.size() >= 7) {
                struct LocalStopTc final : public qv::TokenConstraint {
                    int eog;
                    explicit LocalStopTc(int t) : eog(t) {}
                    bool awaiting() const override { return true; }
                    bool is_dead() const override { return false; }
                    bool is_eog(int tok) const override { return tok == eog; }
                    bool probe_allowed(int) const override { return true; }
                    bool try_accept(int) override { return true; }
                    void mask_logits(float*, size_t) override {}
                };
                const int eog_g = g_on_l1[4];
                LocalStopTc tc_g(eog_g);
                eng_l1_on->reset();
                eng_l1_on->prefill(prompt.data(), T, 0);
                std::vector<int> g_eog;
                eng_l1_on->decode_greedy_constrained(g0_on, T, 16, g_eog, &tc_g);
                bool g_ok = (g_eog.size() == 5 && g_eog.back() == eog_g &&
                             std::equal(g_eog.begin(), g_eog.end(), g_on_l1.begin()));
                if (g_ok) eng_l1_on->step(eog_g, T + int(g_eog.size()));
                check_cond("MTP greedy stops cleanly at EOG with StopTokenConstraint", g_ok);

                const int eog_s = sg_on[5];
                LocalStopTc tc_s(eog_s);
                eng_l1_on->reset();
                eng_l1_on->prefill(prompt.data(), T, 0);
                std::vector<int> s_eog;
                eng_l1_on->decode_speculative_constrained(eng_l1_on->argmax(), T, 16, sp_l1, s_eog, &tc_s);
                bool s_ok = (s_eog.size() == 6 && s_eog.back() == eog_s &&
                             std::equal(s_eog.begin(), s_eog.end(), sg_on.begin()));
                if (s_ok) eng_l1_on->step(eog_s, T + int(s_eog.size()));
                check_cond("MTP speculative T=1.0 stops cleanly at EOG with StopTokenConstraint", s_ok);
            }

            // 9i: DRY inside MTP decode_speculative preserves cycles and breaks repeated continuation
            {
                check_cond("MTP engine reports has_speculative_dry()", eng_l1_on->has_speculative_dry());
                std::vector<int> rep_prompt;
                const size_t pat_n = std::min<size_t>(10, prompt.size());
                for (int r = 0; r < 3; ++r) {
                    rep_prompt.insert(rep_prompt.end(), prompt.begin(), prompt.begin() + pat_n);
                }
                const int Tr = int(rep_prompt.size());
                eng_l1_on->reset();
                eng_l1_on->prefill(rep_prompt.data(), Tr, 0);
                const int first_r = eng_l1_on->argmax();

                qv::SpecSamplingParams sp_dry;
                sp_dry.temperature = 1.0f;
                sp_dry.top_k = 20;
                sp_dry.top_p = 0.95f;
                sp_dry.min_p = 0.05f;
                sp_dry.seed = 314;

                std::vector<int> nodry_out, dry_out;
                eng_l1_on->decode_speculative(first_r, Tr, 10, sp_dry, nodry_out);

                sp_dry.dry.multiplier = 50.0f;
                sp_dry.dry.base = 2.0f;
                sp_dry.dry.allowed_length = 2;
                sp_dry.dry.penalty_last_n = 64;
                sp_dry.dry.history = rep_prompt;
                // Ensure the first suffix already repeats in history so DRY triggers on step 0+
                sp_dry.dry.history.push_back(prompt[0]);
                sp_dry.dry.history.push_back(prompt[1]);
                const int penalized_tok = prompt[2];

                eng_l1_on->reset();
                eng_l1_on->prefill(rep_prompt.data(), Tr, 0);
                qv::MtpStats dry_before, dry_after;
                eng_l1_on->mtp_stats(dry_before);
                eng_l1_on->decode_speculative(eng_l1_on->argmax(), Tr, 10, sp_dry, dry_out);
                eng_l1_on->mtp_stats(dry_after);
                eng_l1_on->step(dry_out.back(), Tr + int(dry_out.size()));
                std::vector<float> post_dry_lg;
                eng_l1_on->logits(post_dry_lg);
                check_cond("DRY inside MTP decode_speculative runs cycles & valid logits",
                           dry_out.size() == 10 &&
                           (dry_after.cycles - dry_before.cycles) > 0 &&
                           post_dry_lg.size() == size_t(dims.vocab));

                // Direct check of compute_dry_penalties suffix matching + breakers + penalty_last_n
                std::vector<int> h_dry{10, 20, 30, 99, 10, 20, 30, 77, 10, 20};
                std::vector<std::pair<int, float>> d_out;
                qv::compute_dry_penalties(h_dry.data(), h_dry.size(), 0.8f, 2.0f, 2, 16, {99}, d_out);
                std::sort(d_out.begin(), d_out.end());
                // Match against [10,20,30,77,10,20] gives tok 30 len=2 (-0.8); breaker 99 stops extending past 99
                const bool cdp_ok = (d_out.size() == 1 && d_out[0].first == 30 && std::abs(d_out[0].second + 0.8f) < 1e-6f);
                check_cond("compute_dry_penalties respects allowed_length and breaker_ids", cdp_ok);
                (void)nodry_out;
                (void)penalized_tok;
            }

            // 9j: EngineOptions::logit_ban_mask across Plain, Greedy MTP, and Speculative MTP
            {
                qv::EngineOptions o_ban = o_l1;
                const size_t words = (size_t(dims.vocab) + 31) / 32;
                o_ban.logit_ban_mask.assign(words, 0u);
                std::vector<int> banned_ids{g0_on};
                for (int k = 0; k < 4 && size_t(k) < g_on_l1.size(); ++k) banned_ids.push_back(g_on_l1[size_t(k)]);
                for (int bid : banned_ids) {
                    if (bid >= 0 && bid < dims.vocab) {
                        o_ban.logit_ban_mask[size_t(bid) >> 5] |= (1u << (bid & 31));
                    }
                }
                auto is_banned = [&](int tok) {
                    return std::find(banned_ids.begin(), banned_ids.end(), tok) != banned_ids.end();
                };

                set_env_var("QV_QWEN4_GRAPH", "1");
                set_env_var("QV_QWEN4_KV_L1_MIB", "8");
                auto eng_ban = qv::make_cuda_engine(mf, o_ban);
                set_env_var("QV_QWEN4_KV_L1_MIB", "");
                set_env_var("QV_QWEN4_GRAPH", "");

                // Plain prefill + argmax + logits check
                eng_ban->reset();
                eng_ban->prefill(prompt.data(), T, 0);
                std::vector<float> ban_lg;
                eng_ban->logits(ban_lg);
                bool mask_inf = true;
                for (int bid : banned_ids) {
                    if (!(ban_lg[size_t(bid)] < -1e30f)) mask_inf = false;
                }
                const int b0 = eng_ban->argmax();
                check_cond("logit_ban_mask masks prefill logits to -INF & blocks banned argmax",
                           mask_inf && !is_banned(b0));

                // Greedy MTP with CUDA Graph
                std::vector<int> bg_out;
                qv::MtpStats bm0, bm1;
                eng_ban->mtp_stats(bm0);
                eng_ban->decode_greedy(b0, T, 12, bg_out, false);
                eng_ban->mtp_stats(bm1);
                bool bg_ok = (bg_out.size() == 12 && (bm1.cycles - bm0.cycles) > 0);
                for (int tok : bg_out) if (is_banned(tok)) bg_ok = false;
                check_cond("logit_ban_mask blocks banned tokens in Greedy MTP (CUDA Graph)", bg_ok);

                // Speculative MTP T=1.0 + DRY with CUDA Graph
                eng_ban->reset();
                eng_ban->prefill(prompt.data(), T, 0);
                const int bs0 = eng_ban->argmax();
                qv::SpecSamplingParams sp_ban;
                sp_ban.temperature = 1.0f;
                sp_ban.top_k = 20;
                sp_ban.top_p = 0.95f;
                sp_ban.min_p = 0.05f;
                sp_ban.seed = 4242;
                sp_ban.dry.multiplier = 0.8f;
                sp_ban.dry.base = 1.75f;
                sp_ban.dry.allowed_length = 2;
                sp_ban.dry.penalty_last_n = 64;
                sp_ban.dry.history = prompt;
                std::vector<int> bs_out;
                eng_ban->mtp_stats(bm0);
                eng_ban->decode_speculative(bs0, T, 12, sp_ban, bs_out);
                eng_ban->mtp_stats(bm1);
                bool bs_ok = (bs_out.size() == 12 && (bm1.cycles - bm0.cycles) > 0);
                for (int tok : bs_out) if (is_banned(tok)) bs_ok = false;
                check_cond("logit_ban_mask blocks banned tokens in Speculative MTP + DRY", bs_ok);
            }
        }
    }

    // 9e: Direct kernel parity for split MoE GEMVs (incl. K=512), zero-stack parallel routing,
    // vectorized uint4 KV gather, and 32-bit RadixSort tie-breaking.
    {
        std::printf("Running Qwen4 MoE K=512 split & sparse vec gather parity suite\n");
        cudaStream_t stream = nullptr;
        if (cudaStreamCreate(&stream) != cudaSuccess) std::abort();

        std::mt19937 rng(2026);
        auto rand_vec = [&](size_t n, float amp) {
            std::uniform_real_distribution<float> dist(-amp, amp);
            std::vector<float> v(n);
            for (auto& x : v) x = dist(rng);
            return v;
        };
        auto upload_bytes = [](const void* p, size_t nbytes) -> void* {
            void* d = nullptr;
            if (cudaMalloc(&d, nbytes) != cudaSuccess) std::abort();
            if (cudaMemcpy(d, p, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) std::abort();
            return d;
        };
        struct PackedQ {
            qv::cuda::QMat mat{};
            uint32_t* d_q = nullptr;
            __half2* d_sm = nullptr;
        };
        auto make_qmat = [&](const std::vector<float>& vals, int rows, int cols, int bits = 3, int group = 64) {
            const int chunks = cols / 32;
            const int groups = cols / group;
            const float qmax_f = float((1 << bits) - 1);
            std::vector<uint32_t> q(size_t(rows) * chunks * bits, 0);
            std::vector<__half2> sm(size_t(rows) * groups);
            for (int r = 0; r < rows; ++r) {
                for (int g = 0; g < groups; ++g) {
                    const float* src = vals.data() + size_t(r) * cols + g * group;
                    float mn = src[0], mx = src[0];
                    for (int i = 1; i < group; ++i) { mn = std::min(mn, src[i]); mx = std::max(mx, src[i]); }
                    __half s16 = __float2half((mx - mn) / qmax_f);
                    __half m16 = __float2half(mn);
                    float sf = __half2float(s16);
                    if (sf <= 0.0f) { sf = 1.0f; s16 = __float2half(1.0f); }
                    const float mf = __half2float(m16);
                    sm[size_t(r) * groups + g] = __halves2half2(s16, m16);
                    for (int i = 0; i < group; ++i) {
                        const int k = g * group + i;
                        const int c = k >> 5;
                        const int idx = k & 31;
                        int qv = std::clamp(int(std::lround((src[i] - mf) / sf)), 0, (1 << bits) - 1);
                        uint32_t* w = q.data() + (size_t(r) * chunks + c) * bits;
                        if (bits == 3) {
                            w[idx & 1] |= uint32_t(qv & 3) << (2 * (idx >> 1));
                            w[2] |= uint32_t((qv >> 2) & 1) << idx;
                        } else if (bits == 4) {
                            w[idx & 3] |= uint32_t(qv & 15) << (4 * (idx >> 2));
                        }
                    }
                }
            }
            PackedQ out{};
            out.d_q = static_cast<uint32_t*>(upload_bytes(q.data(), q.size() * sizeof(uint32_t)));
            out.d_sm = static_cast<__half2*>(upload_bytes(sm.data(), sm.size() * sizeof(__half2)));
            out.mat = {out.d_q, out.d_sm, rows, cols, bits, group == 128 ? 7 : 6, nullptr, nullptr, 0.f, 0.f};
            return out;
        };

        // 1) MoE K=512, inter=512, experts=16, topk=4 (single & pair, normalize_topk true & false)
        {
            constexpr int H = 512, I = 512, E = 16, K = 4, SW = 512;
            auto gu_pq = make_qmat(rand_vec(size_t(E) * 2 * I * H, 0.1f), E * 2 * I, H, 3);
            gu_pq.mat.N = 2 * I;
            auto dn_pq = make_qmat(rand_vec(size_t(E) * H * I, 0.1f), E * H, I, 3);
            dn_pq.mat.N = H;
            auto sg_pq = make_qmat(rand_vec(size_t(SW) * H, 0.1f), SW, H, 3);
            auto su_pq = make_qmat(rand_vec(size_t(SW) * H, 0.1f), SW, H, 3);
            auto sd_pq = make_qmat(rand_vec(size_t(H) * SW, 0.1f), H, SW, 3);

            auto r_w = rand_vec(size_t(E) * H, 0.25f);
            // Force exact tie between expert 1 and expert 5 weights to check deterministic tie-break
            for (int i = 0; i < H; ++i) r_w[5 * H + i] = r_w[1 * H + i];
            auto sg_w = rand_vec(H, 0.25f);
            float* d_router = static_cast<float*>(upload_bytes(r_w.data(), r_w.size() * sizeof(float)));
            float* d_sgate = static_cast<float*>(upload_bytes(sg_w.data(), sg_w.size() * sizeof(float)));

            qv::cuda::Qwen4MoeWeights mw{d_router, d_sgate, gu_pq.mat, dn_pq.mat, sg_pq.mat, su_pq.mat, sd_pq.mat};
            auto in_h = rand_vec(2 * H, 0.5f);
            float *d_in = static_cast<float*>(upload_bytes(in_h.data(), in_h.size() * sizeof(float)));
            float *d_out_ref = nullptr, *d_out_gpu = nullptr;
            cudaMalloc(&d_out_ref, size_t(2) * H * sizeof(float));
            cudaMalloc(&d_out_gpu, size_t(2) * H * sizeof(float));

            const int ew = std::max(I, SW);
            qv::cuda::Qwen4MoeScratch sc{};
            cudaMalloc(&sc.logits, size_t(2) * (E + 1) * sizeof(float));
            cudaMalloc(&sc.gate_up, size_t(4) * ew * sizeof(float));
            cudaMalloc(&sc.activated, size_t(2) * ew * sizeof(float));
            cudaMalloc(&sc.down, size_t(2) * H * sizeof(float));
            cudaMalloc(&sc.input_sums, size_t(2) * (H / 32) * sizeof(float));
            cudaMalloc(&sc.act_sums, size_t(2) * (ew / 32) * sizeof(float));

            const int MT = 2 * K;
            qv::cuda::Qwen4MoeGpuRoute gpu{};
            gpu.max_tasks = MT;
            cudaMalloc(&gpu.task_exp, MT * sizeof(int));
            cudaMalloc(&gpu.task_mode, MT * sizeof(int));
            cudaMalloc(&gpu.pair_tasks, K * sizeof(int));
            cudaMalloc(&gpu.single_tasks, MT * sizeof(int));
            cudaMalloc(&gpu.task_w0, MT * sizeof(float));
            cudaMalloc(&gpu.task_w1, MT * sizeof(float));
            cudaMalloc(&gpu.shared_scale, 2 * sizeof(float));
            cudaMalloc(&gpu.gu0, size_t(MT) * 2 * I * sizeof(float));
            cudaMalloc(&gpu.gu1, size_t(MT) * 2 * I * sizeof(float));
            cudaMalloc(&gpu.act0, size_t(MT) * I * sizeof(float));
            cudaMalloc(&gpu.act1, size_t(MT) * I * sizeof(float));
            cudaMalloc(&gpu.as0, size_t(MT) * (I / 32) * sizeof(float));
            cudaMalloc(&gpu.as1, size_t(MT) * (I / 32) * sizeof(float));
            cudaMalloc(&gpu.dn0, size_t(MT) * H * sizeof(float));
            cudaMalloc(&gpu.dn1, size_t(MT) * H * sizeof(float));
            cudaMalloc(&gpu.shared_dn, size_t(2) * H * sizeof(float));

            std::vector<float> hlog1(E + 1), hlog2(2 * (E + 1)), out_ref_h(2 * H), out_gpu_h(2 * H);
            std::vector<qv::cuda::Qwen4ExpertRoute> rt0(K), rt1(K);
            for (bool norm_topk : {true, false}) {
                sc.gpu = nullptr;
                qv::cuda::qwen4_moe(mw, sc, d_in, d_out_ref, hlog1, rt0, norm_topk, stream);
                sc.gpu = &gpu;
                qv::cuda::qwen4_moe(mw, sc, d_in, d_out_gpu, hlog1, rt0, norm_topk, stream);
                cudaStreamSynchronize(stream);
                cudaMemcpy(out_ref_h.data(), d_out_ref, size_t(H) * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(out_gpu_h.data(), d_out_gpu, size_t(H) * sizeof(float), cudaMemcpyDeviceToHost);
                double diff_s = 0.0;
                for (int i = 0; i < H; ++i) diff_s = std::max(diff_s, std::abs(double(out_ref_h[i]) - double(out_gpu_h[i])));
                check_cond(norm_topk ? "MoE single K=512 parity (norm)" : "MoE single K=512 parity (full)", diff_s <= 1e-4);

                sc.gpu = nullptr;
                qv::cuda::qwen4_moe_pair(mw, sc, d_in, d_out_ref, hlog2, rt0, rt1, norm_topk, stream);
                sc.gpu = &gpu;
                qv::cuda::qwen4_moe_pair(mw, sc, d_in, d_out_gpu, hlog2, rt0, rt1, norm_topk, stream);
                cudaStreamSynchronize(stream);
                cudaMemcpy(out_ref_h.data(), d_out_ref, size_t(2) * H * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(out_gpu_h.data(), d_out_gpu, size_t(2) * H * sizeof(float), cudaMemcpyDeviceToHost);
                double diff_p = 0.0;
                for (int i = 0; i < 2 * H; ++i) diff_p = std::max(diff_p, std::abs(double(out_ref_h[i]) - double(out_gpu_h[i])));
                check_cond(norm_topk ? "MoE pair K=512 parity (norm)" : "MoE pair K=512 parity (full)", diff_p <= 1e-4);
            }

            cudaFree(gu_pq.d_q); cudaFree(gu_pq.d_sm); cudaFree(dn_pq.d_q); cudaFree(dn_pq.d_sm);
            cudaFree(sg_pq.d_q); cudaFree(sg_pq.d_sm); cudaFree(su_pq.d_q); cudaFree(su_pq.d_sm);
            cudaFree(sd_pq.d_q); cudaFree(sd_pq.d_sm); cudaFree(d_router); cudaFree(d_sgate);
            cudaFree(d_in); cudaFree(d_out_ref); cudaFree(d_out_gpu);
            cudaFree(sc.logits); cudaFree(sc.gate_up); cudaFree(sc.activated); cudaFree(sc.down);
            cudaFree(sc.input_sums); cudaFree(sc.act_sums);
            cudaFree(gpu.task_exp); cudaFree(gpu.task_mode); cudaFree(gpu.pair_tasks); cudaFree(gpu.single_tasks);
            cudaFree(gpu.task_w0); cudaFree(gpu.task_w1); cudaFree(gpu.shared_scale);
            cudaFree(gpu.gu0); cudaFree(gpu.gu1); cudaFree(gpu.act0); cudaFree(gpu.act1);
            cudaFree(gpu.as0); cudaFree(gpu.as1); cudaFree(gpu.dn0); cudaFree(gpu.dn1); cudaFree(gpu.shared_dn);
        }

        // 2) Sparse attention kv_width=512 (vec uint4 int8_4 gather) + Split-K Flash-Decoding (count > 64) + RadixSort(32,64)
        {
            constexpr int H = 512, HEADS = 8, KVH = 4, HD = 128, KV_W = KVH * HD; // 512
            constexpr int IH = 4, ID = 128, GRP = 4, BUD = 256, CAP = 320;
            const int MAX_G = CAP / GRP;
            const int SEL_N = BUD + GRP - 1;
            const qv::cuda::Qwen4SparseConfig spc{HEADS, KVH, HD, IH, ID, GRP, BUD, 64, 10000.f, 1e-6f};

            auto q_pq = make_qmat(rand_vec(size_t(HEADS * 2 * HD) * H, 0.1f), HEADS * 2 * HD, H, 3);
            auto k_pq = make_qmat(rand_vec(size_t(KV_W) * H, 0.1f), KV_W, H, 3);
            auto v_pq = make_qmat(rand_vec(size_t(KV_W) * H, 0.1f), KV_W, H, 3);
            auto iqk_pq = make_qmat(rand_vec(size_t((IH + 1) * ID) * H, 0.1f), (IH + 1) * ID, H, 3);
            auto out_pq = make_qmat(rand_vec(size_t(H) * (HEADS * HD), 0.1f), H, HEADS * HD, 3);
            std::vector<float> ones_hd(HD, 1.0f), ones_id(ID, 1.0f);
            float* d_qs = static_cast<float*>(upload_bytes(ones_hd.data(), HD * sizeof(float)));
            float* d_ks = static_cast<float*>(upload_bytes(ones_hd.data(), HD * sizeof(float)));
            float* d_iqs = static_cast<float*>(upload_bytes(ones_id.data(), ID * sizeof(float)));
            float* d_iks = static_cast<float*>(upload_bytes(ones_id.data(), ID * sizeof(float)));
            const qv::cuda::Qwen4SparseWeights spw{q_pq.mat, k_pq.mat, v_pq.mat, iqk_pq.mat, out_pq.mat, d_qs, d_ks, d_iqs, d_iks};

            const size_t k_row_b = qv::cuda::qwen4_kv_row_bytes(KV_W, qv::cuda::Qwen4KvFmt::Int8);
            const size_t v_row_b = qv::cuda::qwen4_kv_row_bytes(KV_W, qv::cuda::Qwen4KvFmt::Int4);
            auto alloc_sp_state = [&]() {
                qv::cuda::Qwen4SparseState st{};
                cudaMalloc(&st.k, size_t(CAP) * k_row_b);
                cudaMalloc(&st.v, size_t(CAP) * v_row_b);
                cudaMalloc(&st.index_keys, size_t(MAX_G) * ID * sizeof(__half));
                cudaMalloc(&st.index_sum, size_t(ID) * sizeof(float));
                cudaMemset(st.index_keys, 0, size_t(MAX_G) * ID * sizeof(__half));
                cudaMemset(st.index_sum, 0, size_t(ID) * sizeof(float));
                st.capacity = CAP;
                st.k_fmt = qv::cuda::Qwen4KvFmt::Int8;
                st.v_fmt = qv::cuda::Qwen4KvFmt::Int4;
                return st;
            };
            auto st_ref = alloc_sp_state();
            auto st_pair = alloc_sp_state();
            auto st_pair_null = alloc_sp_state();

            auto alloc_sp_scratch = [&](int tok_m) {
                qv::cuda::Qwen4SparseScratch t{};
                cudaMalloc(&t.q, size_t(tok_m) * HEADS * 2 * HD * sizeof(float));
                cudaMalloc(&t.k, size_t(tok_m) * KV_W * sizeof(float));
                cudaMalloc(&t.v, size_t(tok_m) * KV_W * sizeof(float));
                cudaMalloc(&t.index_qk, size_t(tok_m) * (IH + 1) * ID * sizeof(float));
                cudaMalloc(&t.q_norm, size_t(tok_m) * HEADS * HD * sizeof(float));
                cudaMalloc(&t.index_q_norm, size_t(IH) * ID * sizeof(float));
                cudaMalloc(&t.selected, size_t(SEL_N) * sizeof(int));
                cudaMalloc(&t.logits, size_t(HEADS) * SEL_N * sizeof(float));
                cudaMalloc(&t.mixed, size_t(tok_m) * HEADS * HD * sizeof(float));
                cudaMalloc(&t.sums, size_t(tok_m) * (std::max(H, HEADS * HD) / 32) * sizeof(float));
                t.gathered_capacity = 2 * SEL_N;
                cudaMalloc(&t.gathered_k, size_t(t.gathered_capacity) * KV_W * sizeof(__half));
                cudaMalloc(&t.gathered_v, size_t(t.gathered_capacity) * KV_W * sizeof(__half));
                cudaMalloc(&t.group_ranks, size_t(MAX_G) * sizeof(uint64_t));
                cudaMalloc(&t.sorted_group_ranks, size_t(MAX_G) * sizeof(uint64_t));
                t.sort_workspace_bytes = qv::cuda::qwen4_sparse_sort_workspace_size(MAX_G);
                cudaMalloc(&t.sort_workspace, t.sort_workspace_bytes);
                t.max_groups = MAX_G;
                cudaMalloc(&t.group_slot, size_t(MAX_G) * sizeof(int));
                cudaMemset(t.group_slot, 0xff, size_t(MAX_G) * sizeof(int));
                cudaMalloc(&t.t1_gather_idx, size_t(SEL_N) * sizeof(int));
                cudaMalloc(&t.miss_src_ids, size_t(SEL_N) * sizeof(int));
                cudaMalloc(&t.miss_dst_ids, size_t(SEL_N) * sizeof(int));
                cudaMalloc(&t.miss_count, sizeof(int));
                cudaMalloc(&t.l1_stats, 2 * sizeof(unsigned long long));
                cudaMemset(t.l1_stats, 0, 2 * sizeof(unsigned long long));
                t.flash_max_splits = 16;
                cudaMalloc(&t.flash_o, size_t(HEADS) * t.flash_max_splits * HD * sizeof(float));
                cudaMalloc(&t.flash_m, size_t(HEADS) * t.flash_max_splits * sizeof(float));
                cudaMalloc(&t.flash_l, size_t(HEADS) * t.flash_max_splits * sizeof(float));
                return t;
            };
            auto sc1 = alloc_sp_scratch(1);
            auto sc2 = alloc_sp_scratch(2);

            auto in_all = rand_vec(size_t(266) * H, 0.4f);
            float* d_in_all = static_cast<float*>(upload_bytes(in_all.data(), in_all.size() * sizeof(float)));
            float *d_out1 = nullptr, *d_out2 = nullptr, *d_snap = nullptr;
            cudaMalloc(&d_out1, size_t(2) * H * sizeof(float));
            cudaMalloc(&d_out2, size_t(2) * H * sizeof(float));
            cudaMalloc(&d_snap, size_t(ID) * sizeof(float));

            // Populate 66 groups (> keep=64, count=257..258 -> splits=5), then compare non-flash single vs flash pair
            for (int p = 0; p < 264; ++p) {
                qv::cuda::qwen4_sparse_attention(spc, spw, st_ref, sc1, d_in_all + size_t(p) * H, d_out1, p, stream, true);
                qv::cuda::qwen4_sparse_attention(spc, spw, st_pair, sc1, d_in_all + size_t(p) * H, d_out2, p, stream, true);
            }
            cudaMemcpyAsync(st_pair_null.k, st_pair.k, size_t(CAP) * k_row_b, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(st_pair_null.v, st_pair.v, size_t(CAP) * v_row_b, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(st_pair_null.index_keys, st_pair.index_keys, size_t(MAX_G) * ID * sizeof(__half), cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(st_pair_null.index_sum, st_pair.index_sum, size_t(ID) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            float* saved_flash_o = sc1.flash_o;
            sc1.flash_o = nullptr; // force 2-pass reference for st_ref
            qv::cuda::qwen4_sparse_attention(spc, spw, st_ref, sc1, d_in_all + size_t(264) * H, d_out1, 264, stream);
            qv::cuda::qwen4_sparse_attention(spc, spw, st_ref, sc1, d_in_all + size_t(265) * H, d_out1 + H, 265, stream);
            sc1.flash_o = saved_flash_o; // enable Split-K Flash-Decoding (splits=5) for st_pair
            qv::cuda::qwen4_sparse_attention_pair(spc, spw, st_pair, sc1, sc2, d_in_all + size_t(264) * H, d_out2, d_snap, 264, stream);
            cudaStreamSynchronize(stream);

            std::vector<float> sp_ref_h(2 * H), sp_pair_h(2 * H), sp_null_h(2 * H);
            cudaMemcpy(sp_ref_h.data(), d_out1, size_t(2) * H * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(sp_pair_h.data(), d_out2, size_t(2) * H * sizeof(float), cudaMemcpyDeviceToHost);
            auto sc2_null = sc2;
            sc2_null.index_q_norm = nullptr;
            sc2_null.group_ranks = nullptr;
            qv::cuda::qwen4_sparse_attention_pair(spc, spw, st_pair_null, sc1, sc2_null, d_in_all + size_t(264) * H, d_out1, d_snap, 264, stream);
            cudaStreamSynchronize(stream);
            cudaMemcpy(sp_null_h.data(), d_out1, size_t(2) * H * sizeof(float), cudaMemcpyDeviceToHost);
            double sp_diff = 0.0, sp_pair_score_diff = 0.0;
            for (int i = 0; i < 2 * H; ++i) {
                sp_diff = std::max(sp_diff, std::abs(double(sp_ref_h[i]) - double(sp_pair_h[i])));
                sp_pair_score_diff = std::max(sp_pair_score_diff, std::abs(double(sp_pair_h[i]) - double(sp_null_h[i])));
            }
            std::printf("    Sparse Flash(splits=5) vs 2-pass max_diff=%.3e, score_groups_pair diff=%.3e\n",
                        sp_diff, sp_pair_score_diff);
            check_cond("Sparse pair kv_width=512 int8_4 vec gather & Flash parity", sp_diff <= 1e-4);
            check_cond("Sparse score_groups_pair bit-exact == score_groups", sp_pair_score_diff == 0.0);

            // Explicit tied-score test: zero out index_keys so all groups score 0.0f -> must pick groups 0..63 (0..255)
            cudaMemsetAsync(st_ref.index_keys, 0, size_t(MAX_G) * ID * sizeof(__half), stream);
            qv::cuda::qwen4_sparse_attention(spc, spw, st_ref, sc1, d_in_all + size_t(264) * H, d_out1, 264, stream);
            cudaStreamSynchronize(stream);
            std::vector<int> sel_h(BUD);
            cudaMemcpy(sel_h.data(), sc1.selected, size_t(BUD) * sizeof(int), cudaMemcpyDeviceToHost);
            bool tie_ok = true;
            for (int i = 0; i < BUD; ++i) {
                if (sel_h[i] != i) tie_ok = false;
            }
            auto free_sp_state = [](qv::cuda::Qwen4SparseState& st) {
                cudaFree(st.k); cudaFree(st.v); cudaFree(st.index_keys); cudaFree(st.index_sum);
            };
            check_cond("Sparse RadixSort(32,64) tied-score ascending group order", tie_ok);

            // Direct VRAM KV L1 cache parity (eviction + hit reuse + pair + write-invalidation rollback + seq)
            {
                constexpr int L1_CAP = 68; // keeps > BUD/GRP=64 while forcing Clock evictions when groups=66..70
                auto st_l1 = alloc_sp_state();
                st_l1.l1_cap_groups = L1_CAP;
                st_l1.l1_max_groups = MAX_G;
                cudaMalloc(&st_l1.l1_k, (size_t(L1_CAP) * GRP + GRP - 1) * KV_W * sizeof(__half));
                cudaMalloc(&st_l1.l1_v, (size_t(L1_CAP) * GRP + GRP - 1) * KV_W * sizeof(__half));
                cudaMalloc(&st_l1.l1_group_slot, size_t(MAX_G) * sizeof(int));
                cudaMalloc(&st_l1.l1_slot_group, size_t(L1_CAP) * sizeof(int));
                cudaMalloc(&st_l1.l1_slot_stamp, size_t(L1_CAP) * sizeof(uint32_t));
                cudaMalloc(&st_l1.l1_meta, 2 * sizeof(uint32_t));
                qv::cuda::qwen4_sparse_invalidate_l1(st_l1, stream);

                // Sync st_ref and st_l1 to identical prefix [0..264)
                for (int p = 0; p < 264; ++p) {
                    qv::cuda::qwen4_sparse_attention(spc, spw, st_ref, sc1, d_in_all + size_t(p) * H, d_out1, p, stream, true);
                    qv::cuda::qwen4_sparse_attention(spc, spw, st_l1, sc1, d_in_all + size_t(p) * H, d_out2, p, stream, true);
                }
                cudaMemsetAsync(sc1.l1_stats, 0, 2 * sizeof(unsigned long long), stream);

                // Single-token multi-step (forces evictions across 264..269)
                double l1_single_diff = 0.0;
                for (int p = 264; p < 270; ++p) {
                    const int slot_i = p % 266;
                    qv::cuda::qwen4_sparse_attention(spc, spw, st_ref, sc1, d_in_all + size_t(slot_i) * H, d_out1, p, stream);
                    qv::cuda::qwen4_sparse_attention(spc, spw, st_l1, sc1, d_in_all + size_t(slot_i) * H, d_out2, p, stream);
                    cudaStreamSynchronize(stream);
                    std::vector<float> o1(H), o2(H);
                    cudaMemcpy(o1.data(), d_out1, size_t(H) * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(o2.data(), d_out2, size_t(H) * sizeof(float), cudaMemcpyDeviceToHost);
                    for (int i = 0; i < H; ++i) l1_single_diff = std::max(l1_single_diff, std::abs(double(o1[i]) - double(o2[i])));
                }
                unsigned long long h_l1_st[2] = {0, 0};
                cudaMemcpy(h_l1_st, sc1.l1_stats, sizeof(h_l1_st), cudaMemcpyDeviceToHost);
                std::printf("    Sparse KV L1 single(264..269) max_diff=%.3e hits=%llu misses=%llu\n",
                            l1_single_diff, h_l1_st[0], h_l1_st[1]);
                check_cond("Sparse KV L1 single-token bit-exact & hits > 0", l1_single_diff == 0.0 && h_l1_st[0] > 0);

                // Paired T=2 (pos 270, 272) + rollback overwrite at pos 271 (write-invalidation) + explicit invalidate_l1
                double l1_pair_diff = 0.0;
                for (int p0 : {270, 272}) {
                    qv::cuda::qwen4_sparse_attention_pair(spc, spw, st_ref, sc1, sc2, d_in_all + size_t(p0 - 264) * H, d_out1, d_snap, p0, stream);
                    qv::cuda::qwen4_sparse_attention_pair(spc, spw, st_l1, sc1, sc2, d_in_all + size_t(p0 - 264) * H, d_out2, d_snap, p0, stream);
                    cudaStreamSynchronize(stream);
                    std::vector<float> o1(2 * H), o2(2 * H);
                    cudaMemcpy(o1.data(), d_out1, size_t(2 * H) * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(o2.data(), d_out2, size_t(2 * H) * sizeof(float), cudaMemcpyDeviceToHost);
                    for (int i = 0; i < 2 * H; ++i) l1_pair_diff = std::max(l1_pair_diff, std::abs(double(o1[i]) - double(o2[i])));
                }
                // Rollback to pos 272 and overwrite 272..273 with different vectors -> tests store_kv write-invalidation
                qv::cuda::qwen4_sparse_attention_pair(spc, spw, st_ref, sc1, sc2, d_in_all + size_t(10) * H, d_out1, d_snap, 272, stream);
                qv::cuda::qwen4_sparse_attention_pair(spc, spw, st_l1, sc1, sc2, d_in_all + size_t(10) * H, d_out2, d_snap, 272, stream);
                qv::cuda::qwen4_sparse_invalidate_l1(st_l1, stream);
                qv::cuda::qwen4_sparse_attention_pair(spc, spw, st_ref, sc1, sc2, d_in_all + size_t(12) * H, d_out1, d_snap, 274, stream);
                qv::cuda::qwen4_sparse_attention_pair(spc, spw, st_l1, sc1, sc2, d_in_all + size_t(12) * H, d_out2, d_snap, 274, stream);
                cudaStreamSynchronize(stream);
                {
                    std::vector<float> o1(2 * H), o2(2 * H);
                    cudaMemcpy(o1.data(), d_out1, size_t(2 * H) * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(o2.data(), d_out2, size_t(2 * H) * sizeof(float), cudaMemcpyDeviceToHost);
                    for (int i = 0; i < 2 * H; ++i) l1_pair_diff = std::max(l1_pair_diff, std::abs(double(o1[i]) - double(o2[i])));
                }
                std::printf("    Sparse KV L1 pair+rollback+invalidate max_diff=%.3e\n", l1_pair_diff);
                check_cond("Sparse KV L1 pair + write-invalidation rollback bit-exact", l1_pair_diff == 0.0);

                // Prefill seq (T=8 at pos0=276, groups > keep, so L1 lookup + seq store write-invalidation active)
                constexpr int T_SEQ = 8;
                qv::cuda::LinearPrefill lp;
                lp.init(stream, 4u << 20);
                qv::cuda::Qwen4SparseSeqScratch seq_sc{};
                cudaMalloc(&seq_sc.q, size_t(T_SEQ) * 2 * HEADS * HD * sizeof(float));
                cudaMalloc(&seq_sc.k, size_t(T_SEQ) * KV_W * sizeof(float));
                cudaMalloc(&seq_sc.v, size_t(T_SEQ) * KV_W * sizeof(float));
                cudaMalloc(&seq_sc.index_qk, size_t(T_SEQ) * (IH + 1) * ID * sizeof(float));
                cudaMalloc(&seq_sc.q_norm, size_t(T_SEQ) * HEADS * HD * sizeof(float));
                cudaMalloc(&seq_sc.mixed_h, size_t(T_SEQ) * HEADS * HD * sizeof(__half));
                std::vector<__half> in_seq_h(size_t(T_SEQ) * H);
                for (size_t i = 0; i < in_seq_h.size(); ++i) in_seq_h[i] = __float2half(in_all[i]);
                __half* d_in_seq_h = static_cast<__half*>(upload_bytes(in_seq_h.data(), in_seq_h.size() * sizeof(__half)));
                float *d_seq_out1 = nullptr, *d_seq_out2 = nullptr;
                cudaMalloc(&d_seq_out1, size_t(T_SEQ) * H * sizeof(float));
                cudaMalloc(&d_seq_out2, size_t(T_SEQ) * H * sizeof(float));
                qv::cuda::qwen4_sparse_attention_seq(lp, spc, spw, st_ref, sc1, seq_sc, d_in_seq_h, d_seq_out1, 276, T_SEQ, stream);
                qv::cuda::qwen4_sparse_attention_seq(lp, spc, spw, st_l1, sc1, seq_sc, d_in_seq_h, d_seq_out2, 276, T_SEQ, stream);
                cudaStreamSynchronize(stream);
                std::vector<float> so1(size_t(T_SEQ) * H), so2(size_t(T_SEQ) * H);
                cudaMemcpy(so1.data(), d_seq_out1, size_t(T_SEQ) * H * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(so2.data(), d_seq_out2, size_t(T_SEQ) * H * sizeof(float), cudaMemcpyDeviceToHost);
                double l1_seq_diff = 0.0;
                for (size_t i = 0; i < so1.size(); ++i) l1_seq_diff = std::max(l1_seq_diff, std::abs(double(so1[i]) - double(so2[i])));
                std::printf("    Sparse KV L1 seq(T=8) max_diff=%.3e\n", l1_seq_diff);
                check_cond("Sparse KV L1 seq prefill bit-exact", l1_seq_diff == 0.0);

                cudaFree(seq_sc.q); cudaFree(seq_sc.k); cudaFree(seq_sc.v);
                cudaFree(seq_sc.index_qk); cudaFree(seq_sc.q_norm); cudaFree(seq_sc.mixed_h);
                cudaFree(d_in_seq_h); cudaFree(d_seq_out1); cudaFree(d_seq_out2);
                cudaFree(st_l1.l1_k); cudaFree(st_l1.l1_v); cudaFree(st_l1.l1_group_slot);
                cudaFree(st_l1.l1_slot_group); cudaFree(st_l1.l1_slot_stamp); cudaFree(st_l1.l1_meta);
                free_sp_state(st_l1);
            }

            auto free_sp_scratch = [](qv::cuda::Qwen4SparseScratch& t) {
                cudaFree(t.q); cudaFree(t.k); cudaFree(t.v); cudaFree(t.index_qk);
                cudaFree(t.q_norm); cudaFree(t.index_q_norm); cudaFree(t.selected);
                cudaFree(t.logits); cudaFree(t.mixed); cudaFree(t.sums);
                cudaFree(t.gathered_k); cudaFree(t.gathered_v); cudaFree(t.group_ranks);
                cudaFree(t.sorted_group_ranks); cudaFree(t.sort_workspace);
                cudaFree(t.group_slot); cudaFree(t.t1_gather_idx); cudaFree(t.miss_src_ids); cudaFree(t.miss_dst_ids); cudaFree(t.miss_count);
                cudaFree(t.l1_stats);
                cudaFree(t.flash_o); cudaFree(t.flash_m); cudaFree(t.flash_l);
            };
            free_sp_state(st_ref); free_sp_state(st_pair); free_sp_state(st_pair_null);
            free_sp_scratch(sc1); free_sp_scratch(sc2);
            cudaFree(q_pq.d_q); cudaFree(q_pq.d_sm); cudaFree(k_pq.d_q); cudaFree(k_pq.d_sm);
            cudaFree(v_pq.d_q); cudaFree(v_pq.d_sm); cudaFree(iqk_pq.d_q); cudaFree(iqk_pq.d_sm);
            cudaFree(out_pq.d_q); cudaFree(out_pq.d_sm); cudaFree(d_qs); cudaFree(d_ks); cudaFree(d_iqs); cudaFree(d_iks);
            cudaFree(d_in_all); cudaFree(d_out1); cudaFree(d_out2); cudaFree(d_snap);
        }

        // 3) Direct gemv_q_pair bit-exact check for K in {64, 128, 256, 512}
        for (int K : {64, 128, 256, 512}) {
            for (int bits : {3, 4}) {
                constexpr int N = 71; // non-multiple-of-4 rows to test tail bounds
                auto pq = make_qmat(rand_vec(size_t(N) * K, 0.2f), N, K, bits, 64);
                auto xh = rand_vec(2 * K, 0.5f);
                float* d_x = static_cast<float*>(upload_bytes(xh.data(), xh.size() * sizeof(float)));
                float *d_s = nullptr, *d_yr = nullptr, *d_yp = nullptr;
                cudaMalloc(&d_s, 2 * size_t(K / 32) * sizeof(float));
                cudaMalloc(&d_yr, 2 * size_t(N) * sizeof(float));
                cudaMalloc(&d_yp, 2 * size_t(N) * sizeof(float));
                qv::cuda::xsum32(d_x, d_s, 2 * K, stream);
                qv::cuda::gemv_q(pq.mat, d_x, d_s, d_yr, nullptr, stream);
                qv::cuda::gemv_q(pq.mat, d_x + K, d_s + K / 32, d_yr + N, nullptr, stream);
                qv::cuda::gemv_q_pair(pq.mat, d_x, d_s, d_yp, d_x + K, d_s + K / 32, d_yp + N, stream);
                cudaStreamSynchronize(stream);
                std::vector<float> hr(2 * N), hp(2 * N);
                cudaMemcpy(hr.data(), d_yr, 2 * size_t(N) * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hp.data(), d_yp, 2 * size_t(N) * sizeof(float), cudaMemcpyDeviceToHost);
                double diff = 0.0;
                for (int i = 0; i < 2 * N; ++i) diff = std::max(diff, std::abs(double(hr[i]) - double(hp[i])));
                char msg[96];
                std::snprintf(msg, sizeof(msg), "gemv_q_pair K=%d b%d bit-exact == gemv_q", K, bits);
                check_cond(msg, diff == 0.0);
                cudaFree(pq.d_q); cudaFree(pq.d_sm); cudaFree(d_x); cudaFree(d_s); cudaFree(d_yr); cudaFree(d_yp);
            }
        }

        // 4) Tall-skinny {1, 8} gemv_q_pair (N=64, K=4096) & gemv_q_pair_dual (K=2048) bit-exact == gemv_q
        {
            constexpr int N = 64, K = 4096;
            for (int bits : {3, 4}) {
                auto pq = make_qmat(rand_vec(size_t(N) * K, 0.2f), N, K, bits, 64);
                auto xh = rand_vec(2 * K, 0.5f);
                float* d_x = static_cast<float*>(upload_bytes(xh.data(), xh.size() * sizeof(float)));
                float *d_s = nullptr, *d_yr = nullptr, *d_yp = nullptr;
                cudaMalloc(&d_s, 2 * size_t(K / 32) * sizeof(float));
                cudaMalloc(&d_yr, 2 * size_t(N) * sizeof(float));
                cudaMalloc(&d_yp, 2 * size_t(N) * sizeof(float));
                qv::cuda::xsum32(d_x, d_s, 2 * K, stream);
                qv::cuda::gemv_q(pq.mat, d_x, d_s, d_yr, nullptr, stream);
                qv::cuda::gemv_q(pq.mat, d_x + K, d_s + K / 32, d_yr + N, nullptr, stream);
                qv::cuda::gemv_q_pair(pq.mat, d_x, d_s, d_yp, d_x + K, d_s + K / 32, d_yp + N, stream);
                cudaStreamSynchronize(stream);
                std::vector<float> hr(2 * N), hp(2 * N);
                cudaMemcpy(hr.data(), d_yr, 2 * size_t(N) * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hp.data(), d_yp, 2 * size_t(N) * sizeof(float), cudaMemcpyDeviceToHost);
                double diff = 0.0;
                for (int i = 0; i < 2 * N; ++i) diff = std::max(diff, std::abs(double(hr[i]) - double(hp[i])));
                char msg[96];
                std::snprintf(msg, sizeof(msg), "gemv_q_pair {1,8} N=%d K=%d b%d bit-exact == gemv_q", N, K, bits);
                check_cond(msg, diff == 0.0);
                cudaFree(pq.d_q); cudaFree(pq.d_sm); cudaFree(d_x); cudaFree(d_s); cudaFree(d_yr); cudaFree(d_yp);
            }
        }
        {
            constexpr int N0 = 512, N1 = 256, K = 2048;
            for (int bits : {3, 4}) {
                auto pq0 = make_qmat(rand_vec(size_t(N0) * K, 0.2f), N0, K, bits, 64);
                auto pq1 = make_qmat(rand_vec(size_t(N1) * K, 0.2f), N1, K, bits, 64);
                auto xh = rand_vec(2 * K, 0.5f);
                float* d_x = static_cast<float*>(upload_bytes(xh.data(), xh.size() * sizeof(float)));
                float *d_s = nullptr, *d_yr0 = nullptr, *d_yr1 = nullptr, *d_yp0 = nullptr, *d_yp1 = nullptr;
                cudaMalloc(&d_s, 2 * size_t(K / 32) * sizeof(float));
                cudaMalloc(&d_yr0, 2 * size_t(N0) * sizeof(float));
                cudaMalloc(&d_yr1, 2 * size_t(N1) * sizeof(float));
                cudaMalloc(&d_yp0, 2 * size_t(N0) * sizeof(float));
                cudaMalloc(&d_yp1, 2 * size_t(N1) * sizeof(float));
                qv::cuda::xsum32(d_x, d_s, 2 * K, stream);
                qv::cuda::gemv_q(pq0.mat, d_x, d_s, d_yr0, nullptr, stream);
                qv::cuda::gemv_q(pq0.mat, d_x + K, d_s + K / 32, d_yr0 + N0, nullptr, stream);
                qv::cuda::gemv_q(pq1.mat, d_x, d_s, d_yr1, nullptr, stream);
                qv::cuda::gemv_q(pq1.mat, d_x + K, d_s + K / 32, d_yr1 + N1, nullptr, stream);
                qv::cuda::gemv_q_pair_dual(pq0.mat, pq1.mat, d_x, d_s, d_yp0, d_yp1,
                                           d_x + K, d_s + K / 32, d_yp0 + N0, d_yp1 + N1, stream);
                cudaStreamSynchronize(stream);
                std::vector<float> hr0(2 * N0), hp0(2 * N0), hr1(2 * N1), hp1(2 * N1);
                cudaMemcpy(hr0.data(), d_yr0, 2 * size_t(N0) * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hp0.data(), d_yp0, 2 * size_t(N0) * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hr1.data(), d_yr1, 2 * size_t(N1) * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hp1.data(), d_yp1, 2 * size_t(N1) * sizeof(float), cudaMemcpyDeviceToHost);
                double diff = 0.0;
                for (int i = 0; i < 2 * N0; ++i) diff = std::max(diff, std::abs(double(hr0[i]) - double(hp0[i])));
                for (int i = 0; i < 2 * N1; ++i) diff = std::max(diff, std::abs(double(hr1[i]) - double(hp1[i])));
                char msg[96];
                std::snprintf(msg, sizeof(msg), "gemv_q_pair_dual K=%d b%d bit-exact == gemv_q", K, bits);
                check_cond(msg, diff == 0.0);
                cudaFree(pq0.d_q); cudaFree(pq0.d_sm); cudaFree(pq1.d_q); cudaFree(pq1.d_sm);
                cudaFree(d_x); cudaFree(d_s); cudaFree(d_yr0); cudaFree(d_yr1); cudaFree(d_yp0); cudaFree(d_yp1);
            }
        }

        // 5) qwen4_inject_and_mix_residual_pair bit-exact == inject_residual_seq + mix_residual_pair
        {
            constexpr int S = 4, H = 128, F = S * H, MR = 64;
            auto dn_pq = make_qmat(rand_vec(size_t(MR) * F, 0.1f), MR, F, 4, 64);
            auto up_pq = make_qmat(rand_vec(size_t(F) * MR, 0.1f), F, MR, 4, 64);
            float* d_nw = static_cast<float*>(upload_bytes(rand_vec(F, 1.0f).data(), size_t(F) * sizeof(float)));
            float* d_iw = static_cast<float*>(upload_bytes(rand_vec(size_t(S) * F, 0.1f).data(), size_t(S) * F * sizeof(float)));
            const qv::cuda::Qwen4GatedResidualWeights gw{d_nw, dn_pq.mat, up_pq.mat, d_iw};

            qv::cuda::Qwen4GatedResidualScratch gs{};
            cudaMalloc(&gs.normalized, 2 * size_t(F) * sizeof(float));
            cudaMalloc(&gs.lowrank, 2 * size_t(MR) * sizeof(float));
            cudaMalloc(&gs.mix_logits, 2 * size_t(F) * sizeof(float));
            cudaMalloc(&gs.sums, 2 * size_t(std::max(F, MR) / 32) * sizeof(float));

            auto res_h = rand_vec(2 * F, 0.5f);
            auto br_h = rand_vec(2 * H, 0.3f);
            auto inj_h = rand_vec(2 * S, 0.4f);
            float* d_res_ref = static_cast<float*>(upload_bytes(res_h.data(), res_h.size() * sizeof(float)));
            float* d_res_fused = static_cast<float*>(upload_bytes(res_h.data(), res_h.size() * sizeof(float)));
            float* d_br = static_cast<float*>(upload_bytes(br_h.data(), br_h.size() * sizeof(float)));
            float* d_inj_in = static_cast<float*>(upload_bytes(inj_h.data(), inj_h.size() * sizeof(float)));
            float *d_mix_ref = nullptr, *d_mix_fused = nullptr, *d_inj_ref = nullptr, *d_inj_fused = nullptr;
            cudaMalloc(&d_mix_ref, 2 * size_t(H) * sizeof(float));
            cudaMalloc(&d_mix_fused, 2 * size_t(H) * sizeof(float));
            cudaMalloc(&d_inj_ref, 2 * size_t(S) * sizeof(float));
            cudaMalloc(&d_inj_fused, 2 * size_t(S) * sizeof(float));

            qv::cuda::qwen4_inject_residual_seq(d_res_ref, d_br, d_inj_in, 2, S, H, stream);
            qv::cuda::qwen4_mix_residual_pair(gw, gs, d_res_ref, d_mix_ref, d_inj_ref, S, H, 1e-6f, stream);
            cudaMemcpyAsync(d_inj_fused, d_inj_in, 2 * size_t(S) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            qv::cuda::qwen4_inject_and_mix_residual_pair(gw, gs, d_res_fused, d_br, d_inj_fused,
                                                       d_mix_fused, d_inj_fused, S, H, 1e-6f, stream);
            cudaStreamSynchronize(stream);

            std::vector<float> r0(2 * F), r1(2 * F), m0(2 * H), m1(2 * H), i0(2 * S), i1(2 * S);
            cudaMemcpy(r0.data(), d_res_ref, 2 * size_t(F) * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(r1.data(), d_res_fused, 2 * size_t(F) * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(m0.data(), d_mix_ref, 2 * size_t(H) * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(m1.data(), d_mix_fused, 2 * size_t(H) * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(i0.data(), d_inj_ref, 2 * size_t(S) * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(i1.data(), d_inj_fused, 2 * size_t(S) * sizeof(float), cudaMemcpyDeviceToHost);
            double max_d = 0.0;
            for (int i = 0; i < 2 * F; ++i) max_d = std::max(max_d, std::abs(double(r0[i]) - double(r1[i])));
            for (int i = 0; i < 2 * H; ++i) max_d = std::max(max_d, std::abs(double(m0[i]) - double(m1[i])));
            for (int i = 0; i < 2 * S; ++i) max_d = std::max(max_d, std::abs(double(i0[i]) - double(i1[i])));
            check_cond("qwen4_inject_and_mix_residual_pair bit-exact == inject+mix", max_d == 0.0);

            cudaFree(dn_pq.d_q); cudaFree(dn_pq.d_sm); cudaFree(up_pq.d_q); cudaFree(up_pq.d_sm);
            cudaFree(d_nw); cudaFree(d_iw); cudaFree(gs.normalized); cudaFree(gs.lowrank);
            cudaFree(gs.mix_logits); cudaFree(gs.sums);
            cudaFree(d_res_ref); cudaFree(d_res_fused); cudaFree(d_br); cudaFree(d_inj_in);
            cudaFree(d_mix_ref); cudaFree(d_mix_fused); cudaFree(d_inj_ref); cudaFree(d_inj_fused);
        }

        // 6) extract_topk_batch exact parity (V=248320, k=64, incl. ties) & temp=1.0 top_k=20 top_p=0.95 SpecDist parity
        {
            constexpr int V_FULL = 248320, K_EXT = 64, STRIDE = 4096;
            std::vector<float> logits_h(2 * size_t(V_FULL));
            std::mt19937 rng_t(12345);
            std::uniform_real_distribution<float> dist_u(-12.0f, 12.0f);
            for (auto& x : logits_h) x = dist_u(rng_t);
            // Force explicit tie-breaking cases in row 0 and row 1
            const float tie_v = 11.5f;
            for (int idx : {240001, 15, 99999, 5, 180000}) logits_h[idx] = tie_v;
            logits_h[size_t(V_FULL) + 123456] = 15.0f;
            logits_h[size_t(V_FULL) + 77] = 15.0f;

            float* d_logits = static_cast<float*>(upload_bytes(logits_h.data(), logits_h.size() * sizeof(float)));
            int* d_cid = nullptr;
            float* d_cval = nullptr;
            qv::cuda::CandMeta* d_meta = nullptr;
            cudaMalloc(&d_cid, 2 * size_t(STRIDE) * sizeof(int));
            cudaMalloc(&d_cval, 2 * size_t(STRIDE) * sizeof(float));
            cudaMalloc(&d_meta, 2 * sizeof(qv::cuda::CandMeta));

            qv::cuda::extract_topk_batch(d_logits, V_FULL, 2, K_EXT, STRIDE, d_cid, d_cval, d_meta, stream);
            cudaStreamSynchronize(stream);

            std::vector<int> cid_h(2 * size_t(STRIDE));
            std::vector<float> cval_h(2 * size_t(STRIDE));
            qv::cuda::CandMeta meta_h[2]{};
            cudaMemcpy(cid_h.data(), d_cid, 2 * size_t(STRIDE) * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(cval_h.data(), d_cval, 2 * size_t(STRIDE) * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(meta_h, d_meta, 2 * sizeof(qv::cuda::CandMeta), cudaMemcpyDeviceToHost);

            bool topk_exact = true;
            double dist_diff = 0.0;
            qv::SpecSamplingParams sp;
            sp.temperature = 1.0f;
            sp.top_k = 20;
            sp.top_p = 0.95f;
            sp.min_p = 0.0f;

            for (int r = 0; r < 2; ++r) {
                std::vector<std::pair<float, int>> ref(V_FULL);
                for (int i = 0; i < V_FULL; ++i) ref[i] = {logits_h[size_t(r) * V_FULL + i], i};
                std::partial_sort(ref.begin(), ref.begin() + K_EXT, ref.end(),
                                  [](const auto& a, const auto& b) {
                                      return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                                  });
                if (meta_h[r].count != K_EXT || meta_h[r].mx != ref[0].first) topk_exact = false;
                for (int k = 0; k < K_EXT; ++k) {
                    if (cid_h[size_t(r) * STRIDE + k] != ref[k].second ||
                        cval_h[size_t(r) * STRIDE + k] != ref[k].first) {
                        topk_exact = false;
                    }
                }
                qv::SpecDist d_dense, d_cand;
                qv::build_dist_dense(logits_h.data() + size_t(r) * V_FULL, V_FULL, sp, d_dense);
                const bool ok_cand = qv::build_dist_from_candidates(
                    cid_h.data() + size_t(r) * STRIDE, cval_h.data() + size_t(r) * STRIDE,
                    meta_h[r].count, meta_h[r].mx, double(meta_h[r].sum_exp), sp, d_cand, nullptr, 0.0f);
                if (!ok_cand || d_cand.sp.size() != d_dense.sp.size()) {
                    dist_diff = 1.0;
                } else {
                    for (size_t i = 0; i < d_dense.sp.size(); ++i) {
                        if (d_cand.sp[i].first != d_dense.sp[i].first) dist_diff = 1.0;
                        dist_diff = std::max(dist_diff, std::abs(double(d_cand.sp[i].second) - double(d_dense.sp[i].second)));
                    }
                }
            }
            std::printf("    extract_topk_batch(V=248320,k=64) SpecDist max_diff=%.3e\n", dist_diff);
            check_cond("extract_topk_batch exact == std::partial_sort (incl. ties)", topk_exact);
            check_cond("extract_topk_batch + SpecDist(T=1.0,k=20,p=0.95) == dense", dist_diff <= 1e-6);

            cudaFree(d_logits); cudaFree(d_cid); cudaFree(d_cval); cudaFree(d_meta);
        }

        // 7) apply_logit_deltas & apply_logit_ban_mask CUDA kernel parity (V=248320, n_rows=2)
        {
            constexpr int V_FULL = 248320;
            std::vector<float> base_h(2 * size_t(V_FULL));
            std::mt19937 rng_m(777);
            std::uniform_real_distribution<float> dist_m(-10.0f, 10.0f);
            for (auto& x : base_h) x = dist_m(rng_m);

            std::vector<int> ids_h{0, 17, 1024, 104698, 248319};
            std::vector<float> deltas_h{-0.8f, -1.4f, -2.5f, -5.0f, -0.125f};
            std::vector<uint32_t> mask_h((size_t(V_FULL) + 31) / 32, 0u);
            std::vector<int> ban_list{3, 31, 32, 104698, 200001, 248319};
            for (int b : ban_list) mask_h[size_t(b) >> 5] |= (1u << (b & 31));

            float* d_lg = static_cast<float*>(upload_bytes(base_h.data(), base_h.size() * sizeof(float)));
            int* d_ids = static_cast<int*>(upload_bytes(ids_h.data(), ids_h.size() * sizeof(int)));
            float* d_del = static_cast<float*>(upload_bytes(deltas_h.data(), deltas_h.size() * sizeof(float)));
            uint32_t* d_msk = static_cast<uint32_t*>(upload_bytes(mask_h.data(), mask_h.size() * sizeof(uint32_t)));

            qv::cuda::apply_logit_deltas(d_lg, V_FULL, d_ids, d_del, int(ids_h.size()), stream);
            qv::cuda::apply_logit_ban_mask(d_lg, V_FULL, 2, d_msk, stream);
            cudaStreamSynchronize(stream);

            std::vector<float> out_h(2 * size_t(V_FULL));
            cudaMemcpy(out_h.data(), d_lg, out_h.size() * sizeof(float), cudaMemcpyDeviceToHost);

            double max_d = 0.0;
            bool inf_ok = true;
            std::vector<float> ref_h = base_h;
            for (size_t i = 0; i < ids_h.size(); ++i) ref_h[size_t(ids_h[i])] += deltas_h[i];
            for (int r = 0; r < 2; ++r) {
                for (int i = 0; i < V_FULL; ++i) {
                    const size_t pos = size_t(r) * V_FULL + size_t(i);
                    const bool is_b = (mask_h[size_t(i) >> 5] >> (i & 31)) & 1u;
                    if (is_b) {
                        if (out_h[pos] != -std::numeric_limits<float>::infinity()) inf_ok = false;
                    } else {
                        max_d = std::max(max_d, std::abs(double(out_h[pos]) - double(ref_h[pos])));
                    }
                }
            }
            std::printf("    apply_logit_deltas + apply_logit_ban_mask max_diff=%.3e inf_ok=%d\n", max_d, (int)inf_ok);
            check_cond("apply_logit_deltas + apply_logit_ban_mask exact parity", inf_ok && max_d == 0.0);

            cudaFree(d_lg); cudaFree(d_ids); cudaFree(d_del); cudaFree(d_msk);
        }

        cudaStreamDestroy(stream);
    }

    std::printf(fails ? "FAILED (%d)\n" : "ALL PASS\n", fails);
    return fails ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
    return 1;
}
