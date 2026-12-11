#include "qv/qwen4_ngram.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

bool test_table_preload_and_prefetch() {
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / "qv_test_qwen4_ngram.qv";
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    const std::string json =
        "{\"format\":\"qvolta-v1\","
        "\"config\":{"
        "\"arch\":\"qwen4_ngram\","
        "\"hidden_size\":1,\"num_hidden_layers\":1,\"vocab_size\":1,"
        "\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":64,"
        "\"rms_norm_eps\":1e-6,\"eos_token_id\":248044,"
        "\"ngram\":{\"multipliers\":[\"9223372036854775783\",\"433494437\",\"-3266489917\"],"
        "\"head_sizes\":[2,2],\"head_offsets\":[0,2],\"row_starts\":[0],\"total_rows\":4,\"row_width\":64}"
        "},"
        "\"tensors\":{\"ngram.0\":{\"kind\":\"q\",\"bits\":4,\"group\":64,\"shape\":[4,64],"
        "\"off_q\":0,\"nbytes_q\":128,\"off_sm\":128,\"nbytes_sm\":16}}}";

    const uint64_t jl = json.size();
    const uint64_t doff = ((24 + jl + 4095) / 4096) * 4096;
    std::vector<uint8_t> data(144);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFFu);

    {
        std::ofstream f(tmp, std::ios::binary);
        if (!f) {
            std::cerr << "failed to create temp ngram file\n";
            return false;
        }
        const char magic[8] = {'Q', 'V', 'O', 'L', 'T', 'A', '1', '\0'};
        f.write(magic, 8);
        f.write(reinterpret_cast<const char*>(&jl), 8);
        f.write(reinterpret_cast<const char*>(&doff), 8);
        f.write(json.data(), static_cast<std::streamsize>(jl));
        std::vector<char> pad(static_cast<size_t>(doff - 24 - jl), 0);
        if (!pad.empty()) f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
        f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }

    bool ok = true;
    try {
        qv::Qwen4NgramTable t_lazy(tmp.string(), qv::Qwen4NgramPreload::Off);
        qv::Qwen4NgramTable t_auto(tmp.string());
        qv::Qwen4NgramTable t_auto_nomlock(tmp.string(), qv::Qwen4NgramPreload::Auto, false);
        qv::Qwen4NgramTable t_preload_nomlock(tmp.string(), qv::Qwen4NgramPreload::Force, false);
        qv::Qwen4NgramTable t_preload(tmp.string(), qv::Qwen4NgramPreload::Force, true);
        if (t_lazy.preloaded() || t_lazy.mlocked() ||
            !t_preload_nomlock.preloaded() || t_preload_nomlock.mlocked() ||
            !t_preload.preloaded() || t_auto_nomlock.mlocked() ||
            (!t_auto.preloaded() && t_auto.mlocked())) {
            std::cerr << "preloaded()/mlocked() flag mismatch\n";
            ok = false;
        }
#if !defined(__linux__)
        if (!t_auto.preloaded() || !t_auto_nomlock.preloaded()) {
            std::cerr << "auto preload expected enabled on non-Linux\n";
            ok = false;
        }
#endif
        const std::array<int64_t, 4> rows{3, 0, 2, 1};
        t_lazy.prefetch_rows(rows);
        t_auto.prefetch_rows(rows);
        t_auto_nomlock.prefetch_rows(rows);
        t_preload_nomlock.prefetch_rows(rows);
        t_preload.prefetch_rows(rows);

        for (int64_t r = 0; r < 4; ++r) {
            const auto a = t_lazy.row(r);
            const auto b = t_preload.row(r);
            const auto c = t_preload_nomlock.row(r);
            const auto d = t_auto.row(r);
            const auto e = t_auto_nomlock.row(r);
            if (a.codes.size() != 32 || a.scale_min.size() != 4 ||
                a.codes != b.codes || a.scale_min != b.scale_min ||
                a.codes != c.codes || a.scale_min != c.scale_min ||
                a.codes != d.codes || a.scale_min != d.scale_min ||
                a.codes != e.codes || a.scale_min != e.scale_min ||
                std::memcmp(a.codes.data(), data.data() + size_t(r) * 32, 32) != 0 ||
                std::memcmp(a.scale_min.data(), data.data() + 128 + size_t(r) * 4, 4) != 0) {
                std::cerr << "ngram table row mismatch at " << r << '\n';
                ok = false;
                break;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "ngram table exception: " << e.what() << '\n';
        ok = false;
    }

    std::filesystem::remove(tmp, ec);
    return ok;
}

}  // namespace

int main() {
    constexpr int32_t eos = 248044;
    constexpr std::array<int64_t, 3> multipliers{9223372036854775783LL, 433494437, -3266489917LL};
    constexpr std::array<qv::Qwen4NgramHead, 4> heads{{{7, 0}, {11, 7}, {13, 18}, {17, 31}}};
    constexpr std::array<int32_t, 6> tokens{9, 8, eos, 7, 6, 5};
    // Transformers' signed int64 XOR and remainder, with EOS segment padding.
    constexpr std::array<std::array<int64_t, 4>, 6> expected{{
        {5, 11, 29, 33}, {2, 7, 22, 35}, {5, 10, 27, 36},
        {2, 8, 19, 39}, {3, 13, 21, 41}, {2, 7, 19, 45},
    }};

    qv::Qwen4NgramIndex index(eos, multipliers, heads);
    std::array<int64_t, heads.size()> actual{};
    std::vector<int32_t> saved;
    for (size_t i = 0; i < tokens.size(); ++i) {
        index.append(tokens[i], actual);
        if (actual != expected[i]) {
            std::cerr << "unexpected n-gram rows at token " << i << '\n';
            return 1;
        }
        if (i == 1) {
            const auto st = index.state();
            saved.assign(st.begin(), st.end());
        }
    }

    index.reset();
    index.append(tokens.front(), actual);
    if (actual != expected.front()) {
        std::cerr << "reset did not clear n-gram history\n";
        return 1;
    }

    index.restore(saved);
    for (size_t i = 2; i < tokens.size(); ++i) {
        index.append(tokens[i], actual);
        if (actual != expected[i]) {
            std::cerr << "restore did not resume n-gram history at token " << i << '\n';
            return 1;
        }
    }

    bool threw = false;
    try {
        std::array<int32_t, 1> bad_state{0};
        index.restore(bad_state);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        std::cerr << "restore accepted invalid state size\n";
        return 1;
    }
    if (!test_table_preload_and_prefetch()) {
        return 1;
    }
    return 0;
}
