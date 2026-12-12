// Varied unit tests for Qwen4 DRY sequence-breaker expansion / binary_search path and Asian UTF-8 prefix ban.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

#include "qv/asian_ban.h"
#include "qv/spec_sampling.h"
#include "sampling/sampler.h"

namespace {
int g_n = 0, g_fail = 0;
#define CHECK(c) do { ++g_n; if (!(c)) { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

std::unordered_map<int, float> to_map(const std::vector<std::pair<int, float>>& v) {
    std::unordered_map<int, float> m;
    for (const auto& [k, p] : v) m[k] = p;
    return m;
}

void test_dry_penalties_and_breakers() {
    // 1. Disabled / trivial guards
    {
        std::vector<int> hist = {1, 2, 3, 4, 1, 2, 3};
        std::vector<std::pair<int, float>> out;
        qv::compute_dry_penalties(hist.data(), hist.size(), 0.0f, 1.75f, 2, 64, {}, out);
        CHECK(out.empty());
        qv::compute_dry_penalties(hist.data(), hist.size(), 0.8f, 0.9f, 2, 64, {}, out);
        CHECK(out.empty());
        qv::compute_dry_penalties(hist.data(), hist.size(), 0.8f, 1.75f, 2, 0, {}, out);
        CHECK(out.empty());
        qv::compute_dry_penalties(hist.data(), 1, 0.8f, 1.75f, 2, 64, {}, out);
        CHECK(out.empty());
    }

    // 2. Exponential DRY penalty values for allowed_length = 2, 3, 4
    {
        std::vector<int> hist = {10, 20, 30, 40, 50, 99, 10, 20, 30, 40};
        for (int allowed : {2, 3, 4}) {
            std::vector<std::pair<int, float>> out;
            qv::compute_dry_penalties(hist.data(), hist.size(), 0.8f, 1.75f, allowed, 64, {}, out);
            auto m = to_map(out);
            CHECK(m.count(50) == 1);
            const float expected = -0.8f * std::pow(1.75f, (float)(4 - allowed));
            CHECK(std::fabs(m[50] - expected) < 1e-5f);
        }
        // Threshold below allowed_length yields zero penalties
        std::vector<std::pair<int, float>> none;
        qv::compute_dry_penalties(hist.data(), hist.size(), 0.8f, 1.75f, 5, 64, {}, none);
        CHECK(none.empty());
    }

    // 3. Window clipping: penalty_last_n = 7 misses earlier match, -1 captures whole history
    {
        std::vector<int> hist = {10, 20, 30, 40, 1, 2, 3, 4, 5, 6, 10, 20, 30};
        std::vector<std::pair<int, float>> short_win, full_win;
        qv::compute_dry_penalties(hist.data(), hist.size(), 0.8f, 1.75f, 3, 6, {}, short_win);
        CHECK(short_win.empty());
        qv::compute_dry_penalties(hist.data(), hist.size(), 0.8f, 1.75f, 3, -1, {}, full_win);
        auto m = to_map(full_win);
        CHECK(m.count(40) == 1 && m[40] < -0.7f);
    }

    // 4. Small unsorted (<=16, std::find path) vs large sorted (>16, std::binary_search path)
    {
        std::vector<int> hist = {100, 101, 102, 103, 500, 777, 100, 101, 102};
        std::vector<int> small_unsorted = {500, 300, 999, 501, 12};
        std::vector<int> large_sorted = small_unsorted;
        for (int b = 2000; b < 6100; b += 3) large_sorted.push_back(b);  // ~1370 ids >> 16
        std::sort(large_sorted.begin(), large_sorted.end());
        large_sorted.erase(std::unique(large_sorted.begin(), large_sorted.end()), large_sorted.end());

        std::vector<std::pair<int, float>> a, b;
        qv::compute_dry_penalties(hist.data(), hist.size(), 0.8f, 1.75f, 2, 64, small_unsorted, a);
        qv::compute_dry_penalties(hist.data(), hist.size(), 0.8f, 1.75f, 2, 64, large_sorted, b);
        CHECK(to_map(a) == to_map(b) && to_map(b).count(103) == 1);

        // Merged BPE delimiter (e.g. token 5000 = "\": \"" present in large_sorted) resets streak cleanly!
        std::vector<int> json_hist = {10, 20, 5000, 30, 40, 5001, 10, 20, 5000, 30, 40};
        // Only token 5000 is in the sorted large breaker list, resetting streak after ": " so len=2 < allowed=4
        large_sorted.push_back(5000);
        std::sort(large_sorted.begin(), large_sorted.end());
        std::vector<std::pair<int, float>> unbroken, broken;
        qv::compute_dry_penalties(json_hist.data(), json_hist.size(), 0.8f, 1.75f, 4, 64, {}, unbroken);
        qv::compute_dry_penalties(json_hist.data(), json_hist.size(), 0.8f, 1.75f, 4, 64, large_sorted, broken);
        CHECK(to_map(unbroken).count(5001) == 1);  // without BPE breaker, len=5 >= 4 penalizes continuation!
        CHECK(broken.empty());                      // with merged BPE breaker 5000, streak breaks -> zero JSON corruption!

        // Ending directly on a breaker stops all DRY penalties
        json_hist.push_back(5000);
        std::vector<std::pair<int, float>> at_br;
        qv::compute_dry_penalties(json_hist.data(), json_hist.size(), 0.8f, 1.75f, 2, 64, large_sorted, at_br);
        CHECK(at_br.empty());
    }

    // 5. Sampler::sample uses dry_breaker_ids when populated vs fallback dry_breaker_tokens
    {
        qv::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.dry_multiplier = 5.0f;
        sp.dry_base = 2.0f;
        sp.dry_allowed_length = 3;
        sp.dry_penalty_last_n = 64;
        sp.samplers = {"dry", "temperature"};
        sp.dry_breaker_tokens = {{1}};     // only 1, misses merged BPE breaker 900
        sp.dry_breaker_ids = {1, 900};     // sorted expanded set includes 900

        std::vector<int> prompt = {10, 900, 11, 12, 13, 10, 900, 11, 12};
        std::vector<float> logits(1000, 0.0f);
        logits[13] = 5.0f;
        logits[14] = 4.0f;

        // Prompt tokens alone are never penalized by DRY (DRY scans only generated tokens).
        {
            qv::Sampler s_prompt_only(sp, prompt);
            std::vector<float> lp = logits;
            CHECK(s_prompt_only.sample(lp) == 13);
        }

        // With dry_breaker_ids containing 900 in generated tokens, streak after 900 is only {11, 12} (len=2 < 3) -> token 13 NOT penalized
        qv::Sampler s_expanded(sp, {});
        for (int tok : prompt) s_expanded.accept(tok);
        std::vector<float> l1 = logits;
        CHECK(s_expanded.sample(l1) == 13);

        // Without dry_breaker_ids, fallback only sees breaker {1} -> streak length 4 >= 3 penalizes token 13 by -10.0 -> chooses 14!
        sp.dry_breaker_ids.clear();
        qv::Sampler s_fallback(sp, {});
        for (int tok : prompt) s_fallback.accept(tok);
        std::vector<float> l2 = logits;
        CHECK(s_fallback.sample(l2) == 14);

        // Separate content DRY settings: disabling dry_content_multiplier skips penalty outside reasoning
        sp.dry_content_multiplier = 0.0f;
        qv::Sampler s_split(sp, {});
        for (int tok : prompt) s_split.accept(tok);
        s_split.set_dry_in_reasoning(false);
        std::vector<float> l_content = logits;
        CHECK(s_split.sample(l_content) == 13);
        s_split.set_dry_in_reasoning(true);
        std::vector<float> l_reason = logits;
        CHECK(s_split.sample(l_reason) == 14);
    }
}

void test_asian_ban_utf8() {
    // 1. Positive checks: full UTF-8 across Asian blocks
    const char* pos_full[] = {
        "\xE1\x84\x80",                         // Hangul Jamo U+1100
        "\xE3\x80\x81",                         // CJK Symbol U+3001
        "\xE3\x81\x82",                         // Hiragana U+3042
        "\xE3\x82\xA2",                         // Katakana U+30A2
        "\xE3\x84\x85",                         // Bopomofo U+3105
        "\xE3\x87\x80",                         // CJK Strokes U+31C0
        "\xE3\x90\x80",                         // CJK Ext A U+3400
        "\xE4\xB7\x80",                         // Yijing U+4DC0
        "\xE4\xB8\xAD",                         // CJK Unified U+4E2D ('中')
        "\xE6\x8C\x87\xE5\xBC\x95",             // '指引'
        "\xEA\xA5\xA0",                         // Hangul Jamo Ext A U+A960
        "\xED\x95\x9C",                         // Hangul Syllable U+D55C ('한')
        "\xEF\xA4\x80",                         // CJK Compat Ideograph U+F900
        "\xEF\xB8\xB0",                         // CJK Compat Forms U+FE30
        "\xEF\xBC\xA1",                         // Fullwidth 'Ａ' U+FF21
        "\xF0\xA0\x80\x80",                     // CJK Ext B U+20000
        "hello\xE4\xB8\x96\xE7\x95\x8C",        // mixed ASCII + '世界'
    };
    for (const char* p : pos_full) CHECK(qv::token_has_asian_script_utf8(p));

    // 2. Positive checks: partial 1-byte and 2-byte UTF-8 prefixes exclusive to Asian blocks
    const unsigned char exclusive_leads[] = {0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEB, 0xEC};
    for (unsigned char b : exclusive_leads) {
        std::string one(1, (char)b);
        CHECK(qv::token_has_asian_script_utf8(one));
        CHECK(qv::token_has_asian_script_utf8("pre" + one));
    }
    CHECK(qv::token_has_asian_script_utf8(std::string("\xE7\x8E", 2)));       // partial of '玘'
    CHECK(qv::token_has_asian_script_utf8(std::string("\xE5\x97", 2)));       // partial of '嗱'/'嗰'
    CHECK(qv::token_has_asian_script_utf8(std::string("abc\xE5\x97", 5)));    // ASCII + partial CJK
    CHECK(qv::token_has_asian_script_utf8(std::string("\xE1\x84", 2)));       // partial Hangul Jamo U+1100..U+113F
    CHECK(qv::token_has_asian_script_utf8(std::string("\xEA\xB0", 2)));       // partial Hangul Syllables U+AC00..U+AC3F
    CHECK(qv::token_has_asian_script_utf8(std::string("\xED\x80", 2)));       // partial Hangul Syllables U+D000..U+D03F
    CHECK(qv::token_has_asian_script_utf8(std::string("\xED\x9F", 2)));       // partial Hangul Jamo Ext-B U+D7C0..U+D7FF
    CHECK(qv::token_has_asian_script_utf8(std::string("\xEF\xA4", 2)));       // partial CJK Compat U+F900..U+F93F
    CHECK(qv::token_has_asian_script_utf8(std::string("\xF0\xA0", 2)));       // partial CJK Ext B 2-byte
    CHECK(qv::token_has_asian_script_utf8(std::string("\xF0\xA5\x80", 3)));   // partial CJK Ext B 3-byte

    // 3. Negative checks: ZERO collateral bans on Cyrillic, Latin, Greek, Arabic, Hebrew, Math, Punct, Emoji, continuation bytes
    for (int ch = 0; ch < 128; ++ch) {
        std::string a(1, (char)ch);
        CHECK(!qv::token_has_asian_script_utf8(a));
    }
    const char* neg_non_asian[] = {
        "Привет мир! Ёжик №1",
        "Україна ЄІЇҐ єіїґ Ўў",
        "Café naïve résumé überstraße łódź",
        "Αλφάβητο Ωμέγα",
        "مرحبا بالعالم שלום",
        "გამარჯობა Բարև",
        "नमस्ते สวัสดี Tiếng Việt",
        "— – … «» “” ‘ ’ • → ← ↔ ⇒ ⇔ ≤ ≥ ≠ ≈ ∞ ∑ ∏ √ ∫ ± × ÷ ° € £ ¥ ₽ ₴ ✓ ✗",
        "\xE2\x98\x81\xEF\xB8\x8F \xF0\x9F\x9A\x80 \xF0\x9F\x94\xA5",  // ☁️ 🚀 🔥
        "\xEF\xB8\x8F",                                               // Emoji variation selector-16
        "\xE1\x83",                                                   // Georgian U+10C0..U+10FF partial (must NOT ban!)
        "\xEA\xAF",                                                   // Meetei Mayek U+ABC0..U+ABFF partial (adjacent to Hangul, must NOT ban!)
        "\xEF\xBB",                                                   // Arabic Presentation Forms-B U+FEC0..U+FEFF (must NOT ban!)
    };
    for (const char* s : neg_non_asian) CHECK(!qv::token_has_asian_script_utf8(s));

    // Shared lead bytes alone & all continuation bytes 0x80..0xBF must never be banned
    for (unsigned char b : std::vector<unsigned char>{0xC2, 0xD0, 0xD1, 0xE0, 0xE1, 0xE2, 0xEA, 0xED, 0xEE, 0xEF, 0xF0, 0xF1}) {
        CHECK(!qv::token_has_asian_script_utf8(std::string(1, (char)b)));
    }
    CHECK(!qv::token_has_asian_script_utf8(std::string("\xF0\x9F", 2)));       // Emoji 2-byte prefix
    for (unsigned int b = 0x80u; b <= 0xBFu; ++b) {
        CHECK(!qv::token_has_asian_script_utf8(std::string(1, (char)b)));
    }
}
}  // namespace

int main() {
    test_dry_penalties_and_breakers();
    test_asian_ban_utf8();
    std::printf("%d checks, %d failed\n", g_n, g_fail);
    return g_fail ? 1 : 0;
}
