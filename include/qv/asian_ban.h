// Asian-script UTF-8 token detection (full codepoints + incomplete Asian-only UTF-8 prefixes).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace qv {

inline bool is_asian_script_codepoint(uint32_t cp) {
    return (cp >= 0x1100u && cp <= 0x11FFu) ||   // Hangul Jamo
           (cp >= 0x3000u && cp <= 0x303Fu) ||   // CJK Symbols and Punctuation
           (cp >= 0x3040u && cp <= 0x30FFu) ||   // Hiragana & Katakana
           (cp >= 0x3100u && cp <= 0x31BFu) ||   // Bopomofo, Hangul Compat Jamo, Kanbun, Bopomofo Ext
           (cp >= 0x31C0u && cp <= 0x31EFu) ||   // CJK Strokes
           (cp >= 0x31F0u && cp <= 0x33FFu) ||   // Katakana Phonetic Ext, Enclosed CJK, CJK Compat
           (cp >= 0x3400u && cp <= 0x4DBFu) ||   // CJK Unified Ideographs Ext A
           (cp >= 0x4DC0u && cp <= 0x4DFFu) ||   // Yijing Hexagram Symbols
           (cp >= 0x4E00u && cp <= 0x9FFFu) ||   // CJK Unified Ideographs
           (cp >= 0xA960u && cp <= 0xA97Fu) ||   // Hangul Jamo Ext A
           (cp >= 0xAC00u && cp <= 0xD7FFu) ||   // Hangul Syllables & Jamo Ext B
           (cp >= 0xF900u && cp <= 0xFAFFu) ||   // CJK Compat Ideographs
           (cp >= 0xFE30u && cp <= 0xFE4Fu) ||   // CJK Compat Forms
           (cp >= 0xFF00u && cp <= 0xFFEFu) ||   // Halfwidth and Fullwidth Forms
           (cp >= 0x20000u && cp <= 0x2FA1Fu);   // CJK Extensions B..G & Compat Supplement
}

inline bool token_has_asian_script_utf8(std::string_view s) {
    const size_t n = s.size();
    for (size_t i = 0; i < n;) {
        const unsigned char c0 = (unsigned char)s[i];
        if (c0 < 0x80u) {
            ++i;
            continue;
        }
        if ((c0 & 0xC0u) == 0x80u) {
            // Standalone continuation byte is shared by Cyrillic, Latin, Emoji, etc.
            ++i;
            continue;
        }
        if ((c0 >> 5) == 0x6u) {
            // 2-byte UTF-8 covers U+0080..U+07FF (Latin, Cyrillic, Greek, Arabic, Hebrew, etc. — none Asian).
            if (i + 1 < n && ((unsigned char)s[i + 1] & 0xC0u) == 0x80u) i += 2;
            else ++i;
            continue;
        }
        if ((c0 >> 4) == 0xEu) {
            // Lead bytes 0xE3..0xE9 (U+3000..U+9FFF) and 0xEB..0xEC (U+B000..U+CFFF) are 100% Asian-only.
            if ((c0 >= 0xE3u && c0 <= 0xE9u) || c0 == 0xEBu || c0 == 0xECu) return true;
            if (i + 2 < n && ((unsigned char)s[i + 1] & 0xC0u) == 0x80u && ((unsigned char)s[i + 2] & 0xC0u) == 0x80u) {
                const uint32_t cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                                    ((uint32_t)((unsigned char)s[i + 1] & 0x3Fu) << 6) |
                                    (uint32_t)((unsigned char)s[i + 2] & 0x3Fu);
                if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu) && is_asian_script_codepoint(cp)) return true;
                i += 3;
                continue;
            }
            if (i + 1 < n && ((unsigned char)s[i + 1] & 0xC0u) == 0x80u) {
                const uint32_t lo = ((uint32_t)(c0 & 0x0Fu) << 12) | ((uint32_t)((unsigned char)s[i + 1] & 0x3Fu) << 6);
                if (lo >= 0x800u) {
                    bool all_asian = true;
                    for (uint32_t tail = 0; tail < 64u; ++tail) {
                        const uint32_t cp = lo | tail;
                        if ((cp >= 0xD800u && cp <= 0xDFFFu) || !is_asian_script_codepoint(cp)) {
                            all_asian = false;
                            break;
                        }
                    }
                    if (all_asian) return true;
                }
                i += 2;
                continue;
            }
            ++i;
            continue;
        }
        if ((c0 >> 3) == 0x1Eu) {
            if (i + 3 < n &&
                ((unsigned char)s[i + 1] & 0xC0u) == 0x80u &&
                ((unsigned char)s[i + 2] & 0xC0u) == 0x80u &&
                ((unsigned char)s[i + 3] & 0xC0u) == 0x80u) {
                const uint32_t cp = ((uint32_t)(c0 & 0x07u) << 18) |
                                    ((uint32_t)((unsigned char)s[i + 1] & 0x3Fu) << 12) |
                                    ((uint32_t)((unsigned char)s[i + 2] & 0x3Fu) << 6) |
                                    (uint32_t)((unsigned char)s[i + 3] & 0x3Fu);
                if (cp >= 0x10000u && cp <= 0x10FFFFu && is_asian_script_codepoint(cp)) return true;
                i += 4;
                continue;
            }
            if (i + 1 < n && ((unsigned char)s[i + 1] & 0xC0u) == 0x80u) {
                const uint32_t lo = ((uint32_t)(c0 & 0x07u) << 18) | ((uint32_t)((unsigned char)s[i + 1] & 0x3Fu) << 12);
                const uint32_t hi = lo | 0xFFFu;
                if (lo >= 0x20000u && hi <= 0x2FA1Fu) return true;
                i += (i + 2 < n && ((unsigned char)s[i + 2] & 0xC0u) == 0x80u) ? 3 : 2;
                continue;
            }
            ++i;
            continue;
        }
        ++i;
    }
    return false;
}

}  // namespace qv
