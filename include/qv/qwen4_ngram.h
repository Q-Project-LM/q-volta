#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "qv/model.h"
#include <vector>

namespace qv {

// Qwen4 PLE table addressing. Keep one history per model sequence and clear
// it when starting a new sequence. The metadata comes from the checkpoint.
struct Qwen4NgramHead {
    int64_t vocab_size;
    int64_t offset;
};

class Qwen4NgramIndex {
public:
    Qwen4NgramIndex(int32_t eos, std::span<const int64_t> multipliers,
                   std::span<const Qwen4NgramHead> heads);

    size_t head_count() const { return heads_.size(); }
    std::span<const int32_t> state() const { return previous_; }
    void reset();
    void restore(std::span<const int32_t> previous);
    void append(int32_t token, std::span<int64_t> rows);

private:
    int32_t eos_;
    std::vector<uint64_t> multipliers_;
    std::vector<Qwen4NgramHead> heads_;
    std::vector<int32_t> previous_;
    size_t heads_per_order_;
};

// A packed row borrows the table mapping. Accessing it faults in only the
// pages needed for this lookup, with no device-side table allocation.
struct Qwen4NgramRow {
    std::string_view codes;
    std::string_view scale_min;
    int bits;
    int group;
};

enum class Qwen4NgramPreload {
    Off,    // lazy mmap + MADV_RANDOM + coalesced MADV_WILLNEED (no mlock)
    Force,  // unconditional sequential page-cache warmup (+ optional mlock; no MADV_RANDOM/MADV_WILLNEED)
    Auto,   // sequential page-cache warmup when MemAvailable >= size + 1024 MiB, else fall back to Off
};

class Qwen4NgramTable {
public:
    explicit Qwen4NgramTable(const std::string& path,
                             Qwen4NgramPreload preload = Qwen4NgramPreload::Auto,
                             bool mlock = true);
    ~Qwen4NgramTable();
    Qwen4NgramTable(const Qwen4NgramTable&) = delete;
    Qwen4NgramTable& operator=(const Qwen4NgramTable&) = delete;
    Qwen4NgramIndex make_index() const;
    int row_width() const { return file_.cfg.ngram.row_width; }
    bool preloaded() const { return preloaded_; }
    bool mlocked() const { return mlocked_; }
    void prefetch_rows(std::span<const int64_t> rows) const;
    Qwen4NgramRow row(int64_t id) const;

private:
    struct Chunk {
        uint64_t codes_offset, metadata_offset;
        size_t codes_stride, metadata_stride;
        int bits, group;
    };
    ModelFile file_;
    std::vector<Chunk> chunks_;
    std::string_view bytes_;
    bool preloaded_ = false;
    bool mlocked_ = false;
    void* mlock_addr_ = nullptr;
    size_t mlock_len_ = 0;
};

} // namespace qv
