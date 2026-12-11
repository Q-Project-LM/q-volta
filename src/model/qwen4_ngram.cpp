#include "qv/qwen4_ngram.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace qv {

namespace {
#if defined(__linux__)
bool read_mem_available_bytes(size_t& out) {
    std::ifstream f("/proc/meminfo");
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.compare(0, 13, "MemAvailable:") == 0) {
            const char* p = line.c_str() + 13;
            while (*p == ' ' || *p == '\t') ++p;
            unsigned long long kb = 0;
            bool any = false;
            while (*p >= '0' && *p <= '9') {
                kb = kb * 10 + static_cast<unsigned long long>(*p - '0');
                any = true;
                ++p;
            }
            if (any) {
                out = static_cast<size_t>(kb) * 1024ull;
                return true;
            }
        }
    }
    return false;
}
#endif
}  // namespace

Qwen4NgramIndex::Qwen4NgramIndex(int32_t eos, std::span<const int64_t> multipliers,
                               std::span<const Qwen4NgramHead> heads)
    : eos_(eos), multipliers_(multipliers.begin(), multipliers.end()),
      heads_(heads.begin(), heads.end()), heads_per_order_(0) {
    if (eos < 0 || multipliers.size() < 2 || heads.empty() ||
        heads.size() % (multipliers.size() - 1) != 0) {
        throw std::invalid_argument("invalid Qwen4 n-gram dimensions");
    }
    for (const auto& head : heads_) {
        if (head.vocab_size <= 0 || head.offset < 0 ||
            head.offset > std::numeric_limits<int64_t>::max() - (head.vocab_size - 1)) {
            throw std::invalid_argument("invalid Qwen4 n-gram head range");
        }
    }
    heads_per_order_ = heads_.size() / (multipliers_.size() - 1);
    previous_.assign(multipliers_.size() - 1, eos_);
}

void Qwen4NgramIndex::reset() {
    std::fill(previous_.begin(), previous_.end(), eos_);
}

void Qwen4NgramIndex::restore(std::span<const int32_t> previous) {
    if (previous.size() != previous_.size()) {
        throw std::invalid_argument("invalid Qwen4 n-gram state size");
    }
    std::copy(previous.begin(), previous.end(), previous_.begin());
}

void Qwen4NgramIndex::append(int32_t token, std::span<int64_t> rows) {
    if (token < 0 || rows.size() != heads_.size()) {
        throw std::invalid_argument("invalid Qwen4 token or n-gram output size");
    }

    // Torch int64 multiplication wraps. The remainder uses the signed result
    // of the XOR and is always nonnegative for a positive vocabulary size.
    uint64_t mixed = uint64_t(token) * multipliers_[0];
    size_t head_id = 0;
    for (size_t i = 0; i < previous_.size(); ++i) {
        mixed ^= uint64_t(previous_[i]) * multipliers_[i + 1];
        const auto signed_id = std::bit_cast<int64_t>(mixed);
        for (size_t j = 0; j < heads_per_order_; ++j, ++head_id) {
            const auto& head = heads_[head_id];
            int64_t remainder = signed_id % head.vocab_size;
            if (remainder < 0) {
                remainder += head.vocab_size;
            }
            rows[head_id] = head.offset + remainder;
        }
    }

    // EOS itself uses the preceding context. The next token starts fresh.
    if (token == eos_) {
        reset();
    } else {
        std::move_backward(previous_.begin(), previous_.end() - 1, previous_.end());
        previous_[0] = token;
    }
}

Qwen4NgramTable::Qwen4NgramTable(const std::string& path, Qwen4NgramPreload preload, bool mlock)
    : file_(ModelFile::open(path)) {
    if (file_.cfg.arch != "qwen4_ngram") {
        throw std::runtime_error("expected a Qwen4 n-gram sidecar");
    }
    const auto& cfg = file_.cfg.ngram;
    if (cfg.row_starts.empty() || cfg.row_starts.front() != 0 ||
        cfg.total_rows <= 0 || cfg.row_width <= 0 ||
        cfg.head_sizes.size() != cfg.head_offsets.size()) {
        throw std::runtime_error("invalid Qwen4 n-gram table metadata");
    }
    for (size_t i = 0; i < cfg.head_sizes.size(); ++i) {
        const auto offset = cfg.head_offsets[i];
        if (offset < 0 || offset >= cfg.total_rows ||
            cfg.head_sizes[i] <= 0 || cfg.head_sizes[i] > cfg.total_rows - offset) {
            throw std::runtime_error("Qwen4 n-gram head extends past the table");
        }
    }

    for (size_t i = 0; i < cfg.row_starts.size(); ++i) {
        const auto& tensor = file_.at("ngram." + std::to_string(i));
        const int64_t start = cfg.row_starts[i];
        const int64_t end = i + 1 < cfg.row_starts.size() ? cfg.row_starts[i + 1] : cfg.total_rows;
        if (start < 0 || end <= start || end > cfg.total_rows ||
            tensor.shape.size() != 2 || tensor.shape[0] != end - start || tensor.shape[1] != cfg.row_width ||
            tensor.kind != Kind::Quant || tensor.meta8 ||
            (tensor.group != 64 && tensor.group != 128) || cfg.row_width % tensor.group != 0 ||
            (tensor.bits != 2 && tensor.bits != 3 && tensor.bits != 4 &&
             tensor.bits != 5 && tensor.bits != 6 && tensor.bits != 8)) {
            throw std::runtime_error("invalid Qwen4 n-gram chunk: " + tensor.name);
        }
        const size_t codes_stride = size_t(cfg.row_width) / 8 * tensor.bits;
        const size_t metadata_stride = size_t(cfg.row_width) / tensor.group * 4;
        const uint64_t count = end - start;
        if (tensor.nbytes_q % codes_stride || tensor.nbytes_q / codes_stride != count ||
            tensor.nbytes_sm % metadata_stride || tensor.nbytes_sm / metadata_stride != count ||
            tensor.off_q > file_.bin_size || tensor.nbytes_q > file_.bin_size - tensor.off_q ||
            tensor.off_sm > file_.bin_size || tensor.nbytes_sm > file_.bin_size - tensor.off_sm) {
            throw std::runtime_error("invalid Qwen4 n-gram chunk offsets: " + tensor.name);
        }
        chunks_.push_back({tensor.off_q, tensor.off_sm, codes_stride, metadata_stride, tensor.bits, tensor.group});
    }
    bool do_preload = false;
    switch (preload) {
        case Qwen4NgramPreload::Off:
            do_preload = false;
            break;
        case Qwen4NgramPreload::Force:
            do_preload = true;
            break;
        case Qwen4NgramPreload::Auto:
            do_preload = true;
#if defined(__linux__)
            if (file_.bin_size > 0) {
                size_t avail = 0;
                constexpr size_t kMinHeadroom = 1024ull << 20;
                const size_t required = (file_.bin_size <= std::numeric_limits<size_t>::max() - kMinHeadroom)
                                            ? (size_t(file_.bin_size) + kMinHeadroom)
                                            : std::numeric_limits<size_t>::max();
                if (read_mem_available_bytes(avail) && avail < required) {
                    std::fprintf(stderr,
                                 "warning: skipping automatic Qwen4 n-gram preload: need %.1f MiB + 1024 MiB headroom, MemAvailable=%.1f MiB (using lazy mmap with MADV_RANDOM/MADV_WILLNEED; pass --ngram-preload=true to force)\n",
                                 double(file_.bin_size) / (1024.0 * 1024.0),
                                 double(avail) / (1024.0 * 1024.0));
                    do_preload = false;
                }
            }
#endif
            break;
    }
    preloaded_ = do_preload;

    size_t preload_total_read = 0;
    double preload_sec = 0.0;
    if (do_preload) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<char> buf(4u << 20);
#if !defined(_WIN32)
        const int fd = ::open(file_.bin_path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("cannot open Qwen4 n-gram sidecar for preload: " + file_.bin_path);
        }
#ifdef POSIX_FADV_SEQUENTIAL
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
        for (;;) {
            const ssize_t n = ::read(fd, buf.data(), buf.size());
            if (n > 0) {
                preload_total_read += size_t(n);
            } else if (n == 0) {
                break;
            } else if (errno != EINTR) {
                ::close(fd);
                throw std::runtime_error("failed while preloading Qwen4 n-gram sidecar: " + file_.bin_path);
            }
        }
        ::close(fd);
#else
        std::ifstream in(file_.bin_path, std::ios::binary);
        if (!in) {
            throw std::runtime_error("cannot open Qwen4 n-gram sidecar for preload: " + file_.bin_path);
        }
        while (in.read(buf.data(), static_cast<std::streamsize>(buf.size())) || in.gcount() > 0) {
            preload_total_read += static_cast<size_t>(in.gcount());
        }
        if (in.bad()) {
            throw std::runtime_error("failed while preloading Qwen4 n-gram sidecar: " + file_.bin_path);
        }
#endif
        preload_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    // Reuse ModelFile's read-only mapping and lifetime management.
    constexpr auto mapping = "qwen4_ngram_file";
    file_.blobs.insert_or_assign(mapping, BlobInfo{0, file_.bin_size});
    bytes_ = file_.blob(mapping);
    if (do_preload) {
#if !defined(_WIN32)
        if (mlock && !bytes_.empty()) {
            const long ps = ::sysconf(_SC_PAGESIZE);
            if (ps > 0) {
                const uintptr_t page = static_cast<uintptr_t>(ps);
                const uintptr_t lo = reinterpret_cast<uintptr_t>(bytes_.data()) & ~(page - 1);
                const uintptr_t hi = (reinterpret_cast<uintptr_t>(bytes_.data() + bytes_.size()) + page - 1) & ~(page - 1);
                if (hi > lo) {
                    const size_t lock_len = size_t(hi - lo);
                    bool allow_lock = true;
#if defined(__linux__)
                    size_t avail = 0;
                    constexpr size_t kMinHeadroom = 1024ull << 20;
                    if (read_mem_available_bytes(avail) && avail < lock_len + kMinHeadroom) {
                        std::fprintf(stderr,
                                     "warning: skipping Qwen4 n-gram mlock: need %.1f MiB + 1024 MiB headroom, MemAvailable=%.1f MiB (continuing with page cache)\n",
                                     double(lock_len) / (1024.0 * 1024.0), double(avail) / (1024.0 * 1024.0));
                        allow_lock = false;
                    }
#endif
                    if (allow_lock) {
                        if (::mlock(reinterpret_cast<void*>(lo), lock_len) == 0) {
                            mlocked_ = true;
                            mlock_addr_ = reinterpret_cast<void*>(lo);
                            mlock_len_ = lock_len;
                        } else {
                            std::fprintf(stderr,
                                         "warning: mlock failed for Qwen4 n-gram (%.1f MiB, errno=%d %s); raise RLIMIT_MEMLOCK (ulimits.memlock=-1 in Docker) or pass --no-ngram-mlock\n",
                                         double(lock_len) / (1024.0 * 1024.0), errno, std::strerror(errno));
                        }
                    }
                }
            }
        }
#else
        (void)mlock;
#endif
        const double mib = double(preload_total_read) / (1024.0 * 1024.0);
        const double rate = preload_sec > 0.0 ? mib / preload_sec : 0.0;
        const char* lock_tag = mlocked_ ? ", mlocked" : "";
#if defined(__linux__)
        bool have_mincore = false;
        size_t resident_bytes = 0;
        if (!bytes_.empty()) {
            const long ps = ::sysconf(_SC_PAGESIZE);
            if (ps > 0) {
                const uintptr_t page = static_cast<uintptr_t>(ps);
                const uintptr_t lo = reinterpret_cast<uintptr_t>(bytes_.data()) & ~(page - 1);
                const uintptr_t hi = (reinterpret_cast<uintptr_t>(bytes_.data() + bytes_.size()) + page - 1) & ~(page - 1);
                if (hi > lo) {
                    const size_t n_pages = size_t(hi - lo) / size_t(page);
                    std::vector<unsigned char> vec(n_pages, 0);
                    if (::mincore(reinterpret_cast<void*>(lo), size_t(hi - lo), vec.data()) == 0) {
                        size_t res_pages = 0;
                        for (unsigned char b : vec) res_pages += (b & 1u);
                        resident_bytes = std::min(bytes_.size(), res_pages * size_t(page));
                        have_mincore = true;
                    }
                }
            }
        } else {
            have_mincore = true;
        }
        if (have_mincore) {
            const double res_mib = double(resident_bytes) / (1024.0 * 1024.0);
            const double tot_mib = double(bytes_.size()) / (1024.0 * 1024.0);
            const double pct = bytes_.size() ? 100.0 * double(resident_bytes) / double(bytes_.size()) : 100.0;
            std::fprintf(stderr, "Qwen4 n-gram preloaded: %.1f MiB in %.2fs (%.1f MiB/s), resident: %.1f/%.1f MiB (%.1f%%)%s\n",
                         mib, preload_sec, rate, res_mib, tot_mib, pct, lock_tag);
        } else {
            std::fprintf(stderr, "Qwen4 n-gram preloaded: %.1f MiB in %.2fs (%.1f MiB/s)%s\n", mib, preload_sec, rate, lock_tag);
        }
#else
        std::fprintf(stderr, "Qwen4 n-gram preloaded: %.1f MiB in %.2fs (%.1f MiB/s)%s\n", mib, preload_sec, rate, lock_tag);
#endif
    }
#if !defined(_WIN32)
    if (!do_preload && !bytes_.empty()) {
        const long ps = ::sysconf(_SC_PAGESIZE);
        if (ps > 0) {
            const uintptr_t page = static_cast<uintptr_t>(ps);
            const uintptr_t lo = reinterpret_cast<uintptr_t>(bytes_.data()) & ~(page - 1);
            const uintptr_t hi = (reinterpret_cast<uintptr_t>(bytes_.data() + bytes_.size()) + page - 1) & ~(page - 1);
            if (hi > lo) {
                (void)::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_RANDOM);
            }
        }
    }
#endif
}

Qwen4NgramTable::~Qwen4NgramTable() {
#if !defined(_WIN32)
    if (mlock_addr_ && mlock_len_) {
        (void)::munlock(mlock_addr_, mlock_len_);
    }
#endif
}

void Qwen4NgramTable::prefetch_rows(std::span<const int64_t> rows) const {
    if (preloaded_ || rows.empty() || bytes_.empty()) {
        return;
    }
#if !defined(_WIN32)
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps <= 0) {
        return;
    }
    const uintptr_t page = static_cast<uintptr_t>(ps);
    const uintptr_t map_lo = reinterpret_cast<uintptr_t>(bytes_.data()) & ~(page - 1);
    const uintptr_t map_hi = (reinterpret_cast<uintptr_t>(bytes_.data() + bytes_.size()) + page - 1) & ~(page - 1);

    std::vector<uintptr_t> pages;
    pages.reserve(rows.size() * 2);
    auto add_range = [&](std::string_view sv) {
        if (sv.empty()) {
            return;
        }
        const uintptr_t addr = reinterpret_cast<uintptr_t>(sv.data());
        const uintptr_t lo = std::max(map_lo, addr & ~(page - 1));
        const uintptr_t hi = std::min(map_hi, (addr + sv.size() + page - 1) & ~(page - 1));
        for (uintptr_t p = lo; p < hi; p += page) {
            pages.push_back(p);
        }
    };

    for (const int64_t id : rows) {
        const auto r = row(id);
        add_range(r.codes);
        add_range(r.scale_min);
    }
    if (pages.empty()) {
        return;
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());

    size_t idx = 0;
    while (idx < pages.size()) {
        const uintptr_t run_start = pages[idx];
        uintptr_t run_end = run_start + page;
        ++idx;
        while (idx < pages.size() && pages[idx] == run_end) {
            run_end += page;
            ++idx;
        }
        (void)::madvise(reinterpret_cast<void*>(run_start), size_t(run_end - run_start), MADV_WILLNEED);
    }
#else
    (void)rows;
#endif
}

Qwen4NgramIndex Qwen4NgramTable::make_index() const {
    const auto& cfg = file_.cfg.ngram;
    std::vector<Qwen4NgramHead> heads;
    heads.reserve(cfg.head_sizes.size());
    for (size_t i = 0; i < cfg.head_sizes.size(); ++i) {
        heads.push_back({cfg.head_sizes[i], cfg.head_offsets[i]});
    }
    return Qwen4NgramIndex(file_.cfg.eos, cfg.multipliers, heads);
}

Qwen4NgramRow Qwen4NgramTable::row(int64_t id) const {
    const auto& cfg = file_.cfg.ngram;
    if (id < 0 || id >= cfg.total_rows) {
        throw std::out_of_range("Qwen4 n-gram row outside the table");
    }
    const size_t i = std::upper_bound(cfg.row_starts.begin(), cfg.row_starts.end(), id)
                   - cfg.row_starts.begin() - 1;
    const size_t local = id - cfg.row_starts[i];
    const auto& chunk = chunks_[i];
    return {
        bytes_.substr(chunk.codes_offset + local * chunk.codes_stride, chunk.codes_stride),
        bytes_.substr(chunk.metadata_offset + local * chunk.metadata_stride, chunk.metadata_stride),
        chunk.bits, chunk.group,
    };
}

} // namespace qv
