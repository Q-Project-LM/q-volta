#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace qv::server {

namespace detail {

#if defined(__linux__)
inline bool checkpoint_mem_available_bytes(size_t& out) {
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

}  // namespace detail

struct LockedBlob {
    std::vector<uint8_t> data;
    void* lock_addr = nullptr;
    size_t lock_len = 0;
    bool want_lock = false;

    LockedBlob() = default;
    explicit LockedBlob(std::vector<uint8_t>&& buf, bool mlock_enable = false)
        : data(std::move(buf)) {
        if (mlock_enable) lock();
    }
    ~LockedBlob() { unlock(); }

    LockedBlob(const LockedBlob& other) : data(other.data) {
        if (other.want_lock) lock();
    }
    LockedBlob& operator=(const LockedBlob& other) {
        if (this == &other) return *this;
        unlock();
        data = other.data;
        if (other.want_lock) lock();
        return *this;
    }
    LockedBlob(LockedBlob&& other) noexcept
        : data(std::move(other.data)),
          lock_addr(other.lock_addr),
          lock_len(other.lock_len),
          want_lock(other.want_lock) {
        other.lock_addr = nullptr;
        other.lock_len = 0;
        other.want_lock = false;
    }
    LockedBlob& operator=(LockedBlob&& other) noexcept {
        if (this == &other) return *this;
        unlock();
        data = std::move(other.data);
        lock_addr = other.lock_addr;
        lock_len = other.lock_len;
        want_lock = other.want_lock;
        other.lock_addr = nullptr;
        other.lock_len = 0;
        other.want_lock = false;
        return *this;
    }

    bool lock() {
        unlock();
        want_lock = true;
#if !defined(_WIN32)
        if (data.empty()) return false;
        const long ps = ::sysconf(_SC_PAGESIZE);
        if (ps <= 0) return false;
        const uintptr_t page = static_cast<uintptr_t>(ps);
        const uintptr_t begin = reinterpret_cast<uintptr_t>(data.data());
        const uintptr_t end = begin + data.size();
        // Lock only strictly interior whole pages so munlock never touches adjacent heap blocks.
        const uintptr_t lo = (begin + page - 1) & ~(page - 1);
        const uintptr_t hi = end & ~(page - 1);
        if (hi <= lo) return false;
        const size_t len = static_cast<size_t>(hi - lo);
#if defined(__linux__)
        size_t avail = 0;
        constexpr size_t kMinHeadroom = 512ull << 20;
        if (detail::checkpoint_mem_available_bytes(avail) && avail < kMinHeadroom) {
            static std::atomic<bool> warned_oom{false};
            if (!warned_oom.exchange(true)) {
                std::fprintf(stderr,
                             "warning: skipping checkpoint mlock: MemAvailable=%.1f MiB below 512 MiB headroom (continuing unlocked)\n",
                             double(avail) / (1024.0 * 1024.0));
            }
            return false;
        }
#endif
        if (::mlock(reinterpret_cast<void*>(lo), len) == 0) {
            lock_addr = reinterpret_cast<void*>(lo);
            lock_len = len;
            return true;
        }
        static std::atomic<bool> warned_rlimit{false};
        if (!warned_rlimit.exchange(true)) {
            std::fprintf(stderr,
                         "warning: checkpoint mlock failed (%.1f MiB, errno=%d %s); raise RLIMIT_MEMLOCK (ulimits.memlock=-1 in Docker) or pass --no-checkpoint-mlock\n",
                         double(len) / (1024.0 * 1024.0), errno, std::strerror(errno));
        }
        return false;
#else
        return false;
#endif
    }

    void unlock() noexcept {
#if !defined(_WIN32)
        if (lock_addr && lock_len) {
            (void)::munlock(lock_addr, lock_len);
        }
#endif
        lock_addr = nullptr;
        lock_len = 0;
        want_lock = false;
    }

    void clear() {
        unlock();
        data.clear();
    }

    bool is_locked() const { return lock_len != 0; }
    size_t locked_bytes() const { return lock_len; }
    size_t size() const { return data.size(); }
    bool empty() const { return data.empty(); }
};

struct PromptCheckpoint {
    std::vector<int> tokens;
    LockedBlob blob;
    size_t bytes() const { return tokens.size() * sizeof(int) + blob.size(); }
    bool is_locked() const { return blob.is_locked(); }
};

struct ParkedSlot {
    int kv_tokens = 0;
    LockedBlob kv_blob;
    std::vector<PromptCheckpoint> points;
    long long last_used = 0;

    size_t bytes() const {
        size_t total = kv_blob.size();
        for (const auto& pt : points) total += pt.bytes();
        return total;
    }
    bool is_locked() const {
        if (kv_blob.is_locked()) return true;
        for (const auto& pt : points) {
            if (pt.is_locked()) return true;
        }
        return false;
    }
};

// Thread-safe LRU host-RAM pool of parked contexts bounded by slot count and total byte budget.
class ParkedCheckpointPool {
   public:
    struct Match {
        ParkedSlot slot;
        size_t point_idx = 0;
        size_t match_len = 0;
    };

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        slots_.clear();
        total_bytes_ = 0;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return slots_.size();
    }

    size_t total_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_bytes_;
    }

    // Ensures room for `need_bytes` (1 new slot) before device-to-host allocation so RAM usage does not spike 2x.
    bool reserve_for(size_t need_bytes, int max_slots, size_t max_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (max_slots <= 0 || max_bytes == 0 || need_bytes > max_bytes) return false;
        evict_locked((size_t)(max_slots - 1), max_bytes - need_bytes);
        return true;
    }

    bool insert(ParkedSlot slot, int max_slots, size_t max_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t sz = slot.bytes();
        if (max_slots <= 0 || max_bytes == 0 || sz > max_bytes) return false;
        evict_locked((size_t)(max_slots - 1), max_bytes - sz);
        slot.last_used = ++clock_;
        slots_.push_back(std::move(slot));
        total_bytes_ += sz;
        return true;
    }

    // Finds and removes the parked slot with the longest prefix strictly exceeding `min_len`.
    bool take_best_match(const std::vector<int>& prompt, size_t min_len, Match& out) {
        std::lock_guard<std::mutex> lk(mu_);
        int best_si = -1;
        size_t best_pi = 0;
        size_t best_len = min_len;
        long long best_used = -1;
        for (int si = 0; si < (int)slots_.size(); ++si) {
            const ParkedSlot& s = slots_[si];
            for (size_t pi = 0; pi < s.points.size(); ++pi) {
                const auto& toks = s.points[pi].tokens;
                if (toks.empty() || toks.size() <= min_len || toks.size() > prompt.size()) continue;
                if (toks.size() < best_len) continue;
                if (toks.size() == best_len && s.last_used <= best_used) continue;
                if (std::equal(toks.begin(), toks.end(), prompt.begin())) {
                    best_si = si;
                    best_pi = pi;
                    best_len = toks.size();
                    best_used = s.last_used;
                }
            }
        }
        if (best_si < 0) return false;
        out.slot = std::move(slots_[best_si]);
        out.point_idx = best_pi;
        out.match_len = best_len;
        total_bytes_ -= out.slot.bytes();
        slots_.erase(slots_.begin() + best_si);
        return true;
    }

   private:
    void evict_locked(size_t target_max_slots, size_t target_max_bytes) {
        while (!slots_.empty() && (slots_.size() > target_max_slots || total_bytes_ > target_max_bytes)) {
            size_t lru = 0;
            for (size_t i = 1; i < slots_.size(); ++i) {
                if (slots_[i].last_used < slots_[lru].last_used) lru = i;
            }
            total_bytes_ -= slots_[lru].bytes();
            slots_.erase(slots_.begin() + (std::ptrdiff_t)lru);
        }
    }

    mutable std::mutex mu_;
    std::vector<ParkedSlot> slots_;
    size_t total_bytes_ = 0;
    long long clock_ = 0;
};

}  // namespace qv::server
