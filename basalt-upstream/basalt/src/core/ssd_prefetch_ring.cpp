// src/core/ssd_prefetch_ring.cpp - Asynchronous IOCP ring pool for SSD-resident experts.
#include "basalt/core/ssd_prefetch_ring.hpp"

#include "basalt/core/expert_source.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <chrono>
#include <limits>

namespace basalt::core {

namespace {
constexpr size_t kAlign = platform::DirectFile::alignment();

size_t round_up_align(size_t n) {
    return (n + kAlign - 1) & ~(kAlign - 1);
}
}  // namespace

SsdPrefetchRing::~SsdPrefetchRing() { close(); }

bool SsdPrefetchRing::open(const ExpertSource& src, uint64_t max_blob_bytes, int slots, int io_workers, std::string& err) {
    close();
    err.clear();
    if (slots <= 0 || max_blob_bytes == 0) {
        err = "SsdPrefetchRing: invalid slots or blob size";
        return false;
    }
    const std::string& path = src.file_path();
    if (path.empty()) {
        err = "SsdPrefetchRing: source has no backing file path";
        return false;
    }
    // Critical on Windows: the pack file also has a MapViewOfFile mapping, so mapped_elsewhere=true must be set
    // to prevent NTFS from serializing unbuffered reads one at a time.
    if (!file_.open(path, err, io_workers, /*mapped_elsewhere=*/true)) {
        return false;
    }
    const size_t stride = round_up_align(static_cast<size_t>(max_blob_bytes) + kAlign);
    const size_t total = static_cast<size_t>(slots) * stride;
    void* mem = platform::DirectFile::alloc_aligned(total);
    if (mem == nullptr) {
        file_.close();
        err = "SsdPrefetchRing: failed to allocate aligned slab";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        src_ = &src;
        slab_ = static_cast<uint8_t*>(mem);
        slab_bytes_ = total;
        slot_stride_ = stride;
        slots_.assign(static_cast<size_t>(slots), Slot{});
        index_.clear();
        index_.reserve(static_cast<size_t>(slots) * 2);
        submit_q_.clear();
        quit_ = false;
        clock_ = 0;
        inflight_ = 0;
        hits_.store(0, std::memory_order_relaxed);
        misses_.store(0, std::memory_order_relaxed);
        prefetches_.store(0, std::memory_order_relaxed);
        wait_us_.store(0, std::memory_order_relaxed);
        open_.store(true, std::memory_order_release);
    }
    try {
        io_thread_ = std::thread([this] { io_loop(); });
    } catch (const std::exception& e) {
        err = std::string("SsdPrefetchRing: failed to start IO thread: ") + e.what();
        close();
        return false;
    }
    return true;
}

void SsdPrefetchRing::close() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_.exchange(false, std::memory_order_acq_rel) && !io_thread_.joinable() && slab_ == nullptr &&
            !file_.is_open()) {
            return;
        }
        quit_ = true;
        submit_q_.clear();
    }
    cv_.notify_all();
    if (file_.is_open()) file_.wake();
    if (io_thread_.joinable()) io_thread_.join();
    // DirectFile::close() cancels and drains every kernel read before we free slab_.
    file_.close();
    std::lock_guard<std::mutex> lk(mu_);
    if (slab_ != nullptr) {
        platform::DirectFile::free_aligned(slab_);
        slab_ = nullptr;
    }
    slab_bytes_ = 0;
    slot_stride_ = 0;
    slots_.clear();
    index_.clear();
    submit_q_.clear();
    src_ = nullptr;
    inflight_ = 0;
}

void SsdPrefetchRing::io_loop() {
    std::vector<SubmitReq> batch;
    std::vector<platform::Completion> failed;
    platform::Completion comps[64];
    std::string err;
    for (;;) {
        batch.clear();
        bool should_quit = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            batch.swap(submit_q_);
            should_quit = quit_;
        }
        if (should_quit && batch.empty()) break;

        failed.clear();
        for (const SubmitReq& r : batch) {
            uint8_t* dst = slab_ + static_cast<size_t>(r.idx) * slot_stride_;
            if (!file_.submit(r.off, dst, r.len, r.tag, err)) {
                failed.push_back(platform::Completion{r.tag, 0, false});
            }
        }
        if (!failed.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                apply_completions_locked(failed.data(), static_cast<int>(failed.size()));
            }
            cv_.notify_all();
        }
        if (should_quit) break;

        // Drain any already-queued completions before sleeping, or sleep until IOCP completion or wake().
        const int n = file_.wait(comps, 64, -1);
        if (n > 0) {
            bool any_real = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (int i = 0; i < n; ++i) {
                    if (comps[i].tag != platform::DirectFile::WAKE_TAG) {
                        any_real = true;
                        break;
                    }
                }
                if (any_real) apply_completions_locked(comps, n);
            }
            if (any_real) cv_.notify_all();
        }
    }
}

void SsdPrefetchRing::apply_completions_locked(const platform::Completion* comps, int count) {
    for (int i = 0; i < count; ++i) {
        if (comps[i].tag == platform::DirectFile::WAKE_TAG) continue;
        const int idx = static_cast<int>(static_cast<uint32_t>(comps[i].tag));
        const uint32_t gen = static_cast<uint32_t>(comps[i].tag >> 32);
        if (idx < 0 || idx >= static_cast<int>(slots_.size())) continue;
        Slot& s = slots_[static_cast<size_t>(idx)];
        if (s.state != State::InFlight || s.gen != gen) continue;
        s.state = State::Ready;
        s.ok = comps[i].ok && static_cast<uint64_t>(comps[i].bytes) >= static_cast<uint64_t>(s.skip) + s.blob_bytes;
        if (inflight_ > 0) --inflight_;
    }
}

int SsdPrefetchRing::alloc_slot_locked() {
    // 1. Prefer an Empty slot.
    for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
        if (slots_[static_cast<size_t>(i)].state == State::Empty) return i;
    }
    // 2. Otherwise evict LRU among Ready, unpinned slots. Never evict InFlight or pinned slots.
    int best = -1;
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
        const Slot& s = slots_[static_cast<size_t>(i)];
        if (s.state == State::Ready && !s.pinned && s.stamp < oldest) {
            oldest = s.stamp;
            best = i;
        }
    }
    if (best >= 0) {
        index_.erase(slots_[static_cast<size_t>(best)].key);
        slots_[static_cast<size_t>(best)].state = State::Empty;
    }
    return best;
}

const uint8_t* SsdPrefetchRing::slot_ptr_locked(int idx) const {
    const Slot& s = slots_[static_cast<size_t>(idx)];
    return slab_ + static_cast<size_t>(idx) * slot_stride_ + s.skip;
}

int SsdPrefetchRing::submit_one_locked(int64_t layer, int64_t expert, bool pin, bool is_prefetch, bool& queued_io) {
    if (src_ == nullptr || layer < 0 || expert < 0) return 0;
    if (src_->resident_blob(layer, expert) != nullptr) return 0;

    const uint64_t key = make_key(layer, expert);
    auto it = index_.find(key);
    if (it != index_.end()) {
        Slot& s = slots_[static_cast<size_t>(it->second)];
        if (s.state == State::InFlight || (s.state == State::Ready && s.ok)) {
            s.stamp = ++clock_;
            if (pin) s.pinned = true;
            if (!is_prefetch) hits_.fetch_add(1, std::memory_order_relaxed);
            return 1;
        }
        // Failed previous Ready slot: drop and re-submit.
        index_.erase(it);
        s.state = State::Empty;
        s.pinned = false;
    }

    // Reserve at least half of the ring's in-flight capacity for mandatory active-layer misses so speculative
    // cross-layer prefetching never fills all slots with InFlight reads and starves the current layer.
    if (is_prefetch) {
        const int max_pf_inflight = std::max(1, static_cast<int>(slots_.size()) / 2);
        if (inflight_ >= max_pf_inflight) return 0;
    }

    uint64_t file_off = 0, blob_bytes = 0;
    if (!src_->file_location(layer, expert, file_off, blob_bytes) || blob_bytes == 0) return 0;
    const uint64_t read_off = file_off & ~static_cast<uint64_t>(kAlign - 1);
    const uint32_t skip = static_cast<uint32_t>(file_off - read_off);
    const uint64_t read_end = (file_off + blob_bytes + kAlign - 1) & ~static_cast<uint64_t>(kAlign - 1);
    const uint64_t read_len64 = read_end - read_off;
    if (read_len64 == 0 || read_len64 > slot_stride_ || read_len64 > std::numeric_limits<uint32_t>::max()) return 0;

    const int idx = alloc_slot_locked();
    if (idx < 0) return 0;

    Slot& s = slots_[static_cast<size_t>(idx)];
    s.key = key;
    s.layer = layer;
    s.expert = expert;
    s.gen = s.gen + 1u;
    s.skip = skip;
    s.blob_bytes = blob_bytes;
    s.stamp = ++clock_;
    s.state = State::InFlight;
    s.ok = false;
    s.pinned = pin;
    index_[key] = idx;
    ++inflight_;

    submit_q_.push_back(SubmitReq{idx, read_off, static_cast<uint32_t>(read_len64), make_tag(idx, s.gen)});
    queued_io = true;
    if (is_prefetch) prefetches_.fetch_add(1, std::memory_order_relaxed);
    else misses_.fetch_add(1, std::memory_order_relaxed);
    return 1;
}

int SsdPrefetchRing::prefetch_async(int64_t layer, const int32_t* experts, int n) {
    if (!is_open() || experts == nullptr || n <= 0) return 0;
    int submitted = 0;
    bool queued_io = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_.load(std::memory_order_relaxed) || quit_) return 0;
        for (int i = 0; i < n; ++i) {
            submitted += submit_one_locked(layer, experts[i], /*pin=*/false, /*is_prefetch=*/true, queued_io);
        }
    }
    if (queued_io) file_.wake();
    return submitted;
}

int SsdPrefetchRing::submit_layer_misses(int64_t layer, const int32_t* experts, int n) {
    if (!is_open() || experts == nullptr || n <= 0) return 0;
    int active = 0;
    bool queued_io = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_.load(std::memory_order_relaxed) || quit_) return 0;
        for (int i = 0; i < n; ++i) {
            active += submit_one_locked(layer, experts[i], /*pin=*/true, /*is_prefetch=*/false, queued_io);
        }
    }
    if (queued_io) file_.wake();
    return active;
}

const uint8_t* SsdPrefetchRing::try_get_ready(int64_t layer, int64_t expert) {
    if (!is_open() || layer < 0 || expert < 0) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t key = make_key(layer, expert);
    auto it = index_.find(key);
    if (it == index_.end()) return nullptr;
    Slot& s = slots_[static_cast<size_t>(it->second)];
    if (s.state == State::Ready && s.ok) {
        s.stamp = ++clock_;
        s.pinned = true;
        return slot_ptr_locked(it->second);
    }
    return nullptr;
}

const uint8_t* SsdPrefetchRing::wait_ready(int64_t layer, int64_t expert) {
    if (!is_open() || layer < 0 || expert < 0) return nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t key = make_key(layer, expert);
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] {
        if (!open_.load(std::memory_order_relaxed) || quit_) return true;
        auto it = index_.find(key);
        return it == index_.end() || slots_[static_cast<size_t>(it->second)].state != State::InFlight;
    });
    if (!open_.load(std::memory_order_relaxed) || quit_) return nullptr;
    auto it = index_.find(key);
    if (it == index_.end()) return nullptr;
    Slot& s = slots_[static_cast<size_t>(it->second)];
    if (s.state != State::Ready || !s.ok) return nullptr;
    s.stamp = ++clock_;
    s.pinned = true;
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
    if (us > 0) wait_us_.fetch_add(static_cast<uint64_t>(us), std::memory_order_relaxed);
    return slot_ptr_locked(it->second);
}

void SsdPrefetchRing::release_layer(int64_t layer) {
    if (!is_open()) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (Slot& s : slots_) {
        if (s.layer == layer && s.pinned) s.pinned = false;
    }
}

}  // namespace basalt::core
