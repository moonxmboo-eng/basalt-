// include/basalt/core/ssd_prefetch_ring.hpp - Asynchronous IOCP ring pool for SSD-resident experts.
//
// Replaces synchronous MapViewOfFile page faults for experts not held in VRAM or RAM with overlapped DirectFile
// reads completed via an I/O completion port (`mapped_elsewhere = true` on Windows so NTFS runs reads concurrently).
// All DirectFile::submit() and DirectFile::wait() calls are owned by one dedicated `io_thread_` (matching Basalt's
// FileReads / PleReader threading contract) while caller threads enqueue requests and wait via `cv_`.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace basalt::core {

class ExpertSource;

class SsdPrefetchRing {
public:
    SsdPrefetchRing() = default;
    ~SsdPrefetchRing();
    SsdPrefetchRing(const SsdPrefetchRing&) = delete;
    SsdPrefetchRing& operator=(const SsdPrefetchRing&) = delete;

    /// Open the ring backed by `src.file_path()`. `max_blob_bytes` is the largest expert blob across layers.
    bool open(const ExpertSource& src, uint64_t max_blob_bytes, int slots, int io_workers, std::string& err);
    void close();
    bool is_open() const { return open_.load(std::memory_order_acquire); }

    /// Non-blocking cross-layer prefetch for predicted SSD misses. Returns requests active/submitted.
    int prefetch_async(int64_t layer, const int32_t* experts, int n);

    /// Submit required SSD misses for the active layer and pin their slots until `release_layer(layer)`.
    int submit_layer_misses(int64_t layer, const int32_t* experts, int n);

    /// Non-blocking check whether `(layer, expert)` is Ready in the ring. Pins the slot for the current layer if Ready.
    const uint8_t* try_get_ready(int64_t layer, int64_t expert);

    /// Wait until an in-flight (or ready) slot for `(layer, expert)` finishes; returns nullptr on failure or if absent.
    const uint8_t* wait_ready(int64_t layer, int64_t expert);

    /// Unpin all slots held for `layer` after layer execution completes.
    void release_layer(int64_t layer);

    int slots() const { return (int) slots_.size(); }
    uint64_t hits() const { return hits_.load(std::memory_order_relaxed); }
    uint64_t misses() const { return misses_.load(std::memory_order_relaxed); }
    uint64_t prefetches() const { return prefetches_.load(std::memory_order_relaxed); }
    uint64_t wait_us() const { return wait_us_.load(std::memory_order_relaxed); }

private:
    enum class State : uint8_t { Empty = 0, InFlight = 1, Ready = 2 };

    struct Slot {
        uint64_t key = 0;
        int64_t layer = -1;
        int64_t expert = -1;
        uint32_t gen = 0;
        uint32_t skip = 0;
        uint64_t blob_bytes = 0;
        uint64_t stamp = 0;
        State state = State::Empty;
        bool ok = false;
        bool pinned = false;
    };

    struct SubmitReq {
        int idx = -1;
        uint64_t off = 0;
        uint32_t len = 0;
        uint64_t tag = 0;
    };

    static uint64_t make_key(int64_t layer, int64_t expert) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(expert));
    }
    static uint64_t make_tag(int slot_idx, uint32_t gen) {
        return (static_cast<uint64_t>(gen) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(slot_idx));
    }

    void io_loop();
    void apply_completions_locked(const platform::Completion* comps, int count);
    int alloc_slot_locked();
    int submit_one_locked(int64_t layer, int64_t expert, bool pin, bool is_prefetch, bool& queued_io);
    const uint8_t* slot_ptr_locked(int idx) const;

    const ExpertSource* src_ = nullptr;
    platform::DirectFile file_;
    uint8_t* slab_ = nullptr;
    size_t slab_bytes_ = 0;
    size_t slot_stride_ = 0;

    std::atomic<bool> open_{false};
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Slot> slots_;
    std::unordered_map<uint64_t, int> index_;
    std::vector<SubmitReq> submit_q_;
    std::thread io_thread_;
    bool quit_ = false;
    uint64_t clock_ = 0;
    int inflight_ = 0;

    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
    std::atomic<uint64_t> prefetches_{0};
    std::atomic<uint64_t> wait_us_{0};
};

}  // namespace basalt::core
