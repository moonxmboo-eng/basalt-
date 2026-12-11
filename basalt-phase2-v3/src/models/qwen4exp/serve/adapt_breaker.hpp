#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

struct AdaptBreakerCfg {
    int64_t budget_250 = 2000;
    int freeze_rounds = 32;
    uint64_t max_req_bytes = 8ull << 30;
    int base_adapt_every = 8;
};

/// Sliding 250-round + per-request copy circuit breaker for adaptive swaps.
struct AdaptBreaker {
    static constexpr size_t kWinRounds = 250;

    AdaptBreakerCfg cfg{};
    std::array<int64_t, kWinRounds> ring{};
    size_t ring_idx = 0;
    size_t ring_count = 0;
    int64_t swaps_250 = 0;
    uint64_t req_in_bytes = 0;
    bool frozen = false;
    int freeze_left = 0;
    int64_t freeze_trips = 0;
    const char* trip_reason = "none";

    void init(const AdaptBreakerCfg& c) {
        cfg = c;
        ring.fill(0);
        ring_idx = 0;
        ring_count = 0;
        swaps_250 = 0;
        req_in_bytes = 0;
        frozen = false;
        freeze_left = 0;
        freeze_trips = 0;
        trip_reason = "none";
    }

    int effective_adapt_every() const {
        const int base = std::max(1, cfg.base_adapt_every);
        return frozen ? std::max(base * 4, 32) : base;
    }

    bool ssd_allowed() const { return !frozen; }

    size_t effective_swap_cap(size_t base_swaps, bool saturated, size_t sat_boost) const {
        if (!frozen) return saturated ? base_swaps * sat_boost : base_swaps;
        if (cfg.max_req_bytes > 0 && req_in_bytes >= cfg.max_req_bytes) return 0;
        return std::max<size_t>(1, base_swaps / 4);
    }

    void reset_request() { req_in_bytes = 0; }

    void note_copied_bytes(uint64_t bytes) { req_in_bytes += bytes; }

    /// Forces freeze for at least `rounds` adaptive rounds; returns true if state transitioned to frozen.
    bool force_freeze(int rounds, const char* reason = "guard") {
        const int r = std::max(1, rounds);
        freeze_left = std::max(freeze_left, r);
        trip_reason = reason;
        if (!frozen) {
            frozen = true;
            ++freeze_trips;
            return true;
        }
        return false;
    }

    /// Record one executed adaptive round; returns true when freeze transitions (tripped or thawed).
    bool record_round(int64_t swaps_added, bool& just_tripped, bool& just_thawed) {
        just_tripped = false;
        just_thawed = false;
        if (ring_count == kWinRounds) swaps_250 -= ring[ring_idx];
        else ++ring_count;
        ring[ring_idx] = std::max<int64_t>(0, swaps_added);
        swaps_250 += ring[ring_idx];
        ring_idx = (ring_idx + 1) % kWinRounds;

        const bool over_swaps = cfg.budget_250 > 0 && swaps_250 > cfg.budget_250;
        const bool over_bytes = cfg.max_req_bytes > 0 && req_in_bytes >= cfg.max_req_bytes;
        if (over_swaps || over_bytes) {
            const char* why = over_swaps ? "swap_budget_250" : "req_bytes_cap";
            if (!frozen) {
                frozen = true;
                freeze_left = std::max(1, cfg.freeze_rounds);
                ++freeze_trips;
                trip_reason = why;
                just_tripped = true;
                return true;
            }
            freeze_left = std::max(freeze_left, std::max(1, cfg.freeze_rounds));
            trip_reason = why;
            return false;
        }
        if (frozen && freeze_left > 0) {
            --freeze_left;
            if (freeze_left == 0) {
                frozen = false;
                trip_reason = "thawed";
                just_thawed = true;
                return true;
            }
        }
        return false;
    }
};

}  // namespace basalt::models::qwen4exp::serve
