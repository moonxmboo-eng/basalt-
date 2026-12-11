#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

/// Effective lower bound (in expert slots) that elastic KV shrink must never breach.
inline int64_t effective_cache_floor_slots(int64_t prefill_floor, int64_t min_slots_opt, int64_t full_slots) {
    int64_t floor = prefill_floor;
    if (min_slots_opt > 0) floor = std::max(floor, min_slots_opt);
    if (full_slots > 0) floor = std::min(floor, full_slots);
    return std::max<int64_t>(0, floor);
}

struct GuardInput {
    uint64_t ram_free_b = 0;
    uint64_t ram_reserve_b = 0;
    uint64_t vram_free_b = 0;
    uint64_t vram_reserve_b = 0;
    uint64_t dxgi_used_b = 0;
    uint64_t dxgi_budget_b = 0;
    bool dxgi_ok = false;
};

inline bool detect_sysmem_fallback_risk(const GuardInput& in) {
    if (!in.dxgi_ok || in.dxgi_budget_b == 0) return false;
    return in.dxgi_used_b >= in.dxgi_budget_b || (double) in.dxgi_used_b >= (double) in.dxgi_budget_b * 0.96;
}

inline int evaluate_guard_raw_level(const GuardInput& in) {
    const bool ram_known = in.ram_free_b > 0 && in.ram_reserve_b > 0;
    const bool vram_known = in.vram_free_b > 0;
    const bool ram_l3 = ram_known && in.ram_free_b < (1024ull << 20);
    const bool vram_l3 = vram_known && in.vram_free_b < (128ull << 20);
    if (ram_l3 || vram_l3) return 3;

    const uint64_t ram_l2_thresh =
        in.ram_reserve_b > (512ull << 20) ? std::max<uint64_t>(in.ram_reserve_b - (512ull << 20), 1536ull << 20) : (1536ull << 20);
    const bool ram_l2 = ram_known && in.ram_free_b < ram_l2_thresh;
    const bool vram_l2 = vram_known && in.vram_reserve_b > 0 && in.vram_free_b < in.vram_reserve_b;
    const bool dxgi_l2 = in.dxgi_ok && in.dxgi_budget_b > 0 && in.dxgi_used_b >= in.dxgi_budget_b;
    if (ram_l2 || vram_l2 || dxgi_l2) return 2;

    const bool ram_l1 = ram_known && in.ram_free_b < in.ram_reserve_b;
    const bool vram_l1 = vram_known && in.vram_reserve_b > 0 && in.vram_free_b < in.vram_reserve_b + (64ull << 20);
    if (ram_l1 || vram_l1 || detect_sysmem_fallback_risk(in)) return 1;
    return 0;
}

struct GuardHysteresis {
    static constexpr int kRecoverStreak = 16;
    int level = 0;
    int clear_streak = 0;

    bool update(const GuardInput& in) {
        const int raw = evaluate_guard_raw_level(in);
        const int prev = level;
        if (raw > level) {
            level = raw;
            clear_streak = 0;
        } else if (raw < level) {
            ++clear_streak;
            if (clear_streak >= kRecoverStreak) {
                --level;
                clear_streak = 0;
            }
        } else {
            clear_streak = 0;
        }
        return level != prev;
    }
};

struct SpecWindowGuard {
    static constexpr int kFastRecoverStreak = 32;
    int base_cap = 4;
    int cap = 4;
    int heavy_slow_streak = 0;
    int mid_slow_streak = 0;
    int fast_streak = 0;

    void init(int s) {
        base_cap = std::max(1, s);
        cap = base_cap;
        heavy_slow_streak = 0;
        mid_slow_streak = 0;
        fast_streak = 0;
    }

    bool observe_window(double window_ms, int guard_level) {
        const int prev = cap;
        if (guard_level >= 3) {
            cap = 1;
            heavy_slow_streak = 0;
            mid_slow_streak = 0;
            fast_streak = 0;
            return cap != prev;
        }
        if (guard_level >= 2 && cap > 2) {
            cap = 2;
            fast_streak = 0;
        }
        if (window_ms >= 140.0) {
            ++heavy_slow_streak;
            mid_slow_streak = 0;
            fast_streak = 0;
            if (heavy_slow_streak >= 2) {
                cap = cap > 2 ? 2 : 1;
                heavy_slow_streak = 0;
            }
        } else if (window_ms >= 90.0 || guard_level >= 1) {
            heavy_slow_streak = 0;
            ++mid_slow_streak;
            fast_streak = 0;
            if (mid_slow_streak >= 4) {
                cap = std::min(cap, 2);
                mid_slow_streak = 0;
            }
        } else {
            heavy_slow_streak = 0;
            mid_slow_streak = 0;
            if (window_ms > 0.0 && window_ms < 55.0 && guard_level == 0) {
                if (++fast_streak >= kFastRecoverStreak) {
                    cap = cap < 2 ? std::min(base_cap, 2) : base_cap;
                    fast_streak = 0;
                }
            } else {
                fast_streak = 0;
            }
        }
        return cap != prev;
    }

    bool note_stall_recovery() {
        const int prev = cap;
        cap = 1;
        heavy_slow_streak = 0;
        mid_slow_streak = 0;
        fast_streak = 0;
        return cap != prev;
    }

    int effective_cap(int max_s) const {
        const int m = std::max(1, max_s);
        return std::clamp(cap, 1, m);
    }
};

}  // namespace basalt::models::qwen4exp::serve
