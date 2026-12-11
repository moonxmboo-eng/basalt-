#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

/// Effective lower bound (in expert slots) for elastic KV shrink protection.
inline int64_t effective_cache_floor_slots(int64_t prefill_floor, int64_t min_slots_opt, int64_t full_slots) {
    int64_t floor = prefill_floor;
    if (min_slots_opt > 0) floor = std::max(floor, min_slots_opt);
    if (full_slots > 0) floor = std::min(floor, full_slots);
    return std::max<int64_t>(0, floor);
}

inline int64_t default_soft_floor_for_context(int64_t max_context) {
    return max_context > 131072 ? 1850 : 1600;
}

inline int64_t resolve_soft_floor_slots(int64_t prefill_floor, int64_t min_slots_opt,
                                        int64_t max_context, int64_t full_slots) {
    const int64_t opt = min_slots_opt < 0 ? default_soft_floor_for_context(max_context) : min_slots_opt;
    return effective_cache_floor_slots(prefill_floor, opt, full_slots);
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

/// True when DXGI local VRAM usage exceeds 98% of the OS budget: elastic KV must not
/// consume additional unallocated VRAM headroom (only 1:1 trade against xcache down to soft_floor)
/// and must only map the current turn's required cells.
inline bool dxgi_kv_cap_active(uint64_t dxgi_used_b, uint64_t dxgi_budget_b, bool dxgi_ok) {
    return dxgi_ok && dxgi_budget_b > 0 && (double) dxgi_used_b > (double) dxgi_budget_b * 0.98;
}

inline bool detect_sysmem_fallback_risk(const GuardInput& in) {
    if (!in.dxgi_ok || in.dxgi_budget_b == 0) return false;
    const bool severe_over = (double) in.dxgi_used_b >= (double) in.dxgi_budget_b * 1.15;
    const bool vram_tight = in.vram_free_b > 0 && in.vram_reserve_b > 0 && in.vram_free_b < in.vram_reserve_b;
    return severe_over || (in.dxgi_used_b >= in.dxgi_budget_b && vram_tight);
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
    const uint64_t vram_l2_thresh =
        in.vram_reserve_b > 0 ? std::min<uint64_t>(in.vram_reserve_b, 192ull << 20) : (192ull << 20);
    const bool vram_l2 = vram_known && in.vram_free_b < vram_l2_thresh;
    const bool dxgi_l2 =
        in.dxgi_ok && in.dxgi_budget_b > 0 &&
        ((double) in.dxgi_used_b >= (double) in.dxgi_budget_b * 1.15 ||
         (in.dxgi_used_b >= in.dxgi_budget_b && vram_known && in.vram_free_b < (192ull << 20)));
    if (ram_l2 || vram_l2 || dxgi_l2) return 2;

    const bool ram_l1 = ram_known && in.ram_free_b < in.ram_reserve_b;
    const bool vram_l1 = vram_known && in.vram_reserve_b > 0 && in.vram_free_b < in.vram_reserve_b;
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
    static constexpr int kStallRecoverStreak = 8;
    int base_cap = 4;
    int cap = 4;
    int heavy_slow_streak = 0;
    int mid_slow_streak = 0;
    int fast_streak = 0;
    int stall_recover_streak = 0;

    int min_normal_cap() const { return std::min(base_cap, 2); }

    void init(int s) {
        base_cap = std::max(1, s);
        cap = base_cap;
        heavy_slow_streak = 0;
        mid_slow_streak = 0;
        fast_streak = 0;
        stall_recover_streak = 0;
    }

    bool observe_window(double window_ms, int guard_level) {
        const int prev = cap;
        const int floor_cap = min_normal_cap();

        // Recover quickly from stall-induced cap=1 back to floor_cap (2) once windows stop stalling.
        if (cap < floor_cap) {
            if (window_ms > 0.0 && window_ms < 140.0 && guard_level < 3) {
                if (++stall_recover_streak >= kStallRecoverStreak) {
                    cap = floor_cap;
                    stall_recover_streak = 0;
                    fast_streak = 0;
                }
            } else {
                stall_recover_streak = 0;
            }
            return cap != prev;
        }

        // Never clamp below floor_cap (2 when base_cap >= 2) during slow windows or guard levels:
        // T=1 verification reads the same MoE expert weights as T=2 for half the tokens/window.
        if (guard_level >= 2) {
            cap = std::min(cap, floor_cap);
            heavy_slow_streak = 0;
            mid_slow_streak = 0;
            fast_streak = 0;
            return cap != prev;
        }
        if (window_ms >= 140.0) {
            ++heavy_slow_streak;
            mid_slow_streak = 0;
            fast_streak = 0;
            if (heavy_slow_streak >= 2) {
                cap = std::min(cap, floor_cap);
                heavy_slow_streak = 0;
            }
        } else if (window_ms >= 90.0 || guard_level >= 1) {
            heavy_slow_streak = 0;
            ++mid_slow_streak;
            fast_streak = 0;
            if (mid_slow_streak >= 4) {
                cap = std::min(cap, floor_cap);
                mid_slow_streak = 0;
            }
        } else {
            heavy_slow_streak = 0;
            mid_slow_streak = 0;
            if (window_ms > 0.0 && window_ms < 70.0 && guard_level == 0) {
                if (++fast_streak >= kFastRecoverStreak) {
                    cap = base_cap;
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
        stall_recover_streak = 0;
        return cap != prev;
    }

    int effective_cap(int max_s) const {
        const int m = std::max(1, max_s);
        return std::clamp(cap, 1, m);
    }
};

}  // namespace basalt::models::qwen4exp::serve
