#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

constexpr int kWaterlineMaxSsdDropPercent = 10;

struct WaterlineConfig {
    uint64_t high_water_b = 3584ull << 20;      // 3.5 GiB (calibrated for 16 GiB host active service RAM)
    uint64_t safety_margin_b = 3072ull << 20;   // 3.0 GiB reserve floor kept free when topping up
    uint64_t low_water_b = 2560ull << 20;       // 2.5 GiB (0.5 GiB hysteresis band below safety_margin)
    uint64_t idle_step_b = 256ull << 20;        // +256 MiB per 10 s idle tick
    uint64_t inflight_step_b = 64ull << 20;     // +64 MiB per 10 s window gap
    uint64_t evict_idle_b = 256ull << 20;
    uint64_t evict_inflight_b = 128ull << 20;
    double tick_interval_s = 10.0;
    int base_prefetch_k = 4;
    int charge_prefetch_k = 8;
    int base_ssd_budget = 5;
    int min_ssd_budget = 2;
    double max_ssd_drop_ratio = kWaterlineMaxSsdDropPercent / 100.0;
    double warn_ssd_drop_ratio = 0.08;          // 8% pre-emptive throttle block
    double clear_ssd_drop_ratio = 0.06;         // <= 6% allows relaxing drop-cap floor lock
    int drop_cap_hold_ticks_cfg = 6;            // 60 s hold (6 * 10 s ticks) to prevent budget oscillation
};

struct WaterlineSample {
    uint64_t ram_avail_b = 0;
    uint64_t ram_total_b = 0;
    uint64_t ram_tier_b = 0;
    uint64_t top_up_b = 0;
    int guard_level = 0;
    bool adapt_frozen = false;
    bool in_flight = false;
    bool recent_kv_grow = false;
    bool ram_topup_exhausted = false;
    double staging_ms_ema = 0.0;
    double win_ms_ema = 0.0;
    double io_read_mib_s = 0.0;
    double adapt_in_mib_s = 0.0;
    uint64_t ssd_entries_delta = 0;
    double ssd_drop_ratio = 0.0;
};

struct WaterlineDecision {
    enum class Action {
        None,
        EvictRam,
        TopUpRam,
        ThrottleSsd,
        ChargeSsd,
        RaiseSsdBudgetDropCap,
    };
    Action action = Action::None;
    uint64_t ram_bytes = 0;
    uint64_t ram_total_cap_b = 0;
    int next_prefetch_k = -1;
    int next_ssd_budget = -1;
    bool drop_cap_alarm = false;
    const char* reason = "none";
};

/// Unified P0-5 (RAM tier waterline) + P0-6 (SSD path charge/discharge) 10s-tick controller.
/// Enforces strict priority: P0-2 > P0-5 > P0-6, changing at most one notch per tick.
struct WaterlineController {
    WaterlineConfig cfg{};
    int live_prefetch_k = 4;
    int live_ssd_budget = 5;
    // Drop-cap anti-oscillation floor: 0 = unlocked, >0 = min budget locked, -1 = unlimited (budget=0) locked.
    int drop_cap_floor_budget = 0;
    int drop_cap_hold_ticks = 0;
    bool initialized = false;

    void init(const WaterlineConfig& c) {
        cfg = c;
        live_prefetch_k = std::max(0, c.base_prefetch_k);
        live_ssd_budget = std::max(0, c.base_ssd_budget);
        drop_cap_floor_budget = 0;
        drop_cap_hold_ticks = 0;
        initialized = true;
    }

    static uint64_t compute_ram_cap(uint64_t ram_total_b, uint64_t ram_tier_b, uint64_t ram_avail_b) {
        const uint64_t avail_half = ram_tier_b + (ram_avail_b / 2);
        if (ram_total_b > 0) return std::min<uint64_t>(ram_total_b / 2, avail_half);
        return avail_half;
    }

    /// Escalate live_ssd_budget to hold the 10% drop-ratio quality cap:
    ///   < base (e.g. 2/3) -> jump immediately to base (5)
    ///   5 -> 8 -> 12 -> 0 (unlimited)
    static int raise_budget_for_drop_cap(int cur, int base) {
        if (cur == 0) return 0;
        if (base > 0 && cur < base) return base;
        if (cur < 8) return 8;
        if (cur < 12) return 12;
        return 0;
    }

    WaterlineDecision evaluate(const WaterlineSample& s) {
        WaterlineDecision d{};
        d.next_prefetch_k = live_prefetch_k;
        d.next_ssd_budget = live_ssd_budget;
        d.ram_total_cap_b = compute_ram_cap(s.ram_total_b, s.ram_tier_b, s.ram_avail_b);

        if (!s.ram_topup_exhausted && drop_cap_hold_ticks > 0) --drop_cap_hold_ticks;
        const bool has_ssd_samples = s.ssd_entries_delta >= 100;
        const bool drop_cap_hit = has_ssd_samples && s.ssd_drop_ratio > cfg.max_ssd_drop_ratio;
        const bool drop_warn_hit = has_ssd_samples && s.ssd_drop_ratio >= cfg.warn_ssd_drop_ratio;
        if (drop_cap_hold_ticks == 0 && drop_cap_floor_budget != 0 &&
            (!has_ssd_samples || s.ssd_drop_ratio <= cfg.clear_ssd_drop_ratio)) {
            drop_cap_floor_budget = 0;
        }

        // 0. Enforce SSD drop cap (<= 10%) first: jump back to >= base (5) and escalate 5->8->12->0 if needed,
        //    latching a 60 s hold window so throttling cannot oscillate 2<->3 every 10 s.
        if (drop_cap_hit) {
            d.drop_cap_alarm = true;
            drop_cap_hold_ticks = std::max(1, cfg.drop_cap_hold_ticks_cfg);
            if (cfg.base_ssd_budget > 0 && live_ssd_budget != 0) {
                const int raised = raise_budget_for_drop_cap(live_ssd_budget, cfg.base_ssd_budget);
                live_ssd_budget = raised;
                drop_cap_floor_budget = (raised == 0) ? -1 : raised;
                d.action = WaterlineDecision::Action::RaiseSsdBudgetDropCap;
                d.next_ssd_budget = live_ssd_budget;
                d.reason = "ssd_drop_cap_exceeded";
                return d;
            }
            drop_cap_floor_budget = -1;
        }

        // 1. P0-5 eviction on low available RAM (< 2.5 GiB) takes highest memory-safety priority.
        if (s.ram_avail_b > 0 && s.ram_avail_b < cfg.low_water_b && s.top_up_b > 0) {
            d.action = WaterlineDecision::Action::EvictRam;
            d.ram_bytes = std::min<uint64_t>(s.top_up_b, s.in_flight ? cfg.evict_inflight_b : cfg.evict_idle_b);
            d.reason = "ram_low_water";
            return d;
        }

        const bool budget_cut_blocked =
            drop_cap_hit || drop_warn_hit || drop_cap_hold_ticks > 0 || drop_cap_floor_budget != 0;

        // Helper for stepping SSD throttle down one notch (prefetch first, then budget only when
        // real SSD/PCIe congestion exists and pre-emptive 8% / 60 s drop-cap guards allow it).
        auto try_throttle_ssd = [&](const char* why, bool allow_budget_cut) -> bool {
            if (live_prefetch_k > cfg.base_prefetch_k) {
                live_prefetch_k = cfg.base_prefetch_k;
                d.action = WaterlineDecision::Action::ThrottleSsd;
                d.next_prefetch_k = live_prefetch_k;
                d.reason = why;
                return true;
            }
            if (live_prefetch_k > 0) {
                live_prefetch_k = 0;
                d.action = WaterlineDecision::Action::ThrottleSsd;
                d.next_prefetch_k = live_prefetch_k;
                d.reason = why;
                return true;
            }
            if (allow_budget_cut && !budget_cut_blocked && cfg.base_ssd_budget > 0 &&
                live_ssd_budget > cfg.min_ssd_budget) {
                live_ssd_budget = (live_ssd_budget > 3) ? 3 : cfg.min_ssd_budget;
                d.action = WaterlineDecision::Action::ThrottleSsd;
                d.next_ssd_budget = live_ssd_budget;
                d.reason = why;
                return true;
            }
            return false;
        };

        const bool real_ssd_io_pressure =
            s.in_flight && (s.staging_ms_ema >= 8.0 || s.io_read_mib_s >= 150.0 || s.adapt_in_mib_s >= 256.0);

        // 2. P0-2 breaker frozen or guard L2+: prohibit RAM top-up; always stop prefetch first,
        //    and only cut live_ssd_budget when actual in-flight SSD/PCIe congestion is observed.
        if (s.adapt_frozen || s.guard_level >= 2) {
            if (try_throttle_ssd(s.adapt_frozen ? "p02_frozen_throttle" : "guard_l2_throttle",
                                 real_ssd_io_pressure)) {
                return d;
            }
            return d;
        }

        // 3. P0-5 RAM top-up when RAM >= 3.5 GiB (leaving >= 3.0 GiB margin), L0, not frozen,
        //    no recent KV grow contention, and top-up candidates are not exhausted.
        if (!s.ram_topup_exhausted && s.ram_avail_b >= cfg.high_water_b && s.guard_level == 0 &&
            !s.recent_kv_grow && d.ram_total_cap_b > s.ram_tier_b) {
            const uint64_t headroom =
                s.ram_avail_b > cfg.safety_margin_b ? (s.ram_avail_b - cfg.safety_margin_b) : 0;
            const uint64_t cap_room = d.ram_total_cap_b - s.ram_tier_b;
            const uint64_t want = s.in_flight ? cfg.inflight_step_b : cfg.idle_step_b;
            const uint64_t step = std::min({want, headroom, cap_room});
            if (step >= (32ull << 20)) {
                d.action = WaterlineDecision::Action::TopUpRam;
                d.ram_bytes = step;
                d.reason = s.in_flight ? "ram_high_water_gap" : "ram_high_water_idle";
                return d;
            }
        }

        // 4. P0-6 SSD discharge only under real in-flight SSD/PCIe saturation (do not mis-throttle
        //    ssd_budget on idle ticks or pure VRAM-verify slow windows with idle disk).
        const bool ssd_heavy_congested =
            s.in_flight &&
            (s.staging_ms_ema >= 15.0 || s.io_read_mib_s >= 200.0 || s.adapt_in_mib_s >= 512.0 ||
             (s.guard_level >= 1 && s.staging_ms_ema >= 8.0));
        if (ssd_heavy_congested) {
            if (try_throttle_ssd("ssd_congested", true)) return d;
            return d;
        }
        if (s.in_flight && s.guard_level >= 1) {
            if (try_throttle_ssd("guard_l1_prefetch_off", false)) return d;
            return d;
        }

        // 5. P0-6 SSD charge when drive is quiet, L0, not frozen, and RAM has >= 3.0 GiB safety margin.
        const bool ssd_idle_ready =
            s.guard_level == 0 && !s.adapt_frozen && s.ram_avail_b >= cfg.safety_margin_b &&
            s.io_read_mib_s < 150.0 && (!s.in_flight || (s.staging_ms_ema < 6.0 && s.win_ms_ema < 65.0));
        if (ssd_idle_ready) {
            if (cfg.base_ssd_budget > 0 && live_ssd_budget > 0 && live_ssd_budget < cfg.base_ssd_budget) {
                live_ssd_budget = (live_ssd_budget < 3) ? std::min(3, cfg.base_ssd_budget) : cfg.base_ssd_budget;
                d.action = WaterlineDecision::Action::ChargeSsd;
                d.next_ssd_budget = live_ssd_budget;
                d.reason = "ssd_charge_restore_budget";
                return d;
            }
            if (!s.in_flight && drop_cap_hold_ticks == 0 && drop_cap_floor_budget == 0 && !drop_warn_hit &&
                cfg.base_ssd_budget > 0 && (live_ssd_budget == 0 || live_ssd_budget > cfg.base_ssd_budget)) {
                live_ssd_budget = cfg.base_ssd_budget;
                d.action = WaterlineDecision::Action::ChargeSsd;
                d.next_ssd_budget = live_ssd_budget;
                d.reason = "ssd_charge_normalize_budget";
                return d;
            }
            if (live_prefetch_k < cfg.base_prefetch_k) {
                live_prefetch_k = cfg.base_prefetch_k;
                d.action = WaterlineDecision::Action::ChargeSsd;
                d.next_prefetch_k = live_prefetch_k;
                d.reason = "ssd_charge_restore_prefetch";
                return d;
            }
            if (cfg.base_prefetch_k > 0 && live_prefetch_k < cfg.charge_prefetch_k) {
                live_prefetch_k = cfg.charge_prefetch_k;
                d.action = WaterlineDecision::Action::ChargeSsd;
                d.next_prefetch_k = live_prefetch_k;
                d.reason = "ssd_charge_boost_prefetch";
                return d;
            }
        }

        return d;
    }
};

}  // namespace basalt::models::qwen4exp::serve
