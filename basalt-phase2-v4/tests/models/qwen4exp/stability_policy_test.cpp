#include "models/qwen4exp/serve/adapt_breaker.hpp"
#include "models/qwen4exp/serve/stability_policy.hpp"
#include "models/qwen4exp/serve/tier_waterline.hpp"

#include <cstdio>

using namespace basalt::models::qwen4exp::serve;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    check(effective_cache_floor_slots(384, 1900, 2400) == 1900,
          "P0-1: min_slots=1900 enforces 1900 slot floor above prefill floor");
    check(effective_cache_floor_slots(2100, 1900, 2400) == 2100,
          "P0-1: larger prefill floor wins over 1900");
    check(effective_cache_floor_slots(384, 3000, 2400) == 2400,
          "P0-1: floor clamps to full_slots when GPU holds fewer than min_slots");
    check(effective_cache_floor_slots(384, 0, 2400) == 384,
          "P0-1: min_slots=0 preserves legacy prefill-only floor");
    check(default_soft_floor_for_context(131072) == 1600,
          "P0-1(v4): 128k default soft floor calibrates to 1600 slots");
    check(default_soft_floor_for_context(262144) == 1850,
          "P0-1(v4): 256k default soft floor calibrates to 1850 slots");
    check(resolve_soft_floor_slots(384, -1, 131072, 2386) == 1600,
          "P0-1(v4): auto (-1) resolves 1600 at 128k leaving room for 114k KV");
    check(resolve_soft_floor_slots(384, -1, 262144, 2386) == 1850,
          "P0-1(v4): auto (-1) resolves 1850 at 256k");
    check(resolve_soft_floor_slots(384, 1500, 262144, 2386) == 1500,
          "P0-1(v4): explicit override wins over auto");
    check(resolve_soft_floor_slots(384, 0, 262144, 2386) == 384,
          "P0-1(v4): 0 disables soft floor boost cleanly");

    // P0-2 AdaptBreaker tests
    {
        AdaptBreaker br;
        br.init({2000, 32, 8ull << 30, 8});
        int longest_pause = 0, pause = 0;
        bool within_budget = true, tripped = false, thawed = false;
        for (int i = 0; i < 750; ++i) {
            if (i == 350) br.reset_request();
            const auto swaps = br.effective_swap_cap(16, true, 4);
            br.record_round((int64_t) swaps, tripped, thawed);
            within_budget &= br.swaps_250 <= 2000 && !br.frozen;
            pause = swaps == 0 ? pause + 1 : 0;
            longest_pause = std::max(longest_pause, pause);
        }
        check(within_budget && br.swaps_250 == 2000, "sustained demand uses the rolling swap budget");
        check(longest_pause == 0, "sustained demand retains capacity to adapt in every round");
        br.init({3, 32, 0, 8});
        int granted = 0;
        for (int i = 0; i < 500; ++i) {
            const int swaps = (int) br.effective_swap_cap(16, false, 4);
            br.record_round(swaps, tripped, thawed);
            granted += swaps;
            within_budget &= br.swaps_250 <= 3;
        }
        check(within_budget && granted == 6, "fractional round shares conserve a small rolling budget");
    }
    {
        AdaptBreaker br;
        br.init({2000, 4, 8ull << 30, 8});
        check(br.effective_adapt_every() == 8 && br.ssd_allowed(),
              "P0-2: initial adapt_every=8 and SSD allowed");
        bool tripped = false, thawed = false;
        for (int i = 0; i < 40; ++i) (void) br.record_round(50, tripped, thawed);
        check(!br.frozen && br.swaps_250 == 2000, "P0-2: exact 2000 swaps does not prematurely trip");
        const bool ch = br.record_round(1, tripped, thawed);
        check(ch && tripped && br.frozen && br.effective_adapt_every() == 32 && !br.ssd_allowed(),
              "P0-2: exceeding 2000 swaps trips freeze and extends adapt_every to 32");
        check(br.effective_swap_cap(16, true, 4) == 0,
              "P0-2(v4.1): freeze stops all swaps completely (cap == 0)");
        // Drain 250-round window down below budget
        for (int i = 0; i < 260; ++i) (void) br.record_round(0, tripped, thawed);
        check(!br.frozen && br.ssd_allowed(), "P0-2: breaker thaws after window drains and cooldown finishes");
    }
    {
        // P0-2(v4.1): budget clamping before trip + idle tick thaw
        AdaptBreaker br;
        br.init({2000, 32, 8ull << 30, 8});
        bool tripped = false, thawed = false;
        for (int i = 0; i < 39; ++i) (void) br.record_round(50, tripped, thawed);  // 1950
        (void) br.record_round(48, tripped, thawed);  // 1998
        check(br.effective_swap_cap(64, true, 4) == 2,
              "P0-2(v4.1): effective_swap_cap clamps to remaining budget_250 headroom");
        (void) br.record_round(2, tripped, thawed);  // 2000
        check(br.effective_swap_cap(16, false, 4) == 0,
              "P0-2(v4.1): hitting exact budget_250 caps further swaps to 0");
        (void) br.record_round(10, tripped, thawed);  // trip -> frozen
        check(br.frozen && br.effective_swap_cap(16, false, 4) == 0,
              "P0-2(v4.1): tripped breaker freezes all swaps");
        bool idle_thawed = false;
        for (int t = 0; t < 4 && br.frozen; ++t) (void) br.record_idle_tick(64, idle_thawed);
        check(!br.frozen && idle_thawed && br.swaps_250 == 0,
              "P0-2(v4.1): idle waterline ticks drain sliding window and thaw breaker");
    }
    {
        AdaptBreaker br;
        br.init({2000, 2, 100ull << 20, 8});
        br.note_copied_bytes(100ull << 20);
        bool tripped = false, thawed = false;
        br.record_round(10, tripped, thawed);
        check(tripped && br.frozen && br.effective_swap_cap(16, false, 4) == 0,
              "P0-2: exceeding per-request byte cap freezes swaps completely");
        br.reset_request();
        br.record_round(0, tripped, thawed);
        br.record_round(0, tripped, thawed);
        check(!br.frozen, "P0-2: reset_request lets breaker thaw on next request");
    }

    {
        constexpr uint64_t MiB = 1048576ull;
        GuardHysteresis gh;
        GuardInput ok_in{4096 * MiB, 2560 * MiB, 512 * MiB, 256 * MiB, 6000 * MiB, 7200 * MiB, true};
        check(!detect_sysmem_fallback_risk(ok_in) && evaluate_guard_raw_level(ok_in) == 0,
              "P0-3: healthy RAM/VRAM/DXGI yields level 0");

        GuardInput host_normal{5181 * MiB, 2560 * MiB, 257 * MiB, 256 * MiB, 7638 * MiB, 7131 * MiB, true};
        check(!detect_sysmem_fallback_risk(host_normal) && evaluate_guard_raw_level(host_normal) == 0,
              "P0-3(v4): baseline WDDM usage (~1.07x budget) with free VRAM >= reserve yields level 0");
        check(dxgi_kv_cap_active(7638 * MiB, 7131 * MiB, true),
              "P0-3(v4.1): DXGI usage > 0.98x budget activates zero-net-growth KV cap");
        check(!dxgi_kv_cap_active(6800 * MiB, 7131 * MiB, true),
              "P0-3(v4.1): DXGI usage <= 0.98x budget keeps KV cap inactive");

        GuardInput dxgi_l2_severe{4096 * MiB, 2560 * MiB, 300 * MiB, 256 * MiB, 8201 * MiB, 7131 * MiB, true};
        check(detect_sysmem_fallback_risk(dxgi_l2_severe) && evaluate_guard_raw_level(dxgi_l2_severe) == 2,
              "P0-3(v4): DXGI usage >= 1.15x budget triggers level 2 sysmem fallback risk");

        GuardInput dxgi_l2_vram{4096 * MiB, 2560 * MiB, 180 * MiB, 256 * MiB, 7200 * MiB, 7131 * MiB, true};
        check(detect_sysmem_fallback_risk(dxgi_l2_vram) && evaluate_guard_raw_level(dxgi_l2_vram) == 2,
              "P0-3(v4): DXGI >= budget combined with VRAM < 192 MiB triggers level 2");

        GuardInput dxgi_l1_vram{4096 * MiB, 2560 * MiB, 240 * MiB, 256 * MiB, 7200 * MiB, 7131 * MiB, true};
        check(detect_sysmem_fallback_risk(dxgi_l1_vram) && evaluate_guard_raw_level(dxgi_l1_vram) == 1,
              "P0-3(v4): DXGI >= budget combined with VRAM < reserve (>=192 MiB) triggers level 1");

        GuardInput unknown_ram{0, 2560 * MiB, 512 * MiB, 256 * MiB, 5000 * MiB, 7200 * MiB, true};
        check(evaluate_guard_raw_level(unknown_ram) == 0,
              "P0-3: unknown (0) RAM reading does not falsely trigger guard");

        GuardInput l3{900 * MiB, 2560 * MiB, 512 * MiB, 256 * MiB, 5000 * MiB, 7200 * MiB, true};
        check(gh.update(l3) && gh.level == 3, "P0-3: escalation to level 3 is immediate");

        for (int i = 0; i < GuardHysteresis::kRecoverStreak - 1; ++i) (void) gh.update(ok_in);
        check(gh.level == 3, "P0-3: recovery holds level during hysteresis streak");
        check(gh.update(ok_in) && gh.level == 2, "P0-3: steps down 1 level after 16 clear samples");
    }

    {
        SpecWindowGuard sg;
        sg.init(4);
        check(sg.effective_cap(4) == 4, "P0-4: SpecWindowGuard starts at S=4");
        check(!sg.observe_window(150.0, 0), "P0-4: 1 slow window waits for 2-window hysteresis");
        check(sg.observe_window(160.0, 0) && sg.effective_cap(4) == 2,
              "P0-4: 2 heavy slow windows step down 4 -> 2");
        sg.observe_window(150.0, 0);
        check(!sg.observe_window(180.0, 0) && sg.effective_cap(4) == 2,
              "P0-4(v4.1): slow windows never clamp spec_cap below floor 2");
        check(!sg.observe_window(25.0, 3) && sg.effective_cap(4) == 2,
              "P0-4(v4.1): guard level 3 holds spec_cap at floor 2 (not 1)");
        for (int i = 0; i < SpecWindowGuard::kFastRecoverStreak; ++i) (void) sg.observe_window(60.0, 0);
        check(sg.effective_cap(4) == 4, "P0-4(v4.1): 32 windows < 70 ms at L0 recover 2 -> 4");
        check(sg.note_stall_recovery() && sg.effective_cap(4) == 1,
              "P0-4: note_stall_recovery temporarily forces spec_cap to 1");
        for (int i = 0; i < SpecWindowGuard::kStallRecoverStreak; ++i) (void) sg.observe_window(90.0, 0);
        check(sg.effective_cap(4) == 2,
              "P0-4(v4.1): 8 non-stalling windows (<140 ms) recover stall cap 1 -> 2");
    }

    {
        constexpr uint64_t MiB = 1048576ull;
        constexpr uint64_t GiB = 1073741824ull;
        WaterlineController wc;
        wc.init(WaterlineConfig{});

        // High water idle (3.8 GiB >= 3.5 GiB) -> +256 MiB while leaving >= 3.0 GiB margin.
        WaterlineSample s_idle{};
        s_idle.ram_avail_b = 3891 * MiB;  // ~3.8 GiB, realistic active service headroom on 16 GiB host
        s_idle.ram_total_b = 16 * GiB;
        s_idle.ram_tier_b = 2 * GiB;
        auto d1 = wc.evaluate(s_idle);
        check(d1.action == WaterlineDecision::Action::TopUpRam && d1.ram_bytes == 256 * MiB,
              "P0-5(v4.1): idle RAM >= 3.5 GiB tops up +256 MiB leaving >= 3.0 GiB margin");

        // In-flight -> drops step to +64 MiB.
        auto s_inf = s_idle;
        s_inf.in_flight = true;
        auto d2 = wc.evaluate(s_inf);
        check(d2.action == WaterlineDecision::Action::TopUpRam && d2.ram_bytes == 64 * MiB,
              "P0-5(v4.1): in-flight RAM >= 3.5 GiB caps top-up to +64 MiB");

        // Hysteresis band 3.2 GiB (< 3.5 GiB high, >= 2.5 GiB low): neither tops up nor evicts.
        auto s_mid = s_idle;
        s_mid.ram_avail_b = 3276 * MiB;
        s_mid.top_up_b = 512 * MiB;
        auto d_mid = wc.evaluate(s_mid);
        check(d_mid.action != WaterlineDecision::Action::TopUpRam &&
                  d_mid.action != WaterlineDecision::Action::EvictRam,
              "P0-5(v4.1): 3.2 GiB sits safely inside 2.5-3.5 GiB hysteresis band");

        // Frozen breaker blocks top-up cleanly.
        auto s_frz = s_idle;
        s_frz.adapt_frozen = true;
        auto d3 = wc.evaluate(s_frz);
        check(d3.action != WaterlineDecision::Action::TopUpRam,
              "P0-5(v4): frozen P0-2 breaker blocks RAM top-up");

        // Low water < 2.5 GiB evicts top-up experts.
        WaterlineSample s_low{};
        s_low.ram_avail_b = 2000 * MiB;
        s_low.ram_total_b = 16 * GiB;
        s_low.ram_tier_b = 3 * GiB;
        s_low.top_up_b = 512 * MiB;
        auto d4 = wc.evaluate(s_low);
        check(d4.action == WaterlineDecision::Action::EvictRam && d4.ram_bytes == 256 * MiB,
              "P0-5(v4): RAM < 2.5 GiB triggers cold top-up eviction");
    }

    {
        // P0-6(v4.1): Dynamic SSD charge/discharge + pre-emptive 8% block + 60s anti-oscillation hold + 5->8->12->0 escalation.
        constexpr uint64_t MiB = 1048576ull;
        constexpr uint64_t GiB = 1073741824ull;
        WaterlineController wc;
        wc.init(WaterlineConfig{});  // prefetch=4, budget=5

        WaterlineSample s_busy{};
        s_busy.ram_avail_b = 3300 * MiB;  // inside 3.0-3.5 GiB band so P0-5 does not preempt P0-6
        s_busy.ram_total_b = 16 * GiB;
        s_busy.ram_tier_b = 4 * GiB;
        s_busy.in_flight = true;
        s_busy.staging_ms_ema = 18.0;
        auto p1 = wc.evaluate(s_busy);
        check(p1.action == WaterlineDecision::Action::ThrottleSsd && p1.next_prefetch_k == 0 && p1.next_ssd_budget == 5,
              "P0-6(v4.1): congested tick 1 steps prefetch 4 -> 0 before budget");

        // Pre-emptive 8% warning blocks cutting ssd_budget below 5.
        auto s_warn = s_busy;
        s_warn.ssd_entries_delta = 500;
        s_warn.ssd_drop_ratio = 0.085;
        auto pw = wc.evaluate(s_warn);
        check(pw.action == WaterlineDecision::Action::None && pw.next_ssd_budget == 5,
              "P0-6(v4.1): 8.5% drop ratio pre-emptively blocks cutting ssd_budget");

        auto p2 = wc.evaluate(s_busy);
        check(p2.action == WaterlineDecision::Action::ThrottleSsd && p2.next_ssd_budget == 3,
              "P0-6(v4.1): congested tick 2 steps ssd_budget 5 -> 3 when drop ratio is clean");
        auto p3 = wc.evaluate(s_busy);
        check(p3.action == WaterlineDecision::Action::ThrottleSsd && p3.next_ssd_budget == 2,
              "P0-6(v4.1): congested tick 3 steps ssd_budget 3 -> 2 (min_ssd_budget=2)");
        auto p4 = wc.evaluate(s_busy);
        check(p4.action == WaterlineDecision::Action::None && p4.next_ssd_budget == 2,
              "P0-6(v4.1): congested tick 4 holds floor at min_ssd_budget=2");

        // Drop cap > 10% jumps immediately 2 -> 5 and latches 60 s anti-oscillation hold.
        auto s_drop = s_busy;
        s_drop.ssd_entries_delta = 500;
        s_drop.ssd_drop_ratio = 0.14;
        auto dcap1 = wc.evaluate(s_drop);
        check(dcap1.drop_cap_alarm && dcap1.action == WaterlineDecision::Action::RaiseSsdBudgetDropCap &&
                  dcap1.next_ssd_budget == 5,
              "P0-6(v4.1): drop ratio 14% > 10% jumps ssd_budget 2 -> 5 immediately");
        // Frozen breaker during 60 s hold must NOT oscillate budget back down to 3!
        auto s_frz_busy = s_busy;
        s_frz_busy.adapt_frozen = true;
        auto no_osc = wc.evaluate(s_frz_busy);
        check(no_osc.action == WaterlineDecision::Action::None && no_osc.next_ssd_budget == 5,
              "P0-6(v4.1): 60 s hold prevents p02_frozen from oscillating budget 5 -> 3");
        // Sustained > 10% drop at budget=5 escalates 5 -> 8 -> 12 -> 0 (unlimited).
        auto dcap2 = wc.evaluate(s_drop);
        check(dcap2.action == WaterlineDecision::Action::RaiseSsdBudgetDropCap && dcap2.next_ssd_budget == 8,
              "P0-6(v4.1): sustained >10% drop at budget=5 escalates 5 -> 8");
        auto dcap3 = wc.evaluate(s_drop);
        check(dcap3.action == WaterlineDecision::Action::RaiseSsdBudgetDropCap && dcap3.next_ssd_budget == 12,
              "P0-6(v4.1): sustained >10% drop escalates 8 -> 12");
        auto dcap4 = wc.evaluate(s_drop);
        check(dcap4.action == WaterlineDecision::Action::RaiseSsdBudgetDropCap && dcap4.next_ssd_budget == 0,
              "P0-6(v4.1): sustained >10% drop escalates 12 -> 0 (unlimited)");

        // Pure VRAM slow window with idle disk (stage=0.3ms, io=0.4MiB/s) must NOT cut ssd_budget even if frozen.
        WaterlineController wvram;
        wvram.init(WaterlineConfig{});
        wvram.live_prefetch_k = 0;
        WaterlineSample s_vram_slow{};
        s_vram_slow.ram_avail_b = 3300 * MiB;
        s_vram_slow.ram_total_b = 16 * GiB;
        s_vram_slow.ram_tier_b = 4 * GiB;
        s_vram_slow.in_flight = true;
        s_vram_slow.adapt_frozen = true;
        s_vram_slow.win_ms_ema = 92.0;
        s_vram_slow.staging_ms_ema = 0.3;
        s_vram_slow.io_read_mib_s = 0.4;
        auto pv = wvram.evaluate(s_vram_slow);
        check(pv.action == WaterlineDecision::Action::None && pv.next_ssd_budget == 5,
              "P0-6(v4.1): idle disk under VRAM verify slowdown does not cut ssd_budget");

        // Quiet idle charge back up (budget 2 -> 3 -> 5 -> prefetch 4 -> prefetch 8) at >= 3.0 GiB RAM.
        WaterlineController wchg;
        wchg.init(WaterlineConfig{});
        wchg.live_ssd_budget = 2;
        wchg.live_prefetch_k = 0;
        WaterlineSample s_quiet{};
        s_quiet.ram_avail_b = 3200 * MiB;  // >= 3.0 GiB safety margin, < 3.5 GiB high water
        s_quiet.ram_total_b = 16 * GiB;
        s_quiet.ram_tier_b = 4 * GiB;
        s_quiet.io_read_mib_s = 12.0;
        auto c1 = wchg.evaluate(s_quiet);
        check(c1.action == WaterlineDecision::Action::ChargeSsd && c1.next_ssd_budget == 3,
              "P0-6(v4.1): quiet drive restores ssd_budget 2 -> 3 at >= 3.0 GiB RAM");
        auto c2 = wchg.evaluate(s_quiet);
        check(c2.action == WaterlineDecision::Action::ChargeSsd && c2.next_ssd_budget == 5,
              "P0-6(v4.1): quiet drive restores ssd_budget 3 -> 5");
        auto c3 = wchg.evaluate(s_quiet);
        check(c3.action == WaterlineDecision::Action::ChargeSsd && c3.next_prefetch_k == 4,
              "P0-6(v4.1): quiet drive restores prefetch_k 0 -> 4");
        auto c4 = wchg.evaluate(s_quiet);
        check(c4.action == WaterlineDecision::Action::ChargeSsd && c4.next_prefetch_k == 8,
              "P0-6(v4.1): quiet drive boosts prefetch_k 4 -> 8");

        // Strict priority: P0-5 EvictRam beats P0-6; P0-5 TopUpRam runs before P0-6 ChargeSsd;
        // exhausted RAM top-up falls through cleanly to ChargeSsd; P0-2 freeze blocks TopUpRam.
        WaterlineController wprio;
        wprio.init(WaterlineConfig{});
        WaterlineSample s_hi = s_quiet;
        s_hi.ram_avail_b = 4200 * MiB;
        s_hi.ram_total_b = 16 * GiB;
        s_hi.ram_tier_b = 2 * GiB;
        auto pr1 = wprio.evaluate(s_hi);
        check(pr1.action == WaterlineDecision::Action::TopUpRam,
              "Priority(v4.1): P0-5 TopUpRam runs before P0-6 ChargeSsd when RAM >= 3.5 GiB");
        auto s_exh = s_hi;
        s_exh.ram_topup_exhausted = true;
        auto pr_exh = wprio.evaluate(s_exh);
        check(pr_exh.action == WaterlineDecision::Action::ChargeSsd && pr_exh.next_prefetch_k == 8,
              "Priority(v4.1): exhausted RAM top-up yields cleanly to P0-6 ChargeSsd");
        auto s_frz = s_hi;
        s_frz.adapt_frozen = true;
        auto pr2 = wprio.evaluate(s_frz);
        check(pr2.action == WaterlineDecision::Action::ThrottleSsd && pr2.next_prefetch_k == 4,
              "Priority(v4.1): P0-2 freeze blocks TopUpRam and steps prefetch 8 -> 4");
        WaterlineSample s_low = s_busy;
        s_low.ram_avail_b = 1800 * MiB;
        s_low.top_up_b = 512 * MiB;
        auto pr3 = wprio.evaluate(s_low);
        check(pr3.action == WaterlineDecision::Action::EvictRam,
              "Priority(v4.1): P0-5 EvictRam preempts P0-6 when RAM < 2.5 GiB");
    }

    std::printf("stability_policy_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
