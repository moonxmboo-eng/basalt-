#include "models/qwen4exp/serve/adapt_breaker.hpp"
#include "models/qwen4exp/serve/stability_policy.hpp"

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

    // P0-2 AdaptBreaker tests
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
        check(br.effective_swap_cap(16, true, 4) == 4,
              "P0-2: freeze disables kSatBoost and caps RAM swaps to base/4");
        // Drain 250-round window down below budget
        for (int i = 0; i < 260; ++i) (void) br.record_round(0, tripped, thawed);
        check(!br.frozen && br.ssd_allowed(), "P0-2: breaker thaws after window drains and cooldown finishes");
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

        GuardInput dxgi_warn{4096 * MiB, 2560 * MiB, 512 * MiB, 256 * MiB, 6920 * MiB, 7200 * MiB, true};
        check(detect_sysmem_fallback_risk(dxgi_warn) && evaluate_guard_raw_level(dxgi_warn) == 1,
              "P0-3: DXGI local usage >= 96% budget triggers sysmem risk level 1");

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
        check(sg.observe_window(180.0, 0) && sg.effective_cap(4) == 1,
              "P0-4: another 2 heavy slow windows step down 2 -> 1");
        for (int i = 0; i < SpecWindowGuard::kFastRecoverStreak; ++i) (void) sg.observe_window(25.0, 0);
        check(sg.effective_cap(4) == 2, "P0-4: 32 fast clear windows recover 1 -> 2");
        check(sg.observe_window(25.0, 3) && sg.effective_cap(4) == 1,
              "P0-4: guard level 3 clamps spec_cap to 1 immediately");
        sg.init(4);
        check(sg.note_stall_recovery() && sg.effective_cap(4) == 1,
              "P0-4: note_stall_recovery forces spec_cap to 1");
    }

    std::printf("stability_policy_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
