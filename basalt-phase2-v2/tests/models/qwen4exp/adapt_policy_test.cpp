#include "models/qwen4exp/serve/adapt_policy.hpp"

#include <cstdio>
#include <vector>

using namespace basalt::models::qwen4exp::serve;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    // 1. Hot SSD expert enters by default (ram_only=false, ssd_hysteresis=1.15), and RAM expert swaps against second victim:
    {
        const int64_t NL = 1, NE = 4;
        std::vector<float> usage = {3.69f, 3.55f, 2.00f, 0.20f};
        std::vector<int32_t> host_res = {-1, -1, 0, 1};
        std::vector<int32_t> prof_rank = {0, 1, 2, 3};
        AdaptPolicyCfg cfg;
        cfg.ram_only = false;
        cfg.ssd_hysteresis = 1.15f;
        std::vector<AdaptSwap> swaps;
        select_adaptive_swaps(
            NL, NE, usage.data(), host_res.data(), prof_rank.data(), true, cfg,
            [&](int64_t, int32_t e) { return e == 1; },
            [&](int64_t, int32_t) { return false; },
            swaps);
        check(swaps.size() == 2 && swaps[0].in == 0 && swaps[0].out == 3 && swaps[0].from_ssd &&
                  swaps[1].in == 1 && swaps[1].out == 2 && !swaps[1].from_ssd,
              "default policy promotes very hot SSD expert against cold victim and RAM expert against second victim");
    }

    // 2. Regression check for starved-victim bug:
    //    cand0: e=0 (SSD) u=3.70, vict0: e=2 u=2.00 (needs 2.00 + 1.725 = 3.725 -> SSD candidate skipped!)
    //    cand1: e=1 (RAM) u=3.60, vict0: e=2 u=2.00 (needs 2.00 + 1.500 = 3.500 -> MUST still swap!)
    {
        const int64_t NL = 1, NE = 3;
        std::vector<float> usage = {3.70f, 3.60f, 2.00f};
        std::vector<int32_t> host_res = {-1, -1, 0};
        std::vector<int32_t> prof_rank = {0, 1, 2};
        AdaptPolicyCfg cfg;
        cfg.ram_only = false;
        cfg.ssd_hysteresis = 1.15f;
        std::vector<AdaptSwap> swaps;
        select_adaptive_swaps(
            NL, NE, usage.data(), host_res.data(), prof_rank.data(), true, cfg,
            [&](int64_t, int32_t e) { return e == 1; },
            [&](int64_t, int32_t) { return false; },
            swaps);
        check(swaps.size() == 1 && swaps[0].in == 1 && swaps[0].out == 2 && !swaps[0].from_ssd,
              "across: skipped SSD candidate does not starve victim from subsequent RAM candidate");

        swaps.clear();
        select_adaptive_swaps(
            NL, NE, usage.data(), host_res.data(), prof_rank.data(), false, cfg,
            [&](int64_t, int32_t e) { return e == 1; },
            [&](int64_t, int32_t) { return false; },
            swaps);
        check(swaps.size() == 1 && swaps[0].in == 1 && swaps[0].out == 2 && !swaps[0].from_ssd,
              "per-layer: skipped SSD candidate does not starve victim from subsequent RAM candidate");
    }

    // 3. ssd_hysteresis=1.0 restores legacy threshold behavior
    {
        const int64_t NL = 1, NE = 3;
        std::vector<float> usage = {3.70f, 3.60f, 2.00f};
        std::vector<int32_t> host_res = {-1, -1, 0};
        std::vector<int32_t> prof_rank = {0, 1, 2};
        AdaptPolicyCfg cfg;
        cfg.ssd_hysteresis = 1.0f;
        std::vector<AdaptSwap> swaps;
        select_adaptive_swaps(
            NL, NE, usage.data(), host_res.data(), prof_rank.data(), true, cfg,
            [&](int64_t, int32_t e) { return e == 1; },
            [&](int64_t, int32_t) { return false; },
            swaps);
        check(swaps.size() == 1 && swaps[0].in == 0 && swaps[0].from_ssd,
              "hysteresis=1.0 treats SSD candidate identically to legacy");
    }

    // 4. ram_only=true blocks SSD candidates
    {
        const int64_t NL = 1, NE = 2;
        std::vector<float> usage = {5.0f, 0.1f};
        std::vector<int32_t> host_res = {-1, 0};
        std::vector<int32_t> prof_rank = {0, 1};
        AdaptPolicyCfg cfg;
        cfg.ram_only = true;
        std::vector<AdaptSwap> swaps;
        select_adaptive_swaps(
            NL, NE, usage.data(), host_res.data(), prof_rank.data(), true, cfg,
            [&](int64_t, int32_t) { return false; },
            [&](int64_t, int32_t) { return false; },
            swaps);
        check(swaps.empty(), "ram_only=true blocks SSD-only candidates");
    }

    // 5. select_once_swaps rejects SSD 1-hit experts by default, allows only RAM 1-hit
    {
        const int64_t NL = 1, NE = 4;
        std::vector<float> usage = {1.2f, 1.1f, 0.0f, 0.0f};
        std::vector<int32_t> host_res = {-1, -1, 0, 1};
        std::vector<int32_t> prof_rank = {0, 1, 2, 3};
        AdaptPolicyCfg cfg;
        std::vector<AdaptSwap> swaps;
        select_once_swaps(
            NL, NE, usage.data(), host_res.data(), prof_rank.data(), cfg,
            [&](int64_t, int32_t e) { return e == 1; },
            [&](int64_t, int32_t) { return false; },
            swaps, 8);
        check(swaps.size() == 1 && swaps[0].in == 1 && !swaps[0].from_ssd,
              "select_once_swaps skips SSD 1-hit by default and keeps RAM 1-hit");
    }

    // 6. trim_round_swaps bounds SSD swaps on saturated bursts while keeping RAM burst swaps
    {
        std::vector<AdaptSwap> swaps = {
            {5.0f, 0, 10, 1, 0, true},
            {4.0f, 0, 11, 2, 0, true},
            {3.5f, 0, 12, 3, 0, false},
            {3.0f, 0, 13, 4, 0, true},
            {2.5f, 0, 14, 5, 0, false},
        };
        trim_round_swaps(swaps, 4, 2);
        check(swaps.size() == 4 && swaps[0].in == 10 && swaps[1].in == 11 && swaps[2].in == 12 && swaps[3].in == 14,
              "trim_round_swaps caps SSD swaps to 2 while allowing RAM swaps to fill burst cap 4");
    }

    std::printf("adapt_policy_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
