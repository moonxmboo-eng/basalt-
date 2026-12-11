// tests/models/qwen4exp/adapt_policy_test.cpp - unit test for RAM-only admission and hysteresis swap policy.
#include "models/qwen4exp/serve/adapt_policy.hpp"

#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::models::qwen4exp::serve;

namespace {
int fails = 0;
void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++fails;
    }
}
}  // namespace

int main() {
    constexpr int64_t L = 4, NE = 16;
    const auto no_peer = [](int64_t, int64_t) { return false; };

    // 1. RAM-only mode never admits SSD-only candidates even if their usage is huge.
    {
        std::vector<float> usage((size_t) (L * NE), 0.0f);
        std::vector<int32_t> host_res((size_t) (L * NE), -1);
        std::vector<int32_t> rank((size_t) (L * NE));
        for (int i = 0; i < L * NE; ++i) rank[(size_t) i] = i;
        // Slots 0..3 resident in GPU; slots 4..7 in RAM; 8..15 on SSD only.
        for (int64_t l = 0; l < L; ++l) {
            for (int32_t e = 0; e < 4; ++e) host_res[(size_t) (l * NE + e)] = e;
        }
        auto is_ram = [&](int64_t, int64_t e) { return e >= 4 && e < 8; };

        // Make SSD expert 10 super hot (usage = 20.0) and RAM expert 5 moderately hot (usage = 4.0).
        usage[(size_t) (0 * NE + 10)] = 20.0f;
        usage[(size_t) (0 * NE + 5)] = 4.0f;
        usage[(size_t) (1 * NE + 9)] = 15.0f;

        AdaptPolicyCfg cfg;
        cfg.ram_only = true;
        cfg.hysteresis = 1.25f;
        cfg.allow_rank_once = false;

        std::vector<AdaptSwap> swaps;
        select_adaptive_swaps(L, NE, usage.data(), host_res.data(), rank.data(), true, false, 0.0f, 0.0f,
                              is_ram, no_peer, cfg, swaps);
        check(swaps.size() == 1 && swaps[0].layer == 0 && swaps[0].in == 5,
              "ram_only admits only RAM expert 5 and skips hotter SSD experts 9 & 10");

        select_once_swaps(L, NE, usage.data(), host_res.data(), rank.data(), false, 0.85f, 8, is_ram, no_peer, cfg,
                          swaps);
        check(swaps.size() == 1, "allow_rank_once=false suppresses 1-hit swaps");
    }

    // 2. Hysteresis & active victim protection prevents ping-pong churn.
    {
        std::vector<float> usage((size_t) (L * NE), 0.0f);
        std::vector<int32_t> host_res((size_t) (L * NE), -1);
        for (int64_t l = 0; l < L; ++l) {
            for (int32_t e = 0; e < 4; ++e) host_res[(size_t) (l * NE + e)] = e;
            for (int32_t e = 0; e < 4; ++e) usage[(size_t) (l * NE + e)] = 2.0f;   // active GPU victims
        }
        auto is_ram = [&](int64_t, int64_t e) { return e >= 4; };
        // Candidate has 4.0 vs active victim 2.0:
        //   - old rule (hysteresis=1.0, ram_only=false): 4.0 >= 2.0 + 1.5 -> PASSES
        //   - protected rule (hysteresis=1.25, ram_only=true, active mult=1.5): 4.0 < 2.0*1.5 + 1.5 = 4.5 -> REJECTED
        usage[4] = 4.0f;

        AdaptPolicyCfg legacy;
        legacy.ram_only = false;
        legacy.hysteresis = 1.0f;
        std::vector<AdaptSwap> sw_legacy;
        select_adaptive_swaps(L, NE, usage.data(), host_res.data(), nullptr, true, false, 0.0f, 0.0f,
                              is_ram, no_peer, legacy, sw_legacy);
        check(sw_legacy.size() == 1, "legacy hysteresis=1.0 allows 4.0 vs 2.0 swap");

        AdaptPolicyCfg safe;
        safe.ram_only = true;
        safe.hysteresis = 1.25f;
        std::vector<AdaptSwap> sw_safe;
        select_adaptive_swaps(L, NE, usage.data(), host_res.data(), nullptr, true, false, 0.0f, 0.0f,
                              is_ram, no_peer, safe, sw_safe);
        check(sw_safe.empty(), "safe active victim protection blocks 4.0 vs 2.0 churn");

        usage[4] = 5.0f;
        select_adaptive_swaps(L, NE, usage.data(), host_res.data(), nullptr, true, false, 0.0f, 0.0f,
                              is_ram, no_peer, safe, sw_safe);
        check(sw_safe.size() == 1 && sw_safe[0].in == 4, "candidate 5.0 >= 4.5 passes hysteresis");
    }

    // 3. Multi-round decayed workload simulation: 0 SSD admissions and stable convergence.
    {
        std::vector<float> usage((size_t) (L * NE), 0.0f);
        std::vector<int32_t> host_res((size_t) (L * NE), -1);
        std::vector<int32_t> rank((size_t) (L * NE));
        for (int i = 0; i < L * NE; ++i) rank[(size_t) i] = i;
        for (int64_t l = 0; l < L; ++l)
            for (int32_t e = 0; e < 4; ++e) host_res[(size_t) (l * NE + e)] = e;
        auto is_ram = [&](int64_t, int64_t e) { return e >= 4 && e < 10; };

        AdaptPolicyCfg cfg;
        cfg.ram_only = true;
        cfg.hysteresis = 1.25f;
        cfg.allow_rank_once = false;

        int64_t ssd_admissions = 0;
        std::vector<AdaptSwap> swaps;
        for (int round = 0; round < 20; ++round) {
            // Simulate hot topic shift to RAM experts 6, 7 and noisy SSD expert 12.
            for (int64_t l = 0; l < L; ++l) {
                usage[(size_t) (l * NE + 6)] += 3.0f;
                usage[(size_t) (l * NE + 7)] += 2.5f;
                usage[(size_t) (l * NE + 12)] += 4.0f;
            }
            select_adaptive_swaps(L, NE, usage.data(), host_res.data(), rank.data(), true, false, 0.0f, 0.0f,
                                  is_ram, no_peer, cfg, swaps);
            for (const AdaptSwap& s : swaps) {
                if (!is_ram(s.layer, s.in)) ++ssd_admissions;
                const size_t idx_in = (size_t) (s.layer * NE + s.in);
                const size_t idx_out = (size_t) (s.lout * NE + s.out);
                const int32_t slot = host_res[idx_out];
                host_res[idx_out] = -1;
                host_res[idx_in] = slot;
            }
            for (float& v : usage) v *= 0.85f;
        }
        check(ssd_admissions == 0, "multi-round simulation performs 0 SSD admissions");
        check(host_res[6] >= 0 && host_res[7] >= 0, "hot RAM experts converge into GPU cache");
    }

    std::printf("adapt_policy_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
