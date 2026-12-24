// tests/kernels/route_lossy_test.cpp - the tail skip's rule (basalt/kernels/route_lossy.hpp) on the CPU: the weight rank,
// the residency check over several tables and the drop of an expert no GPU holds, against hand-made windows and a plain
// reference over random windows at each MoE model's geometry.
#include "basalt/kernels/route_lossy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}

// The window rewrite as a model's kernel does it, one entry after another.
int skip(std::vector<int32_t>& ids, std::vector<float>& w, const ResidentTabs& held, int k, int R) {
    const int n = (int) ids.size();
    std::vector<uint8_t> tail((size_t) n);
    std::vector<bool> miss((size_t) n);
    for (int i = 0; i < n; ++i) {
        tail[(size_t) i] = route_weight_rank(w.data(), i, k) >= R;
        miss[(size_t) i] = ids[(size_t) i] >= 0 && !held.held(ids[(size_t) i]);
    }
    std::vector<bool> drop((size_t) n);
    for (int i = 0; i < n; ++i) drop[(size_t) i] = route_tail_drop(ids.data(), tail.data(), n, i, miss[(size_t) i]);
    int dropped = 0;
    for (int i = 0; i < n; ++i)
        if (drop[(size_t) i]) {
            ids[(size_t) i] = -1;
            w[(size_t) i] = 0.0f;
            ++dropped;
        }
    return dropped;
}
}  // namespace

int run_route_lossy_test() {
    // ranks: heavier first, a tie to the lower slot, per token
    {
        const float w[8] = {0.1f, 0.4f, 0.4f, 0.1f, 0.9f, 0.05f, 0.03f, 0.02f};
        check(route_weight_rank(w, 1, 4) == 0 && route_weight_rank(w, 2, 4) == 1, "a tie ranks the lower slot first");
        check(route_weight_rank(w, 0, 4) == 2 && route_weight_rank(w, 3, 4) == 3, "the light ones last");
        check(route_weight_rank(w, 4, 4) == 0 && route_weight_rank(w, 7, 4) == 3, "the second token ranks on its own");
    }
    // residency: any table holds it
    {
        std::vector<int32_t> a(8, -1), b(8, -1);
        a[2] = 5;
        b[6] = 0;
        ResidentTabs h;
        h.add(a.data());
        h.add(nullptr);
        h.add(b.data());
        check(h.n == 2, "a null table is not added");
        check(h.held(2) && h.held(6) && !h.held(3), "held when any table has a slot");
        ResidentTabs none;
        check(!none.held(2), "no table holds nothing");
    }
    // the drop: two tokens, k = 3, R = 2 (rank 2 is the tail)
    {
        std::vector<int32_t> tab(16, -1);
        tab[1] = 0;   // only expert 1 is held
        ResidentTabs h;
        h.add(tab.data());
        // token 0: 7 (tail, not held) ; token 1: 7 at rank 0 keeps it; 9 is tail in both tokens and not held; 1 is held
        std::vector<int32_t> ids = {3, 4, 7, 7, 1, 9};
        std::vector<float> w = {0.5f, 0.3f, 0.2f, 0.6f, 0.3f, 0.1f};
        std::vector<int32_t> ids2 = ids;
        std::vector<float> w2 = w;
        const int d = skip(ids2, w2, h, 3, 2);
        check(d == 1 && ids2[5] == -1 && w2[5] == 0.0f, "the tail expert no GPU holds is dropped");
        check(ids2[2] == 7 && w2[2] == 0.2f, "an expert another token ranks above the tail is kept");
        check(ids2[0] == 3 && ids2[1] == 4 && w2[0] == 0.5f && w2[3] == 0.6f, "the others and their weights are kept");
        tab[9] = 3;
        ids2 = ids;
        w2 = w;
        check(skip(ids2, w2, h, 3, 2) == 0, "a held tail expert is kept");
    }
    // random windows against the plain rule
    std::mt19937 rng(20261119);
    const int geo[3][2] = {{512, 10}, {384, 6}, {512, 16}};
    long dropped = 0, bad = 0;
    for (int it = 0; it < 3000; ++it) {
        const int ne = geo[it % 3][0], k = geo[it % 3][1], nt = 1 + (int) (rng() % 8), n = nt * k;
        const int R = 1 + (int) (rng() % (k - 1));
        std::vector<int32_t> tab((size_t) ne);
        for (auto& t : tab) t = rng() % 3 == 0 ? 0 : -1;
        ResidentTabs h;
        h.add(tab.data());
        std::vector<int32_t> ids((size_t) n);
        std::vector<float> w((size_t) n);
        const int pool = k + 2 + (int) (rng() % 40);
        for (int t = 0; t < nt; ++t) {
            std::vector<int32_t> q((size_t) pool);
            for (int j = 0; j < pool; ++j) q[(size_t) j] = (int32_t) (j * 13 % ne);
            std::shuffle(q.begin(), q.end(), rng);
            for (int j = 0; j < k; ++j) {
                ids[(size_t) (t * k + j)] = q[(size_t) j];
                w[(size_t) (t * k + j)] = (float) (1 + rng() % 50) / 64.0f;
            }
        }
        std::vector<int32_t> want = ids;
        std::vector<float> wantw = w;
        for (int i = 0; i < n; ++i) {
            if (tab[(size_t) ids[(size_t) i]] >= 0) continue;
            bool keep = false;
            for (int j = 0; j < n && !keep; ++j) {
                if (ids[(size_t) j] != ids[(size_t) i]) continue;
                int r = 0;
                const int b = j - j % k;
                for (int m = 0; m < k; ++m) r += w[(size_t) (b + m)] > w[(size_t) j] || (w[(size_t) (b + m)] == w[(size_t) j] && b + m < j);
                keep = r < R;
            }
            if (!keep) {
                want[(size_t) i] = -1;
                wantw[(size_t) i] = 0.0f;
            }
        }
        dropped += skip(ids, w, h, k, R);
        bad += ids != want || w != wantw;
    }
    check(bad == 0, "random windows match the plain rule");
    check(dropped > 0, "random windows drop entries");
    {
        // route_ssd_budget_cpu unit tests: GPU/RAM immunity, quality gate, anchor top-4, decay budget, renorm, off
        std::vector<int32_t> tab0(64, -1);
        std::vector<uint8_t> ram(64, 0);
        for (int e = 0; e < 8; ++e) tab0[e] = e;
        ram[8] = 1;
        ResidentTabs held{};
        held.add(tab0.data());

        // (a)+(b) Quality gate & GPU/RAM immunity + renormalization
        {
            std::vector<int32_t> ids = {10, 11, 12, 13, 14, 15, 1, 8};
            std::vector<float> w = {0.30f, 0.25f, 0.19f, 0.10f, 0.08f, 0.03f, 0.02f, 0.01f};
            RouteSsdBudgetCfg cfg;
            cfg.tail_skip = 4;
            cfg.tail_max_w = 0.06f;
            cfg.ssd_budget = 0;
            cfg.anchor_keep = 4;
            cfg.renorm = true;
            unsigned long long cnt[12] = {};
            route_ssd_budget_cpu(ids.data(), w.data(), held, ram.data(), 1, 8, 64, cfg, cnt);
            float wsum = 0.0f;
            for (float v : w) wsum += v;
            check(ids[4] == 14 && ids[5] == -1 && w[5] == 0.0f, "ssd quality gate keeps w=0.08 and drops w=0.03");
            check(ids[6] == 1 && ids[7] == 8, "gpu and ram experts immune to ssd tail skip");
            check(std::fabs(wsum - 0.98f) < 1e-5f, "renorm preserves token weight sum");
            check(cnt[6] == 6 && cnt[7] == 1 && cnt[8] == 0 && cnt[9] == 1, "ssd quality gate counters");
        }

        // (c) Anchor t==0 top-4 protection + ssd_budget with token_decay + renorm=false
        {
            std::vector<int32_t> ids = {
                0,  1, 20, 21, 2, 3, 4, 5,
                22, 23, 0,  1, 2, 3, 4, 5,
                24,  0, 1,  2, 3, 4, 5, 6,
                25,  0, 1,  2, 3, 4, 5, 6,
            };
            std::vector<float> w = {
                0.40f, 0.30f, 0.05f, 0.04f, 0.04f, 0.03f, 0.02f, 0.01f,
                0.26f, 0.25f, 0.10f, 0.09f, 0.08f, 0.07f, 0.06f, 0.05f,
                0.26f, 0.15f, 0.10f, 0.09f, 0.08f, 0.07f, 0.06f, 0.05f,
                0.26f, 0.14f, 0.10f, 0.09f, 0.08f, 0.07f, 0.06f, 0.05f,
            };
            RouteSsdBudgetCfg cfg;
            cfg.tail_skip = 0;
            cfg.ssd_budget = 4;
            cfg.anchor_keep = 4;
            cfg.token_decay = 0.85f;
            cfg.renorm = false;
            unsigned long long cnt[12] = {};
            route_ssd_budget_cpu(ids.data(), w.data(), held, ram.data(), 4, 8, 64, cfg, cnt);
            check(ids[2] == 20 && ids[3] == 21, "anchor top-4 SSD experts at t=0 always kept");
            check(ids[8] == 22 && ids[9] == 23, "t=1 SSD experts prioritized over later tokens");
            check(ids[16] == -1 && w[16] == 0.0f && ids[24] == -1 && w[24] == 0.0f,
                  "t=2 and t=3 SSD experts pruned by decay budget");
            check(w[17] == 0.15f && w[25] == 0.14f, "renorm=false leaves kept weights untouched");
            check(cnt[10] == 4 && cnt[11] == 2 && cnt[8] == 2, "ssd_budget counters");
        }

        // (d) Disabled mode is a clean no-op
        {
            std::vector<int32_t> ids = {20, 21, 22, 23};
            std::vector<float> w = {0.4f, 0.3f, 0.2f, 0.1f};
            const auto ids0 = ids;
            const auto w0 = w;
            RouteSsdBudgetCfg cfg;
            cfg.tail_skip = 0;
            cfg.ssd_budget = 0;
            unsigned long long cnt[12] = {};
            route_ssd_budget_cpu(ids.data(), w.data(), held, ram.data(), 1, 4, 64, cfg, cnt);
            check(ids == ids0 && w == w0 && cnt[9] == 0, "disabled route_ssd_budget_cpu is no-op");
        }
    }
    std::printf("route_lossy_test: %ld entries dropped over random windows, %d failures\n", dropped, fails);
    return fails == 0 ? 0 : 1;
}
