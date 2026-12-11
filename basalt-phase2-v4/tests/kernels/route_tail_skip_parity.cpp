// tests/kernels/route_tail_skip_parity.cpp - the route tail skip against a plain CPU rule.
//
//     build/route_tail_skip_parity [--bench]
//
// Random windows of 1..8 tokens at each MoE model's geometry (512 experts top 10, 384 top 6, 512 top 16: distinct within
// a token, shared between tokens), random residency on 1..4 tables, ranks 1..k-1, weights sorted as the router leaves
// them and shuffled. An entry must be dropped (id -1, weight 0) exactly when no table holds its expert and every entry
// naming it ranks R or lower by weight in its token; every other id and weight must be untouched, and the counters
// must match the reference.
//
// --bench: one launch of the window kernel at the largest window, timed over many launches.
#include <cstddef>

#include "basalt/kernels/route_lossy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {
constexpr int kMaxExperts = 512, kMaxT = 8;
struct Geometry {
    int experts, top;
};
constexpr Geometry kGeometries[] = {{512, 10}, {384, 6}, {512, 16}};

// the entry's rank by weight in its token: heavier entries first, equal weights in position order
int weight_rank(const std::vector<float>& w, int i, int top) {
    const int base = i - i % top;
    int r = 0;
    for (int j = 0; j < top; ++j) r += w[base + j] > w[i] || (w[base + j] == w[i] && base + j < i);
    return r;
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_tail_skip_parity: no CUDA device, skipped\n");
        return 77;
    }
    std::mt19937 rng(20261030);
    int32_t *d_ids = nullptr, *d_tab[ResidentTabs::kMax] = {};
    float* d_w = nullptr;
    unsigned long long* d_cnt = nullptr;
    cudaMalloc(&d_ids, kRouteTailSkipMax * 4);
    cudaMalloc(&d_w, kRouteTailSkipMax * 4);
    cudaMalloc(&d_cnt, 12 * 8);
    for (auto& t : d_tab) cudaMalloc(&t, kMaxExperts * 4);
    cudaMemset(d_cnt, 0, 12 * 8);
    long bad = 0, dropped = 0, total = 0, missed = 0;
    for (int it = 0; it < 6000; ++it) {
        const int kExperts = kGeometries[it % 3].experts, kTop = kGeometries[it % 3].top;
        const int nt = 1 + (int) (rng() % kMaxT), n = nt * kTop, R = 1 + (int) (rng() % (kTop - 1));
        const int ntab = 1 + (int) (rng() % ResidentTabs::kMax);
        const int pool = kTop + 2 + (int) (rng() % 60);   // a small pool of experts so the tokens share them
        std::vector<std::vector<int32_t>> tab(ntab, std::vector<int32_t>(kExperts));
        for (auto& t : tab)
            for (int e = 0; e < kExperts; ++e) t[e] = rng() % (3 + ntab) == 0 ? e : -1;
        std::vector<int32_t> ids(n);
        std::vector<float> w(n);
        std::vector<int32_t> p(kExperts);
        std::iota(p.begin(), p.end(), 0);
        for (int t = 0; t < nt; ++t) {
            std::vector<int32_t> q(pool);
            for (int j = 0; j < pool; ++j) q[j] = (int32_t) (j * 13 % kExperts);
            std::shuffle(q.begin(), q.end(), rng);
            std::vector<float> ww(kTop);
            for (auto& x : ww) x = 0.01f + (float) (rng() % 1000) / 1000.0f;
            if (it % 2 == 0) std::sort(ww.begin(), ww.end(), std::greater<float>());   // the router's order
            if (it % 7 == 0) ww[3] = ww[4];                                            // an exact tie
            for (int j = 0; j < kTop; ++j) { ids[t * kTop + j] = q[j]; w[t * kTop + j] = ww[j]; }
        }
        std::vector<int32_t> want = ids;
        std::vector<float> wantw = w;
        long want_miss = 0, want_drop = 0;
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            bool held = false;
            for (const auto& t : tab) held |= t[e] >= 0;
            if (held) continue;
            ++want_miss;
            bool keep = false;
            for (int j = 0; j < n && !keep; ++j) keep = ids[j] == e && weight_rank(w, j, kTop) < R;
            if (!keep) { want[i] = -1; wantw[i] = 0.0f; ++want_drop; }
        }
        ResidentTabs held;
        for (int q = 0; q < ntab; ++q) {
            cudaMemcpy(d_tab[q], tab[q].data(), kExperts * 4, cudaMemcpyHostToDevice);
            held.add(d_tab[q]);
        }
        cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_cnt, 0, 12 * 8);
        route_tail_skip(d_ids, d_w, held, n, kTop, R, kExperts, d_cnt, nullptr);
        std::vector<int32_t> gi(n);
        std::vector<float> gw(n);
        unsigned long long c[3] = {};
        cudaMemcpy(gi.data(), d_ids, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gw.data(), d_w, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(c, d_cnt, sizeof c, cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) bad += gi[i] != want[i] || std::memcmp(&gw[i], &wantw[i], 4) != 0;
        bad += (long) c[0] != n || (long) c[1] != want_miss || (long) c[2] != want_drop;
        total += n;
        missed += want_miss;
        dropped += want_drop;
    }
    std::printf("route_tail_skip_parity: %ld of %ld entries dropped (%ld held by no GPU), %ld mismatches\n", dropped, total,
                missed, bad);
    if (bench) {
        ResidentTabs held;
        for (auto* t : d_tab) held.add(t);
        constexpr int kTop = 16;
        std::vector<int32_t> ids(kMaxT * kTop);
        std::vector<float> w(kMaxT * kTop, 0.1f);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (rng() % kMaxExperts);
        cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        cudaStream_t s;
        cudaStreamCreate(&s);
        constexpr int kRuns = 2000;
        for (int i = 0; i < 100; ++i) route_tail_skip(d_ids, d_w, held, kMaxT * kTop, kTop, 7, kMaxExperts, d_cnt, s);
        cudaStreamSynchronize(s);
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        cudaEventRecord(a, s);
        for (int i = 0; i < kRuns; ++i) route_tail_skip(d_ids, d_w, held, kMaxT * kTop, kTop, 7, kMaxExperts, d_cnt, s);
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        std::printf("route_tail_skip_parity: bench %d-token window, top 16, 4 tables: %.2f us per launch\n", kMaxT, 1000.0 * ms / kRuns);
    }
    long budget_dropped = 0, cap_violations = 0, capped_dropped = 0;
    {
        uint8_t* d_ram = nullptr;
        cudaMalloc(&d_ram, kMaxExperts);
        for (int it = 0; it < 2000; ++it) {
            const int kExperts = (it % 2 == 0) ? 256 : 512;
            const int kTop = (it % 2 == 0) ? 8 : 10;
            const int nt = 1 + (int) (rng() % kMaxT);
            const int n = nt * kTop;
            const int ntab = 1 + (int) (rng() % ResidentTabs::kMax);
            const bool use_ram = (it % 5) != 0;
            std::vector<uint8_t> h_ram(kExperts, 0);
            if (use_ram) {
                for (int e = 0; e < kExperts; ++e) h_ram[e] = (rng() % 5 == 0) ? 1 : 0;
                cudaMemcpy(d_ram, h_ram.data(), (size_t) kExperts, cudaMemcpyHostToDevice);
            }
            ResidentTabs gpu_held{}, cpu_held{};
            std::vector<std::vector<int32_t>> h_tabs(ntab, std::vector<int32_t>(kExperts, -1));
            for (int t = 0; t < ntab; ++t) {
                for (int e = 0; e < kExperts; ++e) if (rng() % 4 == 0) h_tabs[t][e] = e;
                cudaMemcpy(d_tab[t], h_tabs[t].data(), (size_t) kExperts * 4, cudaMemcpyHostToDevice);
                gpu_held.add(d_tab[t]);
                cpu_held.add(h_tabs[t].data());
            }
            std::vector<int32_t> h_ids(n);
            std::vector<float> h_w(n);
            for (int tok = 0; tok < nt; ++tok) {
                std::vector<int32_t> pool(kExperts);
                for (int e = 0; e < kExperts; ++e) pool[e] = e;
                for (int j = 0; j < kTop; ++j) {
                    const int pick = j + (int) (rng() % (kExperts - j));
                    std::swap(pool[j], pool[pick]);
                    h_ids[tok * kTop + j] = pool[j];
                    h_w[tok * kTop + j] = (float) (1 + (rng() % 100));
                }
                float ssum = 0.0f;
                for (int j = 0; j < kTop; ++j) ssum += h_w[tok * kTop + j];
                for (int j = 0; j < kTop; ++j) h_w[tok * kTop + j] /= ssum;
            }
            RouteSsdBudgetCfg cfg;
            cfg.tail_skip = (it % 4 == 0) ? 0 : (3 + (int) (rng() % (kTop - 3)));
            cfg.tail_max_w = (it % 3 == 0) ? 0.12f : 0.06f;
            cfg.ssd_budget = (it % 3 == 1) ? 0 : (1 + (int) (rng() % 10));
            if (cfg.tail_skip == 0 && cfg.ssd_budget == 0) cfg.ssd_budget = 4;
            cfg.max_drop_percent = (it % 5 == 2) ? 10 : 0;
            cfg.anchor_keep = 4;
            cfg.token_decay = 0.85f;
            cfg.renorm = (it % 2 == 0);

            cudaMemcpy(d_ids, h_ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_w, h_w.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
            cudaMemset(d_cnt, 0, 12 * 8);
            route_ssd_budget(d_ids, d_w, gpu_held, use_ram ? d_ram : nullptr, nt, kTop, kExperts, cfg, d_cnt, nullptr);
            cudaDeviceSynchronize();

            std::vector<int32_t> ref_ids = h_ids, got_ids(n);
            std::vector<float> ref_w = h_w, got_w(n);
            unsigned long long ref_cnt[12] = {}, got_cnt[12] = {};
            route_ssd_budget_cpu(ref_ids.data(), ref_w.data(), cpu_held, use_ram ? h_ram.data() : nullptr,
                                 nt, kTop, kExperts, cfg, ref_cnt);
            cudaMemcpy(got_ids.data(), d_ids, (size_t) n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(got_w.data(), d_w, (size_t) n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(got_cnt, d_cnt, sizeof got_cnt, cudaMemcpyDeviceToHost);
            for (int i = 0; i < n; ++i) {
                bad += (got_ids[i] != ref_ids[i]);
                bad += (std::fabs(got_w[i] - ref_w[i]) > 1e-5f);
            }
            for (int cidx = 6; cidx < 12; ++cidx) bad += (got_cnt[cidx] != ref_cnt[cidx]);
            if (cfg.max_drop_percent > 0) {
                const auto dropped_entries = got_cnt[7] + got_cnt[8];
                cap_violations += dropped_entries * 100 > got_cnt[6] * cfg.max_drop_percent;
                capped_dropped += (long) dropped_entries;
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < i; ++j)
                        if (h_ids[i] == h_ids[j]) bad += (got_ids[i] < 0) != (got_ids[j] < 0);
            }
            budget_dropped += (long) (ref_cnt[7] + ref_cnt[8]);
        }
        // Verify live_budget device pointer overrides cfg.ssd_budget dynamically (graph-safe live knob).
        {
            const int nt = 4, kTop = 8, kExperts = 256, n = nt * kTop;
            std::vector<int32_t> h_tab(kExperts, -1), h_ids(n);
            std::vector<float> h_w(n);
            std::vector<uint8_t> h_ram(kExperts, 0);
            for (int tok = 0; tok < nt; ++tok) {
                for (int j = 0; j < kTop; ++j) {
                    h_ids[tok * kTop + j] = tok * kTop + j;
                    h_w[tok * kTop + j] = (float) (kTop - j);
                }
                float ssum = 0.0f;
                for (int j = 0; j < kTop; ++j) ssum += h_w[tok * kTop + j];
                for (int j = 0; j < kTop; ++j) h_w[tok * kTop + j] /= ssum;
            }
            cudaMemcpy(d_tab[0], h_tab.data(), (size_t) kExperts * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_ram, h_ram.data(), (size_t) kExperts, cudaMemcpyHostToDevice);
            ResidentTabs g_held{}, c_held{};
            g_held.add(d_tab[0]);
            c_held.add(h_tab.data());
            int32_t* d_live = nullptr;
            cudaMalloc(&d_live, sizeof(int32_t));
            for (int target_bud : {2, 4}) {
                RouteSsdBudgetCfg cfg_gpu{};
                cfg_gpu.tail_skip = 0; cfg_gpu.tail_max_w = 0.0f; cfg_gpu.ssd_budget = 5;
                cfg_gpu.anchor_keep = 1; cfg_gpu.token_decay = 0.85f; cfg_gpu.renorm = true;
                RouteSsdBudgetCfg cfg_ref = cfg_gpu;
                cfg_ref.ssd_budget = target_bud;
                cudaMemcpy(d_live, &target_bud, sizeof(int32_t), cudaMemcpyHostToDevice);
                cudaMemcpy(d_ids, h_ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_w, h_w.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
                cudaMemset(d_cnt, 0, 12 * 8);
                route_ssd_budget(d_ids, d_w, g_held, d_ram, nt, kTop, kExperts, cfg_gpu, d_cnt, nullptr, d_live);
                cudaDeviceSynchronize();
                std::vector<int32_t> ref_ids = h_ids, got_ids(n);
                std::vector<float> ref_w = h_w, got_w(n);
                unsigned long long ref_cnt[12] = {}, got_cnt[12] = {};
                route_ssd_budget_cpu(ref_ids.data(), ref_w.data(), c_held, h_ram.data(), nt, kTop, kExperts, cfg_ref, ref_cnt);
                cudaMemcpy(got_ids.data(), d_ids, (size_t) n * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(got_w.data(), d_w, (size_t) n * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(got_cnt, d_cnt, sizeof got_cnt, cudaMemcpyDeviceToHost);
                for (int i = 0; i < n; ++i) {
                    bad += (got_ids[i] != ref_ids[i]);
                    bad += (std::fabs(got_w[i] - ref_w[i]) > 1e-5f);
                }
                for (int cidx = 6; cidx < 12; ++cidx) bad += (got_cnt[cidx] != ref_cnt[cidx]);
            }
            cudaFree(d_live);
        }
        cudaFree(d_ram);
        std::printf("route_ssd_budget parity: 2000 windows (256x8 & 512x10) + live budget override, "
                    "%ld entries dropped (%ld in capped windows), %ld cap violations, %ld mismatches\n",
                    budget_dropped, capped_dropped, cap_violations, bad);
    }
    return bad == 0 && cap_violations == 0 && dropped > 0 && capped_dropped > 0 ? 0 : 1;
}
