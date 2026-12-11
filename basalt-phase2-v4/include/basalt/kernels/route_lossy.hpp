// include/basalt/kernels/route_lossy.hpp - the opt-in routing changes that trade accuracy for fewer missed experts
// (--route-tail-skip, --route-prior; basalt/model/route_flags.hpp): which experts the GPUs hold, and the tail skip's rule.
//
// Both change the output, so a model applies them to its decode windows only.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define ROUTE_LOSSY_HD __host__ __device__
#else
#define ROUTE_LOSSY_HD
#endif

namespace basalt::kernels {

/// One layer's residency tables, one per GPU tier ([n_expert]: the expert's slot, or -1). A GPU holds an expert
/// when any table has a slot for it.
struct ResidentTabs {
    static constexpr int kMax = 4;
    const int32_t* t[kMax] = {};
    int n = 0;
    void add(const int32_t* tab) { if (tab != nullptr && n < kMax) t[n++] = tab; }
    ROUTE_LOSSY_HD bool held(int32_t e) const {
        bool in = false;
        for (int q = 0; q < n; ++q) in |= t[q][e] >= 0;
        return in;
    }
};

/// The most window entries (tokens x k) one route_tail_skip call takes.
constexpr int kRouteTailSkipMax = 128;

/// The rank (0-based) of entry i by router weight among its token's k entries: the heavier first, a tie to the lower slot.
ROUTE_LOSSY_HD inline int route_weight_rank(const float* w, int i, int k) {
    const float wi = w[i];
    const int base = i - i % k;
    int rank = 0;
    for (int j = 0; j < k; ++j) {
        const float wj = w[base + j];
        rank += wj > wi || (wj == wi && base + j < i);
    }
    return rank;
}

/// Whether entry i is dropped: its expert `miss`es every GPU and every entry of the window naming that expert is in its
/// token's tail (`tail[j]`: rank R or lower).
ROUTE_LOSSY_HD inline bool route_tail_drop(const int32_t* ids, const uint8_t* tail, int n, int i, bool miss) {
    bool drop = miss;
    for (int j = 0; drop && j < n; ++j)
        if (ids[j] == ids[i] && !tail[j]) drop = false;
    return drop;
}

/// --route-tail-skip: an entry whose expert no GPU holds and that every entry naming that expert ranks `rank` or lower by
/// router weight in its token (0-based, of k) gets id -1 and weight 0; the other weights are kept. n_entries <= 128;
/// rank outside 1..k-1 leaves the window as it is.
/// counts (device, optional): [0] entries, [1] entries no GPU holds, [2] entries dropped (added to).
void route_tail_skip(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k, int rank, int n_expert,
                     unsigned long long* counts, void* stream);

/// Configuration for SSD-aware quality-gated tail skipping + MoE-Spec/AcceptMoE window-level SSD budget.
struct RouteSsdBudgetCfg {
    int tail_skip = 0;         ///< SSD-only tail skip starting at 0-based weight rank (1..k-1; 0 = off)
    float tail_max_w = 0.06f;  ///< quality gate: prune tail SSD expert only if max weight across window <= tail_max_w
    int ssd_budget = 0;        ///< window-level hard cap on unique SSD experts (0 = unlimited)
    int max_drop_percent = 0;  ///< maximum share of SSD entries dropped (0 = unlimited)
    int anchor_keep = 4;       ///< always preserve anchor token (t==0) top-anchor_keep experts
    float token_decay = 0.85f; ///< positional acceptance decay across window tokens
    bool renorm = true;        ///< renormalize kept weights per token when entries are dropped
};

struct RouteSsdDecision {
    int n_ssd_entries = 0;
    int n_drop_tail = 0;
    int n_drop_budget = 0;
    int n_uniq_kept = 0;
    int n_uniq_dropped = 0;
    uint8_t drop[kRouteTailSkipMax] = {};
};

/// Deterministic shared window-level pruning decision (host & device).
ROUTE_LOSSY_HD inline void route_ssd_budget_decide(
    const int32_t* ids, const float* w, const ResidentTabs& held, const uint8_t* ram_res,
    int n_tok, int k, int n_expert, const RouteSsdBudgetCfg& cfg, RouteSsdDecision& dec) {
    const int n = n_tok * k;
    if (n <= 0 || n > kRouteTailSkipMax || k <= 0) return;
    uint8_t is_ssd[kRouteTailSkipMax];
    int orig_rank[kRouteTailSkipMax];
    for (int i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        orig_rank[i] = route_weight_rank(w, i, k);
        const bool gpu_held = e >= 0 && e < n_expert && held.held(e);
        const bool ram_held = e >= 0 && e < n_expert && ram_res != nullptr && ram_res[e] != 0;
        is_ssd[i] = (e >= 0 && e < n_expert && !gpu_held && !ram_held) ? 1 : 0;
        dec.n_ssd_entries += is_ssd[i];
        dec.drop[i] = 0;
    }
    float decay_pow[kRouteTailSkipMax];
    float dp = 1.0f;
    for (int t = 0; t < n_tok; ++t) {
        decay_pow[t] = dp;
        dp *= cfg.token_decay;
    }
    int32_t uniq_e[kRouteTailSkipMax];
    float uniq_prio[kRouteTailSkipMax];
    uint8_t uniq_entries[kRouteTailSkipMax];
    uint8_t uniq_pin[kRouteTailSkipMax];
    uint8_t uniq_drop_tail[kRouteTailSkipMax];
    uint8_t uniq_drop_budget[kRouteTailSkipMax];
    int n_uniq = 0;
    const bool do_tail = cfg.tail_skip >= 1 && cfg.tail_skip < k;
    for (int i = 0; i < n; ++i) {
        if (!is_ssd[i]) continue;
        const int32_t e = ids[i];
        bool seen = false;
        for (int u = 0; u < n_uniq; ++u) {
            if (uniq_e[u] == e) { seen = true; break; }
        }
        if (seen) continue;
        bool pinned = false;
        bool tail_ok = do_tail;
        float prio = 0.0f;
        int entries = 0;
        for (int j = i; j < n; ++j) {
            if (!is_ssd[j] || ids[j] != e) continue;
            ++entries;
            const int t = j / k;
            if (t == 0 && orig_rank[j] < cfg.anchor_keep) pinned = true;
            if (orig_rank[j] < cfg.tail_skip || w[j] > cfg.tail_max_w) tail_ok = false;
            prio += w[j] * decay_pow[t];
        }
        if (pinned) tail_ok = false;
        uniq_e[n_uniq] = e;
        uniq_prio[n_uniq] = prio;
        uniq_entries[n_uniq] = (uint8_t) entries;
        uniq_pin[n_uniq] = pinned ? 1 : 0;
        uniq_drop_tail[n_uniq] = tail_ok ? 1 : 0;
        uniq_drop_budget[n_uniq] = 0;
        ++n_uniq;
    }
    int surv = 0;
    int surv_pinned = 0;
    for (int u = 0; u < n_uniq; ++u) {
        if (uniq_drop_tail[u]) continue;
        ++surv;
        if (uniq_pin[u]) ++surv_pinned;
    }
    if (cfg.ssd_budget > 0 && surv > cfg.ssd_budget) {
        uint8_t keep[kRouteTailSkipMax] = {};
        for (int u = 0; u < n_uniq; ++u) {
            if (!uniq_drop_tail[u] && uniq_pin[u]) keep[u] = 1;
        }
        int rem = cfg.ssd_budget - surv_pinned;
        while (rem > 0) {
            int best = -1;
            for (int u = 0; u < n_uniq; ++u) {
                if (uniq_drop_tail[u] || keep[u]) continue;
                if (best < 0 || uniq_prio[u] > uniq_prio[best] ||
                    (uniq_prio[u] == uniq_prio[best] && uniq_e[u] < uniq_e[best])) {
                    best = u;
                }
            }
            if (best < 0) break;
            keep[best] = 1;
            --rem;
        }
        for (int u = 0; u < n_uniq; ++u) {
            if (!uniq_drop_tail[u] && !keep[u]) uniq_drop_budget[u] = 1;
        }
    }
    if (cfg.max_drop_percent > 0) {
        int dropped = 0;
        for (int u = 0; u < n_uniq; ++u)
            if (uniq_drop_tail[u] || uniq_drop_budget[u]) dropped += uniq_entries[u];
        int left = dec.n_ssd_entries * cfg.max_drop_percent / 100;
        if (dropped > left) {
            // Spend the allowance on whole expert groups, taking the quality-gated tail first.
            uint8_t approved[kRouteTailSkipMax] = {};
            while (left > 0) {
                int best = -1;
                for (int u = 0; u < n_uniq; ++u) {
                    if (approved[u] || uniq_entries[u] > left || (!uniq_drop_tail[u] && !uniq_drop_budget[u])) continue;
                    if (best < 0 || uniq_drop_tail[u] > uniq_drop_tail[best] ||
                        (uniq_drop_tail[u] == uniq_drop_tail[best] &&
                         (uniq_prio[u] < uniq_prio[best] ||
                          (uniq_prio[u] == uniq_prio[best] && uniq_e[u] > uniq_e[best]))))
                        best = u;
                }
                if (best < 0) break;
                approved[best] = 1;
                left -= uniq_entries[best];
            }
            for (int u = 0; u < n_uniq; ++u) {
                uniq_drop_tail[u] &= approved[u];
                uniq_drop_budget[u] &= approved[u];
            }
        }
    }
    for (int u = 0; u < n_uniq; ++u) {
        if (uniq_drop_tail[u] || uniq_drop_budget[u]) ++dec.n_uniq_dropped;
        else ++dec.n_uniq_kept;
    }
    for (int i = 0; i < n; ++i) {
        if (!is_ssd[i]) continue;
        const int32_t e = ids[i];
        for (int u = 0; u < n_uniq; ++u) {
            if (uniq_e[u] == e) {
                if (uniq_drop_tail[u]) { dec.drop[i] = 1; ++dec.n_drop_tail; }
                else if (uniq_drop_budget[u]) { dec.drop[i] = 1; ++dec.n_drop_budget; }
                break;
            }
        }
    }
}

/// CPU reference / host helper mirroring `route_ssd_budget` kernel.
inline void route_ssd_budget_cpu(int32_t* ids, float* weights, const ResidentTabs& held, const uint8_t* ram_res,
                                 int n_tok, int k, int n_expert, const RouteSsdBudgetCfg& cfg,
                                 unsigned long long* counts_out = nullptr) {
    const int n = n_tok * k;
    if (n_tok < 1 || k < 1 || n > kRouteTailSkipMax || (cfg.tail_skip <= 0 && cfg.ssd_budget <= 0)) return;
    RouteSsdDecision dec{};
    route_ssd_budget_decide(ids, weights, held, ram_res, n_tok, k, n_expert, cfg, dec);
    for (int t = 0; t < n_tok; ++t) {
        float orig_sum = 0.0f, rem_sum = 0.0f;
        bool any_dropped = false;
        for (int j = 0; j < k; ++j) {
            const int i = t * k + j;
            if (ids[i] >= 0) orig_sum += weights[i];
            if (dec.drop[i]) {
                ids[i] = -1;
                weights[i] = 0.0f;
                any_dropped = true;
            } else if (ids[i] >= 0) {
                rem_sum += weights[i];
            }
        }
        if (cfg.renorm && any_dropped && orig_sum > 0.0f && rem_sum > 1e-6f) {
            const float scale = orig_sum / rem_sum;
            for (int j = 0; j < k; ++j) {
                const int i = t * k + j;
                if (ids[i] >= 0) weights[i] *= scale;
            }
        }
    }
    if (counts_out != nullptr) {
        counts_out[6] += (unsigned long long) dec.n_ssd_entries;
        counts_out[7] += (unsigned long long) dec.n_drop_tail;
        counts_out[8] += (unsigned long long) dec.n_drop_budget;
        counts_out[9] += 1ull;
        counts_out[10] += (unsigned long long) dec.n_uniq_kept;
        counts_out[11] += (unsigned long long) dec.n_uniq_dropped;
    }
}

/// CUDA single-block kernel implementing `RouteSsdBudgetCfg`. `counts` (optional, >= 12 ull) accumulates [6..11].
void route_ssd_budget(int32_t* ids, float* weights, const ResidentTabs& held, const uint8_t* ram_res,
                      int n_tok, int k, int n_expert, const RouteSsdBudgetCfg& cfg,
                      unsigned long long* counts, void* stream, const int32_t* live_budget = nullptr);

}  // namespace basalt::kernels
