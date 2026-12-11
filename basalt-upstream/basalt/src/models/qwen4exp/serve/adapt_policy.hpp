// src/models/qwen4exp/serve/adapt_policy.hpp - RAM-only admission & hysteresis swap policy for Qwen4 adaptive tier.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace basalt::models::qwen4exp::serve {

struct AdaptPolicyCfg {
    bool ram_only = false;           ///< When true, only promote experts resident in RAM or peer GPU (never SSD).
    float hysteresis = 1.25f;        ///< Required multiplicative advantage: cand_u >= vict_u * h + margin.
    float min_cand_across = 1.5f;    ///< Minimum decayed usage for cross-layer swap candidates.
    float min_cand_layer = 2.0f;     ///< Minimum decayed usage for per-layer swap candidates.
    float min_margin = 1.5f;         ///< Minimum absolute decayed usage delta.
    float active_vict_floor = 0.5f;  ///< Victims at or above this usage require stronger hysteresis when ram_only=true.
    bool allow_rank_once = true;     ///< Allow low-frequency 1-hit backfill swaps when capacity remains.
};

struct AdaptSwap {
    float gain = 0.0f;
    int32_t layer = 0;
    int32_t in = 0;
    int32_t out = 0;
    int32_t lout = 0;
};

inline bool swap_passes_hysteresis(float cand_u, float vict_u, const AdaptPolicyCfg& cfg) {
    float mult = std::max(1.0f, cfg.hysteresis);
    if (cfg.ram_only && cfg.active_vict_floor > 0.0f && vict_u >= cfg.active_vict_floor) {
        mult = std::max(1.5f, mult);
    }
    return cand_u >= vict_u * mult + cfg.min_margin;
}

template <class IsRamFn, class IsPeerFn>
void select_adaptive_swaps(
    int64_t n_layers, int64_t n_expert, const float* usage, const int32_t* host_res,
    const int32_t* prof_rank, bool across, bool peer_valid, float promote_margin, float promote_load,
    IsRamFn&& is_ram, IsPeerFn&& is_peer, const AdaptPolicyCfg& cfg, std::vector<AdaptSwap>& swaps) {
    swaps.clear();
    if (n_layers <= 0 || n_expert <= 0 || usage == nullptr || host_res == nullptr) return;

    if (across) {
        struct Ent {
            float u;
            int32_t rank, layer, e;
        };
        std::vector<Ent> cand, vict;
        for (int64_t l = 0; l < n_layers; ++l) {
            const float* u = usage + l * n_expert;
            const int32_t* r = host_res + l * n_expert;
            for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
                const int32_t rk = prof_rank != nullptr ? prof_rank[(size_t) (l * n_expert + e)] : e;
                if (r[e] >= 0) {
                    vict.push_back({u[e], rk, (int32_t) l, e});
                } else if (u[e] >= cfg.min_cand_across) {
                    const bool on_peer = peer_valid && is_peer(l, e);
                    if (cfg.ram_only && !on_peer && !is_ram(l, e)) continue;
                    cand.push_back({on_peer ? u[e] - promote_margin : u[e], rk, (int32_t) l, e});
                }
            }
        }
        if (cand.empty() || vict.empty()) return;
        auto key = [](const Ent& x) { return std::make_tuple(x.rank, x.layer, x.e); };
        std::sort(cand.begin(), cand.end(), [&](const Ent& a, const Ent& b) {
            return a.u != b.u ? a.u > b.u : key(a) < key(b);
        });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(), [&](const Ent& a, const Ent& b) {
            return a.u != b.u ? a.u < b.u : key(a) > key(b);
        });
        for (size_t i = 0; i < nc; ++i) {
            if (!swap_passes_hysteresis(cand[i].u, vict[i].u, cfg)) break;
            swaps.push_back({cand[i].u - vict[i].u, cand[i].layer, cand[i].e, vict[i].e, vict[i].layer});
        }
        std::stable_sort(swaps.begin(), swaps.end(), [](const AdaptSwap& a, const AdaptSwap& b) {
            return a.gain > b.gain;
        });
        return;
    }

    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < n_layers; ++l) {
        cand.clear();
        vict.clear();
        const float* u = usage + l * n_expert;
        const int32_t* r = host_res + l * n_expert;
        float margin = promote_margin;
        if (promote_load > 0.0f && peer_valid) {
            float all = 0.0f, on = 0.0f;
            for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
                all += u[e];
                if (r[e] < 0 && is_peer(l, e)) on += u[e];
            }
            if (all > 0.0f && on * 10.0f > promote_load * all) margin = 0.0f;
        }
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            if (r[e] < 0) {
                const bool on_peer = peer_valid && is_peer(l, e);
                if (u[e] >= cfg.min_cand_layer) {
                    if (cfg.ram_only && !on_peer && !is_ram(l, e)) continue;
                    cand.emplace_back(on_peer ? u[e] - margin : u[e], e);
                }
            } else {
                vict.emplace_back(u[e], e);
            }
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (!swap_passes_hysteresis(cand[i].first, vict[i].first, cfg)) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second, (int32_t) l});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const AdaptSwap& a, const AdaptSwap& b) { return a.gain > b.gain; });
}

template <class IsRamFn, class IsPeerFn>
void select_once_swaps(
    int64_t n_layers, int64_t n_expert, const float* usage, const int32_t* host_res,
    const int32_t* prof_rank, bool peer_valid, float once_bar, size_t room,
    IsRamFn&& is_ram, IsPeerFn&& is_peer, const AdaptPolicyCfg& cfg, std::vector<AdaptSwap>& swaps) {
    if (!cfg.allow_rank_once || room == 0 || n_layers <= 0 || n_expert <= 0) return;
    struct Ent {
        float u;
        int32_t rank, layer, e;
    };
    std::vector<Ent> cand, vict;
    std::vector<uint8_t> taken((size_t) (n_layers * n_expert), 0);
    for (const AdaptSwap& s : swaps) taken[(size_t) s.lout * (size_t) n_expert + (size_t) s.out] = 1;
    for (int64_t l = 0; l < n_layers; ++l) {
        const float* u = usage + l * n_expert;
        const int32_t* r = host_res + l * n_expert;
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            const size_t i = (size_t) (l * n_expert + e);
            if (r[e] >= 0) {
                if (!taken[i] && u[e] < 1.5f - once_bar) {
                    vict.push_back({u[e], prof_rank != nullptr ? prof_rank[i] : e, (int32_t) l, e});
                }
            } else if (u[e] >= once_bar && u[e] < 1.5f && !(peer_valid && is_peer(l, e))) {
                if (cfg.ram_only && !is_ram(l, e)) continue;
                cand.push_back({u[e], prof_rank != nullptr ? prof_rank[i] : e, (int32_t) l, e});
            }
        }
    }
    const size_t nc = std::min(room, std::min(cand.size(), vict.size()));
    if (nc == 0) return;
    auto key = [](const Ent& x) { return std::make_tuple(x.rank, x.layer, x.e); };
    std::sort(cand.begin(), cand.end(), [&](const Ent& a, const Ent& b) {
        return a.u != b.u ? a.u > b.u : key(a) < key(b);
    });
    std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(), [&](const Ent& a, const Ent& b) {
        return a.u != b.u ? a.u < b.u : key(a) > key(b);
    });
    for (size_t i = 0; i < nc; ++i) {
        if (cand[i].u < vict[i].u * std::max(1.0f, cfg.hysteresis) + once_bar) break;
        swaps.push_back({cand[i].u - vict[i].u, cand[i].layer, cand[i].e, vict[i].e, vict[i].layer});
    }
}

}  // namespace basalt::models::qwen4exp::serve
