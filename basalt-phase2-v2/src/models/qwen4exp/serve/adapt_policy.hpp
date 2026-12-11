#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace basalt::models::qwen4exp::serve {

struct AdaptSwap {
    float gain;
    int32_t layer, in, out, lout;
    bool from_ssd = false;
};

struct AdaptPolicyCfg {
    bool ram_only = false;
    float ssd_hysteresis = 1.15f;
    bool allow_once_ssd = false;
    float promote_margin = 0.0f;
    float promote_load = 0.0f;
    float once_bar = 1.0f;
};

template <class IsRamFn, class OnPeerFn>
inline void select_adaptive_swaps(int64_t n_layers, int64_t n_expert, const float* usage, const int32_t* host_res,
                                  const int32_t* prof_rank, bool across, const AdaptPolicyCfg& cfg,
                                  IsRamFn&& is_ram, OnPeerFn&& on_peer, std::vector<AdaptSwap>& swaps) {
    swaps.clear();
    const float h = std::max(cfg.ssd_hysteresis, 1.0f);
    if (across) {
        struct Ent {
            float u;
            int32_t rank, layer, e;
            bool from_ssd;
        };
        std::vector<Ent> cand, vict;
        for (int64_t l = 0; l < n_layers; ++l) {
            const float* u = usage + l * n_expert;
            const int32_t* r = host_res + l * n_expert;
            for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
                const int32_t rk = prof_rank[(size_t) (l * n_expert + e)];
                if (r[e] >= 0) {
                    vict.push_back({u[e], rk, (int32_t) l, e, false});
                    continue;
                }
                const bool peer_held = on_peer(l, e);
                const bool ram_held = is_ram(l, e);
                const bool ssd_cand = !peer_held && !ram_held;
                if (cfg.ram_only && ssd_cand) continue;
                const float floor_u = ssd_cand ? (1.5f * h) : 1.5f;
                if (u[e] >= floor_u)
                    cand.push_back({peer_held ? u[e] - cfg.promote_margin : u[e], rk, (int32_t) l, e, ssd_cand});
            }
        }
        if (cand.empty() || vict.empty()) return;
        auto key = [](const Ent& x) { return std::make_tuple(x.rank, x.layer, x.e); };
        std::sort(cand.begin(), cand.end(), [&](const Ent& a, const Ent& b) {
            return a.u != b.u ? a.u > b.u : key(a) < key(b);
        });
        // Scan all victims ordered by lowest usage first so skipped SSD candidates never starve victims from RAM candidates.
        std::sort(vict.begin(), vict.end(), [&](const Ent& a, const Ent& b) {
            return a.u != b.u ? a.u < b.u : key(a) > key(b);
        });
        size_t vi = 0;
        for (const Ent& c : cand) {
            if (vi >= vict.size()) break;
            const float need = c.from_ssd ? (1.5f * h) : 1.5f;
            if (c.u >= vict[vi].u + need) {
                swaps.push_back({c.u - vict[vi].u, c.layer, c.e, vict[vi].e, vict[vi].layer, c.from_ssd});
                ++vi;
            } else if (!c.from_ssd) {
                break;
            }
        }
        std::stable_sort(swaps.begin(), swaps.end(), [](const AdaptSwap& a, const AdaptSwap& b) { return a.gain > b.gain; });
        return;
    }

    struct LayerEnt {
        float u;
        int32_t e;
        bool from_ssd;
    };
    std::vector<LayerEnt> cand, vict;
    for (int64_t l = 0; l < n_layers; ++l) {
        cand.clear();
        vict.clear();
        const float* u = usage + l * n_expert;
        const int32_t* r = host_res + l * n_expert;
        float margin = cfg.promote_margin;
        if (cfg.promote_load > 0.0f) {
            float all = 0.0f, on = 0.0f;
            for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
                all += u[e];
                if (r[e] < 0 && on_peer(l, e)) on += u[e];
            }
            if (all > 0.0f && on * 10.0f > cfg.promote_load * all) margin = 0.0f;
        }
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            if (r[e] < 0) {
                const bool peer_held = on_peer(l, e);
                const bool ram_held = is_ram(l, e);
                const bool ssd_cand = !peer_held && !ram_held;
                if (cfg.ram_only && ssd_cand) continue;
                const float floor_u = ssd_cand ? (2.0f * h) : 2.0f;
                if (u[e] >= floor_u)
                    cand.push_back({peer_held ? u[e] - margin : u[e], e, ssd_cand});
            } else {
                vict.push_back({u[e], e, false});
            }
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](const LayerEnt& a, const LayerEnt& b) { return a.u > b.u; });
        std::sort(vict.begin(), vict.end(), [](const LayerEnt& a, const LayerEnt& b) { return a.u < b.u; });
        size_t vi = 0;
        for (const LayerEnt& c : cand) {
            if (vi >= vict.size()) break;
            const float need = c.from_ssd ? (1.5f * h) : 1.5f;
            if (c.u >= vict[vi].u + need) {
                swaps.push_back({c.u - vict[vi].u, (int32_t) l, c.e, vict[vi].e, (int32_t) l, c.from_ssd});
                ++vi;
            } else if (!c.from_ssd) {
                break;
            }
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const AdaptSwap& a, const AdaptSwap& b) { return a.gain > b.gain; });
}

template <class IsRamFn, class OnPeerFn>
inline void select_once_swaps(int64_t n_layers, int64_t n_expert, const float* usage, const int32_t* host_res,
                              const int32_t* prof_rank, const AdaptPolicyCfg& cfg, IsRamFn&& is_ram,
                              OnPeerFn&& on_peer, std::vector<AdaptSwap>& swaps, size_t room) {
    struct Ent {
        float u;
        int32_t rank, layer, e;
        bool from_ssd;
    };
    std::vector<Ent> cand, vict;
    std::vector<uint8_t> taken((size_t) (n_layers * n_expert), 0);
    for (const AdaptSwap& s : swaps) taken[(size_t) s.lout * n_expert + s.out] = 1;
    const bool allow_ssd = !cfg.ram_only && cfg.allow_once_ssd;
    for (int64_t l = 0; l < n_layers; ++l) {
        const float* u = usage + l * n_expert;
        const int32_t* r = host_res + l * n_expert;
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            const size_t i = (size_t) (l * n_expert + e);
            if (r[e] >= 0) {
                if (!taken[i] && u[e] < 1.5f - cfg.once_bar) vict.push_back({u[e], prof_rank[i], (int32_t) l, e, false});
            } else if (u[e] >= cfg.once_bar && u[e] < 1.5f && !on_peer(l, e)) {
                const bool ram_held = is_ram(l, e);
                if (!ram_held && !allow_ssd) continue;
                cand.push_back({u[e], prof_rank[i], (int32_t) l, e, !ram_held});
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
        if (cand[i].u < vict[i].u + cfg.once_bar) break;
        swaps.push_back({cand[i].u - vict[i].u, cand[i].layer, cand[i].e, vict[i].e, vict[i].layer, cand[i].from_ssd});
    }
}

/// Cap total round swaps to `cap` while limiting SSD-backed incoming swaps to `max_ssd_swaps`.
inline void trim_round_swaps(std::vector<AdaptSwap>& swaps, size_t cap, size_t max_ssd_swaps) {
    if (cap == 0) {
        swaps.clear();
        return;
    }
    std::vector<AdaptSwap> out;
    out.reserve(std::min(cap, swaps.size()));
    size_t ssd_kept = 0;
    for (const AdaptSwap& s : swaps) {
        if (out.size() >= cap) break;
        if (s.from_ssd) {
            if (ssd_kept >= max_ssd_swaps) continue;
            ++ssd_kept;
        }
        out.push_back(s);
    }
    swaps.swap(out);
}

}  // namespace basalt::models::qwen4exp::serve
