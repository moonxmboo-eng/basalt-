// src/models/qwen4exp/serve/tiers.cpp - tiers operations for the persistent engine.
#include <cstring>
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_engine.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {
bool sync_event(cudaEvent_t ev, const char* what) {
    const cudaError_t e = cudaEventSynchronize(ev);
    if (e != cudaSuccess) {
        basalt::log::error("basalt serve", "%s: %s", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}
}  // namespace

// Seeds the adaptive tier's usage counts from the routing of the prompt just read, so the first adaptation rounds
// of a request already move the experts the new topic uses toward the GPUs.  The earlier usage decays to kSeedKeep and
// the prompt adds its routed-entry counts scaled to kSeedTokens tokens of usage.  Resident experts are always seeded;
// of the rest only the kSeedTop with the most prompt entries are (a peer-held one weighs kSeedPeerWeight, since it
// costs less to leave where it is than a CPU one).
void seed_usage_from_prompt(std::vector<float>& usage, const std::vector<uint32_t>& hist, int64_t tokens,
                            const std::vector<int32_t>& host_res, int64_t n_expert, const basalt::core::PeerExperts& peer) {
    constexpr double kSeedTokens = 64.0;
    constexpr float kSeedKeep = 0.3f, kSeedPeerWeight = 0.35f;
    constexpr size_t kSeedTop = 32;
    if (tokens <= 0 || usage.empty() || hist.size() != usage.size() || host_res.size() != usage.size()) return;
    std::vector<uint8_t> allow(hist.size(), 1);
    std::vector<std::pair<float, size_t>> rank;
    for (size_t i = 0; i < hist.size(); ++i) {
        if (hist[i] == 0 || host_res[i] >= 0) continue;
        allow[i] = 0;
        const bool on_peer = peer.valid() && peer.has((int64_t) i / n_expert, (int64_t) i % n_expert);
        rank.emplace_back((float) hist[i] * (on_peer ? kSeedPeerWeight : 1.0f), i);
    }
    const size_t k = std::min(rank.size(), kSeedTop);
    std::partial_sort(rank.begin(), rank.begin() + (ptrdiff_t) k, rank.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    for (size_t j = 0; j < k; ++j) allow[rank[j].second] = 1;
    const float scale = (float) (kSeedTokens / (double) tokens);
    for (size_t i = 0; i < hist.size(); ++i) usage[i] = usage[i] * kSeedKeep + (allow[i] ? scale * (float) hist[i] : 0.0f);
}

// The same with free places of the RAM copy instead of exchange buffers (see FileExpertSource::set_spares): each
// evicted expert's slot is copied into a free place, which becomes its home once the copies have landed.  A swap with
// no free place waits for a later round.  `released` gets the (layer, in) pairs whose places are free once the incoming
// experts are resident on the GPU.
template <class Swap, class CopyBack, class Wait>
bool resident_spare_swaps(basalt::core::FileExpertSource& src, const std::vector<int32_t>& host_res, int64_t n_expert,
                          std::vector<Swap>& swaps, CopyBack&& copy_back, Wait&& wait,
                          std::vector<std::pair<int32_t, int32_t>>& released) {
    if (!src.complement_ready() || swaps.empty()) return true;
    const size_t rel0 = released.size();
    struct Home { int32_t layer, out; uint64_t off; };
    std::vector<Home> homes;
    std::vector<Swap> kept;
    kept.reserve(swaps.size());
    for (const Swap& s : swaps) {
        if (!src.has_resident(s.layer, s.in) || src.has_resident(s.layer, s.out)) { kept.push_back(s); continue; }
        const int32_t slot = host_res[(size_t) s.layer * (size_t) n_expert + (size_t) s.out];
        if (slot < 0) continue;
        uint64_t off = 0;
        uint8_t* dst = src.spare_take(s.layer, off);
        if (dst == nullptr) continue;
        if (!copy_back(s.layer, slot, dst)) {
            basalt::log::error("basalt serve", "adaptive spare copy failed at layer %d slot %d (%s)",
                               (int) s.layer, (int) slot, cudaGetErrorString(cudaPeekAtLastError()));
            (void) wait();
            src.spare_return(s.layer, off);
            for (const Home& h : homes) src.spare_return(h.layer, h.off);
            released.resize(rel0);
            return false;
        }
        homes.push_back({s.layer, s.out, off});
        released.emplace_back(s.layer, s.in);
        kept.push_back(s);
    }
    if (!homes.empty()) {
        if (!wait()) {
            basalt::log::error("basalt serve", "adaptive spare wait failed (%s)",
                               cudaGetErrorString(cudaPeekAtLastError()));
            for (const Home& h : homes) src.spare_return(h.layer, h.off);
            released.resize(rel0);
            return false;
        }
        for (size_t hi = 0; hi < homes.size(); ++hi) {
            const Home& h = homes[hi];
            if (!src.spare_land(h.layer, h.out, h.off)) {
                basalt::log::error("basalt serve", "adaptive spare land failed at layer %d expert %d",
                                   (int) h.layer, (int) h.out);
                for (size_t hj = hi; hj < homes.size(); ++hj) src.spare_return(homes[hj].layer, homes[hj].off);
                released.resize(rel0);
                return false;
            }
        }
    }
    swaps.swap(kept);
    return true;
}

// a layer split's later stages keep a copy of the residency table on their devices, and swap on their own
void QfnEngine::res_upload() {
    if (d_res != nullptr)
        res_put(d_res);
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        res_put(st->d_res);
    }
}

// the peer tiers take the next most-routed CPU misses: each passes over what the primary (r0) or another tier
// holds or takes in this round; with one tier r0 is its whole view
bool QfnEngine::adapt_peers(const std::vector<int32_t>& r0, std::string& perr) {
    const int swaps_each = o.peer_adapt_swaps >= 0 ? o.peer_adapt_swaps : o.adapt_swaps;
    if (xpeers.empty()) return peer.adapt(drive.d.usage.data(), r0.data(), swaps_each, perr);
    const size_t nt = 1 + xpeers.size();
    auto tier = [&](size_t i) -> basalt::core::PeerExperts& { return i == 0 ? peer : *xpeers[i - 1]; };
    for (size_t t = 0; t < nt; ++t) {
        if (!tier(t).valid()) continue;
        std::vector<int32_t> seen = r0;
        for (size_t u = 0; u < nt; ++u) {
            if (u == t || !tier(u).valid()) continue;
            const std::vector<int32_t>& ru = tier(u).residency();
            for (size_t i = 0; i < seen.size() && i < ru.size(); ++i)
                if (ru[i] >= 0) seen[i] = 0;
            for (size_t i : tier(u).incoming())
                if (i < seen.size()) seen[i] = 0;
        }
        if (!tier(t).adapt(drive.d.usage.data(), seen.data(), swaps_each, perr)) return false;
    }
    return true;
}

void QfnEngine::apply_pending(bool wait, bool exchanges) {
    if (peer.valid()) {
        if (!wait) peer.apply_pending(wait);
        else if (peer_landing) { peer.apply_pending(true); peer_landing = false; }
        else if (peer.has_pending()) { peer.issue_pending(true); peer_landing = true; }
    }
    for (size_t q = 0; q < xpeers.size(); ++q) {
        basalt::core::PeerExperts& x = *xpeers[q];
        if (!x.valid()) continue;
        if (!wait) x.apply_pending(wait);
        else if (xlanding[q]) { x.apply_pending(true); xlanding[q] = 0; }
        else if (x.has_pending()) { x.issue_pending(true); xlanding[q] = 1; }
    }
    if (pending.empty()) return;
    if (wait) {
        if (!sync_event(adapt_ev, "adaptive tier sync")) return;
    } else if (cudaEventQuery(adapt_ev) != cudaSuccess) return;
    for (auto& st : stages)
        if (st->adapt_live) {
            if (wait) {
                if (!sync_event(st->adapt_ev, "adaptive stage sync")) return;
            } else if (cudaEventQuery(st->adapt_ev) != cudaSuccess) return;
        }
    for (auto& st : stages) st->adapt_live = false;
    if (exchanges) src.commit_exchanges();   // the resident RAM mode: the evicted experts take their places in RAM
    for (const auto& [i, slot] : pending) {
        host_res[(size_t) i] = slot;
        srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);   // in VRAM now: RAM not needed
    }
    for (const auto& [l, e] : pending_spare) src.spare_release(l, e);
    pending_spare.clear();
    pending.clear();
    res_upload();
    // a promoted expert is CUDA0's now: its peer slot takes the expert CUDA0 gave up (in RAM since the commit)
    for (const auto& p : promoted) {
        std::string perr;
        if (!peer.reassign(p[0], p[1], p[0], p[2], srcp->blob(p[0], p[2]), perr))
            basalt::log::warn("basalt serve", "%s", perr.c_str());
    }
    promoted.clear();
}

void QfnEngine::rank_swaps(std::vector<Swap>& swaps, bool across) {
    swaps.clear();
    if (across) {
        // one ranking over every layer: a layer that routes more experts than its slots hold takes the slots of
        // the least-routed experts of any layer, so the slots follow the request's layers; with every layer's
        // residents to choose from, a missing expert is a candidate at a lower count.  An expert the peer tier
        // holds ranks lower by the promotion margin, as in the per-layer rounds, and the resident it replaces
        // takes its peer slot.
        struct Ent { float u; int32_t rank, layer, e; };
        std::vector<Ent> cand, vict;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const float* u = drive.d.usage.data() + l * g.n_expert;
            const int32_t* r = host_res.data() + l * g.n_expert;
            for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                const int32_t rk = prof_rank[(size_t) (l * g.n_expert + e)];
                if (r[e] >= 0) vict.push_back({u[e], rk, (int32_t) l, e});
                else if (u[e] >= 1.5f) {
                    const bool on_peer = peer.valid() && peer.has(l, e);
                    const bool on_ram = srcp != &src || src.has_resident(l, e);
                    if ((!adapt_breaker_.ssd_allowed() || (o.guard_actions > 0 && guard_level_ >= 1)) && !on_peer && !on_ram) continue;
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
            if (cand[i].u < vict[i].u + 1.5f) break;
            swaps.push_back({cand[i].u - vict[i].u, cand[i].layer, cand[i].e, vict[i].e, vict[i].layer});
        }
        std::stable_sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        return;
    }
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        cand.clear();
        vict.clear();
        const float* u = drive.d.usage.data() + l * g.n_expert;
        const int32_t* r = host_res.data() + l * g.n_expert;
        float margin = promote_margin;
        if (promote_load > 0.0f && peer.valid()) {
            float all = 0.0f, on = 0.0f;
            for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                all += u[e];
                if (r[e] < 0 && peer.has(l, e)) on += u[e];
            }
            if (all > 0.0f && on * 10.0f > promote_load * all) margin = 0.0f;
        }
        for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
            if (r[e] < 0) {
                const bool on_peer = peer.valid() && peer.has(l, e);
                const bool on_ram = srcp != &src || src.has_resident(l, e);
                if ((!adapt_breaker_.ssd_allowed() || (o.guard_actions > 0 && guard_level_ >= 1)) && !on_peer && !on_ram) continue;
                if (u[e] >= 2.0f)
                    cand.emplace_back(on_peer ? u[e] - margin : u[e], e);
            }
            else vict.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + 1.5f) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second, (int32_t) l});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
}

// Up to `room` more swaps over every layer: CPU-tier experts routed about once lately (a count from once_bar up to the
// main ranking's floor), each against a resident expert at least once_bar below it that no swap of the round takes
void QfnEngine::rank_once(std::vector<Swap>& swaps, size_t room) {
    struct Ent { float u; int32_t rank, layer, e; };
    std::vector<Ent> cand, vict;
    std::vector<uint8_t> taken(host_res.size(), 0);
    for (const Swap& s : swaps) taken[(size_t) s.lout * g.n_expert + s.out] = 1;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const float* u = drive.d.usage.data() + l * g.n_expert;
        const int32_t* r = host_res.data() + l * g.n_expert;
        for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
            const size_t i = (size_t) (l * g.n_expert + e);
            if (r[e] >= 0) {
                if (!taken[i] && u[e] < 1.5f - once_bar) vict.push_back({u[e], prof_rank[i], (int32_t) l, e});
            } else if (u[e] >= once_bar && u[e] < 1.5f && !(peer.valid() && peer.has(l, e))) {
                if ((!adapt_breaker_.ssd_allowed() || (o.guard_actions > 0 && guard_level_ >= 1)) && srcp == &src && !src.has_resident(l, e)) continue;
                cand.push_back({u[e], prof_rank[i], (int32_t) l, e});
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
        if (cand[i].u < vict[i].u + once_bar) break;
        swaps.push_back({cand[i].u - vict[i].u, cand[i].layer, cand[i].e, vict[i].e, vict[i].layer});
    }
}

void QfnEngine::enforce_startup_vram_guard() {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    last_vram_free_b_ = (uint64_t) free_b;
    last_ram_free_b_ = basalt::platform::available_memory();
    last_dxgi_ = basalt::platform::dxgi_local_vram_info();
    if (o.guard_actions <= 0 || !xcache.segmented()) return;
    const int64_t reserve_b = (int64_t) o.vram_reserve_mib << 20;
    int64_t deficit = reserve_b > (int64_t) free_b ? reserve_b - (int64_t) free_b : 0;
    if (last_dxgi_.ok && last_dxgi_.budget > 0 &&
        detect_sysmem_fallback_risk({last_ram_free_b_, basalt::platform::ram_reserve(),
                                     last_vram_free_b_, (uint64_t) reserve_b,
                                     last_dxgi_.usage, last_dxgi_.budget, last_dxgi_.ok})) {
        const uint64_t target_used = (uint64_t) ((double) last_dxgi_.budget * 1.10);
        if (last_dxgi_.usage > target_used) {
            deficit = std::max<int64_t>(deficit, (int64_t) (last_dxgi_.usage - target_used));
        }
    }
    if (deficit <= 0) return;
    const int64_t before = xcache.slots();
    const int64_t floor = cache_floor_slots();
    const int64_t floor_b = xcache.bytes_of(floor);
    const int64_t mapped = xcache.mapped_bytes();
    int64_t keep = std::max<int64_t>(floor_b, mapped - deficit);
    if (xcache.slots_after_shrink(keep) < floor) keep = floor_b;
    if (keep >= mapped) {
        basalt::log::warn("basalt serve",
                          "startup VRAM guard: free %llu MiB < reserve %d MiB (dxgi %llu/%llu MiB), holding floor %lld slots",
                          (unsigned long long) (free_b >> 20), o.vram_reserve_mib,
                          (unsigned long long) (last_dxgi_.usage >> 20),
                          (unsigned long long) (last_dxgi_.budget >> 20), (long long) floor);
        return;
    }
    (void) cudaDeviceSynchronize();
    std::string shrink_err;
    if (!home_given_up(xcache.slots_after_shrink(keep), shrink_err)) {
        basalt::log::warn("basalt serve", "startup VRAM guard tail trim skipped: %s", shrink_err.c_str());
        return;
    }
    const bool shrunk = xcache.shrink(keep, shrink_err);
    const int64_t live = xcache.slots();
    for (size_t i = 0; i < host_res.size(); ++i) {
        if (host_res[i] >= live) {
            vram_evicted.emplace_back((int32_t) i, host_res[i]);
            host_res[i] = basalt::core::kNotResident;
        }
    }
    res_upload();
    if (!shrunk) {
        basalt::log::warn("basalt serve", "startup VRAM guard shrink warning: %s", shrink_err.c_str());
    } else {
        size_t free_after = 0, total_after = 0;
        basalt::core::gpu_mem_info(&free_after, &total_after);
        last_vram_free_b_ = (uint64_t) free_after;
        basalt::log::info("basalt serve",
                          "startup VRAM guard: trimmed expert cache %lld -> %lld slots (floor %lld); VRAM free %llu -> %llu MiB",
                          (long long) before, (long long) live, (long long) floor,
                          (unsigned long long) (free_b >> 20), (unsigned long long) (free_after >> 20));
    }
}

void QfnEngine::update_runtime_guards(bool force) {
    if (!force && (++guard_sample_counter_ & 7) != 0) return;
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    last_vram_free_b_ = (uint64_t) free_b;
    last_ram_free_b_ = basalt::platform::available_memory();
    last_dxgi_ = basalt::platform::dxgi_local_vram_info();
    if (o.guard_actions <= 0) {
        guard_level_ = 0;
        return;
    }
    const GuardInput in{
        last_ram_free_b_,
        basalt::platform::ram_reserve(),
        last_vram_free_b_,
        (uint64_t) std::max(0, o.vram_reserve_mib) << 20,
        last_dxgi_.usage,
        last_dxgi_.budget,
        last_dxgi_.ok,
    };
    const int prev = guard_level_;
    if (guard_state_.update(in)) {
        guard_level_ = guard_state_.level;
        if (std::max(prev, guard_level_) >= 2) kv_ceiling_note();
        int want_prefetch = (o.waterline_control > 0 && waterline_.initialized)
                                ? waterline_.live_prefetch_k
                                : o.ssd_prefetch_k;
        if (guard_level_ >= 2) {
            want_prefetch = 0;
            if (waterline_.initialized) waterline_.live_prefetch_k = 0;
        }
        ver.set_ssd_prefetch_k(want_prefetch);
        for (int st = 1; st < std::max(n_stages, 1); ++st) stage_ver(st).set_ssd_prefetch_k(want_prefetch);
        if (pipe_on) ver_b.set_ssd_prefetch_k(want_prefetch);
        basalt::log::warn("basalt guard",
                          "degrade level %d -> %d (ram_free=%llu MiB, vram_free=%llu MiB, dxgi=%lld/%lld MiB, sysmem_risk=%d)",
                          prev, guard_level_, (unsigned long long) (last_ram_free_b_ >> 20),
                          (unsigned long long) (last_vram_free_b_ >> 20),
                          last_dxgi_.ok ? (long long) (last_dxgi_.usage >> 20) : -1LL,
                          last_dxgi_.ok ? (long long) (last_dxgi_.budget >> 20) : -1LL,
                          detect_sysmem_fallback_risk(in) ? 1 : 0);
    } else {
        guard_level_ = guard_state_.level;
    }
}

bool QfnEngine::adapt() {
    const bool timing = basalt::core::diagnostics().decode_timing;
    if (!pending.empty()) return true;   // the previous swaps are still in flight
    if (adapt_breaker_.frozen) {
        for (float& v : drive.d.usage) v *= fast_decay;
        return true;
    }
    std::vector<Swap> swaps;
    rank_swaps(swaps, false);
    if ((int) swaps.size() > o.adapt_swaps) swaps.resize((size_t) o.adapt_swaps);
    std::vector<int> staged_on;   // the devices whose adapt streams hold copies back (-1: CUDA0)
    const auto copy_back = [&](int32_t layer, int32_t slot, uint8_t* dst) -> bool {
        const int stn = multi_gpu ? stage_of(layer) : 0;
        GpuStage* gs = stn > 0 ? stages[(size_t) stn - 1].get() : nullptr;
        const basalt::core::OnDevice on(gs ? gs->dev : -1);
        staged_on.push_back(gs ? gs->dev : -1);
        const size_t bytes = (size_t) basalt::kernels::cpu::expert_layout().blob_bytes(layer);
        if (cudaMemcpyAsync(dst, gs ? gs->cache.device_slot(slot) : xcache.device_slot(slot), bytes,
                            cudaMemcpyDeviceToHost, gs ? gs->adapt_stream : adapt_stream) != cudaSuccess) return false;
        if (timing) adapt_out_bytes.fetch_add(bytes, std::memory_order_relaxed);
        return true;
    };
    const auto wait_copies = [&]() -> bool {
        bool ok = true;
        for (const auto& st : stages)
            if (std::find(staged_on.begin(), staged_on.end(), st->dev) != staged_on.end()) {
                const basalt::core::OnDevice on(st->dev);
                ok = cudaStreamSynchronize(st->adapt_stream) == cudaSuccess && ok;
            }
        if (std::find(staged_on.begin(), staged_on.end(), -1) != staged_on.end())
            ok = cudaStreamSynchronize(adapt_stream) == cudaSuccess && ok;
        return ok;
    };
    if (!resident_spare_swaps(src, host_res, g.n_expert, swaps, copy_back, wait_copies, pending_spare)) return false;
    bool main_live = false;
    for (const Swap& s : swaps) {
        const size_t in = (size_t) s.layer * g.n_expert + s.in, out = (size_t) s.layer * g.n_expert + s.out;
        const int32_t slot = host_res[out];
        const uint8_t* b = srcp->blob(s.layer, s.in);
        const int stn = multi_gpu ? stage_of(s.layer) : 0;   // the swap stays in the layer's own cache
        GpuStage* gs = stn > 0 ? stages[(size_t) stn - 1].get() : nullptr;
        const basalt::core::OnDevice on(gs ? gs->dev : -1);
        const size_t bytes = (size_t) basalt::kernels::cpu::expert_layout().blob_bytes(s.layer);
        if (slot < 0 || b == nullptr ||
            cudaMemcpyAsync(gs ? gs->cache.device_slot(slot) : xcache.device_slot(slot), b, bytes,
                            cudaMemcpyHostToDevice, gs ? gs->adapt_stream : adapt_stream) != cudaSuccess) {
            basalt::log::error("basalt serve", "adaptive swap copy failed (layer %d, slot %d): %s",
                         (int) s.layer, (int) slot, cudaGetErrorString(cudaGetLastError()));
            if (main_live || !pending.empty()) {
                const basalt::core::OnDevice on0(0);
                cudaEventRecord(adapt_ev, adapt_stream);
            }
            for (auto& st : stages)
                if (st->adapt_live) {
                    const basalt::core::OnDevice ons(st->dev);
                    cudaEventRecord(st->adapt_ev, st->adapt_stream);
                }
            return false;
        }
        if (timing) adapt_in_bytes.fetch_add(bytes, std::memory_order_relaxed);
        if (gs) gs->adapt_live = true;
        else main_live = true;
        host_res[out] = basalt::core::kNotResident;   // evicted now: the CPU computes it meanwhile
        srcp->prefetch(s.layer, s.out);   // a file-backed arena released its pages: read them back ahead
        pending.emplace_back((int32_t) in, slot);      // resident once the copy has landed
        if (peer.valid() && peer.has(s.layer, s.in)) promoted.push_back({s.layer, s.in, s.out});
    }
    if (!swaps.empty()) cudaEventRecord(adapt_ev, adapt_stream);
    (void) main_live;
    for (auto& st : stages)
        if (st->adapt_live) {
            const basalt::core::OnDevice on(st->dev);
            cudaEventRecord(st->adapt_ev, st->adapt_stream);
        }
    // the routing counted since the start (each count adds up to 1 / (1 - --adapt-decay) over its decays: the
    // sum is proportional to the routing itself) - only with --expert-profile-save, else `heat` is empty
    for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) drive.d.usage[i];
    if (peer.valid()) {                   // multi-GPU: the peer tiers take the next most-routed CPU misses
        std::vector<int32_t> r0 = host_res;
        for (const auto& [i, slot] : pending) r0[(size_t) i] = slot;   // swapped into the primary already
        std::string perr;
        if (!adapt_peers(r0, perr)) {
            basalt::log::error("basalt serve", "%s", perr.c_str());
            return false;
        }
    }
    for (float& v : drive.d.usage) v *= o.adapt_decay;
    return true;
}

void QfnEngine::xq_settle() {
    if (!xq_unsettled) return;
    (void) sync_event(adapt_ev, "adaptive settle sync");
    for (const auto& [l, e] : xq_spare_released) src.spare_release(l, e);
    xq_spare_released.clear();
    for (const auto& [l, e] : xq_released) srcp->release(l, e);
    xq_released.clear();
    res_upload();
    xq_unsettled = false;
}

// `ranked`: the round's ranking already made (rank_swaps reads nothing xq_settle changes)
bool QfnEngine::xq_round(std::vector<Swap>* ranked) {
    xq_settle();
    const bool timing = basalt::core::diagnostics().decode_timing;
    const size_t base = (size_t) o.adapt_swaps;
    const size_t cap = adapt_breaker_.effective_swap_cap(base, xq_saturated, (size_t) kSatBoost);
    if (cap == 0) {
        xq_saturated = false;
        xq.clear();
        for (float& v : drive.d.usage) v *= fast_decay;
        return true;
    }
    std::vector<Swap> swaps;
    if (ranked != nullptr) swaps.swap(*ranked);
    else rank_swaps(swaps, xq_across);
    const size_t n_ranked = swaps.size();
    // the base share goes first, then the peer takes its own from the rest, then a saturated pipeline's extra
    // swaps take what the peer left: a large round never takes the peer's candidates
    xq_saturated = !adapt_breaker_.frozen && n_ranked >= base * (size_t) kSatRatio;
    if (swaps.size() > cap) swaps.resize(cap);
    // a round with base share to spare spends it on experts routed about once lately
    const size_t once_limit = std::min(base, cap);
    if (!adapt_breaker_.frozen && xq_across && swaps.size() < once_limit) {
        rank_once(swaps, std::min(once_limit - swaps.size(), kOnceSwaps));
    }
    xq.clear();
    size_t n_noplace = 0;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    std::set<size_t> taken;   // the round's victims
    for (const Swap& s : swaps) taken.insert((size_t) s.lout * g.n_expert + s.out);
    auto plan = [&](Swap s) -> bool {
        // an expert only the peer holds is copied from its VRAM; it needs a RAM place for the one it replaces
        const bool p2p = peer_excl && peer.has(s.layer, s.in) && !src.has_resident(s.layer, s.in);
        if (p2p && src.has_resident(s.layer, s.out)) {
            // a lent slot's expert keeps its RAM place, which the incoming one would not have: the layer's
            // least-routed expert without one goes instead, if that is still a gain
            const float* u = drive.d.usage.data() + (size_t) s.layer * g.n_expert;
            int32_t best = -1;
            for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                const size_t k = (size_t) s.layer * g.n_expert + e;
                if (host_res[k] < 0 || src.has_resident(s.layer, e) || taken.count(k)) continue;
                if (best < 0 || u[e] < u[best]) best = e;
            }
            if (best < 0 || u[s.in] - promote_margin < u[best] + 1.5f) return true;
            taken.insert((size_t) s.layer * g.n_expert + best);
            s.out = best;
        }
        const int32_t slot = host_res[(size_t) s.lout * g.n_expert + s.out];
        if (slot < 0) return true;
        const bool xchg = src.complement_ready() && (src.has_complement_arena() || src.spares_free() > 0) &&
                          (p2p || src.has_resident(s.layer, s.in)) && !src.has_resident(s.lout, s.out);
        uint64_t off = 0;
        if (xchg) {
            uint8_t* dst = src.spare_take(s.lout, off);
            if (dst == nullptr) { ++n_noplace; return true; }   // no free place: a later round
            const size_t bytes = (size_t) lay.blob_bytes(s.lout);
            if (cudaMemcpyAsync(dst, xcache.device_slot(slot), bytes,
                                cudaMemcpyDeviceToHost, adapt_stream) != cudaSuccess) {
                basalt::log::error("basalt serve", "an eviction copy failed (layer %d, slot %d): %s",
                             (int) s.lout, (int) slot, cudaGetErrorString(cudaGetLastError()));
                (void) cudaStreamSynchronize(adapt_stream);
                src.spare_return(s.lout, off);
                return false;
            }
            if (timing) adapt_out_bytes.fetch_add(bytes, std::memory_order_relaxed);
        }
        if (p2p) peer.hold(s.layer, s.in);
        xq.push_back({s.layer, s.in, s.out, s.lout, slot, off, xchg,
                      peer.valid() && peer.has(s.layer, s.in), p2p});
        return true;
    };
    auto rollback_xq = [&]() {
        if (xq.empty()) return;
        (void) cudaStreamSynchronize(adapt_stream);
        for (const XSwap& x : xq)
            if (x.xchg) src.spare_return(x.lout, x.off);
        xq.clear();
    };
    const size_t n_base = std::min(swaps.size(), base);
    for (size_t i = 0; i < n_base; ++i)
        if (!plan(swaps[i])) { rollback_xq(); return false; }
    for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) drive.d.usage[i];
    std::vector<size_t> peer_takes;
    if (peer.valid()) {   // the peer tiers take the next most-routed CPU misses (not the ones moving to CUDA0)
        // r0 is CUDA0 after the round: its victims are gone, so a peer copy of one is no second copy to drop
        std::vector<int32_t> r0 = host_res;
        for (const XSwap& x : xq) {
            r0[(size_t) x.layer * g.n_expert + x.in] = x.slot;
            r0[(size_t) x.lout * g.n_expert + x.out] = basalt::core::kNotResident;
        }
        std::string perr;
        if (!adapt_peers(r0, perr)) {
            basalt::log::error("basalt serve", "%s", perr.c_str());
            rollback_xq();
            return false;
        }
        if (swaps.size() > n_base) {
            peer_takes = peer.incoming();
            for (const auto& xpe : xpeers)
                if (xpe->valid())
                    for (size_t i : xpe->incoming()) peer_takes.push_back(i);
        }
        std::sort(peer_takes.begin(), peer_takes.end());
    }
    for (size_t i = n_base; i < swaps.size(); ++i) {
        if (std::binary_search(peer_takes.begin(), peer_takes.end(),
                               (size_t) swaps[i].layer * g.n_expert + swaps[i].in)) continue;
        if (!plan(swaps[i])) { rollback_xq(); return false; }
    }
    xq_swapped += (int64_t) xq.size();
    xq_noplace += (int64_t) n_noplace;
    if (!xq.empty()) {
        cudaEventRecord(adapt_ev, adapt_stream);
        xq_stage = 1;
    }
    for (float& v : drive.d.usage) v *= fast_decay;
    return true;
}

// `wait`: step (3) waits for the copies even with the landed words (the batch windows, a drain)
bool QfnEngine::xq_advance(bool wait, bool offload_copies) {
    if (xq_stage == 0) return true;
    ba_join();   // the round's copies may still be queuing on the worker; this step reads and clears what they write
    if (xq_stage == 2) ver.flush_post_launch();
    const bool nowait = xq_stage == 2 && xq_words && !wait && !xq_word_failed;
    if (!nowait && !sync_event(adapt_ev, "adaptive advance sync")) return false;
    if (xq_stage == 1) {
        const bool timing = basalt::core::diagnostics().decode_timing;
        for (size_t i = 0; i < xq.size(); ++i) {
            const XSwap& x = xq[i];
            // a peer tier that dropped its own copy of the victim this round may have landed it in RAM first: the
            // victim is in RAM then, and the place taken for it goes back
            if (x.xchg && src.has_resident(x.lout, x.out)) src.spare_return(x.lout, x.off);
            else if (x.xchg && !src.spare_land(x.lout, x.out, x.off)) {
                basalt::log::error("basalt serve", "an evicted expert has no RAM place (layer %d, expert %d)",
                             (int) x.lout, (int) x.out);
                for (size_t j = i; j < xq.size(); ++j)
                    if (xq[j].xchg) src.spare_return(xq[j].lout, xq[j].off);
                res_upload();
                xq.clear();
                xq_stage = 0;
                return false;
            }
            host_res[(size_t) x.lout * g.n_expert + x.out] = basalt::core::kNotResident;
        }
        {   // the residency uploads go ahead of the incoming copies in the copy queue
            std::string perr;
            if (!ver.dm_presync(perr)) basalt::log::warn("basalt serve", "%s", perr.c_str());
            res_upload();
            ver.dm_fence(adapt_stream);
        }
        bool deferred = false, p2p = false;
        for (const XSwap& x : xq) {   // stream order keeps each behind its slot's eviction copy
            std::string perr;
            if (x.p2p) {
                if (!peer.copy_to(x.layer, x.in, xcache.device_slot(x.slot), adapt_stream, perr)) {
                    basalt::log::error("basalt serve", "%s", perr.c_str());
                    return false;
                }
                if (timing)
                    adapt_in_bytes.fetch_add((uint64_t) basalt::kernels::cpu::expert_layout().blob_bytes(x.layer),
                                             std::memory_order_relaxed);
                p2p = true;
                continue;
            }
            deferred = true;
        }
        if (p2p) cudaEventRecord(p2p_ev, adapt_stream);
        const uint32_t* pw = nullptr;   // this round's landed words and number
        // the landed words let a window use a swapped-in expert on the GPU the moment its own copy lands, which
        // rounds differently from the CPU's: off, a swap's experts are used only from the step that lands them
        constexpr bool kLandedWords = false;
        xq_words = kLandedWords && xq_pin != nullptr && ver.landed_ok();
        if (xq_words) {
            ++xq_no;
            uint32_t* w = xq_pin + (size_t) (xq_no % kXqPinRounds) * (size_t) (g.n_layers + 1);
            // a layer without an incoming RAM copy is in now (its copies out of the peer are ahead), the others
            // once their own copies are
            for (int64_t l = 0; l < g.n_layers; ++l) w[l] = xq_no;
            for (const XSwap& x : xq)
                if (!x.p2p) w[x.layer] = xq_no - 1;
            w[g.n_layers] = xq_no;
            if (cudaMemcpyAsync(ver.landed_words(), w, (size_t) g.n_layers * 4, cudaMemcpyHostToDevice, adapt_stream) !=
                cudaSuccess) {
                basalt::log::error("basalt serve", "the landed words' copy failed: %s", cudaGetErrorString(cudaGetLastError()));
                return false;
            }
            pw = w;
        }
        xq_copy_ok.assign(xq.size(), 1);
        xq_word_failed = false;
        if (deferred) {   // the RAM copies are queued once the next window is launched, and run beside it
            const bool guard_ok = (o.guard_actions <= 0) || (guard_level_ < 2);
            const bool all_pinned =
                std::all_of(xq.begin(), xq.end(), [&](const XSwap& x) { return x.p2p || srcp->pinned(x.layer, x.in); });
            const bool use_bounce = !all_pinned && offload_copies && o.adapt_async_copy > 0 && guard_ok &&
                                    adapt_bounce_[0] != nullptr && adapt_bounce_[1] != nullptr;
            auto copies = [this, pw, timing, use_bounce] {
                const auto& lay2 = basalt::kernels::cpu::expert_layout();
                std::vector<uint32_t> ord;   // layer order: a layer's word goes up right after its own copies
                for (uint32_t i = 0; i < (uint32_t) xq.size(); ++i)
                    if (!xq[i].p2p) ord.push_back(i);
                std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return xq[a].layer < xq[b].layer; });
                uint64_t copied = 0;
                int bounce_idx = 0;
                for (size_t k = 0; k < ord.size(); ++k) {
                    const uint32_t idx = ord[k];
                    const XSwap& x = xq[idx];
                    const uint8_t* b = srcp->blob(x.layer, x.in);
                    const size_t bytes = (size_t) lay2.blob_bytes(x.layer);
                    bool ok_one = false;
                    if (b != nullptr) {
                        if (use_bounce && !srcp->pinned(x.layer, x.in) && bytes <= adapt_bounce_bytes_) {
                            const int bi = bounce_idx;
                            bounce_idx = (bounce_idx + 1) % kAdaptBounceSlots;
                            if (cudaEventSynchronize(adapt_bounce_ev_[bi]) == cudaSuccess) {
                                std::memcpy(adapt_bounce_[bi], b, bytes);
                                if (cudaMemcpyAsync(xcache.device_slot(x.slot), adapt_bounce_[bi], bytes,
                                                    cudaMemcpyHostToDevice, adapt_stream) == cudaSuccess &&
                                    cudaEventRecord(adapt_bounce_ev_[bi], adapt_stream) == cudaSuccess) {
                                    ok_one = true;
                                }
                            }
                        } else if (cudaMemcpyAsync(xcache.device_slot(x.slot), b, bytes,
                                                   cudaMemcpyHostToDevice, adapt_stream) == cudaSuccess) {
                            ok_one = true;
                        }
                    }
                    if (!ok_one) {
                        xq_copy_ok[idx] = 0;
                        basalt::log::warn("basalt serve", "adaptive swap copy failed (layer %d, slot %d): %s",
                                     (int) x.layer, (int) x.slot, cudaGetErrorString(cudaGetLastError()));
                    } else {
                        copied += bytes;
                    }
                    if (pw != nullptr && (k + 1 == ord.size() || xq[ord[k + 1]].layer != x.layer) &&
                        cudaMemcpyAsync(ver.landed_words() + x.layer, pw + g.n_layers, 4, cudaMemcpyHostToDevice,
                                        adapt_stream) != cudaSuccess) {
                        xq_word_failed = true;
                        basalt::log::warn("basalt serve", "the landed word's copy failed (layer %d): %s", (int) x.layer,
                                     cudaGetErrorString(cudaGetLastError()));
                    }
                }
                adapt_breaker_.note_copied_bytes(copied);
                if (timing) adapt_in_bytes.fetch_add(copied, std::memory_order_relaxed);
                cudaEventRecord(adapt_ev, adapt_stream);
                (void) cudaStreamQuery(adapt_stream);
            };
            // a copy from pageable RAM holds the calling thread until the copy runs, and a window launched ahead of it
            // waits for that thread to serve its rings: such a round's copies are queued here, before the window
            // unless WriteCombined bounce offloading is enabled and memory guards permit async staging
            if (all_pinned || use_bounce)
                ver.set_post_launch(std::move(copies));
            else
                copies();
        } else {
            cudaEventRecord(adapt_ev, adapt_stream);
            (void) cudaStreamQuery(adapt_stream);
        }
        xq_stage = 2;
        return true;
    }
    // with the landed words the incoming experts are resident from the next window on while their copies land:
    // its gate/up launches wait for them, and what needs them done waits in xq_settle
    if (nowait && std::any_of(xq.begin(), xq.end(), [](const XSwap& x) { return x.p2p; }))
        if (!sync_event(p2p_ev, "adaptive p2p sync")) return false;   // a promotion's peer slot is refilled below
    for (size_t i = 0; i < xq.size(); ++i) {
        const XSwap& x = xq[i];
        const bool ok = i >= xq_copy_ok.size() || xq_copy_ok[i] != 0;
        if (!ok) continue;
        host_res[(size_t) x.layer * g.n_expert + x.in] = x.slot;
        if (x.xchg && !x.p2p) {
            if (nowait) xq_spare_released.emplace_back(x.layer, x.in);
            else src.spare_release(x.layer, x.in);
        }
        if (nowait) xq_released.emplace_back(x.layer, x.in);
        else srcp->release(x.layer, x.in);
    }
    if (nowait) {
        std::string perr;
        if (!ver.landed_need(xq_no, perr)) {
            basalt::log::error("basalt serve", "%s", perr.c_str());
            return false;
        }
        xq_unsettled = true;
    } else {
        res_upload();
    }
    for (size_t i = 0; i < xq.size(); ++i) {   // a promoted expert's peer slot takes the one CUDA0 gave up, from any layer
        const XSwap& x = xq[i];
        if (!x.promo || (i < xq_copy_ok.size() && xq_copy_ok[i] == 0)) continue;
        std::string perr;
        if (!peer.reassign(x.layer, x.in, x.lout, x.out, srcp->blob(x.lout, x.out), perr))
            basalt::log::warn("basalt serve", "%s", perr.c_str());
    }
    xq.clear();
    xq_copy_ok.clear();
    xq_word_failed = false;
    xq_stage = 0;
    return true;
}

bool QfnEngine::xq_drain() {
    while (xq_stage != 0)
        if (!xq_advance(true)) return false;
    xq_settle();
    return true;
}

int QfnEngine::init_tiers() {
    all_experts_resident = !host_res.empty() &&
        std::all_of(host_res.begin(), host_res.end(), [](int32_t r) { return r >= 0; });
    if (o.adapt_every > 0 && o.adapt_swaps > 0 && !all_experts_resident)
        drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);

    if (!o.expert_profile_save.empty() && !all_experts_resident) {
        if (drive.d.usage.empty() || host_res.empty())
            basalt::log::warn("basalt serve", "--expert-profile-save needs the adaptive tier (--adapt-every and "
                                 "--adapt-swaps above 0) and an expert profile: nothing will be saved");
        else
            heat.assign(drive.d.usage.size(), 0.0);
    }
    profile_saved_at = Clock::now();
    adapt_stream = nullptr;
    if (cudaStreamCreateWithFlags(&adapt_stream, cudaStreamNonBlocking) != cudaSuccess) {
        basalt::log::error("basalt serve", "cannot create the refill stream");
        return 1;
    }

    adapt_ev = nullptr;
    if (cudaEventCreateWithFlags(&adapt_ev, cudaEventDisableTiming) != cudaSuccess) {
        basalt::log::error("basalt serve", "cannot create the refill event");
        return 1;
    }

    // the peer's swaps land a window after their copies are queued, so no window waits for a copy
    peer_landing = false;
    xlanding = std::vector<uint8_t>(xpeers.size(), 0);

    // the profile's rank of each pair: of equally routed experts the better-ranked one comes in and the worse-ranked
    // one leaves first
    prof_rank = std::vector<int32_t>((size_t) (g.n_layers * g.n_expert), (int32_t) profile.size());
    for (size_t i = 0; i < profile.size(); ++i) {
        const int64_t pl = profile[i].first, pe = profile[i].second;
        if (pl >= 0 && pl < g.n_layers && pe >= 0 && pe < g.n_expert && prof_rank[(size_t) (pl * g.n_expert + pe)] == (int32_t) profile.size())
            prof_rank[(size_t) (pl * g.n_expert + pe)] = (int32_t) i;
    }

    // The resident RAM mode on one GPU, with or without the peer: a round's swaps move in three steps at window
    // boundaries, with no host copy and no blocking copy on the decode path.  (1) The evicted experts' slots are
    // copied by DMA into free places of the RAM copy (they stay resident meanwhile).  (2) Those places become
    // theirs, the CPU computes them, and the incoming experts are copied into the slots.  (3) The incoming experts
    // are resident and their RAM places free.  Step (2) waits for the eviction copies; at step (3) the next
    // window's gate/up launches wait for their own layer's incoming copies (the landed words below), so the loop
    // does not, and where an expert runs depends only on the window count, as with the plain rounds.
    adapt_fast = !multi_gpu;
    // Its rounds come every --adapt-every windows, so the counts decay less per round than the plain default
    // (--adapt-decay when given, else 0.85): the routing counts stay large enough for the thresholds and the peer
    // margin.
    fast_decay = o.adapt_decay_set ? o.adapt_decay : 0.85f;   // PROBE adapt sets it

    peer_excl = o.peer_exclusive && peer.valid() && src.complement_ready();
    // the rounds rank over all layers when at most one peer tier holds experts (not exclusively) and every layer's
    // blobs are one size (a slot then takes any layer's expert)
    xq_across = xpeers.empty() && !peer_excl;
    for (int64_t l = 1; xq_across && l < g.n_layers; ++l)
        xq_across = basalt::kernels::cpu::expert_layout().blob_bytes(l) == basalt::kernels::cpu::expert_layout().blob_bytes(0);

    xq_stage = 0;   // 0 idle, 1 evictions copying to RAM, 2 incoming experts copying to their slots
    xq_saturated = false;   // the last round had at least kSatRatio times --adapt-swaps misses to swap
    xq_swapped = 0;
    xq_noplace = 0;

    xq_no = 0;
    xq_words = false;   // the round in flight writes the landed words
    xq_pin = nullptr;
    if (ver.landed_words() != nullptr &&
        cudaHostAlloc((void**) &xq_pin, (size_t) kXqPinRounds * (size_t) (g.n_layers + 1) * 4, cudaHostAllocPortable) !=
            cudaSuccess) {
        cudaGetLastError();
        xq_pin = nullptr;
    }
    p2p_ev = nullptr;   // the copies out of the peer's slots, which a promotion's reassign refills
    if (cudaEventCreateWithFlags(&p2p_ev, cudaEventDisableTiming) != cudaSuccess) {
        basalt::log::error("basalt serve", "cannot create the peer refill event");
        return 1;
    }
    // a round made resident before its copies were done: the bookkeeping that waits for them (the next round or
    // a drain), and the RAM pages of its experts
    if (o.adapt_async_copy > 0 && adapt_fast && !all_experts_resident) {
        const auto& lay_b = basalt::kernels::cpu::expert_layout();
        size_t max_b = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            max_b = std::max(max_b, (size_t) lay_b.blob_bytes(l));
        if (max_b > 0) {
            bool bounce_ok = true;
            for (int bi = 0; bi < kAdaptBounceSlots; ++bi) {
                if (cudaHostAlloc((void**) &adapt_bounce_[bi], max_b,
                                  cudaHostAllocWriteCombined | cudaHostAllocPortable) != cudaSuccess ||
                    cudaEventCreateWithFlags(&adapt_bounce_ev_[bi], cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    bounce_ok = false;
                    break;
                }
            }
            if (bounce_ok) {
                adapt_bounce_bytes_ = max_b;
            } else {
                for (int bi = 0; bi < kAdaptBounceSlots; ++bi) {
                    if (adapt_bounce_ev_[bi] != nullptr) { cudaEventDestroy(adapt_bounce_ev_[bi]); adapt_bounce_ev_[bi] = nullptr; }
                    if (adapt_bounce_[bi] != nullptr) { cudaFreeHost(adapt_bounce_[bi]); adapt_bounce_[bi] = nullptr; }
                }
                adapt_bounce_bytes_ = 0;
                basalt::log::warn("basalt serve",
                                  "adapt bounce allocation failed (%zu bytes x %d); falling back to sync H2D copies",
                                  max_b, kAdaptBounceSlots);
            }
        }
    }
    adapt_breaker_.init({(int64_t) o.adapt_swap_budget, std::max(1, o.adapt_freeze_rounds),
                         (uint64_t) std::max(0, o.adapt_max_bytes_mib) << 20,
                         std::max(1, o.adapt_every)});
    xq_unsettled = false;
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
