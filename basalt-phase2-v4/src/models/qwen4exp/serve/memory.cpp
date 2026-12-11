// src/models/qwen4exp/serve/memory.cpp - memory operations for the persistent engine.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_engine.hpp"

#include "basalt/core/host_plan.hpp"
#include "basalt/platform/process.hpp"

#include <cmath>

namespace basalt::models::qwen4exp::serve {

// the prompt path's loan with `live` slots: its chunk as large as fits, and the first slot it covers
int32_t QfnEngine::loan_plan(int64_t live, int64_t& chunk) {
    PfPart& p = pf_parts[0];
    auto fits = [&](int64_t c) {
        const int64_t k = part_slots(p, c);
        return k > 0 && k + 128 <= live && !(o.prefill_auto && k * 100 > auto_lend_pct * live);
    };
    // auto: the largest chunk on the start-up's 256-token grid, so a few slots lent away cost a few tokens
    // of chunk, not half of it
    int64_t c = chunk_full;
    if (o.prefill_auto && !fits(c)) {
        c = engine_local::biggest_chunk(chunk_full, fits);
        if (c == 0) c = 256;
    }
    while (c > 256 && !fits(c)) c = std::max<int64_t>(256, c / 2 / 256 * 256);
    chunk = c;
    return (int32_t) std::max<int64_t>(0, live - part_slots(p, c));
}

void QfnEngine::relend() {   // the prompt path's loan: the end of the slots left, its chunk as large as fits
    if (pf_parts.empty() || pf_parts[0].first < 0) return;
    PfPart& p = pf_parts[0];
    int64_t c = 0;
    p.first = loan_plan(xcache.slots(), c);
    o.prefill_chunk = c;
    p.first_now = -1;   // laid out again at the next loan
}

// The resident RAM mode holds only the experts no slot holds, so an expert in a slot about to go has no RAM
// copy: it is copied from its slot into a RAM home first and read from there like the compact copy's.  Refused
// (nothing copied) when the RAM above the floor cannot take them.  `live`: the slots that stay.
bool QfnEngine::home_given_up(int64_t live, std::string& e) {
    if (!src.complement_ready()) return true;
    // the slots the loan will overwrite keep a RAM copy too, so a prompt never costs a file read
    int64_t from = live;
    if (!pf_parts.empty() && pf_parts[0].first >= 0) {
        int64_t c = 0;
        from = std::min<int64_t>(live, loan_plan(live, c));
    }
    std::vector<std::pair<int32_t, int32_t>> give;
    std::vector<int32_t> slots;
    for (size_t i = 0; i < host_res.size(); ++i) {
        const int64_t layer = (int64_t) i / g.n_expert, ex = (int64_t) i % g.n_expert;
        if (host_res[i] >= from && !src.has_resident(layer, ex)) {
            give.emplace_back((int32_t) layer, (int32_t) ex);
            slots.push_back(host_res[i]);
        }
    }
    if (give.empty()) return true;
    std::vector<uint8_t*> dst;
    if (!src.homes_take(give, e, dst)) return false;
    for (size_t k = 0; k < give.size(); ++k) {
        const size_t bytes = (size_t) basalt::kernels::cpu::expert_layout().blob_bytes(give[k].first);
        if (cudaMemcpyAsync(dst[k], xcache.device_slot(slots[k]), bytes, cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
            e = std::string("copying an expert to RAM failed: ") + cudaGetErrorString(cudaGetLastError());
            (void) cudaDeviceSynchronize();   // queued copies stop writing before their regions are freed
            (void) cudaGetLastError();
            src.homes_abort();
            return false;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("copying the experts to RAM failed: ") + cudaGetErrorString(cudaGetLastError());
        (void) cudaDeviceSynchronize();
        (void) cudaGetLastError();
        src.homes_abort();
        return false;
    }
    src.homes_commit();
    basalt::log::info("basalt serve", "VRAM: %zu experts moved from the cache to RAM (%.0f MiB held)", give.size(),
                 (double) src.homes_bytes() / 1048576.0);
    return true;
}

// `for_sleep` (SLEEP and WAKE): the cache goes to its smallest size and comes back to the same placement, with no
// request between the two, so neither --vram-elastic (any segmented cache does) nor a peer card's tier stands in
// the way
bool QfnEngine::vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply) {
    // `VRAM` alone: the reserve the engine started with (--vram-reserve-mib)
    char* end = nullptr;
    const bool bare = cmd.find_first_not_of(' ', 4) == std::string::npos;
    const long long reserve = bare ? (long long) o.vram_reserve_mib : std::strtoll(cmd.c_str() + 4, &end, 10);
    if (!bare && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
    if (reserve < vram_floor_mib() && !for_sleep) {
        e = "VRAM: a reserve below " + std::to_string(vram_floor_mib()) + " MiB is too small for what is allocated "
            "after loading; the smallest safe value is " + std::to_string(vram_floor_mib());
        return false;
    }
    if ((!o.vram_elastic && !for_sleep) || !xcache.segmented()) {
        e = for_sleep ? "SLEEP needs a segmented expert cache (an elastic KV cache or --vram-elastic)"
                      : "VRAM needs an engine started with --vram-elastic (one NVIDIA GPU, --serve)";
        return false;
    }
    if (peer.valid() && !for_sleep) { e = "VRAM: not with a peer card (gpu-mode peer)"; return false; }
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "VRAM: a prompt's loan is still out"; return false; }
    if (!ver.wait_commit(e)) return false;
    apply_pending(true);                     // the adaptive tier's swaps in flight land first
    if (!xq_drain()) { e = "VRAM: an adaptive swap failed"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("VRAM: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const auto t0 = Clock::now();
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const int64_t want_free = (int64_t) reserve << 20, mapped = xcache.mapped_bytes();
    const int64_t before = xcache.slots();
    // what stays at least: the prompt path's smallest loan (256 tokens) and the 128 slots it must leave
    const int64_t floor_slots = std::min<int64_t>(xcache.full_slots(),
        128 + (pf_parts.empty() || pf_parts[0].first < 0 ? 0 : part_slots(pf_parts[0], 256)));
    std::string note;
    if ((int64_t) free_b < want_free) {
        const int64_t floor_b = xcache.bytes_of(floor_slots);
        int64_t keep = mapped - (want_free - (int64_t) free_b);
        if (keep < floor_b) {
            keep = floor_b;
            note = " (the cache keeps its smallest size: the prompt path's buffers)";
        }
        if (!home_given_up(xcache.slots_after_shrink(keep), e)) { e = "VRAM: " + e + " (nothing changed)"; return false; }
        // the homes are committed by now: whatever the shrink left or took is followed from the cache itself
        const bool shrunk = xcache.shrink(keep, e);
        const int64_t live = xcache.slots();
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] >= live) {
                vram_evicted.emplace_back((int32_t) i, host_res[i]);
                host_res[i] = basalt::core::kNotResident;
            }
        res_upload();
        if (!shrunk) return false;
    } else if (mapped < xcache.full_bytes()) {
        std::string gerr;
        if (!xcache.grow(mapped + ((int64_t) free_b - want_free), gerr)) note = " (" + gerr + ")";
        const int64_t live = xcache.slots();
        std::string ferr;
        std::vector<std::pair<int32_t, int32_t>> keep_out;
        struct Fill { int32_t slot; const uint8_t* b; int64_t bytes; };
        std::vector<Fill> fills;
        for (const auto& [i, slot] : vram_evicted) {
            if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
            const int64_t layer = i / g.n_expert;
            int64_t pick = i;
            if (host_res[(size_t) i] >= 0) {   // back already (the adaptive tier): the layer's most-routed miss
                pick = -1;
                float best = -1.0f;
                for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                    const size_t j = (size_t) (layer * g.n_expert + ex);
                    if (host_res[j] >= 0 || (src.complement_ready() && !src.has_resident(layer, ex))) continue;
                    const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[j];
                    if (u > best) { best = u; pick = (int64_t) j; }
                }
            }
            if (pick < 0) continue;
            const uint8_t* b = srcp->blob(layer, pick % g.n_expert);
            if (b == nullptr) {
                e = "VRAM: refilling the cache failed: an expert has no RAM copy";
                return false;
            }
            fills.push_back({slot, b, (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(layer)});
            host_res[(size_t) pick] = slot;
        }
        // after a SLEEP the RAM copy is registered again in address order (WAKE): the copies follow it
        const bool repinning = src.complement_unpinned();
        if (repinning)
            std::sort(fills.begin(), fills.end(),
                      [](const Fill& x, const Fill& y) { return std::less<const uint8_t*>()(x.b, y.b); });
        for (const Fill& f : fills) {
            if (repinning && !src.repin_wait(f.b, (uint64_t) f.bytes)) {
                e = "VRAM: the RAM copy could not be registered again";
                return false;
            }
            if (!xcache.fill_slot_queued(f.slot, f.b, ferr, f.bytes)) {
                e = "VRAM: refilling the cache failed: " + ferr;
                return false;
            }
        }
        vram_evicted.swap(keep_out);
        if (!xcache.sync_queued(ferr)) { e = "VRAM: " + ferr; return false; }
        res_upload();
        relend();
        // the slots hold the experts again: every expert in a slot below the loan has its RAM home freed (the
        // copy is the slots' now: those given up, those the loan range kept, and those the adaptive tier moved
        // back).  The loan's own slots keep theirs: a prompt overwrites them and reads those experts from RAM.
        if (src.complement_ready()) {
            const int64_t loan_from = pf_parts.empty() || pf_parts[0].first < 0 ? INT64_MAX : pf_parts[0].first;
            size_t released = 0;
            for (size_t j = 0; j < host_res.size(); ++j)
                if (host_res[j] >= 0 && host_res[j] < loan_from &&
                    src.home_release((int64_t) j / g.n_expert, (int64_t) j % g.n_expert))
                    ++released;
            const uint64_t freed = src.homes_reclaim() + src.homes_compact();
            basalt::log::info("basalt serve", "VRAM: %zu RAM homes released, %.0f MiB freed, %.0f MiB kept for the "
                              "prompt loan (slots from %lld)", released, (double) freed / 1048576.0,
                              (double) src.homes_bytes() / 1048576.0, (long long) std::min<int64_t>(loan_from, live));
        }
    }
    relend();
    basalt::core::gpu_mem_info(&free_b, &total_b);
    basalt::log::info("basalt serve", "VRAM %lld MiB kept free: the expert cache %lld -> %lld of %lld slots "
                         "(%.2f of %.2f GiB), %lld MiB free now, prompt chunk %lld, in %.0f ms%s",
                 reserve, (long long) before, (long long) xcache.slots(), (long long) xcache.full_slots(),
                 (double) xcache.mapped_bytes() / 1073741824.0, (double) xcache.full_bytes() / 1073741824.0,
                 (long long) (free_b >> 20), (long long) o.prefill_chunk,
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), note.c_str());
    char line[400];
    std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld "
                  "expert_cache_mib=%lld expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%lld "
                  "ram_homes_mib=%lld\n", reserve, (long long) gpu_slots(), (long long) xcache.full_slots(),
                  (long long) (xcache.mapped_bytes() >> 20), (long long) (xcache.full_bytes() >> 20),
                  (long long) (free_b >> 20), (long long) o.prefill_chunk, (long long) (src.homes_bytes() >> 20));
    if (reply != nullptr) *reply = line;
    else std::fputs(line, stdout);
    report_cache_resize(before);
    return true;
}

int QfnEngine::init_memory() {
    // the load's own buffers and the RAM held for buffers nothing made are gone: RAM still free keeps the next-hottest
    // experts the copy left out
    if (const uint64_t held = basalt::core::host_plan_release(); held > 0)
        basalt::log::info("basalt serve", "RAM: %.2f GiB held for host buffers not made, given back",
                          (double) held / 1073741824.0);
    if (g.dense()) return 0;   // no experts: no RAM copy to top up, no tiers to report
    if (srcp == &src && src.complement_ready() && o.resident_budget == 0) {
        int64_t n_top = 0;
        const uint64_t add = src.top_up(stages.empty() ? profile : profile_all, [&](int32_t l, int32_t e) {
            return host_res[(size_t) l * g.n_expert + (size_t) e] >= 0 || (peer.valid() && peer.has(l, e));
        }, o.resident_pin, n_top);
        if (add > 0) {
            basalt::platform::watch_resident_ram(true, src.resident_bytes() + add);
            basalt::log::info("basalt generate", "RAM top-up: +%.2f GiB, %lld experts (total %.2f GiB)",
                         (double) add / 1073741824.0, (long long) n_top,
                         (double) (src.resident_bytes() + add) / 1073741824.0);
        }
    }
    // a VRAM shrink's RAM homes stop 256 MiB above the reserve
    src.set_homes_reserve(256ull << 20);
    WaterlineConfig wc{};
    wc.base_prefetch_k = std::max(0, o.ssd_prefetch_k);
    wc.base_ssd_budget = std::max(0, o.route.ssd_budget);
    waterline_.init(wc);
    last_waterline_tick_ = Clock::now();
    last_wl_io_bytes_ = basalt::platform::process_read_io_bytes();
    last_wl_adapt_bytes_ = adapt_breaker_.total_in_bytes;
    last_wl_stage_ms_ = ver.ms_host;
    last_wl_win_count_ = win_count_total_;
    last_wl_ssd_entries_ = 0;
    last_wl_ssd_dropped_ = 0;
    if (const uint64_t avail = basalt::platform::available_memory(); avail > 0)
        basalt::log::info("basalt serve", "RAM %.2f GiB free", (double) avail / 1073741824.0);
    return 0;
}

void QfnEngine::sync_ram_residency_to_devices() {
    std::string perr;
    if (!ver.dm_presync(perr)) basalt::log::warn("basalt waterline", "%s", perr.c_str());
    for (int st = 1; st < std::max(n_stages, 1); ++st) {
        std::string serr;
        if (!stage_ver(st).dm_presync(serr)) basalt::log::warn("basalt waterline", "%s", serr.c_str());
    }
    if (pipe_on) {
        std::string berr;
        if (!ver_b.dm_presync(berr)) basalt::log::warn("basalt waterline", "%s", berr.c_str());
    }
}

void QfnEngine::idle_tick() {
    run_waterline_tick(false);
}

void QfnEngine::run_waterline_tick(bool in_flight) {
    if (o.waterline_control <= 0 || g.dense() || srcp != &src || multi_gpu) return;
    const Clock::time_point now = Clock::now();
    if (!waterline_.initialized) {
        WaterlineConfig wc{};
        wc.base_prefetch_k = std::max(0, o.ssd_prefetch_k);
        wc.base_ssd_budget = std::max(0, o.route.ssd_budget);
        waterline_.init(wc);
    }
    if (last_waterline_tick_ != Clock::time_point{} &&
        std::chrono::duration<double>(now - last_waterline_tick_).count() < waterline_.cfg.tick_interval_s) {
        return;
    }

    if (!in_flight) {
        std::string cerr;
        if (!commit_settle(cerr)) return;
        apply_pending(true);
        if (!xq_drain()) return;
        if (regrow_due_) room_take();
        update_runtime_guards(true);
        // A warning still blocks SSD promotions, but idle rounds can expire the swap budget.
        if (guard_level_ < 2) {
            bool thawed = false;
            if (adapt_breaker_.record_idle_tick(64, thawed) && thawed) {
                basalt::log::info("basalt batch adapt",
                                  "circuit breaker THAWED (idle): swaps_250=%lld, adapt_every=%d",
                                  (long long) adapt_breaker_.swaps_250,
                                  adapt_breaker_.effective_adapt_every());
                emit_stability_info(true);
            }
        }
    } else {
        if (xq_stage != 0 || ba_job || !pending.empty()) return;
    }
    const double dt_s = last_waterline_tick_ == Clock::time_point{}
                            ? waterline_.cfg.tick_interval_s
                            : std::max(1.0, std::chrono::duration<double>(now - last_waterline_tick_).count());
    last_waterline_tick_ = now;

    const uint64_t io_now = basalt::platform::process_read_io_bytes();
    const uint64_t io_delta = io_now >= last_wl_io_bytes_ ? (io_now - last_wl_io_bytes_) : 0;
    last_wl_io_bytes_ = io_now;
    const double io_read_mib_s = (double) io_delta / (1048576.0 * dt_s);

    const uint64_t adapt_now = adapt_breaker_.total_in_bytes;
    const uint64_t adapt_delta = adapt_now >= last_wl_adapt_bytes_ ? (adapt_now - last_wl_adapt_bytes_) : 0;
    last_wl_adapt_bytes_ = adapt_now;
    const double adapt_in_mib_s = (double) adapt_delta / (1048576.0 * dt_s);

    const double stage_now = ver.ms_host;
    const uint64_t wins_now = win_count_total_;
    if (wins_now > last_wl_win_count_ && stage_now >= last_wl_stage_ms_) {
        const double per_win_stage = (stage_now - last_wl_stage_ms_) / (double) (wins_now - last_wl_win_count_);
        staging_ms_ema_ = staging_ms_ema_ <= 0.0 ? per_win_stage : (0.7 * staging_ms_ema_ + 0.3 * per_win_stage);
    } else if (!in_flight && wins_now == last_wl_win_count_) {
        staging_ms_ema_ *= 0.5;
    }
    last_wl_stage_ms_ = stage_now;
    last_wl_win_count_ = wins_now;

    uint64_t ssd_entries_delta = 0;
    double ssd_drop_ratio = 0.0;
    unsigned long long rc_main[12] = {}, rc_pipe[12] = {};
    bool have_rc = ver.read_route_counts(rc_main);
    uint64_t tot_entries = have_rc ? (uint64_t) rc_main[6] : 0;
    uint64_t tot_dropped = have_rc ? (uint64_t) (rc_main[7] + rc_main[8]) : 0;
    if (pipe_on && ver_b.read_route_counts(rc_pipe)) {
        have_rc = true;
        tot_entries += (uint64_t) rc_pipe[6];
        tot_dropped += (uint64_t) (rc_pipe[7] + rc_pipe[8]);
    }
    if (have_rc) {
        if (tot_entries >= last_wl_ssd_entries_ && tot_dropped >= last_wl_ssd_dropped_) {
            ssd_entries_delta = tot_entries - last_wl_ssd_entries_;
            const uint64_t drop_d = tot_dropped - last_wl_ssd_dropped_;
            if (ssd_entries_delta > 0) ssd_drop_ratio = (double) drop_d / (double) ssd_entries_delta;
        }
        last_wl_ssd_entries_ = tot_entries;
        last_wl_ssd_dropped_ = tot_dropped;
    }
    last_ssd_drop_pct_x10_ = (int64_t) std::llround(ssd_drop_ratio * 1000.0);
    last_staging_ms_x10_ = (int64_t) std::llround(staging_ms_ema_ * 10.0);

    basalt::platform::HostMemory hm{};
    const bool got_hm = basalt::platform::host_available_memory(hm);
    const uint64_t avail = got_hm ? hm.available : basalt::platform::available_memory();
    const uint64_t total = basalt::platform::total_physical_memory();
    const uint64_t ram_tier_before = src.resident_allocation_bytes();

    WaterlineSample sample{};
    sample.ram_avail_b = avail;
    sample.ram_total_b = total;
    sample.ram_tier_b = ram_tier_before;
    sample.top_up_b = src.top_up_bytes();
    sample.guard_level = o.guard_actions > 0 ? guard_level_ : 0;
    sample.adapt_frozen = adapt_breaker_.frozen;
    sample.in_flight = in_flight;
    sample.recent_kv_grow =
        (kv_grow_at_ != Clock::time_point{} && std::chrono::duration<double>(now - kv_grow_at_).count() < 5.0);
    sample.staging_ms_ema = staging_ms_ema_;
    sample.win_ms_ema = win_ms_ema_;
    sample.io_read_mib_s = io_read_mib_s;
    sample.adapt_in_mib_s = adapt_in_mib_s;
    sample.ssd_entries_delta = ssd_entries_delta;
    sample.ssd_drop_ratio = ssd_drop_ratio;

    const int prev_pf = waterline_.live_prefetch_k;
    const int prev_bud = waterline_.live_ssd_budget;
    WaterlineDecision dec = waterline_.evaluate(sample);
    if (dec.drop_cap_alarm) {
        basalt::log::warn("basalt waterline",
                          "SSD drop ratio %.1f%% exceeded cap %.1f%% (entries=%llu, budget=%d -> %d)",
                          ssd_drop_ratio * 100.0, waterline_.cfg.max_ssd_drop_ratio * 100.0,
                          (unsigned long long) ssd_entries_delta, prev_bud, dec.next_ssd_budget);
    }
    if (dec.action == WaterlineDecision::Action::None) {
        if (dec.drop_cap_alarm) emit_stability_info(true);
        return;
    }

    if (dec.action == WaterlineDecision::Action::TopUpRam && dec.ram_bytes > 0) {
        // Priority: hot routed experts still on SSD first, then remaining profile entries.
        std::vector<std::pair<int32_t, int32_t>> candidates;
        if (!drive.d.usage.empty()) {
            std::vector<std::pair<float, size_t>> hot_ssd;
            for (size_t i = 0; i < drive.d.usage.size(); ++i) {
                const float u = drive.d.usage[i];
                if (u <= 0.0f) continue;
                const int32_t l = (int32_t) (i / (size_t) g.n_expert);
                const int32_t e = (int32_t) (i % (size_t) g.n_expert);
                const bool on_gpu = (i < host_res.size() && host_res[i] >= 0) || (peer.valid() && peer.has(l, e));
                if (!on_gpu && !src.has_resident(l, e)) hot_ssd.emplace_back(u, i);
            }
            std::sort(hot_ssd.begin(), hot_ssd.end(),
                      [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            candidates.reserve(hot_ssd.size() + profile.size());
            for (const auto& item : hot_ssd) {
                candidates.emplace_back((int32_t) (item.second / (size_t) g.n_expert),
                                        (int32_t) (item.second % (size_t) g.n_expert));
            }
        }
        const auto& prof = stages.empty() ? profile : profile_all;
        for (const auto& pr : prof) candidates.push_back(pr);

        int64_t added_exp = 0;
        const uint64_t added_b = src.top_up_step(
            candidates,
            [&](int32_t l, int32_t e) {
                return host_res[(size_t) l * g.n_expert + (size_t) e] >= 0 || (peer.valid() && peer.has(l, e));
            },
            dec.ram_bytes, dec.ram_total_cap_b, o.resident_pin, added_exp);
        if (added_b > 0) {
            const uint64_t after = src.resident_allocation_bytes();
            basalt::platform::watch_resident_ram(true, after);
            last_ram_free_b_ = basalt::platform::available_memory();
            update_runtime_guards(true);
            sync_ram_residency_to_devices();
            basalt::log::info("basalt waterline",
                              "RAM tier: %.2f -> %.2f GiB (+%lld experts, +%.0f MiB; top_up=%.2f GiB, reason=%s)",
                              (double) ram_tier_before / 1073741824.0, (double) after / 1073741824.0,
                              (long long) added_exp, (double) added_b / 1048576.0,
                              (double) src.top_up_bytes() / 1073741824.0, dec.reason);
            emit_stability_info(true);
            return;
        }
        // No more RAM top-up candidates fit this tick: yield cleanly to P0-6 SSD charge/discharge.
        sample.ram_topup_exhausted = true;
        dec = waterline_.evaluate(sample);
    }
    if (dec.action == WaterlineDecision::Action::EvictRam && dec.ram_bytes > 0) {
        int64_t evicted_exp = 0;
        const uint64_t freed_b = src.top_up_evict(dec.ram_bytes, drive.d.usage, prof_rank, evicted_exp);
        if (freed_b > 0) {
            const uint64_t after = src.resident_allocation_bytes();
            basalt::platform::watch_resident_ram(true, after);
            last_ram_free_b_ = basalt::platform::available_memory();
            update_runtime_guards(true);
            sync_ram_residency_to_devices();
            basalt::log::info("basalt waterline",
                              "RAM tier: %.2f -> %.2f GiB (-%lld experts, -%.0f MiB; top_up=%.2f GiB, reason=%s)",
                              (double) ram_tier_before / 1073741824.0, (double) after / 1073741824.0,
                              (long long) evicted_exp, (double) freed_b / 1048576.0,
                              (double) src.top_up_bytes() / 1073741824.0, dec.reason);
            emit_stability_info(true);
        }
    } else if (dec.action == WaterlineDecision::Action::ThrottleSsd ||
               dec.action == WaterlineDecision::Action::ChargeSsd ||
               dec.action == WaterlineDecision::Action::RaiseSsdBudgetDropCap) {
        if (dec.next_prefetch_k >= 0 && dec.next_prefetch_k != prev_pf) {
            ver.set_ssd_prefetch_k(dec.next_prefetch_k);
            for (int st = 1; st < std::max(n_stages, 1); ++st)
                stage_ver(st).set_ssd_prefetch_k(dec.next_prefetch_k);
            if (pipe_on) ver_b.set_ssd_prefetch_k(dec.next_prefetch_k);
        }
        if (waterline_.cfg.base_ssd_budget > 0 && dec.next_ssd_budget >= 0 && dec.next_ssd_budget != prev_bud) {
            ver.set_live_ssd_budget(dec.next_ssd_budget);
            for (int st = 1; st < std::max(n_stages, 1); ++st)
                stage_ver(st).set_live_ssd_budget(dec.next_ssd_budget);
            if (pipe_on) ver_b.set_live_ssd_budget(dec.next_ssd_budget);
        }
        basalt::log::info(
            "basalt waterline",
            "SSD path: prefetch_k %d -> %d, ssd_budget %d -> %d "
            "(stage=%.1f ms, win=%.1f ms, io=%.1f MiB/s, adapt=%.1f MiB/s, drop=%.1f%%, reason=%s)",
            prev_pf, dec.next_prefetch_k, prev_bud, dec.next_ssd_budget,
            sample.staging_ms_ema, sample.win_ms_ema, sample.io_read_mib_s, sample.adapt_in_mib_s,
            sample.ssd_drop_ratio * 100.0, dec.reason);
        emit_stability_info(true);
    }
}

}  // namespace basalt::models::qwen4exp::serve
