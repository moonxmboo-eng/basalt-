// src/models/qwen4exp/serve/qfn_commands.cpp - the protocol commands that reach Flash-Next's tiers.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"
#include "basalt/model/batch_check.hpp"
#include "basalt/vision/ffmpeg_api.hpp"
#include "../../../program/tokenizer/unicode_flags.hpp"
#include "../../../program/cli/tokens.hpp"

namespace basalt::models::qwen4exp::serve {

int64_t QfnEngine::gpu_slots() const {
    int64_t n = xcache.slots();
    for (const auto& st : stages) n += st->cache.slots();
    if (peer.valid()) n += peer.cache().slots();
    for (const auto& xpe : xpeers)
        if (xpe->valid()) n += xpe->cache().slots();
    return n;
}

// the experts each card holds: the main card's cache, each layer split stage's, each tier card's
std::vector<basalt::model::ModelSession::CardExperts> QfnEngine::cards_experts() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    std::vector<basalt::model::ModelSession::CardExperts> out{{dev, (int64_t) xcache.slots(), (uint64_t) xcache.mapped_bytes()}};
    for (const auto& st : stages) out.push_back({st->dev, (int64_t) st->cache.slots(), (uint64_t) st->cache.mapped_bytes()});
    if (peer.valid()) out.push_back({peer.device(), (int64_t) peer.cache().slots(), (uint64_t) peer.cache().mapped_bytes()});
    for (const auto& xpe : xpeers)
        if (xpe->valid()) out.push_back({xpe->device(), (int64_t) xpe->cache().slots(), (uint64_t) xpe->cache().mapped_bytes()});
    return out;
}

basalt::program::serve::LookupCounts QfnEngine::lookup_counts() {
    const basalt::core::ExpertDispatch& d = drive.d;   // DONE's counts (done_counts)
    return {d.cache_hits, d.cache_hits + d.cache_admitted + d.cache_refused, d.offload_entries, src.file_reads()};
}

// a sampled expert's home as the start's tier report (report_expert_tiers) counts it: a card's cache, the peer tier, RAM, the file
bool QfnEngine::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    basalt::core::ExpertMapTally& m = drive.d.map;
    if (!m.is_open()) m.open((int) g.n_layers, (int) g.n_expert);
    total = m.total();
    const bool ram_ok = srcp == &src && src.complement_ready(), arena = srcp != &src;
    homes.clear();
    for (const int32_t p : m.pairs()) {
        const int64_t l = p / g.n_expert, e = p % g.n_expert;
        bool on_gpu = (size_t) p < host_res.size() && host_res[(size_t) p] >= 0;
        for (const auto& st : stages) on_gpu = on_gpu || st->cache.slot_of(l, e) >= 0;
        bool on_peer = peer.valid() && peer.has(l, e);
        for (const auto& xpe : xpeers) on_peer = on_peer || (xpe->valid() && xpe->has(l, e));
        homes.push_back((uint8_t) (on_gpu ? basalt::core::ExpertHome::Vram : on_peer ? basalt::core::ExpertHome::Peer
                                   : arena || (ram_ok && src.has_resident(l, e)) ? basalt::core::ExpertHome::Ram
                                                                                 : basalt::core::ExpertHome::File));
    }
    m.take(routed);
    return true;
}


basalt::model::Result QfnEngine::probe_env(basalt::program::ProbeEnv& penv) {
    ba_join();
    penv.pool = &pool;
    penv.ram_blob = [this](int64_t l, int64_t e) { return srcp->resident_blob(l, e); };
    if (const basalt::kernels::cpu::ExpertLayout& lay = basalt::kernels::cpu::expert_layout(); lay.native) penv.fmt = lay.fmt;
    penv.peer_device = peer.valid() ? peer.device() : -1;
    penv.peer_path = basalt::models::qwen4exp::make_probe_peer_path();
    penv.n_layers = g.n_layers;
    penv.n_expert = g.n_expert;
    return {};
}

bool QfnEngine::sleep_cache(bool down, int64_t& slots_now, std::string& verr) {
    // Every peer card's tier goes too.  SLEEP then drops the RAM copy's registration with the driver (a process
    // checkpoint would map the copy into every context again on restore); WAKE registers it again while
    // all caches refill from the ranges already back.  A tier or a registration that cannot come back
    // fails WAKE: the server then starts the engine again.
    std::string reply, uerr;
    const auto tp = Clock::now();
    const bool repin = !down && src.complement_unpinned();
    std::function<bool(const void*, uint64_t)> ready;
    if (repin) {
        src.repin_start(4);
        ready = [this](const void* p, uint64_t n) { return src.repin_wait(p, n); };
    }
    std::vector<basalt::core::PeerExperts*> all_peers;
    if (peer.valid()) all_peers.push_back(&peer);
    for (auto& xpe : xpeers)
        if (xpe && xpe->valid()) all_peers.push_back(xpe.get());
    std::vector<uint8_t> peer_ok(all_peers.size(), 1);
    std::vector<std::string> perrs(all_peers.size());
    for (size_t i = 0; i < all_peers.size(); ++i)
        peer_ok[i] = (uint8_t) (down ? all_peers[i]->sleep(perrs[i]) : all_peers[i]->wake(perrs[i], ready));
    vram_command(down ? "VRAM " + std::to_string(1ll << 30) : std::string("VRAM"), verr, true, &reply);
    if (repin) {
        if (!src.repin_finish(uerr) && verr.empty()) verr = "WAKE: " + uerr;
        basalt::log::info("basalt serve", "WAKE: the RAM copy registered again beside the caches' refill "
                          "in %.0f ms", std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    if (down && verr.empty() && src.complement_ready()) {
        const auto tu = Clock::now();
        if (src.unpin_complement(uerr))
            basalt::log::info("basalt serve", "SLEEP: the RAM copy's registration dropped in %.0f ms",
                              std::chrono::duration<double, std::milli>(Clock::now() - tu).count());
        else
            basalt::log::info("basalt serve", "SLEEP: the RAM copy stays registered (%s)", uerr.c_str());
    }
    bool any_peer_fail = false;
    for (size_t i = 0; i < all_peers.size(); ++i) {
        if (!down && peer_ok[i] && !all_peers[i]->wake_wait(perrs[i])) peer_ok[i] = 0;
        if (!peer_ok[i]) {
            any_peer_fail = true;
            if (!down) {
                if (verr.empty()) verr = "WAKE: the peer card's tier could not come back (" + perrs[i] + ")";
            } else {
                basalt::log::warn("basalt serve", "SLEEP: the peer tier on CUDA%d stays as it is (%s)",
                                  all_peers[i]->device(), perrs[i].c_str());
            }
        }
    }
    if (!all_peers.empty() && !any_peer_fail) {
        basalt::log::info("basalt serve", "%s: the peer tier%s %s; %.0f ms with the main cache",
                          (down ? "SLEEP" : "WAKE"), all_peers.size() > 1 ? "s" : "",
                          down ? "gave VRAM back" : "is back",
                          std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    vram_line_ = reply;
    slots_now = gpu_slots();
    return verr.empty();
}

bool QfnEngine::vram_reserve(int64_t mib, int64_t& slots_now, std::string& e) {
    const bool ok = vram_command(mib < 0 ? std::string("VRAM") : "VRAM " + std::to_string(mib), e, false, &vram_line_);
    slots_now = gpu_slots();
    return ok;
}

QfnEngine::~QfnEngine() {
    ba_join();
    {
        const basalt::core::OnDevice on0(0);
        if (adapt_stream != nullptr) (void) cudaStreamSynchronize(adapt_stream);
        (void) cudaDeviceSynchronize();
        if (adapt_ev != nullptr) { cudaEventDestroy(adapt_ev); adapt_ev = nullptr; }
        if (p2p_ev != nullptr) { cudaEventDestroy(p2p_ev); p2p_ev = nullptr; }
        if (adapt_stream != nullptr) { cudaStreamDestroy(adapt_stream); adapt_stream = nullptr; }
        if (xq_pin != nullptr) { cudaFreeHost(xq_pin); xq_pin = nullptr; }
        for (int bi = 0; bi < kAdaptBounceSlots; ++bi) {
            if (adapt_bounce_ev_[bi] != nullptr) { cudaEventDestroy(adapt_bounce_ev_[bi]); adapt_bounce_ev_[bi] = nullptr; }
            if (adapt_bounce_[bi] != nullptr) { cudaFreeHost(adapt_bounce_[bi]); adapt_bounce_[bi] = nullptr; }
        }
        adapt_bounce_bytes_ = 0;
        if (pair_snap != nullptr) { cudaFree(pair_snap); pair_snap = nullptr; }
    }
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        (void) cudaDeviceSynchronize();
    }
    for (PfPart& p : pf_parts) {   // a read beside the decoding slots that ended with its own memory still held
        if (p.own == nullptr) continue;
        const basalt::core::OnDevice on(p.dev);
        (void) cudaDeviceSynchronize();
        cudaFree(p.own);
        p.own = nullptr;
        p.own_bytes = 0;
    }
    for (float* hh : hand_hosts)
        if (hh != nullptr) cudaFreeHost(hh);
    hand_hosts.clear();
    if (hb_host != nullptr) { cudaFreeHost(hb_host); hb_host = nullptr; }
    if (d_hist != nullptr) {
        const basalt::core::OnDevice on_h(hist_dev >= 0 ? hist_dev : 0);
        cudaFree(d_hist);
        d_hist = nullptr;
    }
    for (auto& [d, p] : fixed_res_d) {
        if (p == nullptr) continue;
        const basalt::core::OnDevice on(d);
        cudaFree(p);
    }
    fixed_res_d.clear();
}

void QfnEngine::at_exit() {
    ba_join();
    apply_pending(true);
    (void) xq_drain();
    for (int st = 0; st < std::max(n_stages, 1); ++st)
        for (const std::string& r : stage_ver(st).route_report()) basalt::log::info("basalt serve", "%s", r.c_str());
    save_profile("exit");   // QUIT, or the server closed stdin
}

// what the server's Monitor tab shows (the server skips unknown lines until READY): the engine's own INFO words
std::string QfnEngine::info_words() {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    // "Experts in VRAM" is every stage's cache, not one card's.  The caches hold disjoint pairs, so they add.
    const int64_t slots_primary = (int64_t) xcache.slots();
    const int64_t mib_primary = (int64_t) (xcache.bytes() >> 20);
    const int64_t slots_all = gpu_slots();
    int64_t mib_all = mib_primary;
    for (const auto& st : stages) mib_all += (int64_t) (st->cache.bytes() >> 20);
    char line[1200];
    std::snprintf(line, sizeof line,
                  "kv=%s kv_resident=%lld expert_slots=%lld expert_cache_mib=%lld "
                  "expert_slots_primary=%lld expert_cache_primary_mib=%lld spec=%d "
                  "mtp_max=%d lookup=%d vram_free_mib=%lld cvec=%s arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                  "conversation_cache_mib=%lld conversation_cache_slots=%d "
                  "conversation_cache_min_free_mib=%lld conversation_cache_min_tokens=%d tail_role_token=%lld vram_elastic=%d "
                  "ram_experts_mib=%lld ",
                  o.kv.c_str(),
                  (long long) (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1
                                   ? ss.qsa_states[ss.qsa_primary()].n_slots * 4 : 0),
                  (long long) slots_all, (long long) mib_all,
                  (long long) slots_primary, (long long) mib_primary,
                  o.spec, o.mtp_max_t,
                  o.suffix_draft, (long long) (free_b >> 20), cvec_summary.c_str(),
                  (long long) ((o.mmap_experts ? src.resident_bytes() : basalt::kernels::cpu::expert_layout().total) >> 20),
                  pool.workers(), o.pcie_frac,
                  (long long) o.conversation_cache_mib, o.conversation_cache_slots,
                  (long long) o.conversation_cache_min_free_mib, o.conversation_cache_min_tokens, (long long) o.tail_role_token,
                  o.vram_elastic && xcache.segmented() ? 1 : 0,
                  // the experts held in RAM: the pinned copy, or the arena of all of them; none when the file's pages are read
                  (long long) ((srcp == &src ? (src.complement_ready() ? src.resident_allocation_bytes() : 0)
                                             : basalt::kernels::cpu::expert_layout().total) >> 20));
    return line;
}

void QfnEngine::emit_stability_info(bool force) {
    ++stab_info_win_;
    int64_t kv_cells = 0;
    if (bslot_ss.empty()) {
        kv_cells = basalt::core::session_kv_cells(ss);
    } else {
        for (size_t b = 0; b < bslot_ss[0].size(); ++b)
            kv_cells += basalt::core::session_kv_cells(slot_state((int) b));
    }
    const int64_t expert_slots = (int64_t) xcache.slots();
    const int64_t expert_slots_floor = cache_floor_slots();
    const int64_t swaps_250 = adapt_breaker_.swaps_250;
    const int adapt_frozen = adapt_breaker_.frozen ? 1 : 0;
    const uint64_t stall_count = stall_count_ + basalt::core::progress().stall_warnings.load(std::memory_order_relaxed);
    const int64_t ram_free_mib = (int64_t) (last_ram_free_b_ >> 20);
    const int64_t vram_free_mib = (int64_t) (last_vram_free_b_ >> 20);
    const int64_t dxgi_used_mib = last_dxgi_.ok ? (int64_t) (last_dxgi_.usage >> 20) : -1;
    const int64_t dxgi_budget_mib = last_dxgi_.ok ? (int64_t) (last_dxgi_.budget >> 20) : -1;
    const int degrade_level = guard_level_;
    const int spec_cap = o.guard_actions > 0 ? spec_guard_.effective_cap(S) : S;
    const int64_t ram_tier_mib =
        (int64_t) ((srcp == &src ? (src.complement_ready() ? src.resident_allocation_bytes() : 0)
                                 : basalt::kernels::cpu::expert_layout().total) >> 20);
    const int64_t ram_topup_experts = srcp == &src ? src.top_up_expert_count() : 0;
    const int ssd_prefetch_k =
        waterline_.initialized ? waterline_.live_prefetch_k : (degrade_level >= 2 ? 0 : o.ssd_prefetch_k);
    const int ssd_budget = waterline_.initialized ? waterline_.live_ssd_budget : o.route.ssd_budget;
    const int64_t ssd_drop_pct_x10 = last_ssd_drop_pct_x10_;
    const int64_t staging_ms_x10 = last_staging_ms_x10_;
    const int64_t kv_soft_breaches = kv_soft_floor_breaches_;

    const bool changed =
        force ||
        expert_slots != last_stab_slots_ ||
        degrade_level != last_stab_degrade_ ||
        adapt_frozen != last_stab_frozen_ ||
        spec_cap != last_stab_spec_ ||
        stall_count != last_stab_stall_ ||
        ram_tier_mib != last_stab_ram_tier_mib_ ||
        ssd_prefetch_k != last_stab_prefetch_ ||
        ssd_budget != last_stab_ssd_budget_ ||
        (ssd_drop_pct_x10 != last_stab_drop_pct_x10_ && (ssd_drop_pct_x10 >= 100 || last_stab_drop_pct_x10_ >= 100)) ||
        (stab_info_win_ % 250 == 0);
    if (!changed) return;

    last_stab_slots_ = expert_slots;
    last_stab_degrade_ = degrade_level;
    last_stab_frozen_ = adapt_frozen;
    last_stab_spec_ = spec_cap;
    last_stab_stall_ = stall_count;
    last_stab_ram_tier_mib_ = ram_tier_mib;
    last_stab_prefetch_ = ssd_prefetch_k;
    last_stab_ssd_budget_ = ssd_budget;
    last_stab_drop_pct_x10_ = ssd_drop_pct_x10;

    std::printf(
        "INFO expert_slots=%lld expert_slots_floor=%lld kv_cells=%lld swaps_250=%lld adapt_frozen=%d "
        "stall_count=%llu ram_free_mib=%lld vram_free_mib=%lld dxgi_local_used_mib=%lld "
        "dxgi_local_budget_mib=%lld degrade_level=%d spec_cap=%d ram_tier_mib=%lld "
        "ram_topup_experts=%lld ssd_prefetch_k=%d ssd_budget=%d ssd_drop_pct_x10=%lld "
        "staging_ms_x10=%lld kv_soft_breaches=%lld\n",
        (long long) expert_slots, (long long) expert_slots_floor, (long long) kv_cells,
        (long long) swaps_250, adapt_frozen, (unsigned long long) stall_count,
        (long long) ram_free_mib, (long long) vram_free_mib,
        (long long) dxgi_used_mib, (long long) dxgi_budget_mib,
        degrade_level, spec_cap, (long long) ram_tier_mib, (long long) ram_topup_experts,
        ssd_prefetch_k, ssd_budget, (long long) ssd_drop_pct_x10,
        (long long) staging_ms_x10, (long long) kv_soft_breaches);
    std::fflush(stdout);
    basalt::log::info(
        "basalt stability",
        "expert_slots=%lld floor=%lld kv_cells=%lld swaps_250=%lld adapt_frozen=%d stall_count=%llu "
        "ram_free_mib=%lld vram_free_mib=%lld dxgi=%lld/%lld MiB degrade_level=%d spec_cap=%d "
        "ram_tier_mib=%lld topup=%lld prefetch_k=%d ssd_budget=%d ssd_drop_pct_x10=%lld "
        "staging_ms_x10=%lld kv_soft_breaches=%lld",
        (long long) expert_slots, (long long) expert_slots_floor, (long long) kv_cells,
        (long long) swaps_250, adapt_frozen, (unsigned long long) stall_count,
        (long long) ram_free_mib, (long long) vram_free_mib,
        (long long) dxgi_used_mib, (long long) dxgi_budget_mib,
        degrade_level, spec_cap, (long long) ram_tier_mib, (long long) ram_topup_experts,
        ssd_prefetch_k, ssd_budget, (long long) ssd_drop_pct_x10,
        (long long) staging_ms_x10, (long long) kv_soft_breaches);
}

// The engine's start: what loaded stays where it is; the verifier, the prompt path, the tiers and the slots' sessions are made
// here, and the shared server takes over (it says READY once the sessions are prepared).
int QfnEngine::init() {
    if (const int code = init_prompt()) return code;
    if (const int code = init_verify()) return code;
    if (const int code = init_tiers()) return code;
    if (const int code = init_memory()) return code;
    if (const int code = capture_windows()) return code;
    return init_slots();   // (it reads what the tiers and the windows set: the adaptive tier, the window width)
}

int run(Context& context) {
    QfnEngine engine(context);
    if (const int code = engine.init()) return code;
    return engine.serve();
}

}  // namespace basalt::models::qwen4exp::serve
