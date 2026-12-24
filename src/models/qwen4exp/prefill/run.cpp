#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused_iq.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

namespace {
int64_t min_lane() { return std::max<int64_t>(stream_all_min(), FP4_MIN_TOKENS); }

// Only these two arrays survive the switch to the next chunk of a layer.
// The ordinary R allocation is wide enough for PLE and the last chunk.
struct LaneBytes {
    uint64_t residual, steps;
    uint64_t total() const { return residual + steps; }
};
LaneBytes lane_bytes(int64_t t) {
    const auto pad = [](uint64_t v) { return (v + 255) & ~uint64_t{255}; };
    return {pad((uint64_t) t * D * sizeof(uint16_t)),
            pad((uint64_t) t * basalt::kernels::kStepCount * sizeof(int32_t))};
}
}  // namespace

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err, bool share_layers) {
    err.clear();
    Impl& m = *impl_;
    const int64_t original = m.T;
    LayerBatch batch;
    int64_t tail_df = 0;
    if (share_layers && n > original && original >= min_lane() && m.borrowed && m.loan_base &&
        m.src && m.g->n_expert > 0 && m.ring >= m.g->n_expert && m.ring == ring_slots(original) &&
        !m.pp && !m.ring_peer && m.remote_dev < 0 && !next_ && !hand_in_ && !rows_in_place_ &&
        !head_chunk_ && !stage_lb_ && stage_le_ == m.g->n_layers && !embd_rows && !on_stage_chunk &&
        !on_layer && df_taps_ && df_ld_ > 0 && df_rows_ > 0 && !basalt::kernels::cvec().loaded() &&
        pinned_share() < 1.0 && fp4_fused_layout(original, true)) {
        bool flat = true;
        for (const auto& f : basalt::kernels::cpu::expert_layout().fmt)
            if (fused::native_supported(f.gu_type, f.d_type, f.up_type)) flat = false;
        if (flat) {
            auto plan_for = [&](int64_t tokens_n, uint64_t space) {
                return plan_layers(tokens_n, original, min_lane(), space,
                    [&](int64_t t) { return ring_slots(t) >= m.g->n_expert ? bytes_needed(*m.g, *m.ss, t, true) : UINT64_MAX; },
                    [](int64_t t) { return lane_bytes(t).total(); });
            };
            const int64_t orig_passes = 1 + (n - 1) / original;
            batch = plan_for(n, m.loan_bytes);
            if (batch.width > 1 && batch.rows < df_rows_) {
                if (n > df_rows_ + min_lane()) {
                    const LayerBatch pref = plan_for(n - df_rows_, m.loan_bytes);
                    const int64_t tail_passes = 1 + (df_rows_ - 1) / original;
                    if (pref.width > 1 && pref.passes + tail_passes < orig_passes) {
                        batch = pref;
                        tail_df = df_rows_;
                    } else {
                        batch = LayerBatch{};
                    }
                } else {
                    batch = LayerBatch{};
                }
            }
            // Reserve as many lookahead ring slots as fit without adding a weight pass
            // so the SSD issuer overlaps layer l+1 behind layer l's GPU compute.
            const int64_t plan_n = n - tail_df;
            if (batch.width > 1 && m.ring < RING_MAX) {
                const uint64_t slot_bytes = ((uint64_t) MAXBLOB() + 255) & ~uint64_t{255};
                const int max_extra = RING_MAX - m.ring;
                for (int extra : {256, 192, 128, 96, 64, 32}) {
                    const int want = std::min(extra, max_extra);
                    if (want <= 0) continue;
                    const uint64_t ahead = (uint64_t) want * slot_bytes;
                    if (ahead >= m.loan_bytes) continue;
                    const auto deep = plan_for(plan_n, m.loan_bytes - ahead);
                    if (deep.width > 1 && deep.passes == batch.passes &&
                        (tail_df > 0 || deep.rows >= df_rows_)) {
                        batch = deep;
                        break;
                    }
                }
            }
            // Every chunk run on the fp4_only workspace must stay >= min_lane() so MMQ buffers are never needed.
            if (batch.width > 1) {
                const int64_t rem = (n - tail_df) % batch.rows;
                if (rem > 0 && rem < min_lane()) {
                    tail_df += rem;
                    if (n - tail_df < 2 * min_lane()) {
                        batch = LayerBatch{};
                        tail_df = 0;
                    }
                }
            }
        }
    }
    if (batch.width == 1) return Run(*this, tokens, n, pos0, err).execute();

    const core::OnDevice on_device(m.device);
    uint8_t* const base = m.loan_base;
    const uint64_t capacity = m.loan_bytes;
    const int64_t streamed = stats_.experts_streamed;
    const int64_t n_group = n - tail_df;
    // Bind only the counted workspace. This also checks that carve() cannot
    // reach the extra lanes in the remainder of the loan.
    bool ok = relayout(batch.rows, base, batch.offset, err, true);
    if (ok) {
        const uint64_t slot_bytes = ((uint64_t) MAXBLOB() + 255) & ~uint64_t{255};
        uint64_t at = batch.offset + (batch.width - 1) * batch.stride;
        while (m.ring < RING_MAX && slot_bytes <= capacity - at) {
            const int i = m.ring++;
            m.stage_dev[i] = base + at;
            m.stage_live[i] = false;
            m.used_of[i] = i;
            at += slot_bytes;
        }
        const int64_t tail_passes = tail_df > 0 ? 1 + (tail_df - 1) / original : 0;
        basalt::log::info("basalt", "layer reuse: %lld tokens, chunk %lld -> %d x %lld, passes %lld -> %lld, ring %d%s",
                          (long long) n, (long long) original, batch.width, (long long) batch.rows,
                          (long long) (1 + (n - 1) / original), (long long) (batch.passes + tail_passes),
                          m.ring, tail_df > 0 ? " (+df tail)" : "");
        Run run(*this, tokens, n_group, pos0, err);
        run.batch = batch;
        ok = run.execute();
    }
    // The serving layer may reuse this same loan, including after a cancel.
    // Destroy the issuer and PLE future before restoring its original layout.
    std::string restore;
    if (!relayout(original, base, capacity, restore, false)) {
        err = "prefill: restoring the layer workspace failed: " + restore;
        return false;
    }
    if (ok && tail_df > 0) {
        ok = Run(*this, tokens + n_group, tail_df, pos0 + n_group, err).execute();
    }
    if (ok) basalt::log::info("basalt", "layer reuse: streamed %lld experts for %lld tokens",
                              (long long) (stats_.experts_streamed - streamed), (long long) n);
    return ok;
}

bool Prefill::Run::execute() {
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    owner.rows_in_place_ = false;
    if (m.hist_on && !rows_in_place) m.hist_tokens += n;   // a kept chunk's tokens counted in the run that kept it
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    // cuBLAS's PLE products load a kernel on their first launch at a new row count: the sub-batch sizes this prompt reaches
    // that the start did not warm (a chunk's short last sub-batch) are warmed on a thread beside the first chunk
    if (ple_batch) {
        const int64_t hd = basalt::kernels::ple_hc_dim();
        const int64_t sb_max = (int64_t) (m.region_bytes / ((uint64_t) (3 * hd + N + 4) * 4 + (uint64_t) N * 2 + 4096));
        for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
            const int64_t cl = chunk_len(c0), sb = std::min(cl, sb_max);
            for (const int64_t rows : {sb, cl % sb})
                if (rows > 0 && rows != 4096 && rows != 16384 && rows != 32768) basalt::prefill::Gemm::warm_ple_products(rows);
        }
    }
    for (int64_t c0 = 0; c0 < n;) {
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        Chunk chunk(*this, c0);
        const int count = batch.lanes(n - c0, min_lane());
        if (count > 1) {
            if (!chunk.execute_group(count)) return false;
            c0 += std::min(n - c0, count * m.T);
            continue;
        }
        if (!chunk.execute()) return false;
        const int flow = chunk.finish();
        if (flow < 0) return false;
        if (flow > 0) break;
        c0 += chunk.T;
    }
    return finish();
}

bool Prefill::Run::finish() {
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    static const bool tp_check = basalt::core::exp_flag("qsa_two_pass_check", 0) != 0 &&
                                 basalt::core::exp_flag("qsa_select_3x", 0) == 0;
    if (tp_check) log_two_pass_counts(m.cs);
    owner.stats_.ms_total += ms_since(t_start);
    return true;
}

bool Prefill::Run::Chunk::execute() {
    core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);
    ++owner.stats_.chunks;
    if (!inputs()) return false;
    if (!start_stream()) return false;
    m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
    for (int64_t l = LB; l < LE; ++l) {
        if (!layer(l)) return false;
    }
    return true;
}

// One issuer and one copy of a layer for the entire group. Within each
// layer the chunks advance strictly in position order, including GDN, PLE
// and QSA state. Only the temporary projections are shared between them.
bool Prefill::Run::Chunk::execute_group(int count) {
    const int64_t start = c0;
    const LaneBytes bytes = lane_bytes(m.T);
    struct Lane {
        uint16_t* residual;
        int32_t* steps;
        std::vector<int32_t> host;
    };
    std::vector<Lane> lanes((size_t) count);
    // Restore all aliases on cancellation and on errors as well as success.
    struct Bindings {
        Impl& state;
        uint16_t* packed;
        int32_t* steps;
        ~Bindings() { state.Rb = packed; state.steps_dev = steps; }
    } original{m, m.Rb, m.steps_dev};
    for (int i = 0; i < count; ++i) {
        Lane& lane = lanes[(size_t) i];
        lane.residual = original.packed;
        lane.steps = original.steps;
        lane.host.resize((size_t) m.T * basalt::kernels::kStepCount);
        if (i + 1 == count) break;
        uint8_t* slot = m.loan_base + run.batch.offset + (uint64_t) i * run.batch.stride;
        lane.residual = reinterpret_cast<uint16_t*>(slot);
        lane.steps = reinterpret_cast<int32_t*>(slot + bytes.residual);
    }
    auto select = [&](int i) {
        c0 = start + i * m.T;
        T = run.chunk_len(c0);
        p0 = pos0 + c0;
        first_lane = i == 0;
        release_layer = i + 1 == count;
    };
    auto copy = [&](void* dst, const void* src, size_t size) {
        const cudaError_t st = cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToDevice, m.cs);
        if (st == cudaSuccess) return true;
        err = std::string("prefill: layer state copy: ") + cudaGetErrorString(st);
        return false;
    };
    grouped = true;
    for (int64_t l = LB; l < LE; ++l) {
        const int64_t qi = qsa_index, gi = gdn_index;
        for (int i = 0; i < count; ++i) {
            if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
            select(i);
            Lane& lane = lanes[(size_t) i];
            struct Steps {
                std::vector<int32_t>& a;
                std::vector<int32_t>& b;
                ~Steps() { a.swap(b); }
            } restore_steps{m.steps_host, lane.host};
            m.steps_host.swap(lane.host);
            m.steps_dev = lane.steps;
            qsa_index = qi;
            gdn_index = gi;
            m.Rb = l == 0 ? original.packed : lane.residual;
            if (l == 0) {
                ++owner.stats_.chunks;
                ple_pending = ple_on;
                if (!inputs()) return false;
                if (i == 0) {
                    if (!start_stream()) return false;
                    m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
                }
            }
            if (!layer(l)) return false;
            if (l == 0) {
                // PLE widens in place and consumes the current embedding
                // buffer before the next chunk starts its own upload.
                if (!prepare_ple(1)) return false;
                if (!release_layer && !copy(lane.residual, m.Rb, (size_t) T * D * sizeof(uint16_t))) return false;
            }
        }
    }
    m.steps_dev = original.steps;
    // Only enabled by the single-slot DFlash2 reader. A group's final lane
    // holds at least the whole draft window. The callback commits precisely
    // the last df_rows_ positions, as for a single chunk of the group size.
    // The target model has already processed every position at every layer.
    owner.stats_.tokens += c0 - start;
    return finish() == 0;
}

}  // namespace basalt::prefill
