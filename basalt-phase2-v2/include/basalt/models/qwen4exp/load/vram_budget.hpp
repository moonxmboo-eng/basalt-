#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::load {

/// Reserve MiB for decode verification windows based on topology and batch size.
inline int64_t verify_window_reserve_mib(bool multi_gpu, bool peer_active, int batch) {
    if (multi_gpu || peer_active) return 96;
    return batch > 1 ? 64 : 48;
}

/// Cap outside-VRAM expert bytes that can actually be pinned into host RAM.
inline uint64_t estimate_ram_pin_cap_bytes(uint64_t outside_bytes, uint64_t ram_avail_bytes,
                                           uint64_t ram_reserve_bytes, uint64_t resident_budget_bytes) {
    uint64_t cap = outside_bytes;
    if (resident_budget_bytes > 0) cap = std::min(cap, resident_budget_bytes);
    if (ram_avail_bytes > 0) {
        const uint64_t fit = ram_avail_bytes > ram_reserve_bytes ? (ram_avail_bytes - ram_reserve_bytes) : 0;
        cap = std::min(cap, fit);
    }
    return cap;
}

/// Reserve device memory needed for CUDA page-locked host mapping of capped RAM experts.
inline int64_t compute_pin_mapping_reserve_bytes(uint64_t outside_bytes, uint64_t ram_pin_cap_bytes,
                                                 double per_gib_bytes, uint64_t probe_bytes) {
    if (per_gib_bytes <= 0.0 || probe_bytes == 0 || outside_bytes == 0) return 0;
    const uint64_t mapped = std::min(outside_bytes, ram_pin_cap_bytes);
    return (int64_t) (per_gib_bytes * (double) mapped / (double) probe_bytes);
}

}  // namespace basalt::models::qwen4exp::load
