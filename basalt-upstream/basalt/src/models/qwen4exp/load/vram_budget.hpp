#pragma once

#include "basalt/core/ram_load.hpp"
#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::generate {

/// Exact VRAM needed for WDDM page-table tracking of CUDA-mapped host experts:
/// only the experts actually pinned in RAM (capped by host RAM budget) are mapped on the GPU,
/// never unpinned SSD-resident experts.
inline uint64_t compute_pin_mapping_reserve_bytes(uint64_t outside_expert_bytes, uint64_t ram_budget_cap_bytes,
                                                  double per_gib_bytes) {
    if (per_gib_bytes <= 0.0 || outside_expert_bytes == 0 || ram_budget_cap_bytes == 0) return 0;
    const uint64_t mapped_bytes = std::min(outside_expert_bytes, ram_budget_cap_bytes);
    constexpr double kOneGiB = 1073741824.0;
    return (uint64_t) (per_gib_bytes * ((double) mapped_bytes / kOneGiB));
}

/// Conservative cap of how many expert bytes can live pinned in RAM given available/pinnable RAM and reserves.
inline uint64_t estimate_ram_pin_cap_bytes(uint64_t host_mem_bytes, uint64_t headroom_bytes,
                                           uint32_t expert_file_cache_mib, bool resident_pin,
                                           uint64_t explicit_budget, bool budget_given) {
    const uint64_t reserve = headroom_bytes + ((uint64_t) expert_file_cache_mib << 20);
    const uint64_t room = basalt::core::ram_tier_room(host_mem_bytes, reserve, resident_pin);
    if (budget_given) return std::min(room, explicit_budget);
    return room;
}

/// Device verify window reserve in MiB: without host-planned staging (dm_ active on solo single GPU),
/// verify arena shrinks by ~81 MiB (115.5 -> 34.5 MiB), so 48 MiB gives safe margin instead of 96 MiB.
inline int64_t verify_window_reserve_mib(bool multi_gpu, bool peer_active, int batch) {
    if (!multi_gpu && !peer_active && batch <= 1) return 48;
    return 96;
}

}  // namespace basalt::models::qwen4exp::generate
