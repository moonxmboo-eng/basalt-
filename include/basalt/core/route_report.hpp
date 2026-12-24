// include/basalt/core/route_report.hpp - the lines a run with the lossy routing flags ends with: what they changed, from
// the counters route_tail_skip and a residency-biased router add to (basalt/kernels/route_lossy.hpp).
#pragma once

#include <cstdio>
#include <string>
#include <vector>

namespace basalt::core {

/// c: [0] entries the tail skip saw, [1] of them no GPU held, [2] dropped; [3] entries a counting biased router picked,
/// [4] picked only because of the bias, [5] held by no GPU.  A flag that is off, or saw nothing, gives no line.
inline std::vector<std::string> route_report(const unsigned long long c[6], int tail_skip, float prior) {
    std::vector<std::string> out;
    char b[240];
    if (tail_skip > 0 && c[0] > 0) {
        std::snprintf(b, sizeof b, "route-tail-skip %d: %llu of %llu routed entries no GPU held dropped (%.1f%%); %.1f%% of all %llu entries",
                      tail_skip, c[2], c[1], c[1] > 0 ? 100.0 * (double) c[2] / (double) c[1] : 0.0,
                      100.0 * (double) c[2] / (double) c[0], c[0]);
        out.push_back(b);
    }
    if (prior > 0.0f && c[3] > 0) {
        std::snprintf(b, sizeof b, "route-prior %g: %.1f%% of %llu routed entries picked because of the bias; %.1f%% of entries held by no GPU",
                      (double) prior, 100.0 * (double) c[4] / (double) c[3], c[3], 100.0 * (double) c[5] / (double) c[3]);
        out.push_back(b);
    }
    return out;
}

/// Extended report adding two-tier RAM prior, SSD quality-gated tail skip, and MoE-Spec SSD budget metrics (c[6..11]).
inline std::vector<std::string> route_report_ext(const unsigned long long c[12], int tail_skip, float prior,
                                                 float prior_ram, int ssd_tail_skip, float ssd_tail_max_w,
                                                 int ssd_budget) {
    std::vector<std::string> out = route_report(c, tail_skip, prior);
    char b[280];
    if (prior_ram > 0.0f && c[3] > 0 && prior <= 0.0f) {
        std::snprintf(b, sizeof b,
                      "route-prior-ram %g: %.1f%% of %llu routed entries picked by bias; %.1f%% outside GPU",
                      (double) prior_ram, 100.0 * (double) c[4] / (double) c[3], c[3],
                      100.0 * (double) c[5] / (double) c[3]);
        out.push_back(b);
    }
    if ((ssd_tail_skip > 0 || ssd_budget > 0) && c[9] > 0) {
        const unsigned long long ssd_drop = c[7] + c[8];
        const unsigned long long uniq_total = c[10] + c[11];
        std::snprintf(b, sizeof b,
                      "route-ssd-budget (tail=%d w<=%g, budget=%d): dropped %llu/%llu SSD entries (%.1f%%: tail=%llu, budget=%llu); "
                      "unique SSD experts pruned %llu/%llu (%.1f%%) across %llu layer-windows",
                      ssd_tail_skip, (double) ssd_tail_max_w, ssd_budget,
                      ssd_drop, c[6], c[6] > 0 ? 100.0 * (double) ssd_drop / (double) c[6] : 0.0,
                      c[7], c[8], c[11], uniq_total,
                      uniq_total > 0 ? 100.0 * (double) c[11] / (double) uniq_total : 0.0, c[9]);
        out.push_back(b);
    }
    return out;
}

}  // namespace basalt::core
