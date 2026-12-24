#include "models/qwen4exp/prefill/layer_batch.hpp"
#include <cstdio>
#include <limits>

using basalt::prefill::detail::plan_layers;
using basalt::prefill::detail::kMaxLayerBatchWidth;

int64_t scan_count(int64_t left, int64_t rows, int width, int64_t floor) {
    int64_t passes = 0;
    while (left > 0) {
        const int lanes = width > 1 && left >= floor
            ? 1 + (int) std::min<int64_t>(width - 1, (left - floor) / rows)
            : 1;
        const int64_t consumed = rows > left / lanes ? left : (int64_t) lanes * rows;
        left -= consumed;
        ++passes;
    }
    return passes;
}

template<class Workspace, class Extra>
int64_t enumerate_scan_count(int64_t tokens, int64_t chunk, int64_t floor, uint64_t bytes,
                             Workspace workspace, Extra extra) {
    if (tokens <= 0 || chunk <= 0 || floor <= 0) return 0;
    int64_t best = scan_count(tokens, chunk, 1, floor);
    for (int64_t rows = chunk / 256 * 256; rows >= floor; rows -= 256) {
        const uint64_t base = workspace(rows);
        const uint64_t stride = extra(rows);
        if (base > bytes || stride == 0) continue;
        for (int width = 2; width <= kMaxLayerBatchWidth; ++width) {
            if ((uint64_t) (width - 1) > (bytes - base) / stride) break;
            best = std::min(best, scan_count(tokens, rows, width, floor));
        }
    }
    return best;
}

int main() {
    constexpr int64_t floor = 2048;
    auto workspace = [](int64_t t) { return uint64_t{8192} + t * 12; };
    auto lane = [](int64_t t) { return uint64_t{1024} + t * 3; };
    int cases = 0;
    for (int64_t cap : {1024, 2048, 2304, 4096, 5120, 7936, 8192, 9472, 16384}) {
        for (int64_t n = 1; n <= 131072; n += 251) {
            auto p = plan_layers(n, cap, floor, workspace(cap), workspace, lane);
            const auto min_scans = enumerate_scan_count(n, cap, floor, workspace(cap), workspace, lane);
            if (p.rows > cap || p.rows <= 0 || p.width > kMaxLayerBatchWidth || p.width < 1) return 1;
            if (p.width > 1 && (p.offset != workspace(p.rows) || p.stride != lane(p.rows) ||
                p.offset + (p.width - 1) * p.stride > workspace(cap) || p.passes >= (n + cap - 1) / cap)) return 2;
            if (p.passes != min_scans) return 9;
            if (p.passes == scan_count(n, cap, 1, floor) && p.width != 1) return 10;
            int64_t passes = 0;
            for (int64_t left = n; left > 0; ++passes) {
                int k = p.lanes(left, floor);
                if (k < 1 || k > p.width || (k > 1 && (p.rows < floor || left - (k - 1) * p.rows < floor))) return 3;
                left -= std::min(left, k * p.rows);
            }
            if (passes != p.passes) return 4;
            ++cases;
        }
    }
    const auto no_fit = plan_layers(65536, 9472, floor, 1024, workspace, lane);
    if (no_fit.width != 1 || no_fit.rows != 9472) return 5;
    const auto fits = plan_layers(65536, 9472, floor, workspace(9472), workspace, lane);
    if (fits.width < 2 || fits.passes > 4) return 6;

    // A stepped workspace makes eight small rows fit where four larger rows do not.
    auto stepped_workspace = [](int64_t t) -> uint64_t {
        if (t <= 2048) return 100;
        return 2000;
    };
    auto stepped_lane = [](int64_t t) -> uint64_t { return t <= 2048 ? 100 : 101; };
    const auto sixteen = plan_layers(65536, 8192, floor, 1600, stepped_workspace, stepped_lane);
    const auto sixteen_min = enumerate_scan_count(65536, 8192, floor, 1600, stepped_workspace, stepped_lane);
    if (sixteen.width != 16 || sixteen.rows != floor || sixteen.passes != 2 ||
        sixteen.passes != sixteen_min) return 11;
    const auto one_byte_short = plan_layers(65536, 8192, floor, 1599, stepped_workspace, stepped_lane);
    // With 32 chunks, width 11 is the smallest width that still fits in three passes.
    if (one_byte_short.width != 11 || one_byte_short.passes != 3) {
        std::printf("one-byte-short: rows=%lld width=%d passes=%lld\n",
                    (long long) one_byte_short.rows, one_byte_short.width, (long long) one_byte_short.passes);
        return 12;
    }

    const auto overflow = plan_layers(65536, 8192, floor, workspace(8192), workspace,
                                      [](int64_t) { return std::numeric_limits<uint64_t>::max(); });
    if (overflow.width != 1) return 7;
    // Fit just two lanes regardless of the grid, forcing the one-token tail.
    const auto tail = plan_layers(16385, 8192, floor, 2,
                                  [](int64_t) { return 1u; }, [](int64_t) { return 1u; });
    if (tail.passes != 2 || tail.lanes(16385, floor) != 2 || tail.lanes(1, floor) != 1) return 8;
    const auto floor_tail = plan_layers(18432, 8192, floor, 2,
                                        [](int64_t) { return 1u; }, [](int64_t) { return 1u; });
    if (floor_tail.passes != 2 || floor_tail.lanes(18432, floor) != 2) return 13;
    std::printf("layer batch: %d coverage, capacity and count cases plus boundary checks passed\n", cases);
    return 0;
}
