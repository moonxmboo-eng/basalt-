// Adjacent prompt chunks can share one pass through a layer's expert ring.
// The workspace is the existing loan. No change to which experts are resident.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::prefill::detail {

constexpr int kMaxLayerBatchWidth = 64;

struct LayerBatch {
    int64_t rows = 0;
    int width = 1;
    int64_t passes = 0;
    uint64_t offset = 0;  // device bytes before the extra lanes
    uint64_t stride = 0;

    // A short tail must use the original dispatcher. In particular it cannot
    // release a streamed layer on behalf of a different (MMQ) kernel.
    int lanes(int64_t left, int64_t floor) const {
        if (width <= 1 || left < floor) return 1;
        return 1 + (int) std::min<int64_t>(width - 1, (left - floor) / rows);
    }
};

// The fit callbacks count the normal layout and one lane's persistent state.
// Prefer the fewest expert passes, then the fewest kernel launches. Never
// shrink the working chunk for a tie with the original single-chunk walk.
template<class Workspace, class Extra>
LayerBatch plan_layers(int64_t tokens, int64_t chunk, int64_t floor, uint64_t bytes,
                       Workspace workspace, Extra extra) {
    if (tokens <= 0 || chunk <= 0 || floor <= 0) return {};
    auto div_up = [](int64_t n, int64_t d) { return 1 + (n - 1) / d; };
    int64_t best_chunks = div_up(tokens, chunk);
    LayerBatch best{chunk, 1, best_chunks};
    if (tokens <= chunk || tokens - floor < floor) return best;
    for (int64_t t = chunk / 256 * 256; t >= floor; t -= 256) {
        const int64_t chunks = div_up(tokens, t);
        if (div_up(chunks, kMaxLayerBatchWidth) > best.passes) break;
        const uint64_t base = workspace(t), stride = extra(t);
        if (base > bytes || !stride) continue;
        // The tail below the streaming threshold runs separately.
        const int tail = tokens % t != 0 && tokens % t < floor;
        for (int k = 2; k <= kMaxLayerBatchWidth && k <= chunks - tail; ++k) {
            if ((uint64_t) (k - 1) > (bytes - base) / stride) break;
            const int64_t passes = div_up(chunks - tail, k) + tail;
            if (passes < best.passes || (best.width > 1 && passes == best.passes &&
                (chunks < best_chunks || (chunks == best_chunks && k < best.width)))) {
                best = {t, k, passes, base, stride};
                best_chunks = chunks;
            }
        }
    }
    return best;
}

}  // namespace basalt::prefill::detail
