// A single reader may borrow the unfilled tail of its KV pool for prompt scratch.
#pragma once
#include <algorithm>
#include <cstdint>

namespace basalt::program::serve {
struct PromptKvPlan {
    int64_t goal = 0;
    int64_t step = 0;
    int64_t backed = 0;

    int64_t start(int64_t positions, int64_t span) {
        goal = positions;
        step = span;
        backed = step > 0 ? next(0) : goal;
        return backed;
    }

    // Leave room for the first decode window even when the prompt ends on a step boundary.
    int64_t next(int64_t pos) const {
        return goal - pos <= step + 4096 ? goal : pos + step;
    }

    int64_t limit(int64_t end) const {
        return step > 0 ? std::min(end, backed) : end;
    }
};
}  // namespace basalt::program::serve
