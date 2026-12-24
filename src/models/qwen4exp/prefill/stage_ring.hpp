#pragma once

#include <array>
#include <atomic>

namespace basalt::prefill::detail {

// Each buffer has one owner until the issuer queues its DMA event. Readers
// behind other slots can sleep independently throughout a long compute pass.
template<int Depth>
class StageRing {
public:
    // The previous issuer has joined and all its readers have drained.
    void reset() {
        for (int b = 0; b < Depth; ++b) next[b].store(b, std::memory_order_relaxed);
    }

    bool acquire(int job) const {
        const auto& slot = next[job % Depth];
        int ticket = slot.load(std::memory_order_acquire);
        while (ticket >= 0 && ticket < job) {
            slot.wait(ticket, std::memory_order_relaxed);
            ticket = slot.load(std::memory_order_acquire);
        }
        return ticket == job;
    }

    // The reader must still wait for the recorded event before writing.
    void issued(int job) {
        auto& slot = next[job % Depth];
        slot.store(job + Depth, std::memory_order_release);
        slot.notify_all();
    }

    // Called after the issuer exits. Change the value as well as notifying
    // so that a late reader cannot miss cancellation and sleep forever.
    void cancel() {
        for (auto& slot : next) {
            slot.store(-1, std::memory_order_release);
            slot.notify_all();
        }
    }

private:
    std::array<std::atomic<int>, Depth> next{};
};

}  // namespace basalt::prefill::detail
