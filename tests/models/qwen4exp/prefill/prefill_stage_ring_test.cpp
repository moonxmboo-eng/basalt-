#include "models/qwen4exp/prefill/stage_ring.hpp"

#include <array>
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

using basalt::prefill::detail::StageRing;

int main() {
    constexpr int depth = 32, readers = 16, jobs = 10003;
    StageRing<depth> ring;
    std::array<int, depth> markers{};
    for (int pass = 0; pass < 4; ++pass) {
        ring.reset();
        std::atomic<int> head{0};
        std::array<std::atomic<int>, depth> ready{};
        std::vector<std::thread> workers;
        std::atomic<bool> bad{false};
        for (int i = 0; i < readers; ++i) workers.emplace_back([&] {
            for (;;) {
                const int j = head.fetch_add(1);
                if (j >= jobs || !ring.acquire(j)) break;
                const int b = j % depth;
                if (j >= depth && markers[b] != j - depth) bad = true;
                ready[b].store(j + 1, std::memory_order_release);
                ready[b].notify_one();
            }
        });
        const int count = pass % 2 == 0 ? depth + 3 : jobs;
        for (int j = 0; j < count; ++j) {
            const int b = j % depth;
            ready[b].wait(0, std::memory_order_acquire);
            if (ready[b].exchange(0) != j + 1) bad = true;
            markers[b] = j;
            ring.issued(j);
        }
        ring.cancel();
        for (auto& worker : workers) worker.join();
        if (bad || ring.acquire(0) || ring.acquire(jobs)) return 1;
    }
    // Two pending turns for the same slot must both wake on shutdown.
    ring.reset();
    std::atomic<int> started{0}, cancelled{0};
    auto pending = [&](int j) {
        ++started;
        if (!ring.acquire(j)) ++cancelled;
    };
    std::thread a(pending, depth), b(pending, 2 * depth);
    while (started.load() != 2) std::this_thread::yield();
    ring.cancel();
    a.join();
    b.join();
    if (cancelled != 2) return 2;
    std::puts("stage ring: wrap, cancellation, wakeup, reuse and publication passed");
    return 0;
}
