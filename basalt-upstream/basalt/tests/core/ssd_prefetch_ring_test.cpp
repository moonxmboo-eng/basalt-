// tests/core/ssd_prefetch_ring_test.cpp - unit test for IOCP SsdPrefetchRing (non-4KB aligned blobs, async prefetch,
// burst submit, LRU eviction respecting pinned slots, EOF short read, and concurrent prefetch/dispatch).
#include "basalt/core/expert_source.hpp"
#include "basalt/core/ssd_prefetch_ring.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#else
#include <unistd.h>
#endif

using basalt::core::ExpertSource;
using basalt::core::SsdPrefetchRing;

namespace {

std::string temp_file_path() {
#if defined(BASALT_TEST_TMPDIR)
    const std::string base = BASALT_TEST_TMPDIR;
#elif defined(_WIN32)
    char dir[MAX_PATH];
    const DWORD n = GetTempPathA((DWORD) sizeof dir, dir);
    const std::string base = (n > 0 && n < (DWORD) sizeof dir) ? std::string(dir, n) : std::string(".");
#else
    const std::string base = "/tmp";
#endif
#if defined(_WIN32)
    const unsigned long owner = (unsigned long) GetCurrentProcessId();
#else
    const unsigned long owner = (unsigned long) getpid();
#endif
    static std::atomic<unsigned> seq{0};
    return base + "/basalt-ssd-ring-test-" + std::to_string(owner) + "-" + std::to_string(seq++) + ".bin";
}

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

// Synthetic multi-layer expert file with non-4KB-aligned header offset and blob size.
class MockFileExpertSource final : public ExpertSource {
public:
    static constexpr int64_t kLayers = 4;
    static constexpr int64_t kExperts = 8;
    // Deliberately non-4KB aligned (0x100000 + 16 = 1,048,592 B), total ~32 MiB.
    static constexpr uint64_t kBlobBytes = (1ull << 20) + 16ull;
    static constexpr uint64_t kFileHeaderOff = 528;   // non-4KB aligned start offset

    explicit MockFileExpertSource(std::string path) : path_(std::move(path)) {
        const size_t total_experts = (size_t) (kLayers * kExperts);
        data_.resize((size_t) kFileHeaderOff + total_experts * (size_t) kBlobBytes);
        for (size_t i = 0; i < data_.size(); ++i) {
            data_[i] = static_cast<uint8_t>((i * 1315423911u + (i >> 8) * 2654435761u) & 0xFFu);
        }
        // Place specific sentinel tags inside each expert.
        for (int64_t l = 0; l < kLayers; ++l) {
            for (int64_t e = 0; e < kExperts; ++e) {
                const uint64_t off = kFileHeaderOff + (uint64_t) (l * kExperts + e) * kBlobBytes;
                data_[(size_t) off + 0] = static_cast<uint8_t>(l + 10);
                data_[(size_t) off + 1] = static_cast<uint8_t>(e + 20);
                data_[(size_t) off + kBlobBytes - 1] = static_cast<uint8_t>((l * 31 + e) & 0xFF);
            }
        }
        std::ofstream os(path_, std::ios::binary | std::ios::trunc);
        check(static_cast<bool>(os), "create temp file");
        os.write(reinterpret_cast<const char*>(data_.data()), static_cast<std::streamsize>(data_.size()));
        os.close();
        check(static_cast<bool>(os), "write temp file");
    }

    ~MockFileExpertSource() override {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }

    const uint8_t* blob(int64_t layer, int64_t expert) override {
        if (layer < 0 || layer >= kLayers || expert < 0 || expert >= kExperts) return nullptr;
        const uint64_t off = kFileHeaderOff + (uint64_t) (layer * kExperts + expert) * kBlobBytes;
        return data_.data() + off;
    }

    const uint8_t* resident_blob(int64_t layer, int64_t expert) const override {
        // Pretend expert 0 on every layer lives in RAM.
        if (layer < 0 || layer >= kLayers || expert != 0) return nullptr;
        const uint64_t off = kFileHeaderOff + (uint64_t) (layer * kExperts + expert) * kBlobBytes;
        return data_.data() + off;
    }

    bool file_location(int64_t layer, int64_t expert, uint64_t& offset, uint64_t& bytes) const override {
        if (layer < 0 || layer >= kLayers || expert < 0 || expert >= kExperts) return false;
        offset = kFileHeaderOff + (uint64_t) (layer * kExperts + expert) * kBlobBytes;
        bytes = kBlobBytes;
        return true;
    }

    const std::string& file_path() const override { return path_; }

    const uint8_t* truth(int64_t layer, int64_t expert) const {
        const uint64_t off = kFileHeaderOff + (uint64_t) (layer * kExperts + expert) * kBlobBytes;
        return data_.data() + off;
    }

private:
    std::string path_;
    std::vector<uint8_t> data_;
};

}  // namespace

int main() {
    try {
        MockFileExpertSource src(temp_file_path());
        std::string err;

        // 1. Non-4KB aligned reads + EOF short read (last expert of last layer).
        {
            SsdPrefetchRing ring;
            check(ring.open(src, MockFileExpertSource::kBlobBytes, 8, 4, err), err.c_str());

            const int32_t pf_ids[4] = {0, 1, 5, MockFileExpertSource::kExperts - 1};
            // Expert 0 is RAM resident -> skipped; other 3 are queued.
            check(ring.prefetch_async(MockFileExpertSource::kLayers - 1, pf_ids, 4) == 3,
                  "prefetch_async should skip RAM resident expert and queue 3 SSD experts");

            for (int i = 1; i < 4; ++i) {
                const int64_t l = MockFileExpertSource::kLayers - 1;
                const int32_t e = pf_ids[i];
                const uint8_t* got = ring.wait_ready(l, e);
                check(got != nullptr, "wait_ready returned nullptr");
                check(std::memcmp(got, src.truth(l, e), (size_t) MockFileExpertSource::kBlobBytes) == 0,
                      "prefetched bytes mismatch ground truth");
            }
            check(ring.try_get_ready(MockFileExpertSource::kLayers - 1, 5) != nullptr, "try_get_ready cached hit");
            ring.release_layer(MockFileExpertSource::kLayers - 1);
            ring.close();
        }

        // 2. LRU eviction respects pinned slots and returns nullptr safely when ring is saturated by pinned slots.
        {
            SsdPrefetchRing ring;
            check(ring.open(src, MockFileExpertSource::kBlobBytes, 4, 4, err), err.c_str());

            const int32_t batch1[4] = {1, 2, 3, 4};
            check(ring.submit_layer_misses(0, batch1, 4) == 4, "submit 4 pinned misses");
            for (int e : batch1) {
                const uint8_t* p = ring.wait_ready(0, e);
                check(p != nullptr, "wait_ready batch1");
                check(std::memcmp(p, src.truth(0, e), (size_t) MockFileExpertSource::kBlobBytes) == 0, "batch1 bytes");
            }
            // All 4 slots are pinned for layer 0 -> submitting layer 1 while pinned cannot evict.
            const int32_t extra = 5;
            check(ring.submit_layer_misses(1, &extra, 1) == 0, "pinned slots must not be evicted");
            check(ring.wait_ready(1, extra) == nullptr, "absent expert returns nullptr cleanly");

            // After releasing layer 0, layer 1 can evict and read.
            ring.release_layer(0);
            const int32_t batch2[3] = {5, 6, 7};
            check(ring.submit_layer_misses(1, batch2, 3) == 3, "after release_layer, LRU eviction succeeds");
            for (int e : batch2) {
                const uint8_t* p = ring.wait_ready(1, e);
                check(p != nullptr, "wait_ready batch2");
                check(std::memcmp(p, src.truth(1, e), (size_t) MockFileExpertSource::kBlobBytes) == 0, "batch2 bytes");
            }
            ring.release_layer(1);
            ring.close();
        }

        // 3. Concurrent cross-layer prefetch + dispatch loop (200 iterations).
        {
            SsdPrefetchRing ring;
            check(ring.open(src, MockFileExpertSource::kBlobBytes, 12, 4, err), err.c_str());
            std::atomic<bool> stop{false};
            std::thread prefetcher([&] {
                for (unsigned iter = 0; !stop.load(std::memory_order_relaxed); ++iter) {
                    const int64_t l = (int64_t) (iter % MockFileExpertSource::kLayers);
                    const int32_t ids[3] = {
                        1 + (int32_t) (iter % 7),
                        1 + (int32_t) ((iter + 2) % 7),
                        1 + (int32_t) ((iter + 4) % 7),
                    };
                    ring.prefetch_async(l, ids, 3);
                    std::this_thread::yield();
                }
            });
            for (int iter = 0; iter < 200; ++iter) {
                const int64_t l = iter % MockFileExpertSource::kLayers;
                const int32_t req[3] = {
                    1 + (iter % 7),
                    1 + ((iter + 1) % 7),
                    1 + ((iter + 3) % 7),
                };
                ring.submit_layer_misses(l, req, 3);
                for (int e : req) {
                    const uint8_t* p = ring.try_get_ready(l, e);
                    if (p == nullptr) p = ring.wait_ready(l, e);
                    check(p != nullptr, "concurrent mandatory miss returned nullptr");
                    check(std::memcmp(p, src.truth(l, e), (size_t) MockFileExpertSource::kBlobBytes) == 0,
                          "concurrent read corruption");
                }
                ring.release_layer(l);
            }
            stop.store(true, std::memory_order_relaxed);
            prefetcher.join();
            check(ring.misses() + ring.hits() >= 200, "dispatch stats recorded");
            ring.close();
        }

        std::cout << "ssd_prefetch_ring_test: all passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
