// tests/models/qwen4exp/vram_budget_test.cpp - unit checks for Phase 1 VRAM recovery helpers (CPU only, no pack).
#include "models/qwen4exp/load/vram_budget.hpp"
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include <cstdint>
#include <cstdio>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    using namespace basalt::models::qwen4exp::generate;
    using basalt::core::Dflash2Config;
    using basalt::core::Dflash2Drafter;
    using basalt::core::ModelGeometry;

    // 1. WDDM pin mapping reserve must cap mapped bytes by RAM budget (never include unpinned SSD experts)
    const uint64_t outside = 14ull << 30;  // 14 GiB outside GPU
    const uint64_t ram_cap = 5ull << 30;   // only 5 GiB actually fits pinned in RAM
    const double per_gib = 16.0 * 1024.0 * 1024.0;
    const uint64_t got = compute_pin_mapping_reserve_bytes(outside, ram_cap, per_gib);
    const uint64_t want = 5ull * (16ull << 20);
    check(got == want, "pin mapping reserve caps by RAM budget instead of charging SSD bytes");
    check(compute_pin_mapping_reserve_bytes(2ull << 30, ram_cap, per_gib) == 2ull * (16ull << 20),
          "pin mapping reserve uses outside bytes when smaller than RAM cap");

    const uint64_t cap = estimate_ram_pin_cap_bytes(9ull << 30, 1ull << 30, 864, true, 0, false);
    check(cap > (6ull << 30) && cap < (8ull << 30), "ram pin cap deducts headroom + file cache + pin tracking");
    check(estimate_ram_pin_cap_bytes(9ull << 30, 1ull << 30, 864, true, 4ull << 30, true) == (4ull << 30),
          "explicit resident budget caps ram_pin_cap");

    // 2. Verify window reserve shrinks when solo single GPU avoids staging_
    check(verify_window_reserve_mib(false, false, 1) == 48, "solo single GPU window reserve is 48 MiB");
    check(verify_window_reserve_mib(false, false, 2) == 96, "batched window reserve remains 96 MiB");
    check(verify_window_reserve_mib(true, false, 1) == 96, "multi-gpu window reserve remains 96 MiB");

    // 3. Dflash2Drafter::choose_tap_rows and plan_bytes scaling
    Dflash2Config dc;
    dc.layers = 5;
    dc.block = 8;
    dc.window = 512;
    dc.n_head = 16;
    dc.n_kv = 2;
    dc.head_dim = 128;
    dc.ff = 6144;
    dc.conv_group = 16;
    dc.rank = 256;
    dc.top_k = 16;
    dc.targets = {1, 8, 16, 24, 38};
    ModelGeometry g;
    g.n_embd = 2048;

    check(Dflash2Drafter::choose_tap_rows(dc, 1, 0) == 512, "single session auto tap rows follows c.window=512");
    check(Dflash2Drafter::choose_tap_rows(dc, 2, 0) == Dflash2Drafter::kTapRows, "multi-session keeps 2048 tap rows");
    check(Dflash2Drafter::choose_tap_rows(dc, 1, 1000) == 1024, "explicit tap_rows rounds up to multiple of 64");

    const uint64_t b2048 = Dflash2Drafter::plan_bytes(dc, g, 1, 150ull << 20, 500ull << 20, 2048);
    const uint64_t b512 = Dflash2Drafter::plan_bytes(dc, g, 1, 150ull << 20, 500ull << 20, 0);
    const uint64_t saved_mib = (b2048 - b512) >> 20;
    std::printf("INFO   dflash2 plan_bytes 2048->512 saves %llu MiB\n", (unsigned long long) saved_mib);
    check(b2048 > b512 && saved_mib >= 140, "dynamic tap_rows saves >= 140 MiB VRAM on single session");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
