#include "basalt/models/qwen4exp/load/vram_budget.hpp"
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include <cstdio>

using namespace basalt::models::qwen4exp::load;
using basalt::core::Dflash2Config;
using basalt::core::Dflash2Drafter;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    check(verify_window_reserve_mib(false, false, 1) == 48, "single GPU solo reserve is 48 MiB");
    check(verify_window_reserve_mib(false, false, 4) == 64, "single GPU batch reserve is 64 MiB");
    check(verify_window_reserve_mib(true, false, 1) == 96, "multi GPU reserve remains 96 MiB");
    check(verify_window_reserve_mib(false, true, 1) == 96, "peer GPU reserve remains 96 MiB");

    const uint64_t GiB = 1ull << 30;
    check(estimate_ram_pin_cap_bytes(16 * GiB, 6 * GiB, 2 * GiB, 0) == 4 * GiB,
          "pin cap clamps outside bytes by available minus reserve");
    check(estimate_ram_pin_cap_bytes(16 * GiB, 12 * GiB, 2 * GiB, 3 * GiB) == 3 * GiB,
          "pin cap honors explicit resident budget");
    check(estimate_ram_pin_cap_bytes(2 * GiB, 12 * GiB, 2 * GiB, 0) == 2 * GiB,
          "pin cap does not exceed outside bytes");
    check(estimate_ram_pin_cap_bytes(4 * GiB, 1 * GiB, 2 * GiB, 0) == 0,
          "pin cap floors at zero when reserve exceeds available");

    const int64_t res = compute_pin_mapping_reserve_bytes(16 * GiB, 4 * GiB, (double) (32ull << 20), GiB);
    check(res == (int64_t) (128ull << 20), "mapping reserve scales only with capped pinned RAM bytes");
    check(compute_pin_mapping_reserve_bytes(16 * GiB, 4 * GiB, 0.0, GiB) == 0,
          "zero per-GiB overhead needs zero reserve");

    Dflash2Config c;
    c.layers = 5;
    c.block = 4;
    c.window = 2048;
    check(Dflash2Drafter::choose_tap_rows(c, 1, 0) == 512,
          "auto tap rows caps Qwen4 c.window=2048 at 512");
    check(Dflash2Drafter::choose_tap_rows(c, 1, 2048) == 2048,
          "explicit override=2048 selects 2048 tap rows");
    check(Dflash2Drafter::choose_tap_rows(c, 1, 16) == 64,
          "tiny override clamps up to safe minimum rows");
    check(Dflash2Drafter::choose_tap_rows(c, 1, 9999) == Dflash2Drafter::kTapRows,
          "oversized override clamps to kTapRows");

    Dflash2Config c_big;
    c_big.layers = 12;
    c_big.block = 8;
    c_big.window = 2048;
    check(Dflash2Drafter::choose_tap_rows(c_big, 1, 0) == 512,
          "larger layers*block <= 512 auto still caps at 512");

    c_big.layers = 16;
    c_big.block = 40;
    check(Dflash2Drafter::choose_tap_rows(c_big, 1, 0) == 640,
          "min_rows exceeds 512 raises auto choice cleanly");

    std::printf("vram_budget_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
