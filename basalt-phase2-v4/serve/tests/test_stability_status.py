"""Tests for P2 stability INFO parsing and /v1/status stability block."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import info_facts  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STABILITY_KEYS = (
    "expert_slots",
    "expert_slots_floor",
    "kv_cells",
    "swaps_250",
    "adapt_frozen",
    "stall_count",
    "ram_free_mib",
    "vram_free_mib",
    "dxgi_local_used_mib",
    "dxgi_local_budget_mib",
    "degrade_level",
    "spec_cap",
    "ram_tier_mib",
    "ram_topup_experts",
    "ssd_prefetch_k",
    "ssd_budget",
    "ssd_drop_pct_x10",
    "staging_ms_x10",
    "kv_soft_breaches",
)


class StabilityStatusTests(unittest.TestCase):
    def test_info_facts_parses_stability_integers(self):
        line = (
            "INFO expert_slots=1900 expert_slots_floor=1900 kv_cells=65536 "
            "swaps_250=120 adapt_frozen=1 stall_count=2 ram_free_mib=2600 "
            "vram_free_mib=320 dxgi_local_used_mib=6900 dxgi_local_budget_mib=7200 "
            "degrade_level=1 spec_cap=2 ram_tier_mib=3072 ram_topup_experts=256 "
            "ssd_prefetch_k=8 ssd_budget=5 ssd_drop_pct_x10=42 staging_ms_x10=38 kv_soft_breaches=1\n"
        )
        parsed = info_facts(line)
        for key in STABILITY_KEYS:
            self.assertIsInstance(parsed[key], int)
        self.assertEqual(parsed["expert_slots"], 1900)
        self.assertEqual(parsed["adapt_frozen"], 1)
        self.assertEqual(parsed["dxgi_local_used_mib"], 6900)
        self.assertEqual(parsed["spec_cap"], 2)

    def test_v1_status_exposes_stability_dict_and_defaults_none(self):
        tok = ByteTokenizer()
        tmpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        eng = MockEngine(tok, "ok", max_context=4096)
        svc = Service(eng, tok, tmpl)

        empty_status = svc.v1_status()
        self.assertIn("stability", empty_status)
        for key in STABILITY_KEYS:
            self.assertIsNone(empty_status["stability"][key])

        eng.info = {
            "expert_slots": 1920,
            "expert_slots_floor": 1900,
            "kv_cells": 32768,
            "swaps_250": 512,
            "adapt_frozen": 0,
            "stall_count": 0,
            "ram_free_mib": 3400,
            "vram_free_mib": 410,
            "dxgi_local_used_mib": 6500,
            "dxgi_local_budget_mib": 7200,
            "degrade_level": 0,
            "spec_cap": 4,
            "ram_tier_mib": 3072,
            "ram_topup_experts": 256,
            "ssd_prefetch_k": 8,
            "ssd_budget": 5,
            "ssd_drop_pct_x10": 42,
            "staging_ms_x10": 38,
            "kv_soft_breaches": 1,
        }
        status = svc.v1_status()
        for key in STABILITY_KEYS:
            self.assertEqual(status["stability"][key], eng.info[key])


if __name__ == "__main__":
    unittest.main()
