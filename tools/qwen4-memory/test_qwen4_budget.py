#!/usr/bin/env python3
"""Hermetic: the size model against the published pack, the engine terms against mlx-serve's own
arithmetic, and the budget verdicts. Run: pypy3 test_qwen4_budget.py (or python3)."""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen4_budget as qb  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "qwen4-35b-a3b-4bit.config.json")))
# mlx-community/Qwen4-35B-A3B-4bit: the seven shards' sizes and the index's metadata.total_size.
SHARDS = [4_840_536_296, 5_040_107_375, 5_309_039_490, 5_269_865_294, 5_266_925_558, 5_360_164_735, 1_068_319_037]
TOTAL_SIZE = 32_154_633_936


class PackModel(unittest.TestCase):
    def test_the_model_reproduces_the_published_pack(self):
        # The files add their safetensors JSON headers to the tensor bytes total_size counts.
        self.assertTrue(0 < sum(SHARDS) - TOTAL_SIZE < len(SHARDS) * 64 * 1024)
        modelled = qb.pack_total(qb.pack_components(CFG))
        self.assertLess(abs(modelled - TOTAL_SIZE) / TOTAL_SIZE, 0.0005)

    def test_experts_and_the_ple_table_are_nine_tenths_of_it(self):
        c = qb.pack_components(CFG)
        self.assertEqual(c["expert_bytes"], 1_769_472)
        self.assertEqual(c["routed_experts"], 40 * 256 * 1_769_472)
        self.assertGreater((c["routed_experts"] + c["ple_table"]) / qb.pack_total(c), 0.9)

    def test_a_bf16_vision_tower_would_not_match(self):
        c = qb.pack_components(CFG)
        bf16_tower = qb.pack_total(c) + c["vision"]  # roughly doubles the tower
        self.assertGreater(abs(bf16_tower - TOTAL_SIZE) / TOTAL_SIZE, 0.01)


class EngineTerms(unittest.TestCase):
    def test_per_slot_terms_equal_mlx_serves_arithmetic(self):
        # Printed by mlx-serve's bill for this config (README.md, "Re-deriving the engine numbers").
        self.assertEqual(qb.engine_state(CFG), {
            "kv_per_token": 20_480, "qsa_per_token": 1_920, "qsa_ring": 81_920, "gdn_state": 64_389_120})

    def test_load_requirement_is_the_preflight_formula(self):
        self.assertEqual(qb.load_requirement(20_200_000_000), 23_798_741_824)
        self.assertEqual(qb.load_requirement(3_100_000_000), 4_561_241_824)


class Verdicts(unittest.TestCase):
    def test_upstream_copies_every_expert_and_is_refused_at_load(self):
        b = qb.budget(CFG, "upstream")
        self.assertGreater(b["weights"], 20e9)
        self.assertTrue(qb.verdict(b).startswith("refused at load"))

    def test_the_streamed_plan_fits_the_app_budget_at_8k(self):
        b = qb.budget(CFG, "streamed", ctx=8192, rows=21)
        self.assertEqual(qb.verdict(b), "fits")
        self.assertLess(b["prefill_peak"], qb.APP_MODEL_BUDGET)

    def test_the_stream_on_default_of_a_quarter_of_the_experts_is_refused(self):
        self.assertTrue(qb.verdict(qb.budget(CFG, "streamed", rows=64)).startswith("refused at load"))

    def test_8bit_dense_or_32k_context_pass_the_app_budget(self):
        for kw in ({"dense_bits": 8}, {"ctx": 32768}):
            self.assertEqual(qb.verdict(qb.budget(CFG, "streamed", **kw)),
                             "fits the process cap, over the app's 5.5 GB model budget", kw)

    def test_last_row_logits_saves_the_chunks_vocab_projection(self):
        a = qb.budget(CFG, "streamed")
        b = qb.budget(CFG, "streamed", last_row_logits=True)
        self.assertEqual(a["prefill_peak"] - b["prefill_peak"], 512 * 248_320 * 2)

    def test_an_mtp_head_left_loaded_costs_its_unstreamed_experts(self):
        a = qb.budget(CFG, "streamed")
        b = qb.budget(CFG, "streamed", mtp=True)
        self.assertGreater(b["weights"] - a["weights"], 0.45e9)


if __name__ == "__main__":
    unittest.main(verbosity=1)
