"""Pure-Python tests for KL0Config parsing, validation, and package syntax integrity."""
import ast
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from glm_kl0.config import KL0Config


class TestConfigAndIntegrity(unittest.TestCase):
    def test_defaults_valid(self):
        cfg = KL0Config().validate()
        self.assertEqual(cfg.dsa_backward, "persistent")
        self.assertEqual(cfg.train_moe_pad, "floor")
        self.assertEqual(cfg.rollout_moe_pad, "active")
        self.assertTrue(cfg.response_only_logprob)
        self.assertTrue(cfg.fast_mhc)
        self.assertTrue(cfg.fast_dsa)
        self.assertTrue(cfg.fast_moe_pad)
        self.assertTrue(cfg.piecewise_graph_decode)
        self.assertTrue(cfg.moe_mask_dummy)

    def test_env_overrides(self):
        env = {
            "DSA_BACKEND": "blocked",
            "TRAIN_PAD": "fixed",
            "MOE_PAD": "bucket",
            "EXPERT_ROWS": "4096",
            "RESP_ONLY_LP": "0",
            "CAUSAL_DIAG": "false",
            "P2_OPT": "0",
            "P2_GRAPH": "0",
            "FAST_MOE_PAD": "0",
            "MOE_MASK_DUMMY": "0",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = KL0Config.from_env()
        self.assertEqual(cfg.dsa_backward, "blocked")
        self.assertEqual(cfg.train_moe_pad, "fixed")
        self.assertEqual(cfg.rollout_moe_pad, "bucket")
        self.assertEqual(cfg.moe_capacity_rows, 4096)
        self.assertFalse(cfg.response_only_logprob)
        self.assertFalse(cfg.causal_kda)
        self.assertFalse(cfg.fast_mhc)
        self.assertFalse(cfg.fast_dsa)
        self.assertFalse(cfg.piecewise_graph_decode)
        self.assertFalse(cfg.fast_moe_pad)
        self.assertFalse(cfg.moe_mask_dummy)

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            KL0Config(dsa_backward="unknown").validate()
        with self.assertRaises(ValueError):
            KL0Config(train_moe_pad="bad").validate()
        with self.assertRaises(ValueError):
            KL0Config(cache_tile=0).validate()

    def test_all_python_sources_parse_cleanly(self):
        repo_root = Path(__file__).resolve().parent.parent
        py_files = list((repo_root / "src").rglob("*.py")) + list((repo_root / "tests").rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 20)
        for path in py_files:
            ast.parse(path.read_text(), filename=str(path))


if __name__ == "__main__":
    unittest.main()
