"""Unit tests for the megatron-kl0 0.2.0 public API, KL0Engine boundary, graph layout, and audit contracts."""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

import megatron_kl0
from megatron_kl0 import (
    InstallReport,
    KL0Config,
    KL0Engine,
    PatchRegistry,
    RolloutRequest,
    RuntimeContext,
    make_request_seed,
    reset_cpu_sync_group,
)
from megatron_kl0.integrations.glm5 import graph_layout


def _make_dummy_ctx(model: object | None = None, *, rank: int = 0, run_dir: Path | None = None) -> RuntimeContext:
    return RuntimeContext(
        rank=rank,
        local_rank=rank,
        world_size=1,
        run_dir=run_dir if run_dir is not None else Path("/tmp/megatron_kl0_engine_test"),
        args=None,
        models=[model] if model is not None else [],
        model=model,
        optimizer=None,
        scheduler=None,
        model_config=None,
        sm=None,
        data_iterator_cls=None,
        get_tokenizer=None,
        dsa_bwd_calls=[],
        dsa_bwd_kernel=None,
        _hash_stage=None,
    )


class _DummyModel:
    def __init__(self, training: bool = True) -> None:
        self.training = training
        self.train_calls: list[bool] = []

    def eval(self) -> "_DummyModel":
        self.training = False
        return self

    def train(self, mode: bool = True) -> "_DummyModel":
        self.training = bool(mode)
        self.train_calls.append(bool(mode))
        return self


class TestPublicContractAndImports(unittest.TestCase):
    def test_version_and_top_level_exports_zero_third_party_deps(self):
        self.assertEqual(megatron_kl0.__version__, "0.2.0")
        src_dir = Path(__file__).resolve().parent.parent / "src"
        script = (
            f"import sys\n"
            f"sys.path.insert(0, {str(src_dir)!r})\n"
            "for blocked in ('torch', 'triton', 'fla', 'megatron', 'slime', 'slime_plugins', "
            "'slime_kl0', 'blake3', 'numpy', 'safetensors'):\n"
            "    sys.modules[blocked] = None\n"
            "from megatron_kl0 import (\n"
            "    KL0Config, RuntimeContext, KL0Engine, RolloutRequest,\n"
            "    make_request_seed, reset_cpu_sync_group, __version__,\n"
            ")\n"
            "assert __version__ == '0.2.0'\n"
            "req = RolloutRequest(request_id=0, prompt=(1, 2), max_new_tokens=4, seed=make_request_seed(7, 0, 0))\n"
            "assert req.max_new_tokens == 4\n"
            "reset_cpu_sync_group()\n"
            "print('PURE_CPU_IMPORT_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("PURE_CPU_IMPORT_OK", proc.stdout)

    def test_no_reverse_dependency_on_slime_kl0(self):
        src_root = Path(__file__).resolve().parent.parent / "src" / "megatron_kl0"
        offenders = []
        for path in sorted(src_root.rglob("*.py")):
            if "slime_kl0" in path.read_text():
                offenders.append(str(path.relative_to(src_root)))
        self.assertEqual(offenders, [], f"Forbidden reverse reference to slime_kl0 in: {offenders}")


class TestKL0EngineLifecycle(unittest.TestCase):
    def test_init_has_no_side_effects_and_open_close_are_lifecycle_safe(self):
        model = _DummyModel(training=True)
        ctx = _make_dummy_ctx(model, rank=2, run_dir=Path("/tmp/kl0_eng_run"))
        cfg = KL0Config(rollout_backend="piecewise_graph")

        with patch("megatron_kl0.engine.install_kl0") as mock_install:
            engine = KL0Engine(ctx, cfg)
            mock_install.assert_not_called()
            self.assertFalse(engine.is_open)
            self.assertIsNone(engine.report)

            # close() before open() is an idempotent no-op.
            engine.close()
            engine.close()

            # generate / generate_continuous fail closed before open().
            with self.assertRaisesRegex(RuntimeError, "not open"):
                engine.generate([[1, 2]], 4, 42)
            req = RolloutRequest(request_id=0, prompt=(1, 2), max_new_tokens=4, seed=42)
            with self.assertRaisesRegex(RuntimeError, "not open"):
                engine.generate_continuous([req], slot_capacity=1)

        uninstall_calls = []

        def _make_report():
            reg = PatchRegistry()
            reg.record_callback("stub", lambda: uninstall_calls.append("uninstalled"))
            return InstallReport({"rollout_backend": "piecewise_graph"}, registry=reg)

        fake_report = _make_report()
        with patch("megatron_kl0.engine.install_kl0", side_effect=[fake_report, _make_report()]) as mock_install:
            opened = engine.open()
            self.assertIs(opened, fake_report)
            self.assertTrue(engine.is_open)
            self.assertIs(engine.report, fake_report)
            mock_install.assert_called_once_with(
                model,
                cfg,
                kda_cache_dir=Path("/tmp/kl0_eng_run/kda2"),
                pin_config_dir=None,
            )

            # Double open fails closed instead of double-patching.
            with self.assertRaisesRegex(RuntimeError, "already open"):
                engine.open()

            # Idempotent close uninstalls exactly once.
            engine.close()
            engine.close()
            self.assertFalse(engine.is_open)
            self.assertIsNone(engine.report)
            self.assertEqual(uninstall_calls, ["uninstalled"])

            # Re-open works cleanly via context manager.
            with engine as entered:
                self.assertIs(entered, engine)
                self.assertTrue(engine.is_open)
            self.assertFalse(engine.is_open)
            self.assertEqual(len(uninstall_calls), 2)

    def test_external_report_uninstall_blocks_generate_and_failed_close_keeps_handle(self):
        model = _DummyModel(training=True)
        ctx = _make_dummy_ctx(model)
        cfg = KL0Config(rollout_backend="piecewise_graph")
        engine = KL0Engine(ctx, cfg)
        req = RolloutRequest(request_id=0, prompt=(1, 2), max_new_tokens=4, seed=7)

        # Case 1: caller uninstalls returned InstallReport directly -> engine must treat itself as closed.
        reg1 = PatchRegistry()
        restored1 = []
        reg1.record_callback("site1", lambda: restored1.append("site1"))
        report1 = InstallReport({"rollout_backend": "piecewise_graph"}, registry=reg1)

        with patch("megatron_kl0.engine.install_kl0", return_value=report1):
            returned = engine.open()
            self.assertIs(returned, report1)
            self.assertTrue(engine.is_open)
            returned.uninstall()
            self.assertTrue(returned.uninstalled)
            self.assertFalse(engine.is_open)
            self.assertIsNone(engine.report)

            with self.assertRaisesRegex(RuntimeError, "not open"):
                engine.generate([[1, 2]], 4, 7)
            with self.assertRaisesRegex(RuntimeError, "not open"):
                engine.generate_continuous([req], slot_capacity=1)

            # close() after external uninstall is an idempotent no-op.
            engine.close()
            self.assertEqual(restored1, ["site1"])

        # Case 2: failure inside report.uninstall() must NOT drop handle before uninstall succeeds.
        reg2 = PatchRegistry()
        events2 = []

        def _flaky_restore():
            events2.append("flaky")
            if len(events2) == 1:
                raise RuntimeError("transient uninstall failure")

        reg2.record_callback("base_site", lambda: events2.append("base_site"))
        reg2.record_callback("flaky_site", _flaky_restore)
        report2 = InstallReport({"rollout_backend": "piecewise_graph"}, registry=reg2)

        with patch("megatron_kl0.engine.install_kl0", return_value=report2):
            engine.open()
            with self.assertRaisesRegex(RuntimeError, "transient uninstall failure"):
                engine.close()
            # Handle retained because uninstall did not complete.
            self.assertTrue(engine.is_open)
            self.assertIs(engine.report, report2)
            self.assertFalse(report2.uninstalled)

            # Retry drains remaining rollback entries and releases handle cleanly.
            engine.close()
            self.assertTrue(report2.uninstalled)
            self.assertFalse(engine.is_open)
            self.assertIsNone(engine.report)
            self.assertEqual(events2, ["flaky", "base_site"])
            # Subsequent close is a no-op.
            engine.close()
            self.assertEqual(events2, ["flaky", "base_site"])

    def test_generate_and_generate_continuous_dispatch_and_preserve_training_state(self):
        for initial_training in (True, False):
            with self.subTest(initial_training=initial_training):
                model = _DummyModel(training=initial_training)
                ctx = _make_dummy_ctx(model)
                cfg = KL0Config(rollout_backend="batched_eager")
                engine = KL0Engine(ctx, cfg)
                fake_report = InstallReport({"rollout_backend": "batched_eager"})

                def _fake_run_rollout(c, conf, backend, prompts, max_new, seed, **kw):
                    c.model.eval()
                    return ("fixed_result", backend, prompts, max_new, seed)

                def _fake_rollout_cont(c, conf, backend, reqs, *, slot_capacity, per_request_rng, **kw):
                    c.model.eval()
                    return ("cont_result", backend, list(reqs), slot_capacity, per_request_rng)

                req = RolloutRequest(request_id=0, prompt=(10, 20), max_new_tokens=8, seed=123)
                with patch("megatron_kl0.engine.install_kl0", return_value=fake_report), patch(
                    "megatron_kl0.engine.run_rollout", side_effect=_fake_run_rollout
                ), patch("megatron_kl0.engine.rollout_continuous", side_effect=_fake_rollout_cont):
                    with engine:
                        out = engine.generate([[1, 2, 3]], 16, 99)
                        self.assertEqual(out, ("fixed_result", "batched_eager", [[1, 2, 3]], 16, 99))
                        self.assertEqual(model.training, initial_training)

                        out_c = engine.generate_continuous([req], slot_capacity=2)
                        self.assertEqual(out_c, ("cont_result", "batched_eager", [req], 2, True))
                        self.assertEqual(model.training, initial_training)

                        out_c2 = engine.generate_continuous([req], slot_capacity=4, per_request_rng=False)
                        self.assertEqual(out_c2[3:], (4, False))
                        self.assertEqual(model.training, initial_training)

    def test_generate_restores_training_state_on_exception_and_rejects_model_swap(self):
        model = _DummyModel(training=True)
        ctx = _make_dummy_ctx(model)
        cfg = KL0Config(rollout_backend="piecewise_graph")
        engine = KL0Engine(ctx, cfg)
        fake_report = InstallReport({"rollout_backend": "piecewise_graph"})

        def _failing_rollout(c, *args, **kw):
            c.model.eval()
            raise RuntimeError("boom")

        req = RolloutRequest(request_id=0, prompt=(1, 2), max_new_tokens=4, seed=7)
        with patch("megatron_kl0.engine.install_kl0", return_value=fake_report), patch(
            "megatron_kl0.engine.run_rollout", side_effect=_failing_rollout
        ), patch("megatron_kl0.engine.rollout_continuous", side_effect=_failing_rollout):
            with engine:
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    engine.generate([[1, 2]], 4, 7)
                self.assertTrue(model.training)

                with self.assertRaisesRegex(RuntimeError, "boom"):
                    engine.generate_continuous([req], slot_capacity=1)
                self.assertTrue(model.training)

                ctx.model = _DummyModel(training=True)
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    engine.generate([[1, 2]], 4, 7)


class TestGraphLayoutValidation(unittest.TestCase):
    def setUp(self):
        self.attn = types.SimpleNamespace(
            KimiDeltaAttention=type("KDA", (), {}),
            NopeDSAttention=type("DSA", (), {}),
        )
        self.layers = [
            types.SimpleNamespace(self_attention=self.attn.KimiDeltaAttention(), mlp=object())
            for _ in range(3)
        ]
        self.layers.append(
            types.SimpleNamespace(
                self_attention=self.attn.NopeDSAttention(),
                mlp=types.SimpleNamespace(router=object()),
            )
        )

    def test_supported_layout(self):
        self.assertEqual(graph_layout(self.layers, self.attn), (True, True, True, False))

    def test_incompatible_layouts_fail_before_capture(self):
        for bad_layers in (self.layers[:3], self.layers[::-1], self.layers * 2):
            with self.assertRaises(ValueError):
                graph_layout(bad_layers, self.attn)
        self.layers[2].mlp = self.layers[3].mlp
        with self.assertRaisesRegex(ValueError, "MoE"):
            graph_layout(self.layers, self.attn)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class TestHardenedTensorAudit(unittest.TestCase):
    def test_compare_logprobs_signed_zero_and_non_contiguous(self):
        import torch

        from megatron_kl0.audit.kl0 import bits_diff, compare_logits, compare_logprobs

        x = torch.tensor([-0.0, -1.0, -2.5], dtype=torch.float32)
        y = torch.tensor([0.0, -1.0, -2.5], dtype=torch.float32)
        res = compare_logprobs(x, y)
        self.assertEqual(res["bit_diffs"], 1)
        self.assertEqual(res["total_positions"], 3)
        self.assertEqual(res["max_abs_lp_diff"], 0.0)

        # Non-contiguous transposed logits must work cleanly and compute exact FP64 KL.
        logits = torch.tensor([[0.0, -1.0], [2.0, -3.0]], dtype=torch.float32).t()
        self.assertFalse(logits.is_contiguous())
        same = compare_logits(logits, logits)
        self.assertEqual(same["logit_mismatches"], 0)
        self.assertEqual(same["kl_per_position"], [0.0, 0.0])

        shifted = logits.clone()
        shifted[0, 1] += 1.0
        diff = compare_logits(logits, shifted)
        self.assertEqual(diff["logit_mismatches"], 1)
        self.assertGreater(diff["kl_per_position"][0], 0.0)

        with self.assertRaises(ValueError):
            bits_diff(torch.zeros(2, dtype=torch.float32), torch.zeros(2, dtype=torch.bfloat16))
        for bad in (
            torch.empty(0, dtype=torch.float32),
            torch.tensor([float("inf")], dtype=torch.float32),
            torch.zeros(2, dtype=torch.bfloat16),
        ):
            with self.assertRaises(ValueError):
                compare_logprobs(bad, bad)
            with self.assertRaises(ValueError):
                compare_logits(bad.reshape(-1, 1) if bad.numel() else bad.reshape(0, 1), bad.reshape(-1, 1) if bad.numel() else bad.reshape(0, 1))
        with self.assertRaises(ValueError):
            compare_logits(torch.zeros(2, dtype=torch.float32), torch.zeros(2, dtype=torch.float32))


if __name__ == "__main__":
    unittest.main()
