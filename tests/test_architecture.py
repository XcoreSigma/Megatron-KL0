"""Architecture regression tests: layer DAG, legacy single-identity shims, and shared paths."""
from __future__ import annotations

import ast
import importlib
from pathlib import Path
import runpy
import sys
import types
import unittest
from unittest.mock import patch

from glm_kl0.audit.kl0 import TrainingAuditObserver, merge_kl0_rep_stats
from glm_kl0.config import KL0Config
from glm_kl0.installer import install_dsa_backward
from glm_kl0.integrations.megatron import RuntimeContext, attach_dsa_bwd_observer
from glm_kl0.rollout.backends import RolloutResult, run_rollout

SRC_ROOT = Path(__file__).resolve().parent.parent / "src" / "glm_kl0"

# Canonical legacy-to-new single-identity module alias map.
LEGACY_ALIAS_PAIRS: tuple[tuple[str, str], ...] = (
    # ops -> kernels
    ("glm_kl0.ops.persistent_bwd", "glm_kl0.kernels.persistent_bwd"),
    ("glm_kl0.ops.persistent_dsa", "glm_kl0.kernels.persistent_dsa"),
    ("glm_kl0.ops.private_bwd", "glm_kl0.kernels.private_bwd"),
    ("glm_kl0.ops.blocked_dsa", "glm_kl0.kernels.blocked_dsa"),
    ("glm_kl0.ops.causal_kda", "glm_kl0.kernels.causal_kda"),
    ("glm_kl0.ops.fast_dsa", "glm_kl0.kernels.fast_dsa"),
    ("glm_kl0.ops.sparse_order", "glm_kl0.kernels.sparse_order"),
    # determinism moved modules -> kernels / training
    ("glm_kl0.determinism.fast_mhc", "glm_kl0.kernels.fast_mhc"),
    ("glm_kl0.determinism.det_logprob", "glm_kl0.kernels.det_logprob"),
    ("glm_kl0.determinism.resp_logprob", "glm_kl0.training.resp_logprob"),
    ("glm_kl0.determinism.sparse_output", "glm_kl0.training.sparse_output"),
    # cache -> rollout / rollout.cache
    ("glm_kl0.cache.dsa_cache", "glm_kl0.rollout.cache.dsa_cache"),
    ("glm_kl0.cache.dsa_pools", "glm_kl0.rollout.cache.dsa_pools"),
    ("glm_kl0.cache.compact_dsa", "glm_kl0.rollout.cache.compact_dsa"),
    ("glm_kl0.cache.kda_cache", "glm_kl0.rollout.cache.kda_cache"),
    ("glm_kl0.cache.batched_cache", "glm_kl0.rollout.cache.batched_cache"),
    ("glm_kl0.cache.batched_cache_v2", "glm_kl0.rollout.cache.batched_cache_v2"),
    ("glm_kl0.cache.graph_decode", "glm_kl0.rollout.graph_decode"),
    ("glm_kl0.cache.sampling", "glm_kl0.rollout.sampling"),
    # runtime -> training / rollout
    ("glm_kl0.runtime.dist_setup", "glm_kl0.training.runtime"),
    ("glm_kl0.runtime.trainer", "glm_kl0.training.trainer"),
    ("glm_kl0.runtime.flex_rollout", "glm_kl0.rollout.flex_rollout"),
    ("glm_kl0.runtime.online_grpo", "glm_kl0.training.online_grpo"),
    ("glm_kl0.runtime.checkpoint", "glm_kl0.training.checkpoint"),
    ("glm_kl0.runtime.prompts", "glm_kl0.training.prompts"),
)

PURE_PYTHON_ALIAS_PAIRS: tuple[tuple[str, str], ...] = (
    ("glm_kl0.ops.causal_kda", "glm_kl0.kernels.causal_kda"),
    ("glm_kl0.determinism.sparse_output", "glm_kl0.training.sparse_output"),
    ("glm_kl0.runtime.dist_setup", "glm_kl0.training.runtime"),
    ("glm_kl0.runtime.online_grpo", "glm_kl0.training.online_grpo"),
    ("glm_kl0.runtime.checkpoint", "glm_kl0.training.checkpoint"),
    ("glm_kl0.runtime.prompts", "glm_kl0.training.prompts"),
)

LEGACY_SHIM_FILES: set[str] = {
    legacy.removeprefix("glm_kl0.").replace(".", "/") + ".py" for legacy, _ in LEGACY_ALIAS_PAIRS
} | {
    "ops/__init__.py",
    "cache/__init__.py",
    "runtime/__init__.py",
}

ALLOWED_LAYER_DEPS: dict[str, set[str]] = {
    "config": {"config"},
    "patch_registry": {"patch_registry"},
    "audit": {"config", "audit"},
    "integrations": {"config", "audit", "integrations"},
    "kernels": {"config", "audit", "integrations", "kernels"},
    "determinism": {"config", "audit", "integrations", "kernels", "determinism"},
    "rollout": {"config", "audit", "integrations", "kernels", "determinism", "rollout"},
    "training": {"config", "audit", "integrations", "kernels", "determinism", "rollout", "training"},
    "installer": {
        "config",
        "patch_registry",
        "audit",
        "integrations",
        "kernels",
        "determinism",
        "rollout",
        "training",
        "installer",
    },
    "bench": {
        "config",
        "patch_registry",
        "audit",
        "integrations",
        "kernels",
        "determinism",
        "rollout",
        "training",
        "installer",
        "bench",
    },
    "__init__": {"config", "installer", "patch_registry"},
}

LEGACY_PACKAGES = {"ops", "cache", "runtime"}


def _module_layer(rel_path: str) -> str:
    parts = rel_path.split("/")
    if len(parts) == 1:
        return parts[0].removesuffix(".py")
    return parts[0]


def _extract_glm_kl0_imports(path: Path) -> list[tuple[str, str]]:
    """Return list of (target_layer, full_module_path) imported from glm_kl0.*."""
    tree = ast.parse(path.read_text(), filename=str(path))
    found: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "glm_kl0":
                    found.append(("__init__", "glm_kl0"))
                elif alias.name.startswith("glm_kl0."):
                    sub = alias.name.split(".")[1]
                    found.append((sub, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "glm_kl0":
                for alias in node.names:
                    found.append((alias.name, f"glm_kl0.{alias.name}"))
            elif node.module.startswith("glm_kl0."):
                sub = node.module.split(".")[1]
                found.append((sub, node.module))
    return found


class TestArchitectureBoundaries(unittest.TestCase):
    def test_acyclic_layer_dependency_direction(self):
        violations = []
        for path in sorted(SRC_ROOT.rglob("*.py")):
            rel = path.relative_to(SRC_ROOT).as_posix()
            if rel in LEGACY_SHIM_FILES:
                continue
            layer = _module_layer(rel)
            self.assertIn(layer, ALLOWED_LAYER_DEPS, f"Unregistered layer {layer!r} for {rel}")
            allowed = set(ALLOWED_LAYER_DEPS[layer])
            # Entrypoint training/trainer.py may dispatch to bench.timing when BENCH=1.
            if rel == "training/trainer.py":
                allowed.update({"installer", "bench"})
            for target_layer, full_mod in _extract_glm_kl0_imports(path):
                if target_layer in LEGACY_PACKAGES:
                    violations.append(f"{rel} imports legacy package {full_mod}")
                elif target_layer not in allowed:
                    violations.append(f"{rel} (layer={layer}) illegally imports {full_mod} (layer={target_layer})")
        self.assertEqual(violations, [], "Layer dependency violations:\n" + "\n".join(violations))

    def test_top_level_init_is_thin_facade(self):
        init_src = (SRC_ROOT / "__init__.py").read_text()
        tree = ast.parse(init_src)
        top_defs = [
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        self.assertEqual(top_defs, [], f"__init__.py should be a thin facade, found defs: {top_defs}")

    def test_legacy_shims_are_pure_single_identity_aliases(self):
        for legacy, canonical in LEGACY_ALIAS_PAIRS:
            rel = legacy.removeprefix("glm_kl0.").replace(".", "/") + ".py"
            src = (SRC_ROOT / rel).read_text()
            self.assertIn("sys.modules[__name__] = _target", src, f"{rel} missing single-identity sys.modules binding")
            self.assertIn(canonical.rsplit(".", 1)[-1], src, f"{rel} does not reference {canonical}")


class TestLegacySingleIdentity(unittest.TestCase):
    def test_pure_python_legacy_aliases_share_exact_module_object(self):
        for legacy_name, canonical_name in PURE_PYTHON_ALIAS_PAIRS:
            legacy_mod = importlib.import_module(legacy_name)
            canonical_mod = importlib.import_module(canonical_name)
            self.assertIs(legacy_mod, canonical_mod, f"{legacy_name} is not identical to {canonical_name}")
            self.assertIs(sys.modules[legacy_name], sys.modules[canonical_name])
            # Mutating module state via one name must be immediately visible via the other.
            marker = f"_test_identity_marker_{legacy_name.replace('.', '_')}"
            setattr(legacy_mod, marker, 12345)
            try:
                self.assertEqual(getattr(canonical_mod, marker), 12345)
            finally:
                delattr(legacy_mod, marker)

    def test_all_legacy_aliases_identity_when_runtime_deps_available(self):
        try:
            import torch  # noqa: F401
            import triton  # noqa: F401
            import tilelang  # noqa: F401
            import slime_plugins  # noqa: F401
        except ImportError:
            self.skipTest("Requires GPU container deps (torch, triton, tilelang, slime_plugins)")

        for legacy_name, canonical_name in LEGACY_ALIAS_PAIRS:
            legacy_mod = importlib.import_module(legacy_name)
            canonical_mod = importlib.import_module(canonical_name)
            self.assertIs(legacy_mod, canonical_mod, f"{legacy_name} is not identical to {canonical_name}")
            self.assertIs(sys.modules[legacy_name], sys.modules[canonical_name])

    def test_legacy_runtime_trainer_main_entrypoint(self):
        called = []
        fake_trainer = types.ModuleType("glm_kl0.training.trainer")
        fake_trainer.main = lambda: called.append("main_called")

        import glm_kl0.training as train_pkg

        saved_runtime_trainer = sys.modules.pop("glm_kl0.runtime.trainer", None)
        try:
            with patch.dict(sys.modules, {"glm_kl0.training.trainer": fake_trainer}):
                with patch.object(train_pkg, "trainer", fake_trainer, create=True):
                    runpy.run_module("glm_kl0.runtime.trainer", run_name="__main__")
        finally:
            if saved_runtime_trainer is not None:
                sys.modules["glm_kl0.runtime.trainer"] = saved_runtime_trainer
            else:
                sys.modules.pop("glm_kl0.runtime.trainer", None)
        self.assertEqual(called, ["main_called"])


class TestSharedExecutionPaths(unittest.TestCase):
    def test_training_audit_observer_and_rep_merge(self):
        class _FakeTensor:
            def __init__(self, vals):
                self.vals = list(vals)

            def detach(self):
                return self

            def float(self):
                return self

            def clone(self):
                return _FakeTensor(self.vals)

            def flatten(self):
                return self

        orig_calls = []

        def _orig_get_lp(logits, **kw):
            orig_calls.append((logits, kw))
            return None, {"log_probs": [_FakeTensor([1.0, 2.0])]}

        loss_mod = types.SimpleNamespace(get_log_probs_and_entropy=_orig_get_lp)
        step_calls = []
        opt = types.SimpleNamespace(step=lambda *a, **kw: step_calls.append("step"))
        param = types.SimpleNamespace(requires_grad=True, main_grad="g0")
        model = types.SimpleNamespace(named_parameters=lambda: [("w", param)])

        obs = TrainingAuditObserver(
            loss_mod,
            optimizer=opt,
            model=model,
            snapshot_fn=lambda pairs: {k: str(v) for k, v in pairs},
            extract_logit_rows=lambda logits, kw: _FakeTensor([logits]),
            capture_grads=True,
            capturing=True,
        )
        with obs:
            self.assertIsNot(loss_mod.get_log_probs_and_entropy, _orig_get_lp)
            loss_mod.get_log_probs_and_entropy(99, total_lengths=[10], response_lengths=[2])
            opt.step()
            self.assertEqual(len(obs.logprobs), 1)
            self.assertEqual(obs.logprobs[0].vals, [1.0, 2.0])
            self.assertEqual(obs.logit_rows[0].vals, [99])
            self.assertEqual(obs.grad_snapshot, {"w": "g0"})

            obs.reset()
            obs.set_capturing(False)
            loss_mod.get_log_probs_and_entropy(100)
            self.assertEqual(obs.logprobs, [])
            self.assertEqual(obs.logit_rows, [])

        # Uninstall restores both hooks cleanly.
        self.assertIs(loss_mod.get_log_probs_and_entropy, _orig_get_lp)
        self.assertEqual(len(step_calls), 1)

        acc = merge_kl0_rep_stats(None, {"bit_diffs": 0, "total_positions": 100, "max_abs_lp_diff": 0.0}, 0)
        acc = merge_kl0_rep_stats(acc, {"bit_diffs": 2, "total_positions": 100, "max_abs_lp_diff": 1e-4}, 1)
        self.assertEqual(acc["bit_diffs"], 2)
        self.assertEqual(acc["total_positions"], 200)
        self.assertAlmostEqual(acc["max_abs_lp_diff"], 1e-4)
        self.assertEqual(acc["checked_reps"], [0, 1])

    def test_rollout_backends_dispatch(self):
        cfg = KL0Config.preset("p2")
        fake_ctx = RuntimeContext(
            rank=0,
            local_rank=0,
            world_size=1,
            run_dir=Path("/tmp/glm_kl0_arch_test"),
            args=None,
            models=[],
            model=None,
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
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(synchronize=lambda: None)

        batched_calls = []
        seq_calls = []

        def _fake_batched(ctx, c, backend, prompts, resp_len, seed_base, **kw):
            batched_calls.append((backend, len(prompts), resp_len, seed_base))
            return ["s"], ["lp"], 1.5, 2.5

        def _fake_seq(ctx, c, prompts, resp_len, seed_base, **kw):
            seq_calls.append((len(prompts), resp_len, seed_base))
            return ["s2"], ["lp2"], 3.0, 4.0

        with patch.dict(sys.modules, {"torch": fake_torch}):
            with patch("glm_kl0.rollout.backends.rollout_batched", side_effect=_fake_batched), patch(
                "glm_kl0.rollout.backends.rollout_sequential", side_effect=_fake_seq
            ):
                r1 = run_rollout(fake_ctx, cfg, "piecewise_graph", [[1, 2]], 16, 42)
                self.assertIsInstance(r1, RolloutResult)
                self.assertEqual(r1.prefill_ms, 1.5)
                self.assertEqual(r1.decode_ms, 2.5)

                r2 = run_rollout(fake_ctx, cfg, "batched_eager", [[1, 2], [3, 4]], 16, 43)
                self.assertEqual(r2.seqs, ["s"])

                r3 = run_rollout(fake_ctx, cfg, "seq", [[1, 2]], 8, 44)
                self.assertEqual(r3.prefill_ms, 3.0)
                self.assertEqual(r3.decode_ms, 4.0)

                with self.assertRaises(ValueError):
                    run_rollout(fake_ctx, cfg, "invalid_backend", [[1, 2]], 8, 45)

        self.assertEqual(batched_calls, [("piecewise_graph", 1, 16, 42), ("batched_eager", 2, 16, 43)])
        self.assertEqual(seq_calls, [(1, 8, 44)])

    def test_install_dsa_backward_preserves_observer(self):
        recorded = []

        def native_fn(q, *a, **kw):
            recorded.append(("native", q.shape[0]))
            return "native"

        def fake_blocked(q, *a, **kw):
            recorded.append(("blocked", q.shape[0]))
            return "blocked"

        slime_plugins = types.ModuleType("slime_plugins")
        slime_models = types.ModuleType("slime_plugins.models")
        glm5_pkg = types.ModuleType("slime_plugins.models.glm5")
        glm5_ops = types.ModuleType("slime_plugins.models.glm5.ops")
        sparse_mla = types.ModuleType("slime_plugins.models.glm5.ops.sparse_mla")
        sparse_mla.sparse_mla_bwd = native_fn
        glm5_ops.sparse_mla = sparse_mla
        glm5_pkg.ops = glm5_ops
        slime_models.glm5 = glm5_pkg
        slime_plugins.models = slime_models

        fake_blocked_mod = types.ModuleType("glm_kl0.kernels.blocked_dsa")
        fake_blocked_mod.blocked = fake_blocked

        ctx = RuntimeContext(
            rank=0,
            local_rank=0,
            world_size=1,
            run_dir=Path("/tmp/glm_kl0_arch_test"),
            args=None,
            models=[],
            model=None,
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
        cfg = KL0Config(dsa_backward="blocked")
        mods = {
            "slime_plugins": slime_plugins,
            "slime_plugins.models": slime_models,
            "slime_plugins.models.glm5": glm5_pkg,
            "slime_plugins.models.glm5.ops": glm5_ops,
            "slime_plugins.models.glm5.ops.sparse_mla": sparse_mla,
            "glm_kl0.kernels.blocked_dsa": fake_blocked_mod,
        }
        import glm_kl0.kernels as kernels_pkg

        with patch.dict(sys.modules, mods):
            with patch.object(kernels_pkg, "blocked_dsa", fake_blocked_mod, create=True):
                attach_dsa_bwd_observer(ctx, sparse_mla_module=sparse_mla)
                restore = install_dsa_backward(cfg)
                self.assertEqual(sparse_mla.sparse_mla_bwd(types.SimpleNamespace(shape=(256,))), "blocked")
                restore()
                self.assertEqual(sparse_mla.sparse_mla_bwd(types.SimpleNamespace(shape=(128,))), "native")

        self.assertEqual(ctx.dsa_bwd_calls, [256, 128])
        self.assertEqual(recorded, [("blocked", 256), ("native", 128)])

    def test_training_step_shared_helper(self):
        from glm_kl0.training.step import make_multi_batch, make_single_batch, run_train_step

        fake_torch = types.ModuleType("torch")
        fake_torch.int = "int32"
        fake_torch.ones = lambda n, device=None, dtype=None: ("ones", n, device, dtype)
        fake_torch.full = lambda shape, val, device=None: ("full", shape, val, device)
        fake_torch.cuda = types.SimpleNamespace(synchronize=lambda: None, max_memory_allocated=lambda: 2**30)

        train_calls = []

        class _FakeModel:
            def __init__(self):
                self.in_train = False

            def train(self):
                self.in_train = True

        def _fake_train_one_step(args, step_idx, zero, iters, models, opt, sched, b_local, b_global):
            train_calls.append((step_idx, b_local, b_global, iters[0]))
            ctx.dsa_bwd_calls.append(128)
            return {"pg_loss": 0.5}, 1.25

        ctx = RuntimeContext(
            rank=1,
            local_rank=1,
            world_size=4,
            run_dir=Path("/tmp/glm_kl0_step_test"),
            args="args",
            models=["m"],
            model=_FakeModel(),
            optimizer="opt",
            scheduler="sched",
            model_config=None,
            sm=types.SimpleNamespace(train_one_step=_fake_train_one_step),
            data_iterator_cls=lambda batch, mbs: (batch, mbs),
            get_tokenizer=None,
            dsa_bwd_calls=[],
            dsa_bwd_kernel=None,
            _hash_stage=None,
        )

        with patch.dict(sys.modules, {"torch": fake_torch}):
            b1 = make_single_batch([1, 2, 3, 4], 2, rank=1)
            self.assertEqual(b1["total_lengths"], [4])
            self.assertEqual(b1["response_lengths"], [2])

            bm = make_multi_batch([[1, 2, 3], [4, 5, 6, 7]], 2, rank=1)
            self.assertEqual(bm["total_lengths"], [3, 4])

            res = run_train_step(ctx, 3, [[1, 2, 3], [4, 5, 6]], 2, b_global=8)
            self.assertTrue(ctx.model.in_train)
            self.assertEqual(res.grad_norm, 1.25)
            self.assertEqual(res.backward_calls, 1)
            self.assertEqual(res.padded_lengths, [128])
            self.assertAlmostEqual(res.peak_gib, 1.0)
            self.assertEqual(len(train_calls), 1)
            self.assertEqual(train_calls[0][:3], (3, 2, 8))

    def test_slime_prepare_and_forward_packed_batch(self):
        from glm_kl0.integrations.slime import DEFAULT_BATCH_KEYS, forward_packed_batch, prepare_packed_batch

        captured = {}

        def _fake_get_batch(iterator, keys, pad_mult, allgather_cp):
            captured["iterator"] = iterator
            captured["keys"] = keys
            captured["pad_mult"] = pad_mult
            captured["allgather_cp"] = allgather_cp
            return {
                "tokens": "packed_tokens",
                "packed_seq_params": "psp",
                "full_loss_masks": "masks",
            }

        sm = types.SimpleNamespace(get_batch=_fake_get_batch)
        args = types.SimpleNamespace(data_pad_size_multiplier=128, allgather_cp=False)
        raw_batch = {"tokens": [[1, 2, 3]], "total_lengths": [3]}

        packed = prepare_packed_batch(sm, lambda raw, idx: (raw, idx), args, raw_batch)
        self.assertEqual(captured["iterator"], (raw_batch, [[0]]))
        self.assertEqual(captured["keys"], list(DEFAULT_BATCH_KEYS))
        self.assertEqual(captured["pad_mult"], 128)
        self.assertFalse(captured["allgather_cp"])

        fwd_calls = []

        def _fake_model(**kw):
            fwd_calls.append(kw)
            return "logits"

        out = forward_packed_batch(_fake_model, packed)
        self.assertEqual(out, "logits")
        self.assertEqual(
            fwd_calls[0],
            dict(
                input_ids="packed_tokens",
                position_ids=None,
                attention_mask=None,
                labels=None,
                packed_seq_params="psp",
                loss_mask="masks",
            ),
        )


if __name__ == "__main__":
    unittest.main()
