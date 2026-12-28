"""Pure-Python regression tests for entrypoint env parsing, profiling checks, and DSA bwd observation."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from glm_kl0 import KL0Config, install_kl0, parse_bool_env
from glm_kl0.bench.timing import PROFILE_FORBIDDEN_FLAGS, check_profile_env
from glm_kl0.runtime.dist_setup import RuntimeContext, attach_dsa_bwd_observer


class _FakeQ:
    def __init__(self, rows: int):
        self.shape = (rows, 16, 128)


def _make_ctx() -> RuntimeContext:
    return RuntimeContext(
        rank=0,
        local_rank=0,
        world_size=1,
        run_dir=Path("/tmp/glm_kl0_test"),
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


def _fake_torch_module():
    torch_mod = types.ModuleType("torch")
    matmul = types.SimpleNamespace(allow_bf16_reduced_precision_reduction=True)
    cuda = types.SimpleNamespace(matmul=matmul)
    torch_mod.backends = types.SimpleNamespace(cuda=cuda)
    return torch_mod


def _fake_sparse_mla_modules(native_fn):
    slime_plugins = types.ModuleType("slime_plugins")
    models = types.ModuleType("slime_plugins.models")
    glm5 = types.ModuleType("slime_plugins.models.glm5")
    ops = types.ModuleType("slime_plugins.models.glm5.ops")
    sparse_mla = types.ModuleType("slime_plugins.models.glm5.ops.sparse_mla")
    sparse_mla.sparse_mla_bwd = native_fn
    ops.sparse_mla = sparse_mla
    glm5.ops = ops
    models.glm5 = glm5
    slime_plugins.models = models
    return {
        "slime_plugins": slime_plugins,
        "slime_plugins.models": models,
        "slime_plugins.models.glm5": glm5,
        "slime_plugins.models.glm5.ops": ops,
        "slime_plugins.models.glm5.ops.sparse_mla": sparse_mla,
    }, sparse_mla


def _minimal_dsa_cfg(dsa_backward: str) -> KL0Config:
    return KL0Config(
        dsa_backward=dsa_backward,
        persistent_ctas=64,
        persistent_threads=256,
        persistent_workspace_mib=512,
        check_dsa_indices=False,
        causal_kda=False,
        stable_dsa_index=False,
        tiled_linear=False,
        tiled_mhc=False,
        tiled_router=False,
        tiled_indexer=False,
        disable_bf16_reduced_precision=True,
        moe_capacity_rows=0,
        response_only_logprob=False,
        sparse_output_layer=False,
        triton_det_logprob=False,
        fast_mhc=False,
        fast_dsa=False,
        fast_moe_pad=False,
        piecewise_graph_decode=False,
        moe_mask_dummy=False,
    )


class TestBoolEnvParsing(unittest.TestCase):
    def test_parse_bool_env_values(self):
        for raw in ("", "0", "false", "False", "FALSE", "no", "NO", "off", "Off", "  0  ", "  false "):
            with patch.dict(os.environ, {"TEST_FLAG": raw}, clear=False):
                self.assertFalse(parse_bool_env("TEST_FLAG", default=True), f"Expected False for {raw!r}")
        for raw in ("1", "true", "True", "yes", "on", "2"):
            with patch.dict(os.environ, {"TEST_FLAG": raw}, clear=False):
                self.assertTrue(parse_bool_env("TEST_FLAG", default=False), f"Expected True for {raw!r}")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TEST_FLAG", None)
            self.assertFalse(parse_bool_env("TEST_FLAG", default=False))
            self.assertTrue(parse_bool_env("TEST_FLAG", default=True))

    def test_profile_env_allows_zero_and_false(self):
        env = {k: "0" for k in PROFILE_FORBIDDEN_FLAGS}
        env["AUDIT"] = "0"  # Matches scripts/run_profile.sh
        env["ROW_STATS"] = "false"
        with patch.dict(os.environ, env, clear=False):
            check_profile_env()

    def test_profile_env_rejects_active_audit_flags(self):
        base_env = {k: "0" for k in PROFILE_FORBIDDEN_FLAGS}
        for flag in PROFILE_FORBIDDEN_FLAGS:
            env = dict(base_env)
            env[flag] = "1"
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaises(AssertionError) as ctx:
                    check_profile_env()
                self.assertIn(flag, str(ctx.exception))


class TestDsaBwdObserver(unittest.TestCase):
    def test_observer_after_install_kl0_persistent(self):
        recorded = []

        def native_fn(q, *a, **kw):
            recorded.append(("native", q.shape[0], kw))
            return "native"

        def fake_persistent(q, *a, **kw):
            recorded.append(("persistent", q.shape[0], kw))
            return "persistent"

        fake_persistent_mod = types.ModuleType("glm_kl0.ops.persistent_dsa")
        fake_persistent_mod.persistent = fake_persistent
        mods, sparse_mla = _fake_sparse_mla_modules(native_fn)
        mods["torch"] = _fake_torch_module()
        mods["glm_kl0.ops.persistent_dsa"] = fake_persistent_mod

        ctx = _make_ctx()
        cfg = _minimal_dsa_cfg("persistent")
        with patch.dict(sys.modules, mods):
            # Disable moe_capacity_rows check via config; call install_kl0 directly without validate() rejecting 0
            with patch.object(KL0Config, "validate", return_value=cfg):
                install_kl0(model=None, config=cfg)
            attach_dsa_bwd_observer(ctx, sparse_mla_module=sparse_mla)
            out = sparse_mla.sparse_mla_bwd(_FakeQ(256))

        self.assertEqual(out, "persistent")
        self.assertEqual(ctx.dsa_bwd_calls, [256])
        self.assertEqual(recorded[0][0], "persistent")
        self.assertEqual(recorded[0][2]["ctas"], 64)
        self.assertEqual(recorded[0][2]["threads"], 256)
        self.assertEqual(recorded[0][2]["workspace_mib"], 512)
        self.assertFalse(recorded[0][2]["check_indices"])

    def test_observer_before_install_kl0_rebinds_without_losing_calls(self):
        recorded = []

        def native_fn(q, *a, **kw):
            recorded.append(("native", q.shape[0]))
            return "native"

        def fake_blocked(q, *a, **kw):
            recorded.append(("blocked", q.shape[0]))
            return "blocked"

        fake_blocked_mod = types.ModuleType("glm_kl0.ops.blocked_dsa")
        fake_blocked_mod.blocked = fake_blocked
        mods, sparse_mla = _fake_sparse_mla_modules(native_fn)
        mods["torch"] = _fake_torch_module()
        mods["glm_kl0.ops.blocked_dsa"] = fake_blocked_mod

        ctx = _make_ctx()
        cfg = _minimal_dsa_cfg("blocked")
        with patch.dict(sys.modules, mods):
            attach_dsa_bwd_observer(ctx, sparse_mla_module=sparse_mla)
            with patch.object(KL0Config, "validate", return_value=cfg):
                install_kl0(model=None, config=cfg)
            out = sparse_mla.sparse_mla_bwd(_FakeQ(512))

        self.assertEqual(out, "blocked")
        self.assertEqual(ctx.dsa_bwd_calls, [512])
        self.assertEqual(recorded, [("blocked", 512)])

    def test_observer_atomic_and_idempotent(self):
        recorded = []

        def native_fn(q, *a, **kw):
            recorded.append(("native", q.shape[0]))
            return "native"

        mods, sparse_mla = _fake_sparse_mla_modules(native_fn)
        mods["torch"] = _fake_torch_module()
        ctx = _make_ctx()
        cfg = _minimal_dsa_cfg("atomic")
        with patch.dict(sys.modules, mods):
            with patch.object(KL0Config, "validate", return_value=cfg):
                install_kl0(model=None, config=cfg)
            attach_dsa_bwd_observer(ctx, sparse_mla_module=sparse_mla)
            attach_dsa_bwd_observer(ctx, sparse_mla_module=sparse_mla)
            out = sparse_mla.sparse_mla_bwd(_FakeQ(128))

        self.assertEqual(out, "native")
        self.assertEqual(ctx.dsa_bwd_calls, [128])
        self.assertEqual(recorded, [("native", 128)])

    def test_install_kl0_uninstall_roundtrip_preserves_observer(self):
        recorded = []

        def native_fn(q, *a, **kw):
            recorded.append(("native", q.shape[0]))
            return "native"

        def fake_blocked(q, *a, **kw):
            recorded.append(("blocked", q.shape[0]))
            return "blocked"

        fake_blocked_mod = types.ModuleType("glm_kl0.ops.blocked_dsa")
        fake_blocked_mod.blocked = fake_blocked
        mods, sparse_mla = _fake_sparse_mla_modules(native_fn)
        fake_torch = _fake_torch_module()
        mods["torch"] = fake_torch
        mods["glm_kl0.ops.blocked_dsa"] = fake_blocked_mod

        ctx = _make_ctx()
        cfg = _minimal_dsa_cfg("blocked")
        with patch.dict(sys.modules, mods):
            attach_dsa_bwd_observer(ctx, sparse_mla_module=sparse_mla)
            with patch.object(KL0Config, "validate", return_value=cfg):
                report = install_kl0(model=None, config=cfg)
            self.assertEqual(report["dsa_backward"], "blocked")
            self.assertFalse(fake_torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
            self.assertIn("sparse_mla.sparse_mla_bwd", report.patched_sites)

            self.assertEqual(sparse_mla.sparse_mla_bwd(_FakeQ(128)), "blocked")
            restored = report.uninstall()
            self.assertGreaterEqual(restored, 2)
            self.assertTrue(report.uninstalled)
            self.assertEqual(report.uninstall(), 0)
            self.assertTrue(fake_torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)

            # Observer stays attached and now dispatches to the restored native kernel
            self.assertEqual(sparse_mla.sparse_mla_bwd(_FakeQ(256)), "native")

        self.assertEqual(ctx.dsa_bwd_calls, [128, 256])
        self.assertEqual(recorded, [("blocked", 128), ("native", 256)])


class TestE2EAndRuntimeHelpers(unittest.TestCase):
    def test_parse_cases_and_resolve_backend(self):
        from glm_kl0.bench.e2e import parse_cases, resolve_backend

        self.assertEqual(parse_cases("16:4, 512:64"), [(16, 4), (512, 64)])
        with self.assertRaises(ValueError):
            parse_cases("bad")
        with self.assertRaises(ValueError):
            parse_cases("0:4")

        p2_cfg = KL0Config.preset("p2")
        compat_cfg = KL0Config.preset("compat")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ROLLOUT_BACKEND", None)
            os.environ.pop("E2E_MODE", None)
            self.assertEqual(resolve_backend(p2_cfg), "piecewise_graph")
            self.assertEqual(resolve_backend(compat_cfg), "seq")

        with patch.dict(os.environ, {"ROLLOUT_BACKEND": "piecewise_graph"}, clear=False):
            with self.assertRaises(ValueError):
                resolve_backend(compat_cfg)

        with patch.dict(os.environ, {"E2E_MODE": "kl0_seq"}, clear=False):
            os.environ.pop("ROLLOUT_BACKEND", None)
            self.assertEqual(resolve_backend(p2_cfg), "seq")

    def test_online_grpo_edit_distance(self):
        from glm_kl0.runtime.online_grpo import edit_distance

        self.assertEqual(edit_distance("42", "42"), 0)
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance("", "abc"), 3)


if __name__ == "__main__":
    unittest.main()
