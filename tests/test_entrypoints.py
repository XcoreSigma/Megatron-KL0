"""Pure-Python regression tests for entrypoint env parsing, profiling checks, and install lifecycle."""
from __future__ import annotations

import contextlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from megatron_kl0 import KL0Config, install_kl0, parse_bool_env
from megatron_kl0.bench.timing import PROFILE_FORBIDDEN_FLAGS, check_profile_env
from megatron_kl0.integrations.megatron import RuntimeContext, attach_dsa_bwd_observer


class _FakeQ:
    def __init__(self, rows: int):
        self.shape = (rows, 16, 128)


def _make_ctx() -> RuntimeContext:
    return RuntimeContext(
        rank=0,
        local_rank=0,
        world_size=1,
        run_dir=Path("/tmp/megatron_kl0_test"),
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
        pin_fla_autotune=False,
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
        moe_dispatcher="alltoall",
        moe_expert_gemm="te",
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

        fake_persistent_mod = types.ModuleType("megatron_kl0.kernels.persistent_dsa")
        fake_persistent_mod.persistent = fake_persistent
        mods, sparse_mla = _fake_sparse_mla_modules(native_fn)
        mods["torch"] = _fake_torch_module()
        mods["megatron_kl0.kernels.persistent_dsa"] = fake_persistent_mod

        ctx = _make_ctx()
        cfg = _minimal_dsa_cfg("persistent")
        with patch.dict(sys.modules, mods):
            import megatron_kl0.kernels as kernels_pkg

            with patch.object(kernels_pkg, "persistent_dsa", fake_persistent_mod, create=True):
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

        fake_blocked_mod = types.ModuleType("megatron_kl0.kernels.blocked_dsa")
        fake_blocked_mod.blocked = fake_blocked
        mods, sparse_mla = _fake_sparse_mla_modules(native_fn)
        mods["torch"] = _fake_torch_module()
        mods["megatron_kl0.kernels.blocked_dsa"] = fake_blocked_mod

        ctx = _make_ctx()
        cfg = _minimal_dsa_cfg("blocked")
        with patch.dict(sys.modules, mods):
            import megatron_kl0.kernels as kernels_pkg

            attach_dsa_bwd_observer(ctx, sparse_mla_module=sparse_mla)
            with patch.object(kernels_pkg, "blocked_dsa", fake_blocked_mod, create=True):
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

        fake_blocked_mod = types.ModuleType("megatron_kl0.kernels.blocked_dsa")
        fake_blocked_mod.blocked = fake_blocked
        mods, sparse_mla = _fake_sparse_mla_modules(native_fn)
        fake_torch = _fake_torch_module()
        mods["torch"] = fake_torch
        mods["megatron_kl0.kernels.blocked_dsa"] = fake_blocked_mod

        ctx = _make_ctx()
        cfg = _minimal_dsa_cfg("blocked")
        with patch.dict(sys.modules, mods):
            import megatron_kl0.kernels as kernels_pkg

            attach_dsa_bwd_observer(ctx, sparse_mla_module=sparse_mla)
            with patch.object(kernels_pkg, "blocked_dsa", fake_blocked_mod, create=True):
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
        from megatron_kl0.bench.e2e import parse_cases, resolve_backend

        self.assertEqual(parse_cases("16:4, 512:64"), [(16, 4), (512, 64)])
        with self.assertRaises(ValueError):
            parse_cases("bad")
        with self.assertRaises(ValueError):
            parse_cases("0:4")

        default_cfg = KL0Config.preset("default")
        compat_cfg = KL0Config.preset("compat")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ROLLOUT_BACKEND", None)
            self.assertEqual(resolve_backend(default_cfg), "piecewise_graph")
            self.assertEqual(resolve_backend(compat_cfg), "seq")

        with patch.dict(os.environ, {"ROLLOUT_BACKEND": "piecewise_graph"}, clear=False):
            with self.assertRaises(ValueError):
                resolve_backend(compat_cfg)

        with patch.dict(os.environ, {"ROLLOUT_BACKEND": "seq"}, clear=False):
            self.assertEqual(resolve_backend(default_cfg), "seq")

        with patch.dict(os.environ, {"ROLLOUT_BACKEND": "kl0_seq"}, clear=False):
            with self.assertRaises(ValueError):
                resolve_backend(default_cfg)

    def test_build_prompt_pool_guards_and_sizing(self):
        from megatron_kl0.bench.e2e import build_prompt_pool

        # P0-2: empty lines / zero tokens must raise instead of looping forever
        with self.assertRaises(ValueError):
            build_prompt_pool([], lambda s: [], prompt_len=16, min_prompts=4)
        empty_jsonl = [json.dumps({"prompt": [{"content": ""}]})]
        with self.assertRaises(ValueError):
            build_prompt_pool(empty_jsonl, lambda s: [], prompt_len=16, min_prompts=4)
        with self.assertRaises(ValueError):
            build_prompt_pool(empty_jsonl, lambda s: [1, 2], prompt_len=0, min_prompts=4)
        with self.assertRaises(ValueError):
            build_prompt_pool(empty_jsonl, lambda s: [1, 2], prompt_len=16, min_prompts=0)

        # Dynamically sizes beyond 512 prompts when B > 512
        seed_jsonl = [json.dumps({"prompt": [{"content": "hello"}]})]
        prompts = build_prompt_pool(seed_jsonl, lambda s: [11, 22, 33], prompt_len=8, min_prompts=600)
        self.assertEqual(len(prompts), 600)
        self.assertTrue(all(len(p) == 8 for p in prompts))

    def test_run_e2e_sh_env_resolution(self):
        repo_root = Path(__file__).resolve().parent.parent
        script = repo_root / "scripts" / "run_e2e.sh"

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_bin = td_path / "bin"
            fake_bin.mkdir()
            torchrun_stub = fake_bin / "torchrun"
            torchrun_stub.write_text(
                "#!/bin/bash\n"
                "echo ROLLOUT_BACKEND=${ROLLOUT_BACKEND-<UNSET>}\n"
                "echo KL0_PRESET=${KL0_PRESET-<UNSET>}\n"
                "echo MOE_DISPATCHER=${MOE_DISPATCHER-<UNSET>}\n"
                "echo MOE_EXPERT_GEMM=${MOE_EXPERT_GEMM-<UNSET>}\n"
                "echo DET_MODE=${DET_MODE-<UNSET>}\n"
                "echo LP_CHUNK=${LP_CHUNK-<UNSET>}\n"
                "echo NVTE=${NVTE_ALLOW_NONDETERMINISTIC_ALGO-<UNSET>}\n"
                "echo ARGS=$*\n"
            )
            torchrun_stub.chmod(0o755)

            base_env = {
                "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
                "HF_CHECKPOINT": str(td_path / "hf"),
                "PROMPT_DATA": str(td_path / "prompts.jsonl"),
                "GPUS": "0,1,2,3",
            }

            def _run(name: str, extra: dict[str, str]) -> dict[str, str]:
                env = dict(base_env)
                env.update(extra)
                env["RUN_DIR"] = str(td_path / name)
                out = subprocess.check_output(["bash", str(script)], env=env, text=True)
                parsed = {}
                for line in out.splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        parsed[k] = v
                return parsed

            # 0. Default preset -> deepep + deepgemm
            res_default = _run("default", {})
            self.assertEqual(res_default["KL0_PRESET"], "default")
            self.assertEqual(res_default["MOE_DISPATCHER"], "deepep")
            self.assertEqual(res_default["MOE_EXPERT_GEMM"], "deepgemm")
            self.assertIn("--moe-token-dispatcher-type flex --moe-enable-deepep --moe-flex-dispatcher-backend deepep", res_default["ARGS"])

            # 1. compat preset without ROLLOUT_BACKEND -> leaves ROLLOUT_BACKEND unset, alltoall + te, DET_MODE=1, LP_CHUNK=1
            res_compat = _run("compat", {"KL0_PRESET": "compat"})
            self.assertEqual(res_compat["ROLLOUT_BACKEND"], "<UNSET>")
            self.assertEqual(res_compat["KL0_PRESET"], "compat")
            self.assertEqual(res_compat["MOE_DISPATCHER"], "alltoall")
            self.assertEqual(res_compat["MOE_EXPERT_GEMM"], "te")
            self.assertEqual(res_compat["DET_MODE"], "1")
            self.assertEqual(res_compat["LP_CHUNK"], "1")
            self.assertEqual(res_compat["NVTE"], "0")
            self.assertIn("--moe-token-dispatcher-type alltoall", res_compat["ARGS"])
            self.assertIn("--deterministic-mode", res_compat["ARGS"])

            # 2. PIECEWISE_GRAPH=0 without ROLLOUT_BACKEND -> leaves ROLLOUT_BACKEND unset, keeps default deepep + deepgemm
            res_eager = _run("eager", {"PIECEWISE_GRAPH": "0"})
            self.assertEqual(res_eager["ROLLOUT_BACKEND"], "<UNSET>")
            self.assertEqual(res_eager["MOE_DISPATCHER"], "deepep")
            self.assertEqual(res_eager["MOE_EXPERT_GEMM"], "deepgemm")
            self.assertEqual(res_eager["DET_MODE"], "1")
            self.assertEqual(res_eager["LP_CHUNK"], "1")

            # 3. native_train -> defaults alltoall + te, DET_MODE=0, LP_CHUNK=256, NVTE=1, omits --deterministic-mode
            res_native = _run("native", {"ROLLOUT_BACKEND": "native_train"})
            self.assertEqual(res_native["ROLLOUT_BACKEND"], "native_train")
            self.assertEqual(res_native["MOE_DISPATCHER"], "alltoall")
            self.assertEqual(res_native["MOE_EXPERT_GEMM"], "te")
            self.assertEqual(res_native["DET_MODE"], "0")
            self.assertEqual(res_native["LP_CHUNK"], "256")
            self.assertEqual(res_native["NVTE"], "1")
            self.assertIn("--moe-token-dispatcher-type alltoall", res_native["ARGS"])
            self.assertNotIn("--deterministic-mode", res_native["ARGS"])

    def test_model_args_glm53_arbitrary_layers(self):
        repo_root = Path(__file__).resolve().parent.parent
        helper = repo_root / "scripts" / "model_args_glm53.sh"

        expected = {
            "4": "[0]*3+[1]*1",
            "8": "[0]*3+[1]*5",
            "12": "[0]*3+[1]*9",
            "16": "[0]*3+[1]*13",
            "45": "[0]*3+[1]*42",
            "2": "[0]*2",
        }
        for n_layers, exp_freq in expected.items():
            with self.subTest(num_layers=n_layers):
                out = subprocess.check_output(
                    ["bash", "-c", f'NUM_LAYERS={n_layers} source "{helper}" && printf "%s\\n" "${{MODEL_ARGS[@]}}"'],
                    text=True,
                ).splitlines()
                idx_nl = out.index("--num-layers")
                idx_mf = out.index("--moe-layer-freq")
                self.assertEqual(out[idx_nl + 1], n_layers)
                self.assertEqual(out[idx_mf + 1], exp_freq)

        # Edge case: FIRST_K_DENSE_REPLACE=0 -> all MoE
        out_all_moe = subprocess.check_output(
            [
                "bash",
                "-c",
                f'NUM_LAYERS=4 FIRST_K_DENSE_REPLACE=0 source "{helper}" && printf "%s\\n" "${{MODEL_ARGS[@]}}"',
            ],
            text=True,
        ).splitlines()
        self.assertEqual(out_all_moe[out_all_moe.index("--moe-layer-freq") + 1], "[1]*4")

    def test_run_scripts_ep8_and_multinode_ep16_env(self):
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_bin = td_path / "bin"
            fake_bin.mkdir()
            torchrun_stub = fake_bin / "torchrun"
            torchrun_stub.write_text(
                "#!/bin/bash\n"
                "echo NCCL_IB_DISABLE=${NCCL_IB_DISABLE-<UNSET>}\n"
                "echo NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME-<UNSET>}\n"
                "echo GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME-<UNSET>}\n"
                "echo CASES=${CASES-<UNSET>}\n"
                "echo ARGS=$*\n"
            )
            torchrun_stub.chmod(0o755)

            base_env = {
                "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
                "HF_CHECKPOINT": str(td_path / "hf"),
                "PROMPT_DATA": str(td_path / "prompts.jsonl"),
                "GPUS": "0,1,2,3,4,5,6,7",
            }

            def _run(script_name: str, run_name: str, extra: dict[str, str]) -> dict[str, str]:
                env = dict(base_env)
                env.update(extra)
                env["RUN_DIR"] = str(td_path / run_name)
                out = subprocess.check_output(["bash", str(repo_root / "scripts" / script_name)], env=env, text=True)
                return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)

            # 1. Single-node 8L EP8 on run_e2e.sh
            res_ep8 = _run("run_e2e.sh", "ep8_e2e", {"NUM_LAYERS": "8", "NPROC": "8"})
            self.assertEqual(res_ep8["NCCL_IB_DISABLE"], "1")
            self.assertEqual(res_ep8["NCCL_SOCKET_IFNAME"], "lo")
            self.assertEqual(res_ep8["CASES"], "16:8,512:8,512:64")
            self.assertIn("--nnodes=1 --node-rank=0 --master-addr=127.0.0.1", res_ep8["ARGS"])
            self.assertIn("--nproc-per-node=8", res_ep8["ARGS"])
            self.assertIn("--num-layers 8", res_ep8["ARGS"])
            self.assertIn("--moe-layer-freq [0]*3+[1]*5", res_ep8["ARGS"])
            self.assertIn("--expert-model-parallel-size 8", res_ep8["ARGS"])
            self.assertIn("--global-batch-size 8", res_ep8["ARGS"])

            # 2. Multi-node 16L EP16 on run_kl0.sh (node rank 1, RDMA enabled, must not clobber with lo/IB_DISABLE=1)
            res_ep16 = _run(
                "run_kl0.sh",
                "ep16_kl0",
                {
                    "NUM_LAYERS": "16",
                    "NNODES": "2",
                    "NODE_RANK": "1",
                    "NPROC": "8",
                    "MASTER_ADDR": "172.2.46.35",
                    "PORT": "41991",
                    "NCCL_IB_DISABLE": "0",
                    "NCCL_SOCKET_IFNAME": "eth0",
                    "GLOO_SOCKET_IFNAME": "eth0",
                },
            )
            self.assertEqual(res_ep16["NCCL_IB_DISABLE"], "0")
            self.assertEqual(res_ep16["NCCL_SOCKET_IFNAME"], "eth0")
            self.assertEqual(res_ep16["GLOO_SOCKET_IFNAME"], "eth0")
            self.assertIn("--nnodes=2 --node-rank=1 --master-addr=172.2.46.35 --master-port=41991", res_ep16["ARGS"])
            self.assertIn("--actor-num-nodes 2 --actor-num-gpus-per-node 8", res_ep16["ARGS"])
            self.assertIn("--num-layers 16", res_ep16["ARGS"])
            self.assertIn("--moe-layer-freq [0]*3+[1]*13", res_ep16["ARGS"])
            self.assertIn("--expert-model-parallel-size 16", res_ep16["ARGS"])
            self.assertIn("--global-batch-size 16", res_ep16["ARGS"])
            self.assertIn("--n-samples-per-prompt 16", res_ep16["ARGS"])

    def test_online_grpo_edit_distance(self):
        from megatron_kl0.training.online_grpo import edit_distance

        self.assertEqual(edit_distance("42", "42"), 0)
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance("", "abc"), 3)


class TestInstallLifecycleAndRollback(unittest.TestCase):
    def test_mid_install_failure_rolls_back_earlier_patches(self):
        def native_fn(q, *a, **kw):
            return "native"

        mods, sparse_mla = _fake_sparse_mla_modules(native_fn)
        fake_torch = _fake_torch_module()
        fake_torch_nn = types.ModuleType("torch.nn")
        fake_torch_nn.functional = types.SimpleNamespace(linear=lambda x, w: x)
        fake_torch.nn = fake_torch_nn
        fake_torch.no_grad = lambda: (lambda fn: fn)
        mods["torch"] = fake_torch
        mods["torch.nn"] = fake_torch_nn

        # Force a runtime failure after allow_bf16_reduced_precision_reduction and dsa_backward are mutated.
        failing_kda = types.ModuleType("megatron_kl0.kernels.causal_kda")

        def _boom(_cache_dir):
            raise RuntimeError("boom during causal_kda.install")

        failing_kda.install = _boom
        failing_kda.uninstall = lambda: None
        mods["megatron_kl0.kernels.causal_kda"] = failing_kda

        fake_blocked_mod = types.ModuleType("megatron_kl0.kernels.blocked_dsa")
        fake_blocked_mod.blocked = lambda q, *a, **kw: "blocked"
        mods["megatron_kl0.kernels.blocked_dsa"] = fake_blocked_mod

        cfg = KL0Config(
            dsa_backward="blocked",
            causal_kda=True,
            pin_fla_autotune=False,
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
            moe_dispatcher="alltoall",
            moe_expert_gemm="te",
        )

        with tempfile.TemporaryDirectory() as td:
            with patch.dict(sys.modules, mods):
                import megatron_kl0.kernels as kernels_pkg

                with patch.object(kernels_pkg, "causal_kda", failing_kda, create=True), patch.object(
                    kernels_pkg, "blocked_dsa", fake_blocked_mod, create=True
                ):
                    with patch.object(KL0Config, "validate", return_value=cfg):
                        with self.assertRaisesRegex(RuntimeError, "boom during causal_kda.install"):
                            install_kl0(model=None, config=cfg, kda_cache_dir=Path(td) / "kda")

        # Earlier global state and DSA backward patch must both be rolled back.
        self.assertTrue(fake_torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        self.assertIs(sparse_mla.sparse_mla_bwd, native_fn)

    def test_triton_pin_uninstall_restores_autotuner(self):
        class _FakeJIT:
            pass

        def orig_check_disk_cache(self, tuning_key, configs, bench_fn):
            return "orig"

        class _FakeAutotuner:
            check_disk_cache = orig_check_disk_cache

        triton_mod = types.ModuleType("triton")
        triton_runtime = types.ModuleType("triton.runtime")
        triton_autotuner = types.ModuleType("triton.runtime.autotuner")
        triton_jit = types.ModuleType("triton.runtime.jit")
        triton_autotuner.Autotuner = _FakeAutotuner
        triton_jit.JITFunction = _FakeJIT
        triton_runtime.autotuner = triton_autotuner
        triton_runtime.jit = triton_jit
        triton_mod.runtime = triton_runtime

        mods = {
            "torch": _fake_torch_module(),
            "triton": triton_mod,
            "triton.runtime": triton_runtime,
            "triton.runtime.autotuner": triton_autotuner,
            "triton.runtime.jit": triton_jit,
        }
        cfg = KL0Config(
            dsa_backward="atomic",
            causal_kda=False,
            pin_fla_autotune=False,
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
            triton_pin_mode="pair",
            moe_dispatcher="alltoall",
            moe_expert_gemm="te",
        )

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            (td_path / "config006.json").write_text(json.dumps({}))
            (td_path / "config028.json").write_text(json.dumps({}))
            with patch.dict(sys.modules, mods):
                with patch.object(KL0Config, "validate", return_value=cfg):
                    report = install_kl0(model=None, config=cfg, pin_config_dir=td_path)
                self.assertEqual(report["triton_pin"], "pair")
                self.assertIsNot(_FakeAutotuner.check_disk_cache, orig_check_disk_cache)
                report.uninstall()
                self.assertIs(_FakeAutotuner.check_disk_cache, orig_check_disk_cache)

    def test_p2_compat_p2_roundtrip_and_cleanup(self):
        fake_torch = _fake_torch_module()

        class _FakeLinear:
            def __init__(self):
                self.forward = self._orig_forward

            def _orig_forward(self, x, *a, **kw):
                return x

        class _FakeMLP:
            def __init__(self):
                self.forward = self._orig_forward

            def _orig_forward(self, x, *a, **kw):
                return x

        _FakeMLP.__name__ = "MLP"

        class _FakeOutputLayer:
            def __init__(self):
                self.forward = self._orig_forward

            def _orig_forward(self, x, *a, **kw):
                return x

        class _FakeRouter:
            def __init__(self):
                self.gating = self._orig_gating

            def _orig_gating(self, x):
                return x

        class _DeepepManager:
            pass

        class _FakeFlexDispatcher:
            def __init__(self):
                self.config = types.SimpleNamespace(
                    moe_token_dispatcher_type="flex",
                    moe_enable_deepep=True,
                    moe_flex_dispatcher_backend="deepep",
                )
                self._comm_manager = _DeepepManager()

        _FakeFlexDispatcher.__name__ = "MoEFlexTokenDispatcher"

        class _FakeAlltoAllDispatcher:
            def __init__(self):
                self.config = types.SimpleNamespace(
                    moe_token_dispatcher_type="alltoall",
                    moe_enable_deepep=False,
                )

        _FakeAlltoAllDispatcher.__name__ = "MoEAlltoAllTokenDispatcher"

        class _FakeMoELayer:
            def __init__(self, dispatcher):
                self.token_dispatcher = dispatcher

        class _FakeModel:
            def __init__(self, *, dispatcher=None):
                self.attn_proj = _FakeLinear()
                self.mlp = _FakeMLP()
                self.output_layer = _FakeOutputLayer()
                self.router = _FakeRouter()
                self.moe_layer = _FakeMoELayer(dispatcher or _FakeFlexDispatcher())

            def named_modules(self):
                return [
                    ("decoder.layers.0.self_attention.q_proj", self.attn_proj),
                    ("decoder.layers.0.mlp", self.mlp),
                    ("decoder.layers.1.mlp", self.moe_layer),
                    ("decoder.layers.1.mlp.router", self.router),
                    ("language_model.output_layer", self.output_layer),
                ]

            def modules(self):
                return [m for _, m in self.named_modules()]

        fake_nn = types.SimpleNamespace(
            Linear=_FakeLinear,
            functional=types.SimpleNamespace(linear=lambda x, w: x),
        )
        fake_torch.nn = fake_nn
        fake_torch.no_grad = lambda: (lambda fn: fn)

        def native_bwd(q, *a, **kw):
            return "native_bwd"

        mods, sparse_mla = _fake_sparse_mla_modules(native_bwd)
        mods["torch"] = fake_torch
        mods["torch.nn"] = fake_nn

        # Fake slime_plugins.models.glm5_next.{glm5_next, attention}
        glm5_next_pkg = types.ModuleType("slime_plugins.models.glm5_next")
        glm5_next_mod = types.ModuleType("slime_plugins.models.glm5_next.glm5_next")
        orig_mhc_pre = lambda *a, **kw: "orig_mhc_pre"
        orig_mhc_post = lambda *a, **kw: "orig_mhc_post"
        glm5_next_mod.mhc_pre = orig_mhc_pre
        glm5_next_mod.mhc_post = orig_mhc_post

        attn_mod = types.ModuleType("slime_plugins.models.glm5_next.attention")
        orig_pooled_topk = lambda *a, **kw: "orig_topk"

        class _FakePooledIndexer:
            def forward(self, *a, **kw):
                return "orig_indexer"

        orig_indexer_fwd = _FakePooledIndexer.forward
        attn_mod.PooledIndexer = _FakePooledIndexer
        attn_mod.pooled_indexer_topk = orig_pooled_topk
        glm5_next_pkg.glm5_next = glm5_next_mod
        glm5_next_pkg.attention = attn_mod
        mods["slime_plugins.models"].glm5_next = glm5_next_pkg
        mods["slime_plugins.models.glm5_next"] = glm5_next_pkg
        mods["slime_plugins.models.glm5_next.glm5_next"] = glm5_next_mod
        mods["slime_plugins.models.glm5_next.attention"] = attn_mod

        # Fake megatron TEGroupedMLP
        megatron_pkg = types.ModuleType("megatron")
        megatron_core = types.ModuleType("megatron.core")
        megatron_tf = types.ModuleType("megatron.core.transformer")
        megatron_moe = types.ModuleType("megatron.core.transformer.moe")
        megatron_exp = types.ModuleType("megatron.core.transformer.moe.experts")

        class _FakeTEGroupedMLP:
            def forward(self, *a, **kw):
                return "orig_moe"

        orig_moe_fwd = _FakeTEGroupedMLP.forward
        megatron_exp.TEGroupedMLP = _FakeTEGroupedMLP
        mods.update(
            {
                "megatron": megatron_pkg,
                "megatron.core": megatron_core,
                "megatron.core.transformer": megatron_tf,
                "megatron.core.transformer.moe": megatron_moe,
                "megatron.core.transformer.moe.experts": megatron_exp,
            }
        )

        # Fake slime.backends.megatron_utils.model (for sparse_output)
        slime_pkg = types.ModuleType("slime")
        slime_be = types.ModuleType("slime.backends")
        slime_mu = types.ModuleType("slime.backends.megatron_utils")
        slime_model = types.ModuleType("slime.backends.megatron_utils.model")
        orig_get_batch = lambda *a, **kw: {}
        slime_model.get_batch = orig_get_batch
        mods.update(
            {
                "slime": slime_pkg,
                "slime.backends": slime_be,
                "slime.backends.megatron_utils": slime_mu,
                "slime.backends.megatron_utils.model": slime_model,
            }
        )

        # Fake canonical rollout.graph_decode with cache clear
        graph_dec_mod = types.ModuleType("megatron_kl0.rollout.graph_decode")
        graph_dec_mod._GRAPH_DECODER_CACHE = {}

        def _fake_clear_cache(target_model=None):
            if target_model is None:
                n = len(graph_dec_mod._GRAPH_DECODER_CACHE)
                graph_dec_mod._GRAPH_DECODER_CACHE.clear()
                return n
            keys = [
                k
                for k, v in graph_dec_mod._GRAPH_DECODER_CACHE.items()
                if k[0] == id(target_model) or v.model is target_model
            ]
            for k in keys:
                del graph_dec_mod._GRAPH_DECODER_CACHE[k]
            return len(keys)

        graph_dec_mod.clear_graph_decoder_cache = _fake_clear_cache
        mods["megatron_kl0.rollout.graph_decode"] = graph_dec_mod

        # Stub GPU-only patch modules while keeping REAL tiled.py, indexer_tiles.py, sparse_output.py
        persistent_mod = types.ModuleType("megatron_kl0.kernels.persistent_dsa")
        persistent_mod.persistent = lambda q, *a, **kw: "persistent"

        kda_state = {"installed": False}
        causal_kda_mod = types.ModuleType("megatron_kl0.kernels.causal_kda")
        causal_kda_mod.install = lambda _d: kda_state.__setitem__("installed", True)
        causal_kda_mod.uninstall = lambda: kda_state.__setitem__("installed", False)

        fast_dsa_mod = types.ModuleType("megatron_kl0.kernels.fast_dsa")

        def _install_fast_dsa():
            origs = ((attn_mod, "pooled_indexer_topk", attn_mod.pooled_indexer_topk),)
            attn_mod.pooled_indexer_topk = lambda *a, **kw: "fast_dsa"
            return origs

        fast_dsa_mod.install = _install_fast_dsa

        sparse_order_mod = types.ModuleType("megatron_kl0.kernels.sparse_order")

        def _install_sparse_order():
            origs = ((attn_mod, "pooled_indexer_topk", attn_mod.pooled_indexer_topk),)
            attn_mod.pooled_indexer_topk = lambda *a, **kw: "sparse_order"
            return origs

        sparse_order_mod.install = _install_sparse_order

        fast_mhc_mod = types.ModuleType("megatron_kl0.kernels.fast_mhc")

        def _install_fast_mhc():
            op, oq = glm5_next_mod.mhc_pre, glm5_next_mod.mhc_post
            glm5_next_mod.mhc_pre = lambda *a, **kw: "fast_mhc_pre"
            glm5_next_mod.mhc_post = lambda *a, **kw: "fast_mhc_post"
            return op, oq

        fast_mhc_mod.install = _install_fast_mhc

        mhc_tiles_mod = types.ModuleType("megatron_kl0.determinism.mhc_tiles")

        def _install_mhc_tiles():
            op = glm5_next_mod.mhc_pre
            glm5_next_mod.mhc_pre = lambda *a, **kw: "mhc_tiles_pre"
            return op

        mhc_tiles_mod.install = _install_mhc_tiles

        router_tiles_mod = types.ModuleType("megatron_kl0.determinism.router_tiles")

        def _install_router(model, *, tile=128):
            orig = model.router.gating
            model.router.gating = lambda x: x
            return [(model.router, orig)]

        router_tiles_mod.install = _install_router

        fast_moe_mod = types.ModuleType("megatron_kl0.determinism.fast_moe_pad")

        def _install_fast_moe(model, cap, **kw):
            orig = _FakeTEGroupedMLP.forward
            _FakeTEGroupedMLP.forward = lambda self, *a, **kw: "fast_moe"
            return orig

        fast_moe_mod.install_fast = _install_fast_moe

        fixed_moe_mod = types.ModuleType("megatron_kl0.determinism.fixed_moe")

        def _install_fixed_moe(model, cap, **kw):
            orig = _FakeTEGroupedMLP.forward
            _FakeTEGroupedMLP.forward = lambda self, *a, **kw: "fixed_moe"
            return orig

        fixed_moe_mod.install = _install_fixed_moe

        resp_lp_state = {"installed": False, "triton": None}
        resp_lp_mod = types.ModuleType("megatron_kl0.training.resp_logprob")

        def _install_resp_lp(*, use_triton=False):
            resp_lp_state["installed"] = True
            resp_lp_state["triton"] = use_triton

        def _uninstall_resp_lp():
            resp_lp_state["installed"] = False
            resp_lp_state["triton"] = None

        resp_lp_mod.install = _install_resp_lp
        resp_lp_mod.uninstall = _uninstall_resp_lp

        fla_at_state = {"installed": False}
        fla_at_mod = types.ModuleType("megatron_kl0.determinism.fla_autotune")

        def _install_fla_at():
            fla_at_state["installed"] = True

            def _restore():
                fla_at_state["installed"] = False

            return {"fla.modules.l2norm.l2norm_fwd_kernel": "BT: 8, num_warps: 2"}, _restore

        fla_at_mod.install = _install_fla_at

        deep_ep_mod = types.ModuleType("deep_ep")

        class _FakeEPBuffer:
            def dispatch(self, *a, **kw):
                return a

            def combine(self, *a, **kw):
                return a

        deep_ep_mod.Buffer = _FakeEPBuffer

        dg_state = {"installed": False}
        deepgemm_moe_mod = types.ModuleType("megatron_kl0.kernels.deepgemm_moe")

        def _fake_install_deepgemm(target_model, *, jit_isolated_root=None):
            dg_state["installed"] = True

            class _FakeDGCtrl:
                num_layers = 1
                jit_cache_info = {"dir": str(jit_isolated_root or "/tmp"), "mode": "reuse", "isolated": False}

                def uninstall(self_ctrl):
                    dg_state["installed"] = False

            return _FakeDGCtrl()

        deepgemm_moe_mod.install_deepgemm_experts = _fake_install_deepgemm

        mods.update(
            {
                "deep_ep": deep_ep_mod,
                "megatron_kl0.kernels.deepgemm_moe": deepgemm_moe_mod,
                "megatron_kl0.kernels.persistent_dsa": persistent_mod,
                "megatron_kl0.kernels.causal_kda": causal_kda_mod,
                "megatron_kl0.kernels.fast_dsa": fast_dsa_mod,
                "megatron_kl0.kernels.sparse_order": sparse_order_mod,
                "megatron_kl0.kernels.fast_mhc": fast_mhc_mod,
                "megatron_kl0.determinism.fla_autotune": fla_at_mod,
                "megatron_kl0.determinism.mhc_tiles": mhc_tiles_mod,
                "megatron_kl0.determinism.router_tiles": router_tiles_mod,
                "megatron_kl0.determinism.fast_moe_pad": fast_moe_mod,
                "megatron_kl0.determinism.fixed_moe": fixed_moe_mod,
                "megatron_kl0.training.resp_logprob": resp_lp_mod,
            }
        )

        model = _FakeModel()
        compat_model = _FakeModel(dispatcher=_FakeAlltoAllDispatcher())
        other_model = _FakeModel()
        orig_attn_fwd = model.attn_proj.forward
        orig_mlp_fwd = model.mlp.forward
        orig_out_fwd = model.output_layer.forward
        orig_router_gating = model.router.gating

        with tempfile.TemporaryDirectory() as td:
            kda_dir = Path(td) / "kda"

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.dict(sys.modules, mods))
                import megatron_kl0.determinism as det_pkg
                import megatron_kl0.kernels as kernels_pkg
                import megatron_kl0.training as train_pkg

                stack.enter_context(patch.object(kernels_pkg, "persistent_dsa", persistent_mod, create=True))
                stack.enter_context(patch.object(kernels_pkg, "deepgemm_moe", deepgemm_moe_mod, create=True))
                stack.enter_context(patch.object(kernels_pkg, "causal_kda", causal_kda_mod, create=True))
                stack.enter_context(patch.object(kernels_pkg, "fast_dsa", fast_dsa_mod, create=True))
                stack.enter_context(patch.object(kernels_pkg, "sparse_order", sparse_order_mod, create=True))
                stack.enter_context(patch.object(kernels_pkg, "fast_mhc", fast_mhc_mod, create=True))
                stack.enter_context(patch.object(det_pkg, "fla_autotune", fla_at_mod, create=True))
                stack.enter_context(patch.object(det_pkg, "mhc_tiles", mhc_tiles_mod, create=True))
                stack.enter_context(patch.object(det_pkg, "router_tiles", router_tiles_mod, create=True))
                stack.enter_context(patch.object(det_pkg, "fast_moe_pad", fast_moe_mod, create=True))
                stack.enter_context(patch.object(det_pkg, "fixed_moe", fixed_moe_mod, create=True))
                stack.enter_context(patch.object(train_pkg, "resp_logprob", resp_lp_mod, create=True))

                # Reload real tiled/indexer_tiles/sparse_output against our fake torch
                saved_real = {
                    name: sys.modules.pop(name, None)
                    for name in (
                        "megatron_kl0.determinism.tiled",
                        "megatron_kl0.determinism.indexer_tiles",
                        "megatron_kl0.training.sparse_output",
                    )
                }
                try:
                    tiled_mod = importlib.import_module("megatron_kl0.determinism.tiled")
                    idx_mod = importlib.import_module("megatron_kl0.determinism.indexer_tiles")
                    so_mod = importlib.import_module("megatron_kl0.training.sparse_output")
                    stack.enter_context(patch.object(det_pkg, "tiled", tiled_mod, create=True))
                    stack.enter_context(patch.object(det_pkg, "indexer_tiles", idx_mod, create=True))
                    stack.enter_context(patch.object(train_pkg, "sparse_output", so_mod, create=True))

                    def _assert_clean():
                        self.assertTrue(fake_torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
                        self.assertIs(sparse_mla.sparse_mla_bwd, native_bwd)
                        self.assertFalse(kda_state["installed"])
                        self.assertFalse(fla_at_state["installed"])
                        self.assertIs(attn_mod.pooled_indexer_topk, orig_pooled_topk)
                        self.assertIs(_FakePooledIndexer.forward, orig_indexer_fwd)
                        self.assertIsNone(idx_mod.get_active_tile())
                        self.assertEqual(model.attn_proj.forward, orig_attn_fwd)
                        self.assertEqual(model.mlp.forward, orig_mlp_fwd)
                        self.assertEqual(model.output_layer.forward, orig_out_fwd)
                        self.assertFalse(hasattr(model.attn_proj, "_megatron_kl0_raw_forward"))
                        self.assertFalse(hasattr(model.mlp, "_megatron_kl0_raw_forward"))
                        self.assertFalse(hasattr(model.output_layer, "_megatron_kl0_raw_forward"))
                        self.assertEqual(model.router.gating, orig_router_gating)
                        self.assertIs(glm5_next_mod.mhc_pre, orig_mhc_pre)
                        self.assertIs(glm5_next_mod.mhc_post, orig_mhc_post)
                        self.assertIs(_FakeTEGroupedMLP.forward, orig_moe_fwd)
                        self.assertIs(slime_model.get_batch, orig_get_batch)
                        self.assertFalse(resp_lp_state["installed"])
                        self.assertFalse(dg_state["installed"])

                    # 1. Install default (deepep + deepgemm) -> populate graph cache -> uninstall
                    r_def_1 = install_kl0(model, KL0Config.preset("default"), kda_cache_dir=kda_dir)
                    self.assertEqual(r_def_1["tiled_mhc"], "triton_fast_mhc")
                    self.assertTrue(fla_at_state["installed"])
                    self.assertTrue(dg_state["installed"])
                    self.assertEqual(r_def_1["moe_dispatcher"], "deepep")
                    self.assertEqual(r_def_1["moe_dispatcher_verified"]["dispatcher"], "deepep")
                    self.assertEqual(r_def_1["moe_expert_gemm"], "deepgemm")
                    self.assertEqual(r_def_1["moe_expert_gemm_backward"], "te")
                    self.assertIn("deepgemm_jit_cache", r_def_1)
                    self.assertIn("fla_autotune", r_def_1)
                    self.assertEqual(r_def_1["stable_dsa_index"], "triton_fast_dsa")
                    self.assertTrue(r_def_1["moe_pad"]["fast_eval"])
                    self.assertEqual(idx_mod.get_active_tile(), 128)
                    self.assertIsNot(_FakePooledIndexer.forward, orig_indexer_fwd)
                    self.assertTrue(hasattr(model.attn_proj, "_megatron_kl0_raw_forward"))
                    graph_dec_mod._GRAPH_DECODER_CACHE[(id(model), 4, 128, 4096, True)] = types.SimpleNamespace(
                        model=model
                    )
                    graph_dec_mod._GRAPH_DECODER_CACHE[(id(other_model), 4, 128, 4096, True)] = types.SimpleNamespace(
                        model=other_model
                    )
                    r_def_1.uninstall()
                    _assert_clean()
                    self.assertNotIn((id(model), 4, 128, 4096, True), graph_dec_mod._GRAPH_DECODER_CACHE)
                    self.assertIn((id(other_model), 4, 128, 4096, True), graph_dec_mod._GRAPH_DECODER_CACHE)

                    # 2. Install compat (alltoall + te) in same process -> uninstall
                    r_compat = install_kl0(compat_model, KL0Config.preset("compat"), kda_cache_dir=kda_dir)
                    self.assertEqual(r_compat["tiled_mhc"], "mhc_tiles")
                    self.assertEqual(r_compat["stable_dsa_index"], "sparse_order")
                    self.assertFalse(r_compat["moe_pad"]["fast_eval"])
                    self.assertFalse(resp_lp_state["triton"])
                    self.assertFalse(dg_state["installed"])
                    self.assertEqual(r_compat["moe_dispatcher"], "alltoall")
                    self.assertEqual(r_compat["moe_expert_gemm"], "te")
                    self.assertEqual(idx_mod.get_active_tile(), 128)
                    r_compat.uninstall()
                    _assert_clean()

                    # 3. Re-install default in same process -> uninstall
                    r_def_2 = install_kl0(model, KL0Config.preset("default"), kda_cache_dir=kda_dir)
                    self.assertEqual(r_def_2["tiled_mhc"], "triton_fast_mhc")
                    self.assertEqual(r_def_2["stable_dsa_index"], "triton_fast_dsa")
                    self.assertTrue(resp_lp_state["triton"])
                    self.assertTrue(dg_state["installed"])
                    self.assertEqual(idx_mod.get_active_tile(), 128)
                    r_def_2.uninstall()
                    _assert_clean()
                finally:
                    for name, prev in saved_real.items():
                        if prev is not None:
                            sys.modules[name] = prev
                        else:
                            sys.modules.pop(name, None)

    def test_indexer_tiles_active_tile_policy_and_restore(self):
        fake_torch = _fake_torch_module()
        fake_torch_nn = types.ModuleType("torch.nn")
        fake_torch_nn.functional = types.SimpleNamespace(linear=lambda x, w: x)
        fake_torch.nn = fake_torch_nn
        fake_torch.no_grad = lambda: (lambda fn: fn)

        slime_plugins = types.ModuleType("slime_plugins")
        slime_models = types.ModuleType("slime_plugins.models")
        glm5_next_pkg = types.ModuleType("slime_plugins.models.glm5_next")
        attn_mod = types.ModuleType("slime_plugins.models.glm5_next.attention")

        class _FakePooledIndexer:
            def forward(self, *a, **kw):
                return "orig_indexer"

        orig_indexer_fwd = _FakePooledIndexer.forward
        attn_mod.PooledIndexer = _FakePooledIndexer
        glm5_next_pkg.attention = attn_mod
        slime_models.glm5_next = glm5_next_pkg
        slime_plugins.models = slime_models

        mods = {
            "torch": fake_torch,
            "torch.nn": fake_torch_nn,
            "slime_plugins": slime_plugins,
            "slime_plugins.models": slime_models,
            "slime_plugins.models.glm5_next": glm5_next_pkg,
            "slime_plugins.models.glm5_next.attention": attn_mod,
        }

        saved_idx = sys.modules.pop("megatron_kl0.determinism.indexer_tiles", None)
        try:
            with patch.dict(sys.modules, mods):
                idx_mod = importlib.import_module("megatron_kl0.determinism.indexer_tiles")
                self.assertIsNone(idx_mod.get_active_tile())
                undo = idx_mod.install(tile=128)
                self.assertEqual(idx_mod.get_active_tile(), 128)
                self.assertIsNot(_FakePooledIndexer.forward, orig_indexer_fwd)

                undo()
                self.assertIsNone(idx_mod.get_active_tile())
                self.assertIs(_FakePooledIndexer.forward, orig_indexer_fwd)
        finally:
            if saved_idx is not None:
                sys.modules["megatron_kl0.determinism.indexer_tiles"] = saved_idx
            else:
                sys.modules.pop("megatron_kl0.determinism.indexer_tiles", None)

    def test_subinstaller_failures_leave_zero_residual_mutations(self):
        fake_torch = _fake_torch_module()
        fake_torch_nn = types.ModuleType("torch.nn")
        fake_torch_nn.Linear = type("_FakeLinear", (), {})
        fake_torch_nn.functional = types.SimpleNamespace(linear=lambda x, w: x)
        fake_torch.nn = fake_torch_nn
        fake_torch.distributed = types.SimpleNamespace()

        slime_pkg = types.ModuleType("slime")
        slime_be = types.ModuleType("slime.backends")
        slime_mu = types.ModuleType("slime.backends.megatron_utils")
        slime_model = types.ModuleType("slime.backends.megatron_utils.model")
        slime_loss = types.ModuleType("slime.backends.megatron_utils.loss")
        slime_utils = types.ModuleType("slime.utils")
        slime_ppo = types.ModuleType("slime.utils.ppo_utils")
        orig_get_batch = lambda *a, **kw: {}
        orig_get_lp = lambda *a, **kw: None
        orig_all_reduce = lambda *a, **kw: None
        slime_model.get_batch = orig_get_batch
        slime_loss.get_log_probs_and_entropy = orig_get_lp
        slime_ppo._maybe_all_reduce = orig_all_reduce
        slime_utils.ppo_utils = slime_ppo

        megatron_pkg = types.ModuleType("megatron")
        megatron_core = types.ModuleType("megatron.core")
        megatron_core.mpu = types.SimpleNamespace()

        class _NoOutputModel:
            def named_modules(self):
                return []

        mods = {
            "torch": fake_torch,
            "torch.nn": fake_torch_nn,
            "torch.distributed": fake_torch.distributed,
            "slime": slime_pkg,
            "slime.backends": slime_be,
            "slime.backends.megatron_utils": slime_mu,
            "slime.backends.megatron_utils.model": slime_model,
            "slime.backends.megatron_utils.loss": slime_loss,
            "slime.utils": slime_utils,
            "slime.utils.ppo_utils": slime_ppo,
            "megatron": megatron_pkg,
            "megatron.core": megatron_core,
        }

        cfg = KL0Config(
            dsa_backward="atomic",
            causal_kda=False,
            pin_fla_autotune=False,
            stable_dsa_index=False,
            tiled_linear=False,
            tiled_mhc=False,
            tiled_router=False,
            tiled_indexer=False,
            disable_bf16_reduced_precision=True,
            moe_capacity_rows=0,
            response_only_logprob=False,
            sparse_output_layer=True,
            triton_det_logprob=False,
            fast_mhc=False,
            fast_dsa=False,
            fast_moe_pad=False,
            piecewise_graph_decode=False,
            moe_mask_dummy=False,
            moe_dispatcher="alltoall",
            moe_expert_gemm="te",
        )

        saved_so = sys.modules.pop("megatron_kl0.training.sparse_output", None)
        saved_rlp = sys.modules.pop("megatron_kl0.training.resp_logprob", None)
        saved_tiled = sys.modules.pop("megatron_kl0.determinism.tiled", None)
        try:
            with patch.dict(sys.modules, mods):
                tiled_mod = importlib.import_module("megatron_kl0.determinism.tiled")
                so_mod = importlib.import_module("megatron_kl0.training.sparse_output")
                rlp_mod = importlib.import_module("megatron_kl0.training.resp_logprob")
                import megatron_kl0.determinism as det_pkg
                import megatron_kl0.kernels as kernels_pkg
                import megatron_kl0.training as train_pkg

                with patch.object(det_pkg, "tiled", tiled_mod, create=True), patch.object(
                    train_pkg, "sparse_output", so_mod, create=True
                ):
                    # 1. Model missing output_layer -> fails inside sparse_output.install()
                    with patch.object(KL0Config, "validate", return_value=cfg):
                        with self.assertRaisesRegex(AssertionError, "No output_layer module found"):
                            install_kl0(_NoOutputModel(), config=cfg)
                    self.assertIs(slime_model.get_batch, orig_get_batch)
                    self.assertTrue(fake_torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)

                # 2. resp_logprob.install(use_triton=True) failing to import det_logprob
                # must NOT leave ppo_utils._maybe_all_reduce mutated.
                had_det_attr = hasattr(kernels_pkg, "det_logprob")
                orig_det_attr = getattr(kernels_pkg, "det_logprob", None)
                if had_det_attr:
                    delattr(kernels_pkg, "det_logprob")
                try:
                    with patch.dict(sys.modules, {"megatron_kl0.kernels.det_logprob": None}):
                        with self.assertRaises(ImportError):
                            rlp_mod.install(use_triton=True)
                finally:
                    if had_det_attr:
                        setattr(kernels_pkg, "det_logprob", orig_det_attr)
                self.assertIs(slime_ppo._maybe_all_reduce, orig_all_reduce)
                self.assertIs(slime_loss.get_log_probs_and_entropy, orig_get_lp)

                # Both early and lazy actor imports must use the response-only path
                # while the sparse output layer is active. Leave unrelated hooks alone.
                actor_name = "slime.backends.megatron_utils.actor"
                for order in ("early", "late", "custom"):
                    actor = types.ModuleType(actor_name)
                    custom = object()
                    actor.get_log_probs_and_entropy = custom if order == "custom" else orig_get_lp
                    with self.subTest(order=order), patch.dict(sys.modules, {actor_name: actor}):
                        if order == "late":
                            del sys.modules[actor_name]
                        rlp_mod.install(use_triton=False)
                        active = slime_loss.get_log_probs_and_entropy
                        if order == "late":
                            actor.get_log_probs_and_entropy = active
                            sys.modules[actor_name] = actor
                        self.assertIsNot(active, orig_get_lp)
                        self.assertIs(actor.get_log_probs_and_entropy, custom if order == "custom" else active)
                        self.assertTrue(rlp_mod.uninstall())
                        self.assertIs(actor.get_log_probs_and_entropy, custom if order == "custom" else orig_get_lp)
                        self.assertIs(slime_loss.get_log_probs_and_entropy, orig_get_lp)
        finally:
            for name, prev in (
                ("megatron_kl0.training.sparse_output", saved_so),
                ("megatron_kl0.training.resp_logprob", saved_rlp),
                ("megatron_kl0.determinism.tiled", saved_tiled),
            ):
                if prev is not None:
                    sys.modules[name] = prev
                else:
                    sys.modules.pop(name, None)


if __name__ == "__main__":
    unittest.main()
