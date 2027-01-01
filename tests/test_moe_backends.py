"""Positive and negative CPU + GPU tests for DeepEP dispatcher verification and DeepGEMM expert forward."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from megatron_kl0 import (
    COMPAT_MOE_DISPATCHER,
    COMPAT_MOE_EXPERT_GEMM,
    DEFAULT_MOE_DISPATCHER,
    DEFAULT_MOE_EXPERT_GEMM,
    KL0Config,
    KL0Engine,
    RuntimeContext,
    VALID_MOE_DISPATCHERS,
    VALID_MOE_EXPERT_GEMMS,
    megatron_dispatcher_args,
)
from megatron_kl0.determinism.moe_backends import MoEBackendObserver, verify_moe_dispatcher


def _has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


def _has_cuda_and_deep_gemm() -> bool:
    if not _has_torch() or importlib.util.find_spec("deep_gemm") is None:
        return False
    import torch

    return bool(torch.cuda.is_available())


class _FakeAlltoAllDispatcher:
    def __init__(self, *, cfg=None, comm_manager=None):
        self.config = cfg
        self._comm_manager = comm_manager
        self.dispatch_calls = 0
        self.combine_calls = 0

    def token_dispatch(self, *a, **kw):
        self.dispatch_calls += 1
        return a

    def token_combine(self, *a, **kw):
        self.combine_calls += 1
        return a


_FakeAlltoAllDispatcher.__name__ = "MoEAlltoAllTokenDispatcher"


class _DeepepManager:
    pass


class _DeepepV2Manager:
    pass


class _HybridEPManager:
    pass


class _FakeFlexDispatcher:
    def __init__(self, *, cfg=None, comm_manager=None):
        self.config = cfg
        self._comm_manager = comm_manager
        self.dispatch_calls = 0
        self.combine_calls = 0

    def token_dispatch(self, *a, **kw):
        self.dispatch_calls += 1
        return a

    def token_combine(self, *a, **kw):
        self.combine_calls += 1
        return a


_FakeFlexDispatcher.__name__ = "MoEFlexTokenDispatcher"


class _FakeMoELayer:
    def __init__(self, token_dispatcher, *, training: bool = True):
        self.token_dispatcher = token_dispatcher
        self.training = training
        self.experts = types.SimpleNamespace(linear_fc1=object(), linear_fc2=object())


class _FakeModelWithMoE:
    def __init__(self, layers, *, training: bool = True):
        self._layers = list(layers)
        self.training = training

    def modules(self):
        return [self, *self._layers]


class TestMoEBackendConfigAndScripts(unittest.TestCase):
    def test_dispatcher_args_and_constants(self):
        self.assertEqual(VALID_MOE_DISPATCHERS, ("alltoall", "deepep"))
        self.assertEqual(VALID_MOE_EXPERT_GEMMS, ("te", "deepgemm"))
        self.assertEqual(DEFAULT_MOE_DISPATCHER, "deepep")
        self.assertEqual(DEFAULT_MOE_EXPERT_GEMM, "deepgemm")
        self.assertEqual(COMPAT_MOE_DISPATCHER, "alltoall")
        self.assertEqual(COMPAT_MOE_EXPERT_GEMM, "te")
        self.assertEqual(
            megatron_dispatcher_args("alltoall"),
            ("--moe-token-dispatcher-type", "alltoall"),
        )
        self.assertEqual(
            megatron_dispatcher_args("DeepEP"),
            (
                "--moe-token-dispatcher-type",
                "flex",
                "--moe-enable-deepep",
                "--moe-flex-dispatcher-backend",
                "deepep",
            ),
        )
        with self.assertRaises(ValueError):
            megatron_dispatcher_args("deepepv2")

    def test_native_baseline_does_not_misreport_deepgemm(self):
        from megatron_kl0.bench.e2e import resolve_backend

        with patch.dict(os.environ, {"ROLLOUT_BACKEND": "native_train"}):
            with self.assertRaisesRegex(ValueError, "MOE_EXPERT_GEMM=te"):
                resolve_backend(KL0Config(moe_expert_gemm="deepgemm"))

    def test_launch_scripts_four_arms_and_rejection(self):
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_bin = td_path / "bin"
            fake_bin.mkdir()
            torchrun_stub = fake_bin / "torchrun"
            torchrun_stub.write_text(
                "#!/bin/bash\n"
                "echo KL0_PRESET=${KL0_PRESET-<UNSET>}\n"
                "echo MOE_DISPATCHER=${MOE_DISPATCHER-<UNSET>}\n"
                "echo MOE_EXPERT_GEMM=${MOE_EXPERT_GEMM-<UNSET>}\n"
                "echo DG_JIT_CACHE_DIR=${DG_JIT_CACHE_DIR-<UNSET>}\n"
                "echo MEGATRON_KL0_DEEPGEMM_CACHE_MODE=${MEGATRON_KL0_DEEPGEMM_CACHE_MODE-<UNSET>}\n"
                "echo ARGS=$*\n"
            )
            torchrun_stub.chmod(0o755)

            base_env = {
                "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
                "HF_CHECKPOINT": str(td_path / "hf"),
                "PROMPT_DATA": str(td_path / "prompts.jsonl"),
                "GPUS": "0,1,2,3",
            }

            for script_name in ("run_e2e.sh", "run_kl0.sh"):
                script = repo_root / "scripts" / script_name
                # Default arm enables DeepEP + DeepGEMM.
                env_default = dict(base_env, RUN_DIR=str(td_path / f"{script_name}_default"))
                out = subprocess.check_output(["bash", str(script)], env=env_default, text=True)
                parsed = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
                self.assertEqual(parsed["KL0_PRESET"], "default")
                self.assertEqual(parsed["MOE_DISPATCHER"], "deepep")
                self.assertEqual(parsed["MOE_EXPERT_GEMM"], "deepgemm")
                self.assertIn(
                    "--moe-token-dispatcher-type flex --moe-enable-deepep --moe-flex-dispatcher-backend deepep",
                    parsed["ARGS"],
                )

                # compat preset defaults to alltoall + te.
                env_compat = dict(base_env, RUN_DIR=str(td_path / f"{script_name}_compat"), KL0_PRESET="compat")
                out_c = subprocess.check_output(["bash", str(script)], env=env_compat, text=True)
                p_c = dict(line.split("=", 1) for line in out_c.splitlines() if "=" in line)
                self.assertEqual(p_c["MOE_DISPATCHER"], "alltoall")
                self.assertEqual(p_c["MOE_EXPERT_GEMM"], "te")
                self.assertIn("--moe-token-dispatcher-type alltoall", p_c["ARGS"])
                self.assertNotIn("--moe-enable-deepep", p_c["ARGS"])

                # Single-flag overrides are honored cleanly.
                env_s1 = dict(base_env, RUN_DIR=str(td_path / f"{script_name}_s1"), MOE_DISPATCHER="alltoall")
                p_s1 = dict(
                    line.split("=", 1)
                    for line in subprocess.check_output(["bash", str(script)], env=env_s1, text=True).splitlines()
                    if "=" in line
                )
                self.assertEqual((p_s1["MOE_DISPATCHER"], p_s1["MOE_EXPERT_GEMM"]), ("alltoall", "deepgemm"))

                env_s2 = dict(base_env, RUN_DIR=str(td_path / f"{script_name}_s2"), MOE_EXPERT_GEMM="te")
                p_s2 = dict(
                    line.split("=", 1)
                    for line in subprocess.check_output(["bash", str(script)], env=env_s2, text=True).splitlines()
                    if "=" in line
                )
                self.assertEqual((p_s2["MOE_DISPATCHER"], p_s2["MOE_EXPERT_GEMM"]), ("deepep", "te"))

                env_s3 = dict(
                    base_env,
                    RUN_DIR=str(td_path / f"{script_name}_s3"),
                    KL0_PRESET="compat",
                    MOE_DISPATCHER="deepep",
                    DG_JIT_CACHE_DIR=str(td_path / "dg_cache"),
                    MEGATRON_KL0_DEEPGEMM_CACHE_MODE="isolated",
                )
                p_s3 = dict(
                    line.split("=", 1)
                    for line in subprocess.check_output(["bash", str(script)], env=env_s3, text=True).splitlines()
                    if "=" in line
                )
                self.assertEqual((p_s3["MOE_DISPATCHER"], p_s3["MOE_EXPERT_GEMM"]), ("deepep", "te"))
                self.assertEqual(p_s3["DG_JIT_CACHE_DIR"], str(td_path / "dg_cache"))
                self.assertEqual(p_s3["MEGATRON_KL0_DEEPGEMM_CACHE_MODE"], "isolated")

                # All 4 combinations pass exact dispatcher CLI flags & env vars.
                for disp in ("alltoall", "deepep"):
                    for gemm in ("te", "deepgemm"):
                        env_arm = dict(
                            base_env,
                            RUN_DIR=str(td_path / f"{script_name}_{disp}_{gemm}"),
                            MOE_DISPATCHER=disp,
                            MOE_EXPERT_GEMM=gemm,
                        )
                        out_arm = subprocess.check_output(["bash", str(script)], env=env_arm, text=True)
                        p_arm = dict(line.split("=", 1) for line in out_arm.splitlines() if "=" in line)
                        self.assertEqual(p_arm["MOE_DISPATCHER"], disp)
                        self.assertEqual(p_arm["MOE_EXPERT_GEMM"], gemm)
                        if disp == "deepep":
                            self.assertIn(
                                "--moe-token-dispatcher-type flex --moe-enable-deepep --moe-flex-dispatcher-backend deepep",
                                p_arm["ARGS"],
                            )
                        else:
                            self.assertIn("--moe-token-dispatcher-type alltoall", p_arm["ARGS"])

                # Invalid values fail closed before torchrun.
                bad_p = subprocess.run(
                    ["bash", str(script)],
                    env=dict(base_env, RUN_DIR=str(td_path / f"{script_name}_bad_p"), KL0_PRESET="bogus"),
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(bad_p.returncode, 0)
                self.assertIn("Unsupported KL0_PRESET", bad_p.stderr)

                bad_d = subprocess.run(
                    ["bash", str(script)],
                    env=dict(base_env, RUN_DIR=str(td_path / f"{script_name}_bad_d"), MOE_DISPATCHER="hybridep"),
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(bad_d.returncode, 0)
                self.assertIn("Unsupported MOE_DISPATCHER", bad_d.stderr)

                bad_g = subprocess.run(
                    ["bash", str(script)],
                    env=dict(base_env, RUN_DIR=str(td_path / f"{script_name}_bad_g"), MOE_EXPERT_GEMM="triton"),
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(bad_g.returncode, 0)
                self.assertIn("Unsupported MOE_EXPERT_GEMM", bad_g.stderr)

            # run_e2e.sh native_train defaults to alltoall + te, allows MOE_DISPATCHER=deepep, rejects deepgemm.
            e2e = repo_root / "scripts" / "run_e2e.sh"
            p_nt = dict(
                line.split("=", 1)
                for line in subprocess.check_output(
                    ["bash", str(e2e)],
                    env=dict(base_env, RUN_DIR=str(td_path / "e2e_nt"), ROLLOUT_BACKEND="native_train"),
                    text=True,
                ).splitlines()
                if "=" in line
            )
            self.assertEqual((p_nt["MOE_DISPATCHER"], p_nt["MOE_EXPERT_GEMM"]), ("alltoall", "te"))

            bad_nt = subprocess.run(
                ["bash", str(e2e)],
                env=dict(
                    base_env,
                    RUN_DIR=str(td_path / "e2e_nt_bad"),
                    ROLLOUT_BACKEND="native_train",
                    MOE_EXPERT_GEMM="deepgemm",
                ),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_nt.returncode, 0)
            self.assertIn("MOE_EXPERT_GEMM=te", bad_nt.stderr)


class TestDispatcherVerificationAndObserver(unittest.TestCase):
    def _fake_deep_ep_mod(self):
        mod = types.ModuleType("deep_ep")

        class _Buffer:
            def dispatch(self, *a, **kw):
                return "ep_dispatch"

            def combine(self, *a, **kw):
                return "ep_combine"

            def low_latency_dispatch(self, *a, **kw):
                return "ll_dispatch"

            def low_latency_combine(self, *a, **kw):
                return "ll_combine"

        mod.Buffer = _Buffer
        return mod

    def test_verify_alltoall_and_deepep_positive_and_negative(self):
        a2a_cfg = types.SimpleNamespace(moe_token_dispatcher_type="alltoall", moe_enable_deepep=False)
        a2a_model = _FakeModelWithMoE([_FakeMoELayer(_FakeAlltoAllDispatcher(cfg=a2a_cfg))])
        res_a = verify_moe_dispatcher(a2a_model, "alltoall", args=a2a_cfg)
        self.assertTrue(res_a["verified"])
        self.assertEqual(res_a["dispatcher"], "alltoall")
        self.assertEqual(res_a["moe_layers"], 1)

        ep_cfg = types.SimpleNamespace(
            moe_token_dispatcher_type="flex",
            moe_enable_deepep=True,
            moe_flex_dispatcher_backend="deepep",
        )
        ep_model = _FakeModelWithMoE([_FakeMoELayer(_FakeFlexDispatcher(cfg=ep_cfg, comm_manager=_DeepepManager()))])
        with patch.dict(sys.modules, {"deep_ep": self._fake_deep_ep_mod()}):
            res_ep = verify_moe_dispatcher(ep_model, "deepep", args=ep_cfg)
        self.assertTrue(res_ep["verified"])
        self.assertEqual(res_ep["dispatcher"], "deepep")
        self.assertEqual(res_ep["comm_managers"], ["_DeepepManager"])

        # Negative 1: asking deepep on AlltoAll model fails closed (no fake activation).
        with self.assertRaisesRegex(RuntimeError, "MoEFlexTokenDispatcher"):
            verify_moe_dispatcher(a2a_model, "deepep", check_deep_ep_import=False)

        # Negative 2: asking alltoall on Flex/DeepEP model fails closed (no silent mismatch).
        with self.assertRaisesRegex(RuntimeError, "MOE_DISPATCHER=alltoall mismatch"):
            verify_moe_dispatcher(ep_model, "alltoall")

        # Negative 3: wrong flex comm manager (_DeepepV2Manager / _HybridEPManager / None) fails closed.
        for bad_cm in (_DeepepV2Manager(), _HybridEPManager(), None):
            bad_model = _FakeModelWithMoE([_FakeMoELayer(_FakeFlexDispatcher(cfg=ep_cfg, comm_manager=bad_cm))])
            with self.assertRaisesRegex(RuntimeError, "_DeepepManager"):
                verify_moe_dispatcher(bad_model, "deepep", check_deep_ep_import=False)

        # Negative 4: 0 MoE layers with deepep fails closed.
        dense_model = _FakeModelWithMoE([])
        with self.assertRaisesRegex(RuntimeError, "found 0"):
            verify_moe_dispatcher(dense_model, "deepep", check_deep_ep_import=False)
        self.assertEqual(verify_moe_dispatcher(dense_model, "alltoall")["moe_layers"], 0)

        # Negative 5: args mismatch fails closed before model pass.
        with self.assertRaisesRegex(RuntimeError, "pre-construction Megatron args"):
            verify_moe_dispatcher(ep_model, "deepep", args=a2a_cfg, check_deep_ep_import=False)
        with self.assertRaisesRegex(RuntimeError, "conflicts with built Megatron args"):
            verify_moe_dispatcher(a2a_model, "alltoall", args=ep_cfg)

        # Negative 6: missing deep_ep module fails closed with actionable hint when check_deep_ep_import=True.
        with patch.dict(sys.modules, {"deep_ep": None}):
            with self.assertRaises(RuntimeError) as cm:
                verify_moe_dispatcher(ep_model, "deepep", args=ep_cfg, check_deep_ep_import=True)
            self.assertIn("deep_ep", str(cm.exception))
            self.assertIn("MOE_DISPATCHER=alltoall", str(cm.exception))
            self.assertIn("KL0_PRESET=compat", str(cm.exception))

    def test_kl0_engine_passes_ctx_args_to_install_kl0(self):
        fake_args = types.SimpleNamespace(moe_token_dispatcher_type="alltoall")
        model = _FakeModelWithMoE([])
        ctx = RuntimeContext(
            rank=0,
            local_rank=0,
            world_size=1,
            run_dir=Path("/tmp/kl0_args_test"),
            args=fake_args,
            models=[model],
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
        cfg = KL0Config(moe_dispatcher="deepep")
        engine = KL0Engine(ctx, cfg)
        with patch("megatron_kl0.engine.install_kl0") as mock_install:
            engine.open()
            mock_install.assert_called_once_with(
                model,
                cfg,
                kda_cache_dir=Path("/tmp/kl0_args_test/kda0"),
                pin_config_dir=None,
                args=fake_args,
            )

    def test_evidence_failure_restores_hooks_and_allows_retry(self):
        gl = types.SimpleNamespace(general_grouped_gemm=lambda: None)
        original = gl.general_grouped_gemm
        with tempfile.TemporaryDirectory() as tmp:
            obs = MoEBackendObserver(
                None,
                KL0Config(moe_dispatcher="alltoall", moe_expert_gemm="te"),
                grouped_linear_module=gl,
                evidence_dir=Path(tmp),
                rank=0,
            )
            with patch.object(obs, "flush_evidence", side_effect=OSError("full")):
                with self.assertRaises(OSError):
                    obs.install()
            self.assertIs(gl.general_grouped_gemm, original)
            obs.install()
            self.assertIsNot(gl.general_grouped_gemm, original)
            with patch.object(obs, "snapshot", side_effect=OSError("full")), self.assertLogs(level="ERROR"):
                obs.uninstall()
            self.assertIs(gl.general_grouped_gemm, original)

    def test_moe_backend_observer_counts_and_uninstall(self):
        ep_cfg = types.SimpleNamespace(
            moe_token_dispatcher_type="flex",
            moe_enable_deepep=True,
            moe_flex_dispatcher_backend="deepep",
        )
        td = _FakeFlexDispatcher(cfg=ep_cfg, comm_manager=_DeepepManager())
        layer = _FakeMoELayer(td, training=False)
        model = _FakeModelWithMoE([layer], training=False)
        deep_ep_mod = self._fake_deep_ep_mod()
        orig_ep_dispatch = deep_ep_mod.Buffer.dispatch

        gl_mod = types.SimpleNamespace(general_grouped_gemm=lambda *a, **kw: "te")
        orig_ggg = gl_mod.general_grouped_gemm
        cfg = KL0Config(moe_dispatcher="deepep", moe_expert_gemm="te")

        with tempfile.TemporaryDirectory() as tmpdir:
            obs = MoEBackendObserver(
                model,
                cfg,
                evidence_dir=Path(tmpdir),
                grouped_linear_module=gl_mod,
                deep_ep_module=deep_ep_mod,
                rank=3,
            )
            with obs:
                td.token_dispatch("x")
                deep_ep_mod.Buffer().dispatch("x")
                gl_mod.general_grouped_gemm(single_output=True, layout="TN", grad=False)
                td.token_combine("x")
                deep_ep_mod.Buffer().combine("x")

                layer.training = True
                model.training = True
                gl_mod.general_grouped_gemm(single_output=True, layout="TN", grad=False)
                gl_mod.general_grouped_gemm(single_output=False, layout="NN", grad=True)

                snap = obs.snapshot()
                self.assertEqual(snap["rank"], 3)
                self.assertEqual(snap["counts"]["eval.token_dispatch"], 1)
                self.assertEqual(snap["counts"]["eval.token_combine"], 1)
                self.assertEqual(snap["counts"]["eval.deepep_dispatch"], 1)
                self.assertEqual(snap["counts"]["eval.deepep_combine"], 1)
                self.assertEqual(snap["counts"]["eval.te_forward"], 1)
                self.assertEqual(snap["counts"]["train.te_forward"], 1)
                self.assertEqual(snap["counts"]["te_backward"], 1)

            # Uninstall must restore all patched attributes cleanly and flush evidence JSON.
            self.assertIs(deep_ep_mod.Buffer.dispatch, orig_ep_dispatch)
            self.assertIs(gl_mod.general_grouped_gemm, orig_ggg)
            self.assertNotIn("token_dispatch", td.__dict__)
            self.assertTrue((Path(tmpdir) / "moe_backend_rank3.json").exists())


@unittest.skipUnless(_has_torch(), "requires PyTorch")
class TestPaddingMaskAndDeepGemmCPU(unittest.TestCase):
    def test_slice_padding_mask_and_sliced_dp_alltoall_and_flex(self):
        import torch

        from megatron_kl0.rollout.cache.batched_cache_v2 import BatchedDualRolloutV2, _slice_padding_mask

        # Direct helper tests: [1, tile] (batch-first), [tile, 1] (seq-first), [tile], None, invalid.
        pm_bs = torch.arange(16).reshape(1, 16)
        self.assertTrue(torch.equal(_slice_padding_mask(pm_bs, 16, 6, None), pm_bs[:, :6]))
        idx = torch.tensor([1, 4, 9], dtype=torch.long)
        self.assertTrue(torch.equal(_slice_padding_mask(pm_bs, 16, None, idx), torch.tensor([[1, 4, 9]])))

        pm_sb = torch.arange(16).reshape(16, 1)
        self.assertTrue(torch.equal(_slice_padding_mask(pm_sb, 16, 6, None), pm_sb[:6]))
        self.assertTrue(torch.equal(_slice_padding_mask(pm_sb, 16, None, idx), torch.tensor([[1], [4], [9]])))

        pm_1d = torch.arange(16)
        self.assertTrue(torch.equal(_slice_padding_mask(pm_1d, 16, 5, None), pm_1d[:5]))
        self.assertIsNone(_slice_padding_mask(None, 16, 5, None))
        with self.assertRaises(ValueError):
            _slice_padding_mask(torch.zeros(2, 5), 16, 4, None)

        # End-to-end _install_moe_mask_hooks test on both AlltoAll (3-arg) and Flex (4-arg pos/kw).
        a2a_seen = []

        class _A2ADisp:
            def dispatch_preprocess(self, hidden_states, routing_map, probs):
                a2a_seen.append((hidden_states.shape, routing_map.shape, probs.shape))
                return "a2a_ok"

            def combine_postprocess(self, x):
                return x

        flex_seen = []

        class _FlexDisp:
            def dispatch_preprocess(self, hidden_states, routing_map, probs, padding_mask=None):
                flex_seen.append(
                    (
                        hidden_states.shape,
                        routing_map.shape,
                        probs.shape,
                        None if padding_mask is None else padding_mask.clone(),
                    )
                )
                return "flex_ok"

            def combine_postprocess(self, x):
                return x

        class _KeywordFlex(_FlexDisp):
            def dispatch_preprocess(self, hs, rm, pr, *, padding_mask):
                return super().dispatch_preprocess(hs, rm, pr, padding_mask)

        td_kw = _KeywordFlex()
        td_a2a = _A2ADisp()
        td_flex = _FlexDisp()

        cache = object.__new__(BatchedDualRolloutV2)
        cache._mask_dummy = True
        cache.batch_size = 4
        cache.tile = 16
        cache._in_decode = True
        cache._active_slots = None
        cache._active_slots_gpu = None
        cache._orig_routes = []
        cache.moe_layers = [
            types.SimpleNamespace(token_dispatcher=td_kw),
            types.SimpleNamespace(token_dispatcher=td_a2a),
            types.SimpleNamespace(token_dispatcher=td_flex),
        ]
        cache._install_moe_mask_hooks()

        hs = torch.randn(16, 1, 8)
        rm = torch.ones(16, 2, dtype=torch.bool)
        pr = torch.ones(16, 2)
        pm = torch.arange(16).reshape(1, 16)

        # 1. AlltoAll 3-arg call during fixed decode slices to B=4 without passing padding_mask.
        self.assertEqual(td_a2a.dispatch_preprocess(hs, rm, pr), "a2a_ok")
        self.assertEqual(a2a_seen[-1], ((4, 1, 8), (4, 2), (4, 2)))

        self.assertEqual(td_kw.dispatch_preprocess(hs, rm, pr, padding_mask=pm), "flex_ok")
        self.assertTrue(torch.equal(flex_seen[-1][3], pm[:, :4]))

        # 2. Flex 4-arg keyword & positional calls slice [1, 16] -> [1, 4].
        self.assertEqual(td_flex.dispatch_preprocess(hs, rm, pr, padding_mask=pm), "flex_ok")
        self.assertEqual(flex_seen[-1][0], (4, 1, 8))
        self.assertTrue(torch.equal(flex_seen[-1][3], torch.tensor([[0, 1, 2, 3]])))

        self.assertEqual(td_flex.dispatch_preprocess(hs, rm, pr, pm), "flex_ok")
        self.assertTrue(torch.equal(flex_seen[-1][3], torch.tensor([[0, 1, 2, 3]])))

        self.assertEqual(td_flex.dispatch_preprocess(hs, rm, pr, padding_mask=None), "flex_ok")
        self.assertIsNone(flex_seen[-1][3])

        # 3. Continuous batching active_slots=[2, 5, 11] selects exact columns.
        cache._active_slots = [2, 5, 11]
        cache._active_slots_gpu = None
        td_flex.dispatch_preprocess(hs, rm, pr, padding_mask=pm)
        self.assertEqual(flex_seen[-1][0], (3, 1, 8))
        self.assertTrue(torch.equal(flex_seen[-1][3], torch.tensor([[2, 5, 11]])))

        # 4. Duplicate positional + keyword padding_mask raises TypeError.
        with self.assertRaises(TypeError):
            td_flex.dispatch_preprocess(hs, rm, pr, pm, padding_mask=pm)

        # 5. Prefill (_in_decode=False) passes full un-sliced tensors & mask.
        cache._in_decode = False
        td_flex.dispatch_preprocess(hs, rm, pr, padding_mask=pm)
        self.assertEqual(flex_seen[-1][0], (16, 1, 8))
        self.assertTrue(torch.equal(flex_seen[-1][3], pm))

    def test_prepare_grouped_weights_zero_copy_live_update_and_non_stale_copy(self):
        import torch

        from megatron_kl0.kernels.deepgemm_moe import prepare_grouped_inputs, prepare_grouped_weights

        cache = {}
        from collections import OrderedDict

        vc = OrderedDict()

        # 1. Forward-contiguous weights -> zero-copy view_fwd, live mutation visible!
        flat_fwd = torch.randn(4, 16, 32, dtype=torch.bfloat16)
        ws_fwd = [flat_fwd[i] for i in range(4)]
        packed_f, rev_f, kind_f = prepare_grouped_weights(ws_fwd, view_cache=vc)
        self.assertEqual((rev_f, kind_f), (False, "view_fwd"))
        self.assertEqual(packed_f.untyped_storage().data_ptr(), flat_fwd.untyped_storage().data_ptr())
        ws_fwd[2].fill_(3.5)
        packed_f2, _, _ = prepare_grouped_weights(ws_fwd, view_cache=vc)
        self.assertIs(packed_f2, packed_f)
        self.assertTrue(torch.equal(packed_f2[2], ws_fwd[2]))

        # 2. Reverse-contiguous weights (Megatron DDP layout) -> zero-copy view_rev, live mutation visible!
        flat_rev = torch.randn(4, 16, 32, dtype=torch.bfloat16)
        ws_rev = [flat_rev[3 - i] for i in range(4)]
        packed_r, rev_r, kind_r = prepare_grouped_weights(ws_rev, view_cache=vc)
        self.assertEqual((rev_r, kind_r), (True, "view_rev"))
        self.assertEqual(packed_r.untyped_storage().data_ptr(), flat_rev.untyped_storage().data_ptr())
        # Expert i maps to index (G - 1 - i) in packed_r.
        ws_rev[1].fill_(-2.25)
        packed_r2, _, _ = prepare_grouped_weights(ws_rev, view_cache=vc)
        self.assertIs(packed_r2, packed_r)
        self.assertTrue(torch.equal(packed_r2[4 - 1 - 1], ws_rev[1]))

        # 3. Non-contiguous weights -> fresh copy, NEVER cached so mutations are never stale!
        ws_nc = [torch.randn(16, 32, dtype=torch.bfloat16) for _ in range(4)]
        packed_c1, rev_c1, kind_c1 = prepare_grouped_weights(ws_nc, view_cache=vc)
        self.assertEqual((rev_c1, kind_c1), (False, "copy"))
        ws_nc[0].fill_(7.0)
        packed_c2, rev_c2, kind_c2 = prepare_grouped_weights(ws_nc, view_cache=vc)
        self.assertEqual((rev_c2, kind_c2), (False, "copy"))
        self.assertTrue(torch.equal(packed_c2[0], ws_nc[0]))
        self.assertFalse(torch.equal(packed_c1[0], packed_c2[0]))

        # 4. prepare_grouped_inputs: contiguous view vs non-contiguous cat.
        big_x = torch.randn(256, 32, dtype=torch.bfloat16)
        x_v, xk_v = prepare_grouped_inputs(
            [big_x[:128], big_x[128:128], big_x[128:]], [128, 0, 128], expected_k=32, expected_device=big_x.device
        )
        self.assertEqual(xk_v, "x_view")
        self.assertEqual(x_v.untyped_storage().data_ptr(), big_x.untyped_storage().data_ptr())

        x_c, xk_c = prepare_grouped_inputs(
            [torch.randn(128, 32, dtype=torch.bfloat16), torch.randn(128, 32, dtype=torch.bfloat16)],
            [128, 128],
            expected_k=32,
            expected_device=big_x.device,
        )
        self.assertEqual(xk_c, "x_cat")
        self.assertEqual(tuple(x_c.shape), (256, 32))

    def test_deepgemm_controller_scoping_backward_multi_install_and_rollback(self):
        import torch

        from megatron_kl0.kernels.deepgemm_moe import install_deepgemm_experts

        te_calls = []
        dg_calls = []

        def _orig_ggg(ws, xs, outs, *a, **kw):
            te_calls.append((kw.get("grad", False), kw.get("layout", "TN"), len(ws)))
            outs[0].fill_(1.0)
            return "te_out"

        gl_mod = types.SimpleNamespace(general_grouped_gemm=_orig_ggg)

        def _fake_dg(x, w, out, ids):
            dg_calls.append((tuple(x.shape), tuple(w.shape), tuple(out.shape), ids.tolist()[:2]))
            # Exact BF16 matmul reference using ids
            for row in range(x.shape[0]):
                e = int(ids[row].item())
                out[row] = (x[row].float() @ w[e].float().t()).to(torch.bfloat16)

        class _FakeGroupedLinear:
            def __init__(self, weights):
                self.weights = weights

            def forward(self, xs, m_splits, *, single_output=True, use_bias=False, grad=False, layout="TN"):
                total = sum(m_splits)
                out = torch.empty((total, self.weights[0].shape[0]), dtype=torch.bfloat16)
                gl_mod.general_grouped_gemm(
                    self.weights,
                    xs,
                    [out],
                    single_output=single_output,
                    use_bias=use_bias,
                    grad=grad,
                    layout=layout,
                    m_splits=m_splits,
                )
                return out

        class _FakeTEGroupedMLP:
            def __init__(self, ws1, ws2, *, fused=False, grouped_tensor=False, fp8=False):
                self.training = False
                self._with_fused_impl = fused
                self._use_grouped_tensor = grouped_tensor
                self.linear_fc1 = _FakeGroupedLinear(ws1)
                self.linear_fc2 = _FakeGroupedLinear(ws2)
                self.linear_fc1.fp8 = fp8

        class _Model:
            def __init__(self, mlps):
                self._mlps = mlps

            def modules(self):
                return [self, *self._mlps]

        flat_a = torch.randn(2, 16, 16, dtype=torch.bfloat16)
        flat_b = torch.randn(2, 16, 16, dtype=torch.bfloat16)
        mlp_a = _FakeTEGroupedMLP([flat_a[1], flat_a[0]], [flat_a[0], flat_a[1]])
        mlp_b = _FakeTEGroupedMLP([flat_b[0], flat_b[1]], [flat_b[0], flat_b[1]])
        model_a = _Model([mlp_a])
        model_b = _Model([mlp_b])

        x0 = torch.randn(128, 16, dtype=torch.bfloat16)
        x1 = torch.randn(128, 16, dtype=torch.bfloat16)

        # Install on model_a ONLY: model_a hits DeepGEMM, model_b stays on TE!
        ctrl_a = install_deepgemm_experts(
            model_a,
            grouped_linear_module=gl_mod,
            gemm_fn=_fake_dg,
            te_grouped_mlp_cls=_FakeTEGroupedMLP,
        )
        out_a = mlp_a.linear_fc1.forward([x0, x1], [128, 128])
        self.assertEqual(len(dg_calls), 1)
        self.assertEqual(len(te_calls), 0)
        # Reverse-contiguous ws1=[flat_a[1], flat_a[0]]: expert 0 -> id 1 (flat_a[1]), expert 1 -> id 0 (flat_a[0]).
        expected_0 = (x0.float() @ flat_a[1].float().t()).to(torch.bfloat16)
        self.assertTrue(torch.equal(out_a[:128], expected_0))

        # Unscoped model_b MUST stay on native TE!
        mlp_b.linear_fc1.forward([x0, x1], [128, 128])
        self.assertEqual(len(dg_calls), 1)
        self.assertEqual(len(te_calls), 1)

        # Backward calls ALWAYS route to native TE (both inside scope and outside scope).
        mlp_a.linear_fc1.forward([x0, x1], [128, 128], grad=True, layout="NN")
        gl_mod.general_grouped_gemm(mlp_a.linear_fc1.weights, [x0, x1], [torch.empty(256, 16, dtype=torch.bfloat16)], grad=True, layout="NT", m_splits=[128, 128])
        self.assertEqual(len(dg_calls), 1)
        self.assertEqual(len(te_calls), 3)

        # Fail closed (NO silent TE fallback) on bad preconditions!
        with self.assertRaisesRegex(RuntimeError, "single_output=True"):
            mlp_a.linear_fc1.forward([x0, x1], [128, 128], single_output=False)
        with self.assertRaisesRegex(RuntimeError, "use_bias=True"):
            mlp_a.linear_fc1.forward([x0, x1], [128, 128], use_bias=True)
        with self.assertRaisesRegex(ValueError, "128-multiple"):
            mlp_a.linear_fc1.forward([x0[:64], x1[:64]], [64, 64])
        # Zero silent fallback: te_calls unchanged!
        self.assertEqual(len(te_calls), 3)

        # Double-install on same model_a fails closed.
        with self.assertRaisesRegex(RuntimeError, "already installed"):
            install_deepgemm_experts(
                model_a,
                grouped_linear_module=gl_mod,
                gemm_fn=_fake_dg,
                te_grouped_mlp_cls=_FakeTEGroupedMLP,
            )

        # Concurrent multi-model install + FIFO uninstall (uninstall a before b).
        ctrl_b = install_deepgemm_experts(
            model_b,
            grouped_linear_module=gl_mod,
            gemm_fn=_fake_dg,
            te_grouped_mlp_cls=_FakeTEGroupedMLP,
        )
        mlp_b.linear_fc1.forward([x0, x1], [128, 128])
        self.assertEqual(len(dg_calls), 2)

        ctrl_a.uninstall()
        # model_a is back on TE; model_b is still on DeepGEMM; global shim stays active.
        self.assertNotIn("forward", mlp_a.linear_fc1.__dict__)
        self.assertIsNot(gl_mod.general_grouped_gemm, _orig_ggg)
        mlp_a.linear_fc1.forward([x0, x1], [128, 128])
        self.assertEqual(len(te_calls), 4)
        mlp_b.linear_fc1.forward([x0, x1], [128, 128])
        self.assertEqual(len(dg_calls), 3)

        ctrl_b.uninstall()
        ctrl_b.uninstall()  # idempotent
        self.assertIs(gl_mod.general_grouped_gemm, _orig_ggg)
        self.assertNotIn("forward", mlp_b.linear_fc1.__dict__)

        # Re-install after uninstall succeeds cleanly.
        ctrl_a2 = install_deepgemm_experts(
            model_a,
            grouped_linear_module=gl_mod,
            gemm_fn=_fake_dg,
            te_grouped_mlp_cls=_FakeTEGroupedMLP,
        )
        mlp_a.linear_fc2.forward([x0, x1], [128, 128])
        self.assertEqual(len(dg_calls), 4)
        ctrl_a2.uninstall()
        self.assertIs(gl_mod.general_grouped_gemm, _orig_ggg)

        # Reject incompatible TEGroupedMLP configs (fused, grouped_tensor, fp8, 0 layers).
        for bad_mlp in (
            _FakeTEGroupedMLP([flat_a[0]], [flat_a[0]], fused=True),
            _FakeTEGroupedMLP([flat_a[0]], [flat_a[0]], grouped_tensor=True),
            _FakeTEGroupedMLP([flat_a[0]], [flat_a[0]], fp8=True),
        ):
            with self.assertRaises(RuntimeError):
                install_deepgemm_experts(
                    _Model([bad_mlp]),
                    grouped_linear_module=gl_mod,
                    gemm_fn=_fake_dg,
                    te_grouped_mlp_cls=_FakeTEGroupedMLP,
                )
        with self.assertRaises(RuntimeError):
            install_deepgemm_experts(
                _Model([]),
                grouped_linear_module=gl_mod,
                gemm_fn=_fake_dg,
                te_grouped_mlp_cls=_FakeTEGroupedMLP,
            )

        # Mid-install failure rollback: linear_fc2 raises on setattr after linear_fc1 wrapped.
        class _ReadOnlyLinear(_FakeGroupedLinear):
            def __setattr__(self, name, value):
                if name == "forward":
                    raise RuntimeError("read-only linear_fc2.forward")
                super().__setattr__(name, value)

        broken_mlp = _FakeTEGroupedMLP([flat_a[0]], [flat_a[0]])
        broken_mlp.linear_fc2 = _ReadOnlyLinear([flat_a[0]])
        with self.assertRaisesRegex(RuntimeError, "read-only linear_fc2.forward"):
            install_deepgemm_experts(
                _Model([broken_mlp]),
                grouped_linear_module=gl_mod,
                gemm_fn=_fake_dg,
                te_grouped_mlp_cls=_FakeTEGroupedMLP,
            )
        # Both linear_fc1 and global gl.general_grouped_gemm MUST be cleanly rolled back.
        self.assertNotIn("forward", broken_mlp.linear_fc1.__dict__)
        self.assertIs(gl_mod.general_grouped_gemm, _orig_ggg)

        # Missing deep_gemm or unsupported GPU compute capability fails closed with actionable hint.
        with patch.dict(sys.modules, {"deep_gemm": None}):
            with self.assertRaises(RuntimeError) as cm:
                install_deepgemm_experts(
                    model_a,
                    grouped_linear_module=gl_mod,
                    te_grouped_mlp_cls=_FakeTEGroupedMLP,
                )
            self.assertIn("MOE_EXPERT_GEMM=te", str(cm.exception))
            self.assertIn("KL0_PRESET=compat", str(cm.exception))

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)),
        ):
            from megatron_kl0.kernels.deepgemm_moe import _check_deep_gemm_gpu_support

            with self.assertRaises(RuntimeError) as cm:
                _check_deep_gemm_gpu_support()
            self.assertIn("sm_80", str(cm.exception))
            self.assertIn("MOE_EXPERT_GEMM=te", str(cm.exception))


@unittest.skipUnless(_has_cuda_and_deep_gemm(), "requires CUDA and deep_gemm")
class TestDeepGemmMoEGPU(unittest.TestCase):
    def test_expert_id_builder_ring_wrap_and_cross_stream_stress(self):
        import torch

        from megatron_kl0.kernels.deepgemm_moe import ExpertIdBuilder

        device = torch.device("cuda:0")
        builder = ExpertIdBuilder(ring_size=4, max_streams=8, min_blocks=16)
        streams = [torch.cuda.Stream(device=device) for _ in range(4)]

        # Create a GPU workload delay tensor on stream 0 so async H2D & repeat_interleave queue behind it.
        a = torch.randn(1024, 1024, dtype=torch.bfloat16, device=device)
        b = torch.randn(1024, 1024, dtype=torch.bfloat16, device=device)

        produced: list[tuple[torch.Tensor, list[int]]] = []
        try:
            for step in range(40):
                s = streams[step % len(streams)]
                rev = bool(step % 2)
                g = 36
                # Distinct pattern every step to catch ANY premature H2D overwrite!
                sizes = [0] * g
                e0 = step % g
                e1 = (step * 7 + 3) % g
                if e1 == e0:
                    e1 = (e0 + 1) % g
                sizes[e0] = 128 * (1 + (step % 3))
                sizes[e1] = 128 * (1 + ((step // 3) % 2))
                total = sum(sizes)
                expected = [
                    ((g - 1 - i) if rev else i)
                    for i, n in enumerate(sizes)
                    for _ in range(n)
                ]
                with torch.cuda.stream(s):
                    if step % 4 == 0:
                        _ = a @ b
                    ids = builder.build(sizes, total, g, rev, device)
                produced.append((ids, expected))

            torch.cuda.synchronize(device)
            for idx, (ids, expected) in enumerate(produced):
                self.assertEqual(
                    ids.cpu().tolist(),
                    expected,
                    f"ExpertIdBuilder corruption detected at launch {idx}",
                )

            # Graph capture guard must fail closed.
            cap_stream = torch.cuda.Stream(device=device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream):
                with torch.cuda.graph(graph, stream=cap_stream):
                    with self.assertRaisesRegex(RuntimeError, "CUDA graph capture"):
                        builder.build([128, 0], 128, 2, False, device)
        finally:
            builder.clear()
            torch.cuda.synchronize(device)

    def test_real_deepgemm_grouped_forward_layouts_and_live_updates(self):
        import deep_gemm
        import torch

        from megatron_kl0.kernels.deepgemm_moe import install_deepgemm_experts

        device = torch.device("cuda:0")
        g, n, k = 4, 256, 256
        sizes = [128, 0, 256, 128]
        total = sum(sizes)

        te_calls = []

        def _orig_ggg(*a, **kw):
            te_calls.append(kw.get("grad", False))
            return None

        gl_mod = types.SimpleNamespace(general_grouped_gemm=_orig_ggg)

        class _MockLinear:
            def __init__(self, weights):
                self.weights = weights

            def forward(self, xs, m_splits):
                out = torch.empty((sum(m_splits), self.weights[0].shape[0]), dtype=torch.bfloat16, device=device)
                gl_mod.general_grouped_gemm(
                    self.weights,
                    xs,
                    [out],
                    single_output=True,
                    use_bias=False,
                    grad=False,
                    layout="TN",
                    m_splits=m_splits,
                )
                return out

        class _MockMLP:
            def __init__(self, ws1, ws2):
                self.training = False
                self.linear_fc1 = _MockLinear(ws1)
                self.linear_fc2 = _MockLinear(ws2)

        class _MockModel:
            def __init__(self, mlp):
                self.mlp = mlp

            def modules(self):
                return [self, self.mlp]

        gen = torch.Generator(device=device).manual_seed(1234)
        base_w = torch.randn(g, n, k, dtype=torch.bfloat16, device=device, generator=gen) * 0.05
        xs_flat = torch.randn(total, k, dtype=torch.bfloat16, device=device, generator=gen)
        xs = list(xs_flat.split(sizes, dim=0))

        def _ref(ws_list):
            parts = []
            for x_i, w_i, m_i in zip(xs, ws_list, sizes, strict=True):
                if m_i > 0:
                    parts.append((x_i.float() @ w_i.float().t()).to(torch.bfloat16))
            return torch.cat(parts, dim=0)

        # Build forward-contiguous, reverse-contiguous, and non-contiguous weight layouts with identical values.
        buf_fwd = base_w.clone()
        ws_fwd = [buf_fwd[i] for i in range(g)]
        buf_rev = torch.stack([base_w[g - 1 - i] for i in range(g)], dim=0).contiguous()
        ws_rev = [buf_rev[g - 1 - i] for i in range(g)]
        ws_nc = [base_w[i].clone() for i in range(g)]

        outputs_before = {}
        for label, ws_list, expected_kind in (
            ("fwd", ws_fwd, "view_fwd"),
            ("rev", ws_rev, "view_rev"),
            ("nc", ws_nc, "copy"),
        ):
            mlp = _MockMLP(ws_list, ws_list)
            model = _MockModel(mlp)
            ctrl = install_deepgemm_experts(
                model,
                grouped_linear_module=gl_mod,
                gemm_fn=deep_gemm.m_grouped_bf16_gemm_nt_contiguous,
                te_grouped_mlp_cls=_MockMLP,
            )
            try:
                out1 = mlp.linear_fc1.forward(xs, sizes)
                torch.cuda.synchronize(device)
                ref1 = _ref(ws_list)
                max_diff1 = (out1.float() - ref1.float()).abs().max().item()
                self.assertLess(max_diff1, 2e-2, f"{label} forward diff too large: {max_diff1}")
                self.assertEqual(ctrl.snapshot_counts().get(expected_kind), 1)
                outputs_before[label] = out1.clone()

                # In-place weight update (simulating optimizer.step()) MUST be immediately visible!
                with torch.no_grad():
                    ws_list[2].add_(0.25)
                out2 = mlp.linear_fc1.forward(xs, sizes)
                torch.cuda.synchronize(device)
                ref2 = _ref(ws_list)
                max_diff2 = (out2.float() - ref2.float()).abs().max().item()
                self.assertLess(max_diff2, 2e-2, f"{label} post-update diff too large: {max_diff2}")
                self.assertFalse(torch.equal(out1, out2), f"{label} weight update was stale!")
            finally:
                ctrl.uninstall()

        # All 3 weight layouts must produce bit-identical DeepGEMM outputs before update!
        self.assertTrue(torch.equal(outputs_before["fwd"], outputs_before["rev"]))
        self.assertTrue(torch.equal(outputs_before["fwd"], outputs_before["nc"]))
        self.assertEqual(te_calls, [])

    def test_deepgemm_jit_cache_cross_process_reuse_and_isolation(self):
        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        worker_code = (
            "import json, os, time, torch, deep_gemm\n"
            "from megatron_kl0 import configure_deepgemm_jit_cache\n"
            "info = configure_deepgemm_jit_cache()\n"
            "g, n, k, m = 4, 256, 256, 128\n"
            "x = torch.randn(m, k, dtype=torch.bfloat16, device='cuda:0')\n"
            "w = torch.randn(g, n, k, dtype=torch.bfloat16, device='cuda:0') * 0.05\n"
            "out = torch.empty(m, n, dtype=torch.bfloat16, device='cuda:0')\n"
            "ids = torch.zeros(m, dtype=torch.int32, device='cuda:0')\n"
            "torch.cuda.synchronize()\n"
            "t0 = time.perf_counter()\n"
            "deep_gemm.m_grouped_bf16_gemm_nt_contiguous(x, w, out, ids)\n"
            "torch.cuda.synchronize()\n"
            "dt_ms = (time.perf_counter() - t0) * 1000.0\n"
            "print(json.dumps({'path': info['path'], 'mode': info['mode'], 'dt_ms': dt_ms}))\n"
        )
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "dg_shared_cache"
            base_env = dict(os.environ)
            base_env["PYTHONPATH"] = f"{repo_src}:{base_env.get('PYTHONPATH', '')}".rstrip(":")
            base_env["DG_JIT_CACHE_DIR"] = str(cache_dir)
            base_env["MEGATRON_KL0_DEEPGEMM_CACHE_MODE"] = "reuse"

            import json as _json

            # Cold subprocess compiles kernel into fresh DG_JIT_CACHE_DIR.
            out_cold = subprocess.check_output(
                [sys.executable, "-B", "-c", worker_code], env=base_env, text=True
            ).strip().splitlines()[-1]
            cold = _json.loads(out_cold)
            entries_after_cold = sorted(p.name for p in (cache_dir / "cache").iterdir() if p.is_dir())
            self.assertGreaterEqual(len(entries_after_cold), 1)
            self.assertTrue(
                all((cache_dir / "cache" / name / ".committed").exists() for name in entries_after_cold)
            )

            # Warm subprocess reuses compiled kernel with zero new cache entries and lower latency.
            out_warm = subprocess.check_output(
                [sys.executable, "-B", "-c", worker_code], env=base_env, text=True
            ).strip().splitlines()[-1]
            warm = _json.loads(out_warm)
            entries_after_warm = sorted(p.name for p in (cache_dir / "cache").iterdir() if p.is_dir())
            self.assertEqual(entries_after_warm, entries_after_cold)
            self.assertLess(warm["dt_ms"], cold["dt_ms"])

            # Isolated mode refuses to reuse the populated cache_dir.
            iso_bad_env = dict(base_env, MEGATRON_KL0_DEEPGEMM_CACHE_MODE="isolated")
            res_bad = subprocess.run(
                [sys.executable, "-B", "-c", worker_code], env=iso_bad_env, capture_output=True, text=True
            )
            self.assertNotEqual(res_bad.returncode, 0)
            self.assertIn("empty", res_bad.stderr)


@unittest.skipUnless(_has_torch(), "torch is required for masked DeepGEMM and split MoE graph tests")
class TestStage2MaskedAndGraphMoEStaticCPU(unittest.TestCase):
    def test_select_masked_bucket_pigeonhole_and_alignment(self):
        from megatron_kl0.kernels.deepgemm_moe import _select_masked_bucket

        self.assertIsNone(_select_masked_bucket(0, 256))
        self.assertEqual(_select_masked_bucket(1, 256), (64, 4))
        self.assertEqual(_select_masked_bucket(64, 256), (64, 4))
        self.assertEqual(_select_masked_bucket(65, 256), (128, 8))
        self.assertEqual(_select_masked_bucket(128, 256), (128, 8))
        self.assertEqual(_select_masked_bucket(129, 256), (256, 16))
        self.assertEqual(_select_masked_bucket(256, 256), (256, 16))
        self.assertIsNone(_select_masked_bucket(257, 256))
        self.assertIsNone(_select_masked_bucket(65, 64))
        # Every selected max_m must be >= 64 and a multiple of 64 (DeepGEMM SM90 invariant).
        for n in (1, 16, 32, 64, 65, 128, 129, 256):
            bucket = _select_masked_bucket(n, 256)
            self.assertIsNotNone(bucket)
            max_m, expected_m = bucket
            self.assertGreaterEqual(max_m, 64)
            self.assertEqual(max_m % 64, 0)
            self.assertGreaterEqual(max_m, n)
            self.assertGreaterEqual(expected_m, 1)

    def test_try_run_masked_eval_mlp_cpu_both_activation_paths_and_boundaries(self):
        import torch
        import torch.nn.functional as F

        from megatron_kl0.kernels.deepgemm_moe import install_deepgemm_experts

        def _fake_masked_gemm(a3d, b3d, out3d, masked_m, expected_m):
            for e in range(a3d.shape[0]):
                cnt = int(masked_m[e].item())
                if cnt > 0:
                    out3d[e, :cnt].copy_((a3d[e, :cnt].float() @ b3d[e].float().t()).to(torch.bfloat16))

        def _fake_contig_gemm(*a, **kw):
            raise AssertionError("contiguous GEMM should not run on masked small-batch path")

        def _fake_swiglu(x, bias, probs, *_a, **_kw):
            g, u = x.float().chunk(2, dim=-1)
            return ((F.silu(g) * u) * probs.float()).to(x.dtype)

        def _clamped_act(x):
            g, u = x.float().chunk(2, dim=-1)
            return (F.silu(g.clamp(max=7.0)) * u.clamp(-7.0, 7.0)).to(x.dtype)

        gl_mod = types.SimpleNamespace(general_grouped_gemm=lambda *a, **kw: None)

        class _MockLin:
            def __init__(self, weights):
                self._weights = weights
                self.apply_bias = False
                self.fp8 = False
                self.sequence_parallel = False

            def _get_weight_tensors(self):
                return self._weights

            def forward(self, *a, **kw):
                raise AssertionError("linear.forward should be bypassed by masked eval MLP")

        class _MockMLP:
            def __init__(self, w1, w2, *, use_te_act: bool):
                self.training = False
                self._with_fused_impl = False
                self._use_grouped_tensor = False
                self.offload_expert_fc1 = False
                self.offload_moe_act = False
                self.config = types.SimpleNamespace(
                    fp8=None,
                    fp4=None,
                    moe_apply_probs_on_input=False,
                    use_te_activation_func=use_te_act,
                    bias_activation_fusion=not use_te_act,
                    gated_linear_unit=True,
                    moe_mlp_glu_interleave_size=None,
                    activation_func_fp8_input_store=False,
                    activation_func_clamp_value=7.0,
                    activation_func_tanh_clamp_scale=None,
                    activation_func_tanh_clamp_scale_linear=None,
                )
                self.activation_func = _clamped_act if use_te_act else F.silu
                self.linear_fc1 = _MockLin(w1)
                self.linear_fc2 = _MockLin(w2)

        class _MockModel:
            def __init__(self, mlp):
                self.mlp = mlp

            def modules(self):
                return [self, self.mlp]

        g, h, ffn = 4, 32, 16
        gen = torch.Generator().manual_seed(7)
        w1_buf = (torch.randn(g, 2 * ffn, h, generator=gen) * 0.1).to(torch.bfloat16)
        w2_buf = (torch.randn(g, h, ffn, generator=gen) * 0.1).to(torch.bfloat16)
        # Reverse-contiguous layout (Megatron DDP layout)
        w1_rev = [w1_buf[g - 1 - i] for i in range(g)]
        w2_rev = [w2_buf[g - 1 - i] for i in range(g)]

        counts = torch.tensor([2, 0, 5, 1], dtype=torch.int64)
        n_valid = int(counts.sum().item())
        x = torch.randn(n_valid, h, generator=gen).to(torch.bfloat16)
        probs = torch.rand(n_valid, generator=gen).to(torch.float32)

        for use_te_act in (True, False):
            mlp = _MockMLP(w1_rev, w2_rev, use_te_act=use_te_act)
            model = _MockModel(mlp)
            ctrl = install_deepgemm_experts(
                model,
                grouped_linear_module=gl_mod,
                gemm_fn=_fake_contig_gemm,
                masked_gemm_fn=_fake_masked_gemm,
                weighted_swiglu_fn=_fake_swiglu,
                masked_eval=True,
                te_grouped_mlp_cls=_MockMLP,
            )
            try:
                with torch.no_grad():
                    out = ctrl.try_run_masked_eval_mlp(mlp, x, counts, probs)
                self.assertIsNotNone(out)
                # Reference expert-by-expert computation
                parts = []
                off = 0
                for e, cnt in enumerate(counts.tolist()):
                    if cnt == 0:
                        continue
                    xe = x[off : off + cnt]
                    pe = probs[off : off + cnt].unsqueeze(-1)
                    y1 = (xe.float() @ w1_rev[e].float().t()).to(torch.bfloat16)
                    if use_te_act:
                        act = (_clamped_act(y1) * pe).to(torch.bfloat16)
                    else:
                        act = _fake_swiglu(y1, None, pe)
                    y2 = (act.float() @ w2_rev[e].float().t()).to(torch.bfloat16)
                    parts.append(y2)
                    off += cnt
                ref = torch.cat(parts, dim=0)
                self.assertTrue(torch.equal(out, ref))
                snap = ctrl.snapshot_counts()
                self.assertEqual(snap["eval.deepgemm_forward"], 2)
                self.assertEqual(snap["eval.deepgemm_masked_forward"], 2)
                self.assertEqual(snap["eval.deepgemm_masked_bucket_64"], 1)
                self.assertEqual(snap["eval.deepgemm_masked_valid_tokens"], n_valid)

                # Empty token boundary returns empty tensor with 0 shape[0].
                with torch.no_grad():
                    out_empty = ctrl.try_run_masked_eval_mlp(
                        mlp,
                        torch.empty((0, h), dtype=torch.bfloat16),
                        torch.zeros(g, dtype=torch.int64),
                        torch.empty((0,), dtype=torch.float32),
                    )
                self.assertIsNotNone(out_empty)
                self.assertEqual(tuple(out_empty.shape), (0, h))

                # Above max_tokens (e.g. prefill 300 > 256) returns None to fall back to contiguous.
                with torch.no_grad():
                    self.assertIsNone(
                        ctrl.try_run_masked_eval_mlp(
                            mlp,
                            torch.zeros((300, h), dtype=torch.bfloat16),
                            torch.tensor([75, 75, 75, 75], dtype=torch.int64),
                            torch.ones((300,), dtype=torch.float32),
                        )
                    )

                # Training mode or grad-enabled returns None (never takes eval masked path).
                mlp.training = True
                with torch.no_grad():
                    self.assertIsNone(ctrl.try_run_masked_eval_mlp(mlp, x, counts, probs))
                mlp.training = False
                with torch.enable_grad():
                    self.assertIsNone(ctrl.try_run_masked_eval_mlp(mlp, x, counts, probs))
            finally:
                ctrl.uninstall()
            self.assertFalse(hasattr(mlp, "_megatron_kl0_deepgemm_ctrl"))

    def test_split_moe_graph_detection_and_execution_cpu(self):
        import torch

        from megatron_kl0.rollout.graph_decode import PiecewiseGraphDecoder, _can_split_moe_graph

        calls = []

        class _FakeTD:
            def combine_postprocess(self, x):
                calls.append("combine_postprocess")
                return x + 10.0

        class _FakeSplitMoE:
            def __init__(self, *, overlap=False, latent=None):
                self.shared_expert_overlap = overlap
                self.config = types.SimpleNamespace(
                    moe_latent_size=latent,
                    moe_megakernel_backend=None,
                )
                self.fwd_execution_map = ("route", "expert_compute", "postprocess")
                self.token_dispatcher = _FakeTD()

            def select_token_dispatcher(self):
                calls.append("select_token_dispatcher")

            def shared_experts_compute(self, x):
                calls.append("shared_experts_compute")
                return x * 2.0

            def route(self, x):
                calls.append("route")
                return torch.ones((x.shape[0], 4)), torch.ones((x.shape[0], 4), dtype=torch.bool)

            def preprocess(self, x, probs, rmap):
                calls.append("preprocess")
                return x, probs

            def dispatch(self, x, probs):
                calls.append("dispatch")
                return x, probs

            def routed_experts_compute(self, x, probs):
                calls.append("routed_experts_compute")
                return x * 3.0, None

            def combine(self, x):
                calls.append("combine")
                return x

        mlp_ok = _FakeSplitMoE()
        self.assertTrue(_can_split_moe_graph(mlp_ok))
        self.assertFalse(_can_split_moe_graph(_FakeSplitMoE(overlap=True)))
        self.assertFalse(_can_split_moe_graph(_FakeSplitMoE(latent=512)))

        dec = PiecewiseGraphDecoder.__new__(PiecewiseGraphDecoder)
        dec._moe_split_graph = (True,)
        dec.moe_in = torch.ones((4, 1, 8))
        dec.moe_out = torch.zeros((4, 1, 8))
        dec.moe_shared_out = {}
        dec.moe_probs = {}
        dec.moe_routing_map = {}
        dec.h_streams = torch.zeros((4, 1, 8))
        dec.post_f = [torch.ones((4, 1, 1))]
        dec.res_f = [torch.ones((4, 1, 1, 1))]
        layer = types.SimpleNamespace(
            mlp=mlp_ok,
            pre_mlp_layernorm=lambda x: x,
        )
        dec.layers = [layer]
        dec._run_mhc_pre = lambda *a, **kw: torch.full((4, 1, 8), 5.0)
        dec._ensure_moe_split_buffers()
        self.assertIn(0, dec.moe_shared_out)
        self.assertEqual(tuple(dec.moe_shared_out[0].shape), (4, 1, 8))
        calls.clear()

        # Verify split pre -> dynamic -> post matches full MoE semantics:
        # moe_in = 5.0; shared = 10.0; routed = 5.0 * 3.0 + 10.0 = 25.0; sum = 35.0.
        dec._op_moe_pre(0)
        hs, pr = mlp_ok.preprocess(dec.moe_in, dec.moe_probs[0], dec.moe_routing_map[0])
        disp, pr = mlp_ok.dispatch(hs, pr)
        out_m, bias_m = mlp_ok.routed_experts_compute(disp, pr)
        self.assertIsNone(bias_m)
        out_m = mlp_ok.combine(out_m)
        out_m = mlp_ok.token_dispatcher.combine_postprocess(out_m)
        dec.moe_out.copy_(out_m)
        fake_g5n = types.SimpleNamespace(mhc_post=lambda out, h, pf, rf: out)
        with patch("megatron_kl0.rollout.graph_decode.glm5.get_glm5_layer_module", return_value=fake_g5n):
            final = dec._op_moe_post(0)
        self.assertTrue(torch.allclose(final, torch.full((4, 1, 8), 35.0)))
        self.assertEqual(
            calls,
            [
                "shared_experts_compute",
                "route",
                "preprocess",
                "dispatch",
                "routed_experts_compute",
                "combine",
                "combine_postprocess",
            ],
        )

    def test_try_run_direct_deepep_masked_eval_cpu_edge_cases_and_guards(self):
        import torch
        import torch.nn.functional as F

        from megatron_kl0.kernels.deepgemm_moe import install_deepgemm_experts

        g, h, ffn = 6, 16, 8

        def _fake_masked_gemm(x_3d, w_3d, out_3d, masked_m, expected_m):
            for e in range(x_3d.shape[0]):
                cnt = int(masked_m[e].item())
                if cnt > 0:
                    out_3d[e, :cnt].copy_(
                        torch.matmul(x_3d[e, :cnt].float(), w_3d[e].float().t()).to(torch.bfloat16)
                    )

        gl_mod = types.SimpleNamespace(general_grouped_gemm=lambda *a, **kw: None)

        class _MockLin:
            def __init__(self, weights):
                self._weights = weights
                self.apply_bias = False
                self.fp8 = False
                self.sequence_parallel = False

            def _get_weight_tensors(self):
                return self._weights

            def forward(self, *a, **kw):
                raise AssertionError("contiguous forward must not be called")

        class _MockExperts:
            def __init__(self, w1, w2, *, clamp=None):
                self.training = False
                self._with_fused_impl = False
                self._use_grouped_tensor = False
                self.offload_expert_fc1 = False
                self.offload_moe_act = False
                self.config = types.SimpleNamespace(
                    fp8=None,
                    fp4=None,
                    moe_apply_probs_on_input=False,
                    use_te_activation_func=False,
                    bias_activation_fusion=True,
                    gated_linear_unit=True,
                    moe_mlp_glu_interleave_size=None,
                    activation_func_fp8_input_store=False,
                    activation_func_clamp_value=clamp,
                    activation_func_tanh_clamp_scale=None,
                    activation_func_tanh_clamp_scale_linear=None,
                )
                self.activation_func = F.silu
                self.linear_fc1 = _MockLin(w1)
                self.linear_fc2 = _MockLin(w2)

        class _DeepepManager:
            def __init__(self, indices, probs, tpe, *, permute_fusion=True, pad_q=False, router_dtype="fp32"):
                self.dispatched_indices = indices
                self.dispatched_probs = probs
                self.tokens_per_expert = tpe
                self.permute_fusion = permute_fusion
                self.router_dtype = router_dtype
                self.config = types.SimpleNamespace(moe_router_padding_for_quantization=pad_q)

        class _MockMoE:
            def __init__(self, experts, cm):
                self.training = False
                self.experts = experts
                self.token_dispatcher = types.SimpleNamespace(_comm_manager=cm)

            def modules(self):
                return [self, self.experts]

        torch.manual_seed(11)
        w1_buf = torch.randn(g, 2 * ffn, h, dtype=torch.bfloat16) * 0.1
        w2_buf = torch.randn(g, h, ffn, dtype=torch.bfloat16) * 0.1
        recv_x = torch.randn(5, h, dtype=torch.bfloat16)
        # Non-power-of-2 topk=6 with multi-expert rows and dropped (-1) slots
        indices = torch.tensor(
            [
                [3, 0, -1, -1, -1, -1],
                [5, 2, 1, -1, -1, -1],
                [-1, -1, -1, -1, -1, -1],
                [0, 5, -1, -1, -1, -1],
                [4, -1, -1, -1, -1, -1],
            ],
            dtype=torch.int64,
        )
        probs = torch.tensor(
            [
                [0.8, 0.2, 0.0, 0.0, 0.0, 0.0],
                [0.5, 0.3, 0.2, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.6, 0.4, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        tpe = torch.tensor([2, 1, 1, 1, 1, 2], dtype=torch.int64)

        # Reference output (descending expert FP32 accumulation, matching TE moe_unpermute)
        ref = torch.zeros((5, h), dtype=torch.bfloat16)
        for r in range(5):
            acc = torch.zeros((h,), dtype=torch.float32)
            for e_id, p_val in sorted(
                ((int(indices[r, k]), float(probs[r, k])) for k in range(6) if int(indices[r, k]) >= 0),
                reverse=True,
            ):
                fc1 = torch.matmul(recv_x[r : r + 1].float(), w1_buf[e_id].float().t()).to(torch.bfloat16)[0].float()
                act = (F.silu(fc1[:ffn]) * fc1[ffn:] * p_val).to(torch.bfloat16)
                out2 = torch.matmul(act.unsqueeze(0).float(), w2_buf[e_id].float().t()).to(torch.bfloat16)[0].float()
                acc = acc + out2
            ref[r].copy_(acc.to(torch.bfloat16))

        w1_buf_rev = w1_buf.flip(0).contiguous()
        w2_buf_rev = w2_buf.flip(0).contiguous()
        # Verify all 4 (rev1, rev2) layouts produce identical bit-exact results
        for rev1, rev2 in ((False, False), (True, True), (True, False), (False, True)):
            w1_list = [w1_buf_rev[g - 1 - i] for i in range(g)] if rev1 else [w1_buf[i] for i in range(g)]
            w2_list = [w2_buf_rev[g - 1 - i] for i in range(g)] if rev2 else [w2_buf[i] for i in range(g)]
            experts = _MockExperts(w1_list, w2_list)
            cm = _DeepepManager(indices, probs, tpe)
            moe = _MockMoE(experts, cm)
            ctrl = install_deepgemm_experts(
                moe,
                grouped_linear_module=gl_mod,
                gemm_fn=lambda *a, **kw: None,
                masked_gemm_fn=_fake_masked_gemm,
                te_grouped_mlp_cls=_MockExperts,
                masked_eval=True,
                direct_deepep=True,
                configure_jit_cache=False,
            )
            try:
                with torch.no_grad():
                    got = ctrl.try_run_direct_deepep_masked_eval(moe, recv_x)
                self.assertIsNotNone(got)
                self.assertTrue(torch.equal(got.view(torch.int16), ref.view(torch.int16)))
                self.assertEqual(ctrl.snapshot_counts()["eval.deepgemm_direct_deepep"], 1)

                # Edge case: n_recv=0 -> empty [0, h]
                cm_empty = _DeepepManager(
                    torch.empty((0, 6), dtype=torch.int64),
                    torch.empty((0, 6), dtype=torch.float32),
                    torch.zeros((g,), dtype=torch.int64),
                )
                moe.token_dispatcher._comm_manager = cm_empty
                with torch.no_grad():
                    out_empty = ctrl.try_run_direct_deepep_masked_eval(
                        moe, torch.empty((0, h), dtype=torch.bfloat16)
                    )
                self.assertIsNotNone(out_empty)
                self.assertEqual(tuple(out_empty.shape), (0, h))

                # Edge case: n_recv>0 but n_valid=0 -> exact zeros [3, h]
                cm_zero = _DeepepManager(
                    torch.full((3, 6), -1, dtype=torch.int64),
                    torch.zeros((3, 6), dtype=torch.float32),
                    torch.zeros((g,), dtype=torch.int64),
                )
                moe.token_dispatcher._comm_manager = cm_zero
                with torch.no_grad():
                    out_zero = ctrl.try_run_direct_deepep_masked_eval(
                        moe, torch.randn((3, h), dtype=torch.bfloat16)
                    )
                self.assertIsNotNone(out_zero)
                self.assertTrue(torch.equal(out_zero, torch.zeros((3, h), dtype=torch.bfloat16)))
            finally:
                ctrl.uninstall()

        # Guard checks: invalid preconditions must return None (never silently corrupt)
        experts = _MockExperts([w1_buf[i] for i in range(g)], [w2_buf[i] for i in range(g)])
        moe = _MockMoE(experts, _DeepepManager(indices, probs, tpe))
        ctrl = install_deepgemm_experts(
            moe,
            grouped_linear_module=gl_mod,
            gemm_fn=lambda *a, **kw: None,
            masked_gemm_fn=_fake_masked_gemm,
            te_grouped_mlp_cls=_MockExperts,
            masked_eval=True,
            direct_deepep=True,
            configure_jit_cache=False,
        )
        try:
            with torch.no_grad():
                # ROW_STATS=1 disables direct path
                with patch.dict(os.environ, {"ROW_STATS": "1"}):
                    self.assertIsNone(ctrl.try_run_direct_deepep_masked_eval(moe, recv_x))
                # Unknown clamped activation returns None
                experts.config.activation_func_clamp_value = 7.0
                self.assertIsNone(ctrl.try_run_direct_deepep_masked_eval(moe, recv_x))
                experts.config.activation_func_clamp_value = None

                # Exact glm5_next ClampedSwiGLU (act_mode=2) succeeds with 0 bit diff; mismatched limit fails closed
                class ClampedSwiGLU:
                    __module__ = "slime_plugins.models.glm5_next.ops"

                    def __init__(self, limit: float):
                        self.limit = limit

                    def __call__(self, x: torch.Tensor) -> torch.Tensor:
                        gate, up = x.float().chunk(2, dim=-1)
                        return (F.silu(gate.clamp(max=self.limit)) * up.clamp(-self.limit, self.limit)).to(x.dtype)

                experts.config.use_te_activation_func = True
                experts.config.bias_activation_fusion = False
                experts.config.activation_func_clamp_value = 10.0
                experts.activation_func = ClampedSwiGLU(10.0)
                ref_clamp = torch.zeros((5, h), dtype=torch.bfloat16)
                for r in range(5):
                    acc = torch.zeros((h,), dtype=torch.float32)
                    for e_id, p_val in sorted(
                        ((int(indices[r, k]), float(probs[r, k])) for k in range(6) if int(indices[r, k]) >= 0),
                        reverse=True,
                    ):
                        fc1 = torch.matmul(recv_x[r : r + 1].float(), w1_buf[e_id].float().t()).to(torch.bfloat16)[0]
                        act_bf16 = experts.activation_func(fc1)
                        act = (act_bf16.float() * p_val).to(torch.bfloat16)
                        out2 = torch.matmul(act.unsqueeze(0).float(), w2_buf[e_id].float().t()).to(torch.bfloat16)[0].float()
                        acc = acc + out2
                    ref_clamp[r].copy_(acc.to(torch.bfloat16))
                got_clamp = ctrl.try_run_direct_deepep_masked_eval(moe, recv_x)
                self.assertIsNotNone(got_clamp)
                self.assertTrue(torch.equal(got_clamp.view(torch.int16), ref_clamp.view(torch.int16)))
                # Mismatched clamp_val vs limit fails closed
                experts.config.activation_func_clamp_value = 7.0
                self.assertIsNone(ctrl.try_run_direct_deepep_masked_eval(moe, recv_x))
                # Restore original unclamped config
                experts.config.use_te_activation_func = False
                experts.config.bias_activation_fusion = True
                experts.config.activation_func_clamp_value = None
                experts.activation_func = F.silu
                # permute_fusion=False returns None
                moe.token_dispatcher._comm_manager.permute_fusion = False
                self.assertIsNone(ctrl.try_run_direct_deepep_masked_eval(moe, recv_x))
                moe.token_dispatcher._comm_manager.permute_fusion = True
                # router_dtype="fp64" returns None
                moe.token_dispatcher._comm_manager.router_dtype = "fp64"
                self.assertIsNone(ctrl.try_run_direct_deepep_masked_eval(moe, recv_x))
                moe.token_dispatcher._comm_manager.router_dtype = "fp32"
                # Training / grad enabled returns None
                moe.training = True
                self.assertIsNone(ctrl.try_run_direct_deepep_masked_eval(moe, recv_x))
                moe.training = False
            with torch.enable_grad():
                self.assertIsNone(ctrl.try_run_direct_deepep_masked_eval(moe, recv_x))
            # Weight swap invalidates _fast_weight_views immediately
            with torch.no_grad():
                before = ctrl.try_run_direct_deepep_masked_eval(moe, recv_x).clone()
                w1_new = torch.randn_like(w1_buf) * 0.2
                experts.linear_fc1._weights = [w1_new[i] for i in range(g)]
                after = ctrl.try_run_direct_deepep_masked_eval(moe, recv_x)
                self.assertFalse(torch.equal(before, after))
        finally:
            ctrl.uninstall()


@unittest.skipUnless(_has_cuda_and_deep_gemm(), "CUDA + deep_gemm required for real masked GPU bit-exactness test")
class TestStage2MaskedDeepGemmGPU(unittest.TestCase):
    def test_masked_scratch_reused_only_within_stream(self):
        import torch
        from megatron_kl0.kernels.deepgemm_moe import DeepGemmExpertController

        ctrl = DeepGemmExpertController.__new__(DeepGemmExpertController)
        ctrl._masked_buffers = {}
        device = torch.device("cuda:0")
        def buffers():
            return ctrl._get_masked_buffers(device, 8, 64, 256, 256, 128, 256)
        original = buffers()
        other = torch.cuda.Stream(device=device)
        with torch.cuda.stream(other):
            independent = buffers()
            self.assertIs(independent, buffers())
        self.assertIs(original, buffers())
        self.assertTrue(all(x.data_ptr() != y.data_ptr() for x, y in zip(original, independent)))

    def test_real_masked_vs_contiguous_zero_bit_diff_and_live_updates(self):
        import deep_gemm
        import torch
        import torch.nn.functional as F

        from megatron_kl0.kernels.deepgemm_moe import install_deepgemm_experts

        device = torch.device("cuda:0")
        g, h, ffn = 8, 256, 128

        def _clamped_act(x):
            gate, up = x.float().chunk(2, dim=-1)
            return (F.silu(gate.clamp(max=7.0)) * up.clamp(-7.0, 7.0)).to(x.dtype)

        gl_mod = types.SimpleNamespace(general_grouped_gemm=lambda *a, **kw: None)

        class _MockLin:
            def __init__(self, weights):
                self._weights = weights
                self.apply_bias = False
                self.fp8 = False
                self.sequence_parallel = False

            def _get_weight_tensors(self):
                return self._weights

            def forward(self, *a, **kw):
                raise AssertionError("contiguous linear should not run on masked path")

        class _MockMLP:
            def __init__(self, w1, w2):
                self.training = False
                self._with_fused_impl = False
                self._use_grouped_tensor = False
                self.offload_expert_fc1 = False
                self.offload_moe_act = False
                self.config = types.SimpleNamespace(
                    fp8=None,
                    fp4=None,
                    moe_apply_probs_on_input=False,
                    use_te_activation_func=True,
                    bias_activation_fusion=False,
                    gated_linear_unit=True,
                    moe_mlp_glu_interleave_size=None,
                )
                self.activation_func = _clamped_act
                self.linear_fc1 = _MockLin(w1)
                self.linear_fc2 = _MockLin(w2)

        class _MockModel:
            def __init__(self, mlp):
                self.mlp = mlp

            def modules(self):
                return [self, self.mlp]

        gen = torch.Generator(device=device).manual_seed(2026)
        w1_buf = (torch.randn(g, 2 * ffn, h, dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous()
        w2_buf = (torch.randn(g, h, ffn, dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous()
        w1_rev = [w1_buf[g - 1 - i] for i in range(g)]
        w2_rev = [w2_buf[g - 1 - i] for i in range(g)]

        mlp = _MockMLP(w1_rev, w2_rev)
        model = _MockModel(mlp)
        ctrl = install_deepgemm_experts(
            model,
            grouped_linear_module=gl_mod,
            te_grouped_mlp_cls=_MockMLP,
            masked_eval=True,
            configure_jit_cache=False,
        )
        try:
            for counts_list in (
                [5, 0, 11, 3, 0, 9, 2, 6],      # N=36 -> bucket 64
                [16, 8, 12, 14, 10, 9, 11, 15],  # N=95 -> bucket 128
                [25, 30, 18, 22, 19, 28, 21, 17],  # N=180 -> bucket 256
            ):
                counts = torch.tensor(counts_list, dtype=torch.int64, device=device)
                n_valid = sum(counts_list)
                x = torch.randn(n_valid, h, dtype=torch.bfloat16, device=device, generator=gen)
                probs = torch.rand(n_valid, dtype=torch.float32, device=device, generator=gen)

                # Reference: training floor>=256 contiguous DeepGEMM + ClampedSwiGLU
                pad_sizes = [max(256, ((c + 127) // 128) * 128) if c > 0 else 0 for c in counts_list]
                total_pad = sum(pad_sizes)
                x_pad = torch.zeros((total_pad, h), dtype=torch.bfloat16, device=device)
                p_pad = torch.zeros((total_pad, 1), dtype=torch.float32, device=device)
                idx_list = []
                ids_list = []
                in_off = 0
                pad_off = 0
                for e, (c, p) in enumerate(zip(counts_list, pad_sizes, strict=True)):
                    if c > 0:
                        x_pad[pad_off : pad_off + c].copy_(x[in_off : in_off + c])
                        p_pad[pad_off : pad_off + c, 0].copy_(probs[in_off : in_off + c])
                        idx_list.extend(range(pad_off, pad_off + c))
                        ids_list.extend([g - 1 - e] * p)
                    in_off += c
                    pad_off += p
                ids = torch.tensor(ids_list, dtype=torch.int32, device=device)
                ix = torch.tensor(idx_list, dtype=torch.long, device=device)
                fc1_pad = torch.empty((total_pad, 2 * ffn), dtype=torch.bfloat16, device=device)
                deep_gemm.m_grouped_bf16_gemm_nt_contiguous(x_pad, w1_buf, fc1_pad, ids)
                act_pad = (_clamped_act(fc1_pad) * p_pad).to(torch.bfloat16)
                out_pad = torch.empty((total_pad, h), dtype=torch.bfloat16, device=device)
                deep_gemm.m_grouped_bf16_gemm_nt_contiguous(act_pad, w2_buf, out_pad, ids)
                ref = out_pad.index_select(0, ix)

                with torch.no_grad():
                    got = ctrl.try_run_masked_eval_mlp(mlp, x, counts, probs)
                torch.cuda.synchronize(device)
                self.assertIsNotNone(got)
                self.assertTrue(
                    torch.equal(got.view(torch.int16), ref.view(torch.int16)),
                    f"Non-zero bit diff for N={n_valid}: max_abs={(got.float() - ref.float()).abs().max().item()}",
                )

            # Live optimizer update visibility test
            counts = torch.tensor([4, 0, 8, 2, 0, 6, 1, 3], dtype=torch.int64, device=device)
            x = torch.randn(24, h, dtype=torch.bfloat16, device=device, generator=gen)
            probs = torch.rand(24, dtype=torch.float32, device=device, generator=gen)
            with torch.no_grad():
                before = ctrl.try_run_masked_eval_mlp(mlp, x, counts, probs).clone()
                w1_rev[2].add_(0.25)
                after = ctrl.try_run_masked_eval_mlp(mlp, x, counts, probs)
            torch.cuda.synchronize(device)
            self.assertFalse(torch.equal(before, after))
        finally:
            ctrl.uninstall()

    def test_real_direct_deepep_vs_fused_permute_and_contiguous_zero_bit_diff(self):
        import torch
        import torch.nn.functional as F
        import transformer_engine.pytorch as te
        from megatron.core.fusions.fused_indices_converter import fused_indices_to_multihot
        from megatron.core.transformer.moe.moe_utils import permute, unpermute

        from megatron_kl0.kernels.deepgemm_moe import install_deepgemm_experts

        device = torch.device("cuda:0")
        g, h, ffn = 12, 256, 128
        gl_mod = types.SimpleNamespace(general_grouped_gemm=lambda *a, **kw: None)

        class _MockLin:
            def __init__(self, weights):
                self._weights = weights
                self.apply_bias = False
                self.fp8 = False
                self.sequence_parallel = False

            def _get_weight_tensors(self):
                return self._weights

            def forward(self, *a, **kw):
                raise AssertionError("contiguous linear should not run on direct path")

        class _MockExperts:
            def __init__(self, w1, w2, *, act_kind: str):
                self.training = False
                self._with_fused_impl = False
                self._use_grouped_tensor = False
                self.offload_expert_fc1 = False
                self.offload_moe_act = False
                use_te_act = act_kind in ("te_swiglu", "glm5_clamped")
                clamp_val = 10.0 if act_kind == "glm5_clamped" else None
                self.config = types.SimpleNamespace(
                    fp8=None,
                    fp4=None,
                    moe_apply_probs_on_input=False,
                    use_te_activation_func=use_te_act,
                    bias_activation_fusion=not use_te_act,
                    gated_linear_unit=True,
                    moe_mlp_glu_interleave_size=None,
                    activation_func_fp8_input_store=False,
                    activation_func_clamp_value=clamp_val,
                    activation_func_tanh_clamp_scale=None,
                    activation_func_tanh_clamp_scale_linear=None,
                )
                if act_kind == "te_swiglu":
                    self.activation_func = te.ops.SwiGLU()
                elif act_kind == "glm5_clamped":
                    try:
                        from slime_plugins.models.glm5_next.ops import ClampedSwiGLU
                        self.activation_func = ClampedSwiGLU(self.config)
                    except ImportError:
                        class ClampedSwiGLU:
                            __module__ = "slime_plugins.models.glm5_next.ops"

                            def __init__(self, limit: float):
                                self.limit = limit

                            def __call__(self, x: torch.Tensor) -> torch.Tensor:
                                gate, up = x.float().chunk(2, dim=-1)
                                return (F.silu(gate.clamp(max=self.limit)) * up.clamp(-self.limit, self.limit)).to(
                                    x.dtype
                                )

                        self.activation_func = ClampedSwiGLU(10.0)
                else:
                    self.activation_func = F.silu
                self.linear_fc1 = _MockLin(w1)
                self.linear_fc2 = _MockLin(w2)

        class _DeepepManager:
            def __init__(self, indices, probs, tpe):
                self.dispatched_indices = indices
                self.dispatched_probs = probs
                self.tokens_per_expert = tpe
                self.permute_fusion = True
                self.router_dtype = "fp32"
                self.config = types.SimpleNamespace(moe_router_padding_for_quantization=False)

        class _MockMoE:
            def __init__(self, experts, cm):
                self.training = False
                self.experts = experts
                self.token_dispatcher = types.SimpleNamespace(_comm_manager=cm)

            def modules(self):
                return [self, self.experts]

        gen = torch.Generator(device=device).manual_seed(2027)
        w1_buf = (torch.randn(g, 2 * ffn, h, dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous()
        w2_buf = (torch.randn(g, h, ffn, dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous()

        for act_kind in ("fused_silu", "te_swiglu", "glm5_clamped"):
            for topk in (8, 6):
                n_recv = 40
                recv_x = torch.randn((n_recv, h), dtype=torch.bfloat16, device=device, generator=gen)
                indices = torch.full((n_recv, topk), -1, dtype=torch.int64, device=device)
                probs = torch.zeros((n_recv, topk), dtype=torch.float32, device=device)
                counts_cpu = [0] * g
                for r in range(n_recv):
                    k_cnt = 0 if r == 7 else (1 if r < 16 else (4 if r >= 32 else 3))
                    es = torch.randperm(g, generator=gen, device=device)[:k_cnt]
                    if k_cnt > 0:
                        indices[r, :k_cnt] = es
                        probs[r, :k_cnt] = torch.rand(k_cnt, device=device, generator=gen) * 2.5
                        for e_id in es.tolist():
                            counts_cpu[e_id] += 1
                tpe_cpu = torch.tensor(counts_cpu, dtype=torch.int64)

                w1_rev = [w1_buf[g - 1 - i] for i in range(g)]
                w2_rev = [w2_buf[g - 1 - i] for i in range(g)]
                experts = _MockExperts(w1_rev, w2_rev, act_kind=act_kind)
                cm = _DeepepManager(indices, probs, tpe_cpu)
                moe = _MockMoE(experts, cm)
                ctrl = install_deepgemm_experts(
                    moe,
                    grouped_linear_module=gl_mod,
                    te_grouped_mlp_cls=_MockExperts,
                    masked_eval=True,
                    direct_deepep=True,
                    configure_jit_cache=False,
                )
                try:
                    # Reference: fused_indices_to_multihot -> permute(fused=True) -> try_run_masked_eval_mlp -> unpermute(fused=True)
                    rm, dp = fused_indices_to_multihot(indices, probs, g)
                    tpe_gpu = rm.sum(dim=0)
                    n_val = int(tpe_gpu.sum().item())
                    perm_h, perm_p, rev_map, pad_off, _ = permute(
                        recv_x, rm, probs=dp, num_out_tokens=n_val, fused=True, tokens_per_expert=tpe_gpu
                    )
                    with torch.no_grad():
                        out_2d = ctrl.try_run_masked_eval_mlp(experts, perm_h, tpe_gpu, perm_p)
                        self.assertIsNotNone(out_2d)
                        ref = unpermute(
                            out_2d, rev_map, restore_shape=recv_x.shape, routing_map=rm, fused=True, pad_offsets=pad_off
                        )
                        got = ctrl.try_run_direct_deepep_masked_eval(moe, recv_x)
                    torch.cuda.synchronize(device)
                    self.assertIsNotNone(got)
                    diff = int((got.view(torch.uint16) != ref.view(torch.uint16)).sum().item())
                    self.assertEqual(
                        diff,
                        0,
                        f"Direct DeepEP mismatch (act_kind={act_kind}, topk={topk}): {diff} bit diffs",
                    )
                    self.assertGreater(ctrl.snapshot_counts().get("eval.deepgemm_direct_deepep", 0), 0)
                finally:
                    ctrl.uninstall()

        # Non-associative FP32 accumulation order check: TE fused unpermute accumulates
        # local experts in descending expert ID order (e_max -> ... -> e_min).
        from megatron_kl0.kernels.deepgemm_moe import _get_triton_direct_deepep_ops

        _, _, _, run_unpermute = _get_triton_direct_deepep_ops()

        big = float(2**20)
        small = float(2**-12)
        h_na = 16
        # Token 0: experts [0, 1, 2] -> values [+big, -big, +small] => desc ((0 + small) - big) + big = 0.0
        # Token 1: experts [0, 1, 2] -> values [+small, +big, -big] => desc ((0 - big) + big) + small = small
        # Token 2: experts [0, 1, 2, 3] -> [-0.0, -0.0, -0.0, -0.0] => +0.0 (init acc = +0.0)
        idx_na = torch.tensor(
            [[0, 1, 2, -1], [0, 1, 2, -1], [0, 1, 2, 3]],
            dtype=torch.int64,
            device=device,
        )
        probs_na = torch.ones_like(idx_na, dtype=torch.float32)
        probs_na[idx_na < 0] = 0.0
        rm_na, dp_na = fused_indices_to_multihot(idx_na, probs_na, 4)
        tpe_na = rm_na.sum(dim=0)
        dummy_x = torch.zeros((3, h_na), dtype=torch.bfloat16, device=device)
        _, _, rev_na, pad_na, _ = permute(
            dummy_x, rm_na, probs=dp_na, num_out_tokens=int(tpe_na.sum().item()), fused=True, tokens_per_expert=tpe_na
        )
        # Build y_3d[e, slot, :] and matching 2D rows (ordered by expert e=0..3, then token r=0..2)
        y_3d = torch.zeros((4, 4, h_na), dtype=torch.bfloat16, device=device)
        y_3d[0, 0] = big
        y_3d[1, 0] = -big
        y_3d[2, 0] = small
        y_3d[0, 1] = small
        y_3d[1, 1] = big
        y_3d[2, 1] = -big
        neg_zero = torch.tensor(-0.0, dtype=torch.bfloat16, device=device)
        for e in range(4):
            y_3d[e, 2] = neg_zero
        rows_2d = []
        for e in range(4):
            for r in range(3):
                if rm_na[r, e]:
                    rows_2d.append(y_3d[e, r])
        y_2d = torch.stack(rows_2d, dim=0)
        ref_na = unpermute(y_2d, rev_na, restore_shape=(3, h_na), routing_map=rm_na, fused=True, pad_offsets=pad_na)
        slot_id = torch.tensor(
            [[0, 0, 0, -1], [1, 1, 1, -1], [2, 2, 2, 2]],
            dtype=torch.int32,
            device=device,
        )
        got_na = torch.empty((3, h_na), dtype=torch.bfloat16, device=device)
        run_unpermute(y_3d, idx_na, slot_id, got_na, local_e=4, rev2=False)
        torch.cuda.synchronize(device)
        self.assertEqual(
            int((got_na.view(torch.uint16) != ref_na.view(torch.uint16)).sum().item()),
            0,
            f"Non-associative unpermute order mismatch: got={got_na[:, 0].tolist()} ref={ref_na[:, 0].tolist()}",
        )


if __name__ == "__main__":
    unittest.main()
