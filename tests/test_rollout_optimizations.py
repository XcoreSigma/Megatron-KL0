"""Unit tests for Track A strict-KL0 rollout optimizations.

Covers:
1. KDA / DSA ``clone_slot`` exact state copying and stale-state clearing.
2. Active-uniform KDA mode selection in ``PiecewiseGraphDecoder`` for partial ``active_slots``.
3. Direct same-stream DeepEP guard checks and in-graph routing metadata extraction.
4. Direct DeepEP CUDA-graphed 6-op masked expert pipeline bit-exactness on SM90 GPU.
"""
from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from unittest.mock import patch


def _has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


def _has_cuda_and_deep_gemm() -> bool:
    if not _has_torch():
        return False
    import torch

    if not torch.cuda.is_available():
        return False
    try:
        import deep_gemm
    except Exception:
        return False
    return callable(getattr(deep_gemm, "m_grouped_bf16_gemm_nt_masked", None))


class TestRolloutOptimizationsCPU(unittest.TestCase):
    def _import_graph_decode_with_stubs(self):
        stub_mods: dict[str, types.ModuleType] = {}
        if not _has_torch() or importlib.util.find_spec("triton") is None:
            fake_torch = types.ModuleType("torch")
            fake_nn = types.ModuleType("torch.nn")
            fake_nn_f = types.ModuleType("torch.nn.functional")
            fake_nn.functional = fake_nn_f
            fake_torch.nn = fake_nn
            fake_fast_dsa = types.ModuleType("megatron_kl0.kernels.fast_dsa")
            fake_dsa_cache = types.ModuleType("megatron_kl0.rollout.cache.dsa_cache")
            fake_bv2 = types.ModuleType("megatron_kl0.rollout.cache.batched_cache_v2")
            fake_bv2.BatchedDualRolloutV2 = None
            fake_bv2._uniform_cu = None
            fake_bv2._uniform_cu_cpu = None
            fake_kda_cache = types.ModuleType("megatron_kl0.rollout.cache.kda_cache")
            fake_kda_cache.BLOCK = 64
            fake_kda_cache.finish = None
            stub_mods = {
                "torch": fake_torch,
                "torch.nn": fake_nn,
                "torch.nn.functional": fake_nn_f,
                "megatron_kl0.kernels.fast_dsa": fake_fast_dsa,
                "megatron_kl0.rollout.cache.dsa_cache": fake_dsa_cache,
                "megatron_kl0.rollout.cache.batched_cache_v2": fake_bv2,
                "megatron_kl0.rollout.cache.kda_cache": fake_kda_cache,
            }
        return stub_mods

    def test_active_uniform_kda_mode_selection_cpu(self):
        """Partial active_slots with matching (len % 64, has_state) must stay on uniform_mod."""
        from megatron_kl0.integrations.glm5 import LayerLayout, plan_piecewise_segments

        stub_mods = self._import_graph_decode_with_stubs()
        saved_gd = sys.modules.pop("megatron_kl0.rollout.graph_decode", None) if stub_mods else None
        try:
            with patch.dict(sys.modules, stub_mods):
                from megatron_kl0.rollout import graph_decode as gd

                layout = (LayerLayout(is_kda=True, has_router=False),)
                segs = plan_piecewise_segments(layout)

                class _Buf:
                    def copy_(self, _v):
                        return self

                    def __getitem__(self, _idx):
                        return self

                dec = object.__new__(gd.PiecewiseGraphDecoder)
                dec.layout = layout
                dec.is_kda = (True,)
                dec.has_router = (False,)
                dec.segments = segs
                dec.batch_size = 4
                dec._body_captured = True
                dec.dec_tokens = _Buf()
                dec.h_streams = _Buf()
                dec.logits_buf = _Buf()
                dec._body_graphs = {s.name: types.SimpleNamespace(replay=lambda: None) for s in segs}
                dec._prepare_hetero_kda_meta = lambda slots: (32, False)

                seen_modes: list[tuple[str, list[int] | None]] = []
                dec._run_kda_core = lambda i, slots, **kw: seen_modes.append((kw["kda_mode"], slots))

                # Slots 1 and 3 active with identical len=70 (mod 64 == 6) & has_state=True;
                # inactive slots 0 and 2 were cleared (len=0, has_state=False).
                dec._first_kda_cache = types.SimpleNamespace(
                    lengths=[0, 70, 0, 70],
                    has_state=[False, True, False, True],
                )
                dec.step([0, 1, 0, 2], active_slots=[1, 3])
                self.assertEqual(seen_modes[-1], ("uniform_mod", [1, 3]))

                # Active slots with different mod-64 offsets (70 vs 71), both has_state=True -> hetero_graphed
                dec._first_kda_cache = types.SimpleNamespace(
                    lengths=[0, 70, 0, 71],
                    has_state=[False, True, False, True],
                )
                dec.step([0, 1, 0, 2], active_slots=[1, 3])
                self.assertEqual(seen_modes[-1], ("hetero_graphed", [1, 3]))

                # Active slots with matching mod-64=5 and has_state=False (short prompt < 64) -> uniform_mod
                dec._first_kda_cache = types.SimpleNamespace(
                    lengths=[0, 5, 0, 5],
                    has_state=[False, False, False, False],
                )
                dec.step([0, 1, 0, 2], active_slots=[1, 3])
                self.assertEqual(seen_modes[-1], ("uniform_mod", [1, 3]))

                # Empty active_slots -> eager (no-op zero output)
                dec.step([0, 0, 0, 0], active_slots=[])
                self.assertEqual(seen_modes[-1], ("eager", []))
        finally:
            if stub_mods:
                if saved_gd is not None:
                    sys.modules["megatron_kl0.rollout.graph_decode"] = saved_gd
                else:
                    sys.modules.pop("megatron_kl0.rollout.graph_decode", None)

    def test_can_direct_deepep_stream_guards_cpu(self):
        stub_mods = self._import_graph_decode_with_stubs()
        saved_gd = sys.modules.pop("megatron_kl0.rollout.graph_decode", None) if stub_mods else None
        fake_fa = types.ModuleType("megatron.core.transformer.moe.fused_a2a")
        fake_fa.get_buffer = lambda g, hb: None
        fake_fa.get_hidden_bytes = lambda x: 0
        fake_moe_pkg = types.ModuleType("megatron.core.transformer.moe")
        fake_moe_pkg.fused_a2a = fake_fa
        fake_tx_pkg = types.ModuleType("megatron.core.transformer")
        fake_core_pkg = types.ModuleType("megatron.core")
        fake_meg_pkg = types.ModuleType("megatron")
        extra_mods = {
            **stub_mods,
            "megatron": fake_meg_pkg,
            "megatron.core": fake_core_pkg,
            "megatron.core.transformer": fake_tx_pkg,
            "megatron.core.transformer.moe": fake_moe_pkg,
            "megatron.core.transformer.moe.fused_a2a": fake_fa,
        }
        try:
            with patch.dict(sys.modules, extra_mods):
                from megatron_kl0.rollout import graph_decode as gd

                class _DeepepManager:
                    def __init__(self, **kw):
                        self.capacity_factor = kw.get("capacity_factor", None)
                        self.group = kw.get("group", object())
                        self.num_experts = kw.get("num_experts", 128)
                        self.router_topk = kw.get("router_topk", 6)
                        self.config = types.SimpleNamespace(
                            moe_router_padding_for_quantization=kw.get("pad_quant", False)
                        )

                def _make_mlp(*, tp_size=1, shared_experts=None, cm=None):
                    td = types.SimpleNamespace(
                        tp_size=tp_size,
                        shared_experts=shared_experts,
                        _comm_manager=cm if cm is not None else _DeepepManager(),
                    )
                    return types.SimpleNamespace(token_dispatcher=td)

                self.assertTrue(gd._can_direct_deepep_stream(_make_mlp()))
                self.assertFalse(gd._can_direct_deepep_stream(_make_mlp(tp_size=2)))
                self.assertFalse(gd._can_direct_deepep_stream(_make_mlp(shared_experts=object())))
                self.assertFalse(
                    gd._can_direct_deepep_stream(_make_mlp(cm=_DeepepManager(capacity_factor=1.25)))
                )
                self.assertFalse(
                    gd._can_direct_deepep_stream(_make_mlp(cm=_DeepepManager(pad_quant=True)))
                )
                self.assertFalse(
                    gd._can_direct_deepep_stream(_make_mlp(cm=types.SimpleNamespace(group=object())))
                )
        finally:
            if stub_mods:
                if saved_gd is not None:
                    sys.modules["megatron_kl0.rollout.graph_decode"] = saved_gd
                else:
                    sys.modules.pop("megatron_kl0.rollout.graph_decode", None)


@unittest.skipUnless(_has_torch(), "requires PyTorch")
class TestRolloutOptimizationsTorchCPU(unittest.TestCase):
    def test_kda_and_dsa_clone_slot_exact_copy_and_stale_state_clear(self):
        import torch

        from megatron_kl0.rollout.cache.batched_cache_v2 import BatchedDsaLayerV2, BatchedKdaLayerV2

        # KDA clone_slot: both has_state=True and has_state=False (must zero stale dst state!)
        fake_kda_layer = types.SimpleNamespace(
            forward=lambda *a, **kw: None,
            heads=2,
            head_dim=4,
            q_conv1d=types.SimpleNamespace(kernel_size=(4,)),
            k_conv1d=types.SimpleNamespace(kernel_size=(4,)),
            v_conv1d=types.SimpleNamespace(kernel_size=(4,)),
            q_proj=types.SimpleNamespace(out_features=8),
            k_proj=types.SimpleNamespace(out_features=8),
            v_proj=types.SimpleNamespace(out_features=8),
        )
        kda = BatchedKdaLayerV2(fake_kda_layer, tile=16)
        kda.reset(4)
        kda._ensure_buffers(torch.device("cpu"), torch.float32)

        # Populate slot 0 (has_state=True) and dirty slot 1
        for name in ("q", "k", "v"):
            kda.hist_prev[name][0].uniform_(-1.0, 1.0)
            kda.hist_prev[name][1].fill_(99.0)
        for attr in ("pend_q", "pend_k", "pend_v", "pend_g", "pend_b"):
            getattr(kda, attr)[0].uniform_(-1.0, 1.0)
            getattr(kda, attr)[1].fill_(77.0)
        kda.state[0].uniform_(-2.0, 2.0)
        kda.state[1].fill_(55.0)
        kda.lengths[0] = 95
        kda.has_state[0] = True
        kda.lengths[1] = 12
        kda.has_state[1] = False

        kda.clone_slot(0, 1)
        self.assertEqual(kda.lengths[1], 95)
        self.assertTrue(kda.has_state[1])
        self.assertIsNone(kda.uniform_len)
        for name in ("q", "k", "v"):
            self.assertTrue(torch.equal(kda.hist_prev[name][1], kda.hist_prev[name][0]))
        for attr in ("pend_q", "pend_k", "pend_v", "pend_g", "pend_b"):
            self.assertTrue(torch.equal(getattr(kda, attr)[1], getattr(kda, attr)[0]))
        self.assertTrue(torch.equal(kda.state[1], kda.state[0]))

        # Now clone short prompt slot 2 (has_state=False) onto dirty slot 1 (has_state=True) -> state[1] MUST zero!
        kda.lengths[2] = 17
        kda.has_state[2] = False
        kda.pend_q[2].fill_(3.0)
        kda.clone_slot(2, 1)
        self.assertEqual(kda.lengths[1], 17)
        self.assertFalse(kda.has_state[1])
        self.assertTrue(torch.equal(kda.pend_q[1], kda.pend_q[2]))
        self.assertTrue(torch.equal(kda.state[1], torch.zeros_like(kda.state[1])))

        with self.assertRaises(IndexError):
            kda.clone_slot(0, 4)

        # DSA clone_slot: exact prefix copy for kv/ik/gates/pool
        fake_dsa_layer = types.SimpleNamespace(
            forward=lambda *a, **kw: None,
            indexer=types.SimpleNamespace(pool_size=4, topk=8),
        )
        dsa = BatchedDsaLayerV2(fake_dsa_layer, tile=16, max_seq_len=32)
        dsa.reset(3, max_seq_len=32)
        dsa._alloc_done = True
        dsa.kv_buf = torch.zeros((3, 32, 1, 8), dtype=torch.float32)
        dsa.ik_buf = torch.zeros((3, 32, 6), dtype=torch.float32)
        dsa.gates_buf = torch.zeros((3, 32, 1), dtype=torch.float32)
        dsa.pool_buf = torch.zeros((3, 8, 6), dtype=torch.float32)

        L = 11  # 2 complete pools (count=2)
        dsa.lengths[0] = L
        dsa.kv_buf[0, :L].uniform_(-1.0, 1.0)
        dsa.ik_buf[0, :L].uniform_(-1.0, 1.0)
        dsa.gates_buf[0, :L].uniform_(-1.0, 1.0)
        dsa.pool_buf[0, :2].uniform_(-1.0, 1.0)

        dsa.clone_slot(0, 2)
        self.assertEqual(dsa.lengths[2], L)
        self.assertTrue(torch.equal(dsa.kv_buf[2, :L], dsa.kv_buf[0, :L]))
        self.assertTrue(torch.equal(dsa.ik_buf[2, :L], dsa.ik_buf[0, :L]))
        self.assertTrue(torch.equal(dsa.gates_buf[2, :L], dsa.gates_buf[0, :L]))
        self.assertTrue(torch.equal(dsa.pool_buf[2, :2], dsa.pool_buf[0, :2]))

    def test_extract_deepep_routing_metadata_bool_and_dense(self):
        import torch

        from megatron_kl0.rollout.graph_decode import PiecewiseGraphDecoder

        torch.manual_seed(7)
        rows, tile, n_exp, topk = 8, 16, 32, 6
        probs = torch.rand((tile, n_exp), dtype=torch.float32)

        # Case 1: bool routing_map -> torch.topk
        rm_bool = torch.zeros((tile, n_exp), dtype=torch.bool)
        tp_got, ti_got = PiecewiseGraphDecoder._extract_deepep_routing_metadata(probs, rm_bool, rows, topk)
        tp_ref, ti_ref = torch.topk(probs[:rows], topk, dim=-1)
        self.assertTrue(torch.equal(tp_got, tp_ref))
        self.assertTrue(torch.equal(ti_got, ti_ref))

        # Case 2: dense int32 routing_map with -1 invalid routes + bf16 probs -> cast to fp32 & int64
        rm_dense = torch.randint(0, n_exp, (tile, topk), dtype=torch.int32)
        rm_dense[2, 3] = -1
        probs_bf16 = probs.to(torch.bfloat16)
        tp_got2, ti_got2 = PiecewiseGraphDecoder._extract_deepep_routing_metadata(probs_bf16, rm_dense, rows, topk)
        self.assertEqual(tp_got2.dtype, torch.float32)
        self.assertEqual(ti_got2.dtype, torch.int64)
        self.assertEqual(int(ti_got2[2, 3].item()), -1)
        self.assertEqual(float(tp_got2[2, 3].item()), 0.0)
        self.assertEqual(
            float(tp_got2[0, 0].item()),
            float(probs_bf16[0, int(rm_dense[0, 0].item())].float().item()),
        )


@unittest.skipUnless(_has_cuda_and_deep_gemm(), "requires CUDA + deep_gemm")
class TestDirectDeepEPGraphGPU(unittest.TestCase):
    def test_direct_deepep_graphed_vs_eager_zero_bit_diff_and_dynamic_n_recv(self):
        import torch
        import torch.nn.functional as F

        from megatron_kl0.kernels.deepgemm_moe import install_deepgemm_experts

        device = torch.device("cuda:0")
        g, h, ffn, topk = 12, 256, 128, 6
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
                raise AssertionError("contiguous linear should not run")

        class ClampedSwiGLU:
            __module__ = "slime_plugins.models.glm5_next.ops"

            def __init__(self, limit: float):
                self.limit = limit

            def __call__(self, x: torch.Tensor) -> torch.Tensor:
                gate, up = x.float().chunk(2, dim=-1)
                return (F.silu(gate.clamp(max=self.limit)) * up.clamp(-self.limit, self.limit)).to(x.dtype)

        class _MockExperts:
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
                    activation_func_fp8_input_store=False,
                    activation_func_clamp_value=10.0,
                    activation_func_tanh_clamp_scale=None,
                    activation_func_tanh_clamp_scale_linear=None,
                )
                self.activation_func = ClampedSwiGLU(10.0)
                self.linear_fc1 = _MockLin(w1)
                self.linear_fc2 = _MockLin(w2)

        class _DeepepManager:
            def __init__(self):
                self.dispatched_indices = None
                self.dispatched_probs = None
                self.tokens_per_expert = None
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

        gen = torch.Generator(device=device).manual_seed(3031)
        w1_buf = (torch.randn(g, 2 * ffn, h, dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous()
        w2_buf = (torch.randn(g, h, ffn, dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous()
        w1_rev = [w1_buf[g - 1 - i] for i in range(g)]
        w2_rev = [w2_buf[g - 1 - i] for i in range(g)]

        experts_g = _MockExperts(w1_rev, w2_rev)
        moe_g = _MockMoE(experts_g, _DeepepManager())
        ctrl_g = install_deepgemm_experts(
            moe_g,
            grouped_linear_module=gl_mod,
            te_grouped_mlp_cls=_MockExperts,
            masked_eval=True,
            direct_deepep=True,
            direct_deepep_graph=True,
            configure_jit_cache=False,
        )

        experts_e = _MockExperts(w1_rev, w2_rev)
        moe_e = _MockMoE(experts_e, _DeepepManager())
        ctrl_e = install_deepgemm_experts(
            moe_e,
            grouped_linear_module=gl_mod,
            te_grouped_mlp_cls=_MockExperts,
            masked_eval=True,
            direct_deepep=True,
            direct_deepep_graph=False,
            configure_jit_cache=False,
        )
        try:
            # Sweep varying n_recv across buckets 64 and 128 on the SAME captured graphs!
            for n_recv in (1, 7, 19, 32, 48, 80):
                recv_x = torch.randn((n_recv, h), dtype=torch.bfloat16, device=device, generator=gen)
                indices = torch.full((n_recv, topk), -1, dtype=torch.int64, device=device)
                probs = torch.zeros((n_recv, topk), dtype=torch.float32, device=device)
                counts = [0] * g
                for r in range(n_recv):
                    k_cnt = 1 if n_recv >= 40 else min(3, topk)
                    if r == 0 and n_recv > 1:
                        k_cnt = 0
                    es = torch.randperm(g, generator=gen, device=device)[:k_cnt]
                    if k_cnt > 0:
                        indices[r, :k_cnt] = es
                        probs[r, :k_cnt] = torch.rand(k_cnt, device=device, generator=gen)
                        for e_id in es.tolist():
                            counts[e_id] += 1
                with torch.no_grad():
                    out_g = ctrl_g.try_run_direct_deepep_masked_eval_direct(
                        moe_g, recv_x, indices, probs, counts, allow_alias_output=False
                    )
                    out_e = ctrl_e.try_run_direct_deepep_masked_eval_direct(
                        moe_e, recv_x, indices, probs, counts, allow_alias_output=False
                    )
                torch.cuda.synchronize(device)
                self.assertIsNotNone(out_g)
                self.assertIsNotNone(out_e)
                diff = int((out_g.view(torch.uint16) != out_e.view(torch.uint16)).sum().item())
                self.assertEqual(diff, 0, f"Graphed vs eager direct DeepEP mismatch at n_recv={n_recv}: {diff}")

            self.assertEqual(ctrl_g.snapshot_counts().get("eval.deepgemm_direct_deepep_graph", 0), 6)

            # In-place weight mutation (DDP optimizer step) must be immediately visible in captured graph!
            with torch.no_grad():
                before = ctrl_g.try_run_direct_deepep_masked_eval_direct(
                    moe_g, recv_x, indices, probs, counts, allow_alias_output=False
                )
                w1_buf.add_(0.1)
                after_g = ctrl_g.try_run_direct_deepep_masked_eval_direct(
                    moe_g, recv_x, indices, probs, counts, allow_alias_output=False
                )
                after_e = ctrl_e.try_run_direct_deepep_masked_eval_direct(
                    moe_e, recv_x, indices, probs, counts, allow_alias_output=False
                )
            torch.cuda.synchronize(device)
            self.assertFalse(torch.equal(before, after_g))
            self.assertEqual(int((after_g.view(torch.uint16) != after_e.view(torch.uint16)).sum().item()), 0)

            # Weight pointer swap must re-capture cleanly and stay bit-exact!
            w1_new = (torch.randn_like(w1_buf) * 0.05).contiguous()
            experts_g.linear_fc1._weights = [w1_new[g - 1 - i] for i in range(g)]
            experts_e.linear_fc1._weights = [w1_new[g - 1 - i] for i in range(g)]
            with torch.no_grad():
                swap_g = ctrl_g.try_run_direct_deepep_masked_eval_direct(
                    moe_g, recv_x, indices, probs, counts, allow_alias_output=False
                )
                swap_e = ctrl_e.try_run_direct_deepep_masked_eval_direct(
                    moe_e, recv_x, indices, probs, counts, allow_alias_output=False
                )
            torch.cuda.synchronize(device)
            self.assertEqual(int((swap_g.view(torch.uint16) != swap_e.view(torch.uint16)).sum().item()), 0)
        finally:
            ctrl_g.uninstall()
            ctrl_e.uninstall()


if __name__ == "__main__":
    unittest.main()
