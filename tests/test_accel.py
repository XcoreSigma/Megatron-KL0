"""Unit tests for P0 (resp_logprob), P1 (sparse_output), and Triton det_logprob."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import torch
except ImportError:
    torch = None

try:
    import triton
except ImportError:
    triton = None

from megatron_kl0.training import sparse_output


class TestSparseLayout(unittest.TestCase):
    def test_single_seq_single_tile(self):
        # 2051 prompt + 16 response -> logit rows [2050, 2066), all inside tile 16 (2048..2175)
        layout = sparse_output.compute_layout([2067], [16], tile=128)
        self.assertEqual(layout["active_tiles"], [16])
        self.assertEqual(layout["tile_to_pos"], {16: 0})
        self.assertEqual(layout["compact_rows"], 128)

    def test_single_seq_cross_tile_boundary(self):
        # 2040 prompt + 16 response -> logit rows [2039, 2055) -> tiles 15 and 16
        layout = sparse_output.compute_layout([2056], [16], tile=128)
        self.assertEqual(layout["active_tiles"], [15, 16])
        self.assertEqual(layout["compact_rows"], 256)

    def test_multi_seq_packed_with_gap(self):
        # Seq 0: total=256, resp=16 -> logit rows [239, 255) -> tile 1
        # Seq 1: total=512, resp=32 -> logit rows [735, 767) -> tile 5
        layout = sparse_output.compute_layout([256, 512], [16, 32], tile=128)
        self.assertEqual(layout["active_tiles"], [1, 5])
        self.assertEqual(layout["tile_to_pos"], {1: 0, 5: 1})
        self.assertEqual(layout["compact_rows"], 256)

    def test_zero_response_returns_none(self):
        self.assertIsNone(sparse_output.compute_layout([128], [0], tile=128))

    @unittest.skipUnless(torch is not None, "requires torch")
    def test_extract_rows_matches_dense(self):
        from megatron_kl0.training import resp_logprob

        full = torch.arange(1024 * 8, dtype=torch.float32).view(1024, 8)
        layout = sparse_output.compute_layout([256, 512], [16, 32], tile=128)
        compact = torch.cat([full[t * 128 : (t + 1) * 128] for t in layout["active_tiles"]], dim=0)
        self.assertTrue(torch.equal(resp_logprob.extract_rows(compact, 239, 255, layout), full[239:255]))
        self.assertTrue(torch.equal(resp_logprob.extract_rows(compact, 735, 767, layout), full[735:767]))

    @unittest.skipUnless(
        torch is not None and triton is not None and torch.cuda.is_available(),
        "requires CUDA + Triton",
    )
    def test_det_logprob_batch_invariance_and_grad(self):
        from megatron_kl0.kernels import det_logprob

        torch.manual_seed(0)
        V = 154880
        N = 64
        logits = torch.randn((N, V), device="cuda", dtype=torch.float32, requires_grad=True)
        tokens = torch.randint(0, V, (N,), device="cuda", dtype=torch.long)

        lp_batch, ent_batch = det_logprob.calculate_log_probs_and_entropy(
            logits, tokens, None, with_entropy=True, with_entropy_grad=False
        )
        # Bit-exact invariance against N=1!
        for r in (0, 1, 17, 63):
            lp_1, ent_1 = det_logprob.calculate_log_probs_and_entropy(
                logits[r : r + 1].detach(), tokens[r : r + 1], None, with_entropy=True, with_entropy_grad=False
            )
            self.assertEqual(lp_batch[r, 0].view(torch.int32).item(), lp_1[0, 0].view(torch.int32).item())
            self.assertEqual(ent_batch[r].view(torch.int32).item(), ent_1[0].view(torch.int32).item())

        # Numerical accuracy vs FP64 reference (fwd & bwd)
        loss = (lp_batch.squeeze(-1) * torch.linspace(-1.0, 1.0, N, device="cuda")).sum()
        loss.backward()
        grad_triton = logits.grad.clone()

        logits_ref = logits.detach().double().requires_grad_(True)
        lsm = logits_ref.log_softmax(dim=-1)
        lp_ref = lsm[torch.arange(N, device="cuda"), tokens]
        loss_ref = (lp_ref * torch.linspace(-1.0, 1.0, N, device="cuda", dtype=torch.float64)).sum()
        loss_ref.backward()
        self.assertLess((lp_batch.squeeze(-1).double() - lp_ref).abs().max().item(), 1e-5)
        self.assertLess((grad_triton.double() - logits_ref.grad).abs().max().item(), 1e-5)

    @unittest.skipUnless(
        torch is not None and triton is not None and torch.cuda.is_available(),
        "requires CUDA + Triton",
    )
    def test_fast_dsa_select_indices_into_and_append_gpu(self):
        from megatron_kl0.kernels import fast_dsa

        torch.manual_seed(123)
        dev = torch.device("cuda")
        B, pool_size, topk = 8, 4, 2048
        width = (topk + pool_size - 1 + 63) // 64 * 64

        # 1. Uniform cases: groups=0, groups<topk//pool, groups>topk//pool, exact ties
        for end in (1, 3, 4, 15, 64, 513, 2500):
            groups = end // pool_size
            scores = torch.randn((B, groups), device=dev, dtype=torch.float32)
            if groups >= 4:
                scores[:, 1] = scores[:, 0]  # Force exact tie to verify stable argsort order
            pos = torch.full((B,), end, dtype=torch.long, device=dev)
            ref = fast_dsa.select_indices_from_scores(scores.clone(), pos, pool_size, topk)
            out_buf = torch.full((B, 1, 1, width), -7, dtype=torch.int32, device=dev)
            fast_dsa.select_indices_from_scores_into(
                scores.clone(), None, pool_size, topk, out_buf, uniform_end=end
            )
            self.assertTrue(
                torch.equal(out_buf[:, 0, 0], ref[:, 0]),
                f"Uniform select_indices_from_scores_into mismatch for end={end}",
            )

        # 2. Heterogeneous lengths including inactive dummy slot (pos=1) and varying complete counts
        lens = [1, 3, 4, 19, 100, 512, 2051, 2600]
        max_g = max(lens) // pool_size
        scores = torch.randn((B, max_g), device=dev, dtype=torch.float32)
        scores[:, 2] = scores[:, 0]
        pos = torch.tensor(lens, dtype=torch.long, device=dev)
        ref = fast_dsa.select_indices_from_scores(scores.clone(), pos, pool_size, topk)
        out_buf = torch.full((B, 1, 1, width), -7, dtype=torch.int32, device=dev)
        fast_dsa.select_indices_from_scores_into(scores.clone(), pos, pool_size, topk, out_buf)
        self.assertTrue(torch.equal(out_buf[:, 0, 0], ref[:, 0]))

        # 3. Fused uniform & hetero DSA append bit-exactness
        kv_buf = torch.zeros((B, 64, 1, 576), dtype=torch.bfloat16, device=dev)
        ik_buf = torch.zeros((B, 64, 128), dtype=torch.bfloat16, device=dev)
        g_buf = torch.zeros((B, 64, 1), dtype=torch.bfloat16, device=dev)
        kv_new = torch.randn((B, 576), dtype=torch.bfloat16, device=dev)
        ik_new = torch.randn((B, 128), dtype=torch.bfloat16, device=dev)
        g_new = torch.randn((B, 1), dtype=torch.bfloat16, device=dev)

        fast_dsa.dsa_append_uniform(kv_buf, ik_buf, g_buf, kv_new, ik_new, g_new, 17)
        self.assertTrue(torch.equal(kv_buf[:, 17, 0], kv_new))
        self.assertTrue(torch.equal(ik_buf[:, 17], ik_new))
        self.assertTrue(torch.equal(g_buf[:, 17], g_new))

        act_idx = torch.tensor([1, 3, 6], dtype=torch.long, device=dev)
        act_l = torch.tensor([5, 22, 41], dtype=torch.long, device=dev)
        fast_dsa.dsa_append_hetero(kv_buf, ik_buf, g_buf, kv_new, ik_new, g_new, act_idx, act_l)
        self.assertTrue(torch.equal(kv_buf[act_idx, act_l, 0], kv_new[act_idx]))
        self.assertTrue(torch.equal(ik_buf[act_idx, act_l], ik_new[act_idx]))
        self.assertTrue(torch.equal(g_buf[act_idx, act_l], g_new[act_idx]))

        # 4. Pre-allocated out= buffer for triton_indexer_scores
        q = torch.randn((B, 1, 32, 128), dtype=torch.bfloat16, device=dev)
        k = torch.randn((B, 32, 128), dtype=torch.bfloat16, device=dev)
        w = torch.randn((B, 1, 32), dtype=torch.float32, device=dev)
        s_ref = fast_dsa.triton_indexer_scores(q, k, w, 19)
        s_buf = torch.empty((B, 1, 32), dtype=torch.float32, device=dev)
        s_got = fast_dsa.triton_indexer_scores(q, k, w, 19, out=s_buf[:, :, :19])
        self.assertTrue(torch.equal(s_got.view(torch.int32), s_ref.view(torch.int32)))


if __name__ == "__main__":
    unittest.main()
