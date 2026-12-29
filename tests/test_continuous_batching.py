"""CPU unit tests for slot-based continuous batching, EP4 lockstep sync, and variable-length training."""
from __future__ import annotations

from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from megatron_kl0.bench.e2e import parse_eos_ids, parse_int_list
from megatron_kl0.integrations.megatron import RuntimeContext
from megatron_kl0.rollout.continuous import (
    ContinuousBatchScheduler,
    RolloutRequest,
    build_rollout_requests,
)


def _simulate_distributed_lockstep(
    rank_schedulers: list[ContinuousBatchScheduler],
    token_stream_fn,
) -> tuple[int, int]:
    """Run the exact EP4 lockstep protocol across N simulated ranks without GPU/NCCL.

    Returns ``(total_prefill_rounds, total_decode_steps)`` executed globally across all ranks.
    """
    n_ranks = len(rank_schedulers)
    total_prefill_rounds = 0
    total_decode_steps = 0

    while True:
        while True:
            needs = [s.need_prefill_count() for s in rank_schedulers]
            actives = [len(s.active_slots()) for s in rank_schedulers]
            global_need = max(needs)
            global_active = max(actives)
            if global_need == 0:
                break
            for _ in range(global_need):
                total_prefill_rounds += 1
                for r, sched in enumerate(rank_schedulers):
                    adm = sched.pop_next_admission()
                    if adm is not None:
                        slot_idx, order_idx, req = adm
                        tok = token_stream_fn(req, 0)
                        sched.record_prefill(
                            slot_idx,
                            order_idx,
                            req,
                            list(req.prompt),
                            tok,
                            -0.1 * (req.request_id + 1),
                            first_token_id=tok if req.eos_token_ids else None,
                        )
                    else:
                        sched.record_idle_prefill()

        if global_active == 0:
            break

        total_decode_steps += 1
        for r, sched in enumerate(rank_schedulers):
            act = sched.active_slots()
            toks = []
            lps = []
            for slot_idx in act:
                slot = sched.slots[slot_idx]
                assert slot is not None
                step_num = len(slot.gen_tokens)
                tok = token_stream_fn(slot.req, step_num)
                toks.append(tok)
                lps.append(-0.1 * (slot.req.request_id + 1) - 0.01 * step_num)
            sched.record_decode_step(
                act,
                toks,
                lps,
                sampled_token_ids=toks if sched.has_eos_check_active() else None,
            )

    for s in rank_schedulers:
        assert s.is_done()
    assert n_ranks >= 1
    return total_prefill_rounds, total_decode_steps


class TestContinuousBatchScheduler(unittest.TestCase):
    def test_request_validation(self):
        with self.assertRaises(ValueError):
            RolloutRequest(request_id=0, prompt=(), max_new_tokens=4, seed=1)
        with self.assertRaises(ValueError):
            RolloutRequest(request_id=0, prompt=(1, 2), max_new_tokens=0, seed=1)
        with self.assertRaises(ValueError):
            ContinuousBatchScheduler([], slot_capacity=0)

    def test_heavy_tailed_multi_wave_refill_preserves_order_and_reduces_steps(self):
        # 8 requests, slot capacity 2: 6 short (len 4) + 2 long (len 20).
        # Static-padded waves of 2 (each padded to max=20): 4 waves * 19 = 76 decode steps.
        # Continuous batching fills short slots continuously while long ones run!
        budgets = [20, 4, 4, 4, 20, 4, 4, 4]
        prompts = [[10 + i] * (8 + i) for i in range(len(budgets))]
        reqs = build_rollout_requests(prompts, budgets, seed_base=100, request_id_offset=10)
        sched = ContinuousBatchScheduler(reqs, slot_capacity=2)

        prefill_rounds, decode_steps = _simulate_distributed_lockstep(
            [sched], lambda req, step: 1000 + req.request_id * 100 + step
        )
        completed, metrics = sched.finalize()

        self.assertEqual(prefill_rounds, 8)
        self.assertEqual([c.request_id for c in completed], [10 + i for i in range(8)])
        self.assertEqual([c.response_len for c in completed], budgets)
        self.assertEqual([c.prompt_len for c in completed], [8 + i for i in range(8)])
        for req, comp in zip(reqs, completed):
            expected_gen = [1000 + req.request_id * 100 + k for k in range(req.max_new_tokens)]
            self.assertEqual(comp.tokens, list(req.prompt) + expected_gen)
            self.assertEqual(len(comp.sampler_logprobs), req.max_new_tokens)
            self.assertEqual(comp.stop_reason, "max_tokens")

        # Continuous batching executes far fewer decode steps than static-padded 76 steps.
        self.assertLess(decode_steps, 40)
        self.assertEqual(metrics.total_generated_tokens, sum(budgets))
        self.assertEqual(metrics.prefill_calls, 8)
        self.assertEqual(metrics.idle_prefill_calls, 0)
        self.assertGreater(metrics.slot_utilization, 0.70)
        self.assertEqual(metrics.min_response_len, 4)
        self.assertEqual(metrics.max_response_len, 20)
        self.assertAlmostEqual(metrics.mean_response_len, sum(budgets) / len(budgets))

    def test_eos_early_stop_and_token0_immediate_refill(self):
        EOS = 2
        reqs = [
            RolloutRequest(request_id=0, prompt=(1, 2, 3), max_new_tokens=10, seed=1, eos_token_ids=frozenset({EOS})),
            RolloutRequest(request_id=1, prompt=(4, 5), max_new_tokens=1, seed=2),
            RolloutRequest(request_id=2, prompt=(6, 7, 8, 9), max_new_tokens=6, seed=3, eos_token_ids=frozenset({EOS})),
            RolloutRequest(request_id=3, prompt=(10,), max_new_tokens=4, seed=4, eos_token_ids=frozenset({EOS})),
        ]
        sched = ContinuousBatchScheduler(reqs, slot_capacity=2)

        def _stream(req: RolloutRequest, step: int) -> int:
            # req 0 hits EOS on token 0 (prefill!); req 2 hits EOS at step 2 (len 3); req 3 never hits EOS
            if req.request_id == 0 and step == 0:
                return EOS
            if req.request_id == 2 and step == 2:
                return EOS
            return 50 + step

        _simulate_distributed_lockstep([sched], _stream)
        completed, metrics = sched.finalize()

        self.assertEqual([c.request_id for c in completed], [0, 1, 2, 3])
        self.assertEqual([c.response_len for c in completed], [1, 1, 3, 4])
        self.assertEqual([c.stop_reason for c in completed], ["eos", "max_tokens", "eos", "max_tokens"])
        self.assertEqual(metrics.eos_stops, 2)
        self.assertEqual(metrics.max_token_stops, 2)
        self.assertEqual(metrics.prefill_calls, 4)
        self.assertEqual(metrics.total_generated_tokens, 9)

    def test_ep4_lockstep_skewed_ranks_and_idle_rounds(self):
        # 4 ranks with deliberately unequal queues, budgets, and EOS hits -> zero deadlock!
        EOS = 999
        rank_reqs = [
            # Rank 0: 5 short requests, 1 hits EOS on token 0
            [
                RolloutRequest(0, (1, 2), 3, 1, frozenset({EOS})),
                RolloutRequest(1, (1, 2, 3), 2, 2, frozenset({EOS})),
                RolloutRequest(2, (1, 2), 4, 3),
                RolloutRequest(3, (1, 2, 3, 4), 2, 4),
                RolloutRequest(4, (1,), 3, 5),
            ],
            # Rank 1: 2 very long requests
            [
                RolloutRequest(10, (5, 6), 15, 10),
                RolloutRequest(11, (5, 6, 7), 12, 11),
            ],
            # Rank 2: 1 single-token request only (becomes idle immediately after prefill)
            [
                RolloutRequest(20, (8, 9), 1, 20),
            ],
            # Rank 3: 4 mixed requests
            [
                RolloutRequest(30, (11, 12), 5, 30, frozenset({EOS})),
                RolloutRequest(31, (11, 12), 6, 31),
                RolloutRequest(32, (11, 12), 7, 32),
                RolloutRequest(33, (11, 12), 3, 33),
            ],
        ]
        schedulers = [ContinuousBatchScheduler(r, slot_capacity=2) for r in rank_reqs]

        def _stream(req: RolloutRequest, step: int) -> int:
            if req.request_id == 0 and step == 0:
                return EOS
            if req.request_id == 30 and step == 1:
                return EOS
            return 100 + step

        prefill_rounds, decode_steps = _simulate_distributed_lockstep(schedulers, _stream)

        # Every rank executes the EXACT same number of decode steps (lockstep EP4 invariant).
        for r, sched in enumerate(schedulers):
            comp, m = sched.finalize()
            self.assertEqual(m.decode_steps, decode_steps)
            self.assertEqual(m.prefill_calls + m.idle_prefill_calls, prefill_rounds)
            self.assertEqual(len(comp), len(rank_reqs[r]))
            self.assertEqual([c.request_id for c in comp], [req.request_id for req in rank_reqs[r]])

        # Rank 2 finished on prefill token 0 and spent all decode steps idle without deadlocking.
        comp2, m2 = schedulers[2].finalize()
        self.assertEqual(comp2[0].response_len, 1)
        self.assertEqual(m2.active_slot_steps, 0)
        self.assertGreater(m2.idle_prefill_calls, 0)


class TestVariableLengthTrainingAndE2EHelpers(unittest.TestCase):
    def test_make_multi_batch_and_run_train_step_variable_resp_lengths(self):
        from megatron_kl0.training.step import make_multi_batch, run_train_step

        fake_torch = types.ModuleType("torch")
        fake_torch.int = "int32"
        fake_torch.ones = lambda n, device=None, dtype=None: ("ones", n)
        fake_torch.full = lambda shape, val, device=None: ("full", shape, val)
        fake_torch.cuda = types.SimpleNamespace(synchronize=lambda: None, max_memory_allocated=lambda: 2**31)

        captured_batches = []

        class _FakeModel:
            def train(self):
                pass

        def _fake_train_one_step(args, step_idx, zero, iters, models, opt, sched, b_local, b_global):
            captured_batches.append(iters[0])
            ctx.dsa_bwd_calls.append(256)
            return {"pg_loss": 0.25}, 0.75

        ctx = RuntimeContext(
            rank=0,
            local_rank=0,
            world_size=4,
            run_dir=Path("/tmp/megatron_kl0_varlen_train"),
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
            bm = make_multi_batch([[1, 2, 3, 4], [5, 6, 7, 8, 9, 10]], [2, 4], rank=0)
            self.assertEqual(bm["total_lengths"], [4, 6])
            self.assertEqual(bm["response_lengths"], [2, 4])
            self.assertEqual(bm["loss_masks"], [("ones", 2), ("ones", 4)])
            self.assertEqual(bm["rollout_mask_sums"], [2, 4])

            with self.assertRaises(ValueError):
                make_multi_batch([[1, 2], [3, 4]], [1], rank=0)

            res = run_train_step(ctx, 5, [[1, 2, 3], [4, 5, 6, 7, 8]], [1, 3], b_global=8)
            self.assertEqual(res.grad_norm, 0.75)
            self.assertEqual(captured_batches[0][0]["response_lengths"], [1, 3])
            self.assertEqual(captured_batches[0][1], [[0], [1]])

            # Single sequence with 1-element sequence resp_len
            res_single = run_train_step(ctx, 6, [[1, 2, 3, 4]], [2], b_global=4)
            self.assertEqual(res_single.grad_norm, 0.75)
            self.assertEqual(captured_batches[1][0]["response_lengths"], [2])

    def test_e2e_cli_parsers(self):
        self.assertIsNone(parse_int_list(None, name="PROMPT_LENS"))
        self.assertIsNone(parse_int_list("   ", name="PROMPT_LENS"))
        self.assertEqual(parse_int_list("64, 128, 512", name="RESP_BUDGETS"), [64, 128, 512])
        with self.assertRaises(ValueError):
            parse_int_list("64,0", name="RESP_BUDGETS")

        self.assertEqual(parse_eos_ids(None), [])
        self.assertEqual(parse_eos_ids("2, 151329"), [2, 151329])
        self.assertEqual(parse_eos_ids("auto", tokenizer=types.SimpleNamespace(eos_token_id=151329)), [151329])
        self.assertEqual(
            parse_eos_ids("auto", tokenizer=types.SimpleNamespace(eos_token_id=[2, 151329])), [2, 151329]
        )
        with self.assertRaises(ValueError):
            parse_eos_ids("-1")

    def test_build_rollout_requests(self):
        reqs = build_rollout_requests([[1, 2], [3, 4, 5]], [8, 16], seed_base=50, eos_token_ids=[2])
        self.assertEqual(len(reqs), 2)
        self.assertEqual(reqs[0].prompt, (1, 2))
        self.assertEqual(reqs[0].max_new_tokens, 8)
        self.assertEqual(reqs[0].seed, 50)
        self.assertEqual(reqs[0].eos_token_ids, frozenset({2}))
        self.assertEqual(reqs[1].request_id, 1)
        self.assertEqual(reqs[1].max_new_tokens, 16)
        with self.assertRaises(ValueError):
            build_rollout_requests([[1, 2], [3, 4]], [8], seed_base=50)


if __name__ == "__main__":
    unittest.main()
