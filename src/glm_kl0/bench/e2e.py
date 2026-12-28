"""Public end-to-end Megatron KL0 rollout + training benchmark and strict-KL0 verifier.

Supports four execution backends via ``ROLLOUT_BACKEND`` (or ``KL0Config.rollout_backend``):
  - ``piecewise_graph`` (default, P2-b): piecewise CUDA-graph batched decode + batched V2 cache
  - ``batched_eager`` (P2-a / batched): eager batched dual-cache decode (``BatchedDualRolloutV2``
    when P2 Triton ops are enabled, otherwise legacy ``BatchedDualRollout``)
  - ``seq``: single-sequence dual-cache rollout (``CompactDSA`` + ``KdaRollout``)
  - ``native_train``: Megatron training-only baseline without KL0 rollout patches

When ``CHECK_KL0=1`` (default), verifies bit-exact sampler vs trainer logprobs on BOTH:
  - ``rep == 0`` (warmup / CUDA-graph capture pass)
  - ``rep == 1`` (first timed replay pass AFTER ``optimizer.step()`` updates weights)
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import statistics
import time

from glm_kl0 import KL0Config, install_kl0, parse_bool_env
from glm_kl0.config import VALID_ROLLOUT_BACKENDS, normalize_rollout_backend
from glm_kl0.runtime.dist_setup import attach_dsa_bwd_observer, init_runtime

VALID_E2E_BACKENDS = VALID_ROLLOUT_BACKENDS


def parse_cases(spec: str) -> list[tuple[int, int]]:
    """Parse ``'R:B,R:B,...'`` benchmark sweep specification."""
    cases: list[tuple[int, int]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid case spec {item!r}; expected 'response_len:b_global'")
        resp_len, b_global = int(parts[0]), int(parts[1])
        if resp_len <= 0 or b_global <= 0:
            raise ValueError(f"Case dimensions must be positive, got {(resp_len, b_global)}")
        cases.append((resp_len, b_global))
    if not cases:
        raise ValueError("CASES must contain at least one 'response_len:b_global' entry")
    return cases


def resolve_backend(cfg: KL0Config) -> str:
    """Resolve active E2E backend from ``ROLLOUT_BACKEND`` / ``E2E_MODE`` / ``KL0Config``."""
    raw = (os.getenv("ROLLOUT_BACKEND") or os.getenv("E2E_MODE") or cfg.rollout_backend).strip()
    backend = normalize_rollout_backend(raw, piecewise_graph_decode=cfg.piecewise_graph_decode)
    if backend not in VALID_E2E_BACKENDS:
        raise ValueError(f"Unsupported E2E backend {raw!r}; expected one of {VALID_E2E_BACKENDS}")
    if backend == "piecewise_graph" and not (cfg.fast_mhc and cfg.fast_dsa):
        raise ValueError("rollout_backend='piecewise_graph' requires fast_mhc=True and fast_dsa=True (P2 preset)")
    return backend


def build_prompt_pool(raw_lines, encode_fn, prompt_len: int, min_prompts: int = 512) -> list[list[int]]:
    """Build ``min_prompts`` fixed-length prompts from JSONL lines with non-empty validation."""
    if prompt_len <= 0:
        raise ValueError(f"PROMPT_LEN must be positive, got {prompt_len}")
    if min_prompts <= 0:
        raise ValueError(f"min_prompts must be positive, got {min_prompts}")

    target_seed_tokens = max(70, min_prompts) * prompt_len
    pool: list[int] = []
    for line in raw_lines:
        if not line.strip():
            continue
        obj = json.loads(line)
        pool.extend(encode_fn(obj["prompt"][0]["content"]))
        if len(pool) >= target_seed_tokens:
            break
    if not pool:
        raise ValueError("prompt_data yielded zero tokens; cannot construct E2E prompts")

    needed_tokens = (min_prompts + 8) * prompt_len
    while len(pool) < needed_tokens:
        pool.extend(pool[: min(len(pool), 64 * prompt_len)])
    return [pool[i * prompt_len : (i + 1) * prompt_len] for i in range(min_prompts)]


def main():
    import torch
    import torch.distributed as dist
    from megatron.core import mpu
    from slime.backends.megatron_utils import loss as loss_module
    from slime.utils.ppo_utils import calculate_log_probs_and_entropy as slime_calc_lp
    from transformers import AutoTokenizer

    cfg = KL0Config.from_env()
    backend = resolve_backend(cfg)
    cases = parse_cases(os.getenv("CASES", "16:4,512:4,512:64"))
    repeats = int(os.getenv("REPEATS", "1"))
    if repeats < 1:
        raise ValueError(f"REPEATS must be >= 1, got {repeats}")
    prompt_len = int(os.getenv("PROMPT_LEN", "2048"))
    if prompt_len <= 0:
        raise ValueError(f"PROMPT_LEN must be positive, got {prompt_len}")

    mem_fraction = cfg.mem_fraction if cfg.mem_fraction is not None else 0.80
    ctx = init_runtime(
        dsa_backend=cfg.dsa_backward,
        mem_fraction=mem_fraction,
        install_dsa_bwd=False,
        require_deterministic=(backend != "native_train"),
    )
    a, m, opt, sched, models, sm = ctx.args, ctx.model, ctx.optimizer, ctx.scheduler, ctx.models, ctx.sm
    rank = ctx.rank
    world_size = ctx.world_size
    assert a.tensor_model_parallel_size == 1 and a.rollout_temperature == 1

    if backend != "native_train":
        report = install_kl0(m, cfg, kda_cache_dir=ctx.run_dir / f"kda{rank}")
        installed_info = dict(report)
        if cfg.triton_det_logprob:
            from glm_kl0.determinism.det_logprob import calculate_log_probs_and_entropy as sample_calc_lp
        else:
            sample_calc_lp = slime_calc_lp
    else:
        if cfg.dsa_backward != "atomic":
            from slime_plugins.models.glm5.ops import sparse_mla

            if cfg.dsa_backward == "persistent":
                from glm_kl0.ops.persistent_dsa import persistent

                sparse_mla.sparse_mla_bwd = persistent
            else:
                from glm_kl0.ops.blocked_dsa import blocked

                sparse_mla.sparse_mla_bwd = blocked
        installed_info = {"mode": "native_train", "dsa_backward": cfg.dsa_backward}
        sample_calc_lp = slime_calc_lp

    attach_dsa_bwd_observer(ctx)

    tok = AutoTokenizer.from_pretrained(a.hf_checkpoint, trust_remote_code=True)
    raw_lines = Path(a.prompt_data).read_text().splitlines()
    min_prompts = max(512, max(b for _, b in cases))
    all_prompts = build_prompt_pool(
        raw_lines,
        lambda text: tok.encode(text, add_special_tokens=False),
        prompt_len,
        min_prompts=min_prompts,
    )

    fixed_adv = [-0.866024, 0.866024, 0.866024, -0.866024]

    def make_single_batch(tokens: torch.Tensor, count: int):
        adv_val = fixed_adv[rank % len(fixed_adv)]
        return dict(
            tokens=[tokens],
            total_lengths=[len(tokens)],
            response_lengths=[count],
            loss_masks=[torch.ones(count, device="cuda", dtype=torch.int)],
            advantages=[torch.full((count,), adv_val, device="cuda")],
            rollout_mask_sums=[count],
        )

    def make_multi_batch(token_list: list[torch.Tensor], count: int):
        adv_val = fixed_adv[rank % len(fixed_adv)]
        return dict(
            tokens=token_list,
            total_lengths=[int(t.numel()) for t in token_list],
            response_lengths=[count for _ in token_list],
            loss_masks=[torch.ones(count, device="cuda", dtype=torch.int) for _ in token_list],
            advantages=[torch.full((count,), adv_val, device="cuda") for _ in token_list],
            rollout_mask_sums=[count for _ in token_list],
        )

    orig_get_lp = loss_module.get_log_probs_and_entropy
    captured_train_lps: list[torch.Tensor] = []
    capturing = False

    def observing_get_lp(logits, **kw):
        out = orig_get_lp(logits, **kw)
        if capturing:
            for lp_t in out[1]["log_probs"]:
                captured_train_lps.append(lp_t.detach().float().clone().flatten())
        return out

    loss_module.get_log_probs_and_entropy = observing_get_lp

    @torch.no_grad()
    def rollout_batched(prompts_local: list[list[int]], resp_len: int, seed_base: int):
        use_graph = backend == "piecewise_graph"
        use_v2 = use_graph or (cfg.fast_mhc and cfg.fast_dsa)
        B = len(prompts_local)
        m.eval()
        tp_group = mpu.get_tensor_model_parallel_group()
        gen = torch.Generator(device="cuda").manual_seed(seed_base)

        seqs = [torch.tensor(p, dtype=torch.long, device="cuda") for p in prompts_local]
        first_toks = []
        logps = [[] for _ in range(B)]

        max_len = max(len(p) for p in prompts_local) + resp_len + cfg.cache_tile
        graph_dec = None
        if use_graph:
            from glm_kl0.cache.graph_decode import get_graph_decoder

            graph_dec = get_graph_decoder(
                m,
                batch_size=B,
                tile=cfg.cache_tile,
                max_seq_len=max_len,
                mask_dummy=cfg.moe_mask_dummy,
            )
            rollout_ctx = graph_dec.rollout_context()
        elif use_v2:
            from glm_kl0.cache.batched_cache_v2 import BatchedDualRolloutV2

            rollout_ctx = BatchedDualRolloutV2(
                m,
                batch_size=B,
                tile=cfg.cache_tile,
                max_seq_len=max_len,
                mask_dummy=cfg.moe_mask_dummy,
            )
        else:
            from glm_kl0.cache.batched_cache import BatchedDualRollout

            rollout_ctx = BatchedDualRollout(m, batch_size=B, tile=cfg.cache_tile)

        with rollout_ctx as cache:
            t_pre0 = time.perf_counter()
            for b in range(B):
                cache.set_prefill(b)
                raw = make_single_batch(seqs[b], 1)
                data = sm.get_batch(
                    ctx.data_iterator_cls(raw, [[0]]),
                    ["tokens", "total_lengths", "response_lengths", "loss_masks", "multimodal_train_inputs"],
                    a.data_pad_size_multiplier,
                    a.allgather_cp,
                )
                logits = m(
                    input_ids=data["tokens"],
                    position_ids=None,
                    attention_mask=None,
                    labels=None,
                    packed_seq_params=data["packed_seq_params"],
                    loss_mask=data["full_loss_masks"],
                )
                row = logits[0, len(seqs[b]) - 1].float().clone()
                nxt = torch.multinomial(row.softmax(0), 1, generator=gen)
                lp, _ = sample_calc_lp(row[None], nxt, tp_group, chunk_size=a.log_probs_chunk_size)
                first_toks.append(nxt[0])
                logps[b].append(lp.reshape(()))
            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

            cur_toks = torch.stack(first_toks)
            gen_cols = [cur_toks]

            if use_v2 and not use_graph:
                raw_dec = make_single_batch(cur_toks, 0)
                static_dec = sm.get_batch(
                    ctx.data_iterator_cls(raw_dec, [[0]]),
                    ["tokens", "total_lengths", "response_lengths", "loss_masks", "multimodal_train_inputs"],
                    a.data_pad_size_multiplier,
                    a.allgather_cp,
                )
                dec_tokens = static_dec["tokens"]
                dec_psp = static_dec["packed_seq_params"]
                dec_mask = static_dec["full_loss_masks"]

            cache.set_decode()
            t_dec0 = time.perf_counter()
            for _ in range(resp_len - 1):
                if use_graph:
                    logits = graph_dec.step(cur_toks)
                elif use_v2:
                    dec_tokens[0, :B].copy_(cur_toks)
                    logits = m(
                        input_ids=dec_tokens,
                        position_ids=None,
                        attention_mask=None,
                        labels=None,
                        packed_seq_params=dec_psp,
                        loss_mask=dec_mask,
                    )
                else:
                    raw = make_single_batch(cur_toks, 0)
                    data = sm.get_batch(
                        ctx.data_iterator_cls(raw, [[0]]),
                        ["tokens", "total_lengths", "response_lengths", "loss_masks", "multimodal_train_inputs"],
                        a.data_pad_size_multiplier,
                        a.allgather_cp,
                    )
                    logits = m(
                        input_ids=data["tokens"],
                        position_ids=None,
                        attention_mask=None,
                        labels=None,
                        packed_seq_params=data["packed_seq_params"],
                        loss_mask=data["full_loss_masks"],
                    )
                rows = logits[0, :B].float().clone()
                nxt = torch.multinomial(rows.softmax(-1), 1, generator=gen).reshape(B)
                lp, _ = sample_calc_lp(rows, nxt, tp_group, chunk_size=a.log_probs_chunk_size)
                lp_flat = lp.reshape(B)
                for b in range(B):
                    logps[b].append(lp_flat[b])
                cur_toks = nxt
                gen_cols.append(cur_toks)
            torch.cuda.synchronize()
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0

        gen_mat = torch.stack(gen_cols, dim=1)
        full_seqs = [torch.cat([seqs[b], gen_mat[b]]) for b in range(B)]
        full_lps = [torch.stack(logps[b]) for b in range(B)]
        return full_seqs, full_lps, prefill_ms, decode_ms

    @torch.no_grad()
    def rollout_sequential(prompts_local: list[list[int]], resp_len: int, seed_base: int):
        from glm_kl0.cache.compact_dsa import CompactDSA
        from glm_kl0.cache.kda_cache import KdaRollout

        m.eval()
        tp_group = mpu.get_tensor_model_parallel_group()
        full_seqs = []
        full_lps = []
        prefill_ms = 0.0
        decode_ms = 0.0
        for b, p in enumerate(prompts_local):
            gen = torch.Generator(device="cuda").manual_seed(seed_base + b)
            tokens = torch.tensor(p, dtype=torch.long, device="cuda")
            lps = []
            with CompactDSA(m, cfg.cache_tile), KdaRollout(m, cfg.cache_tile, False, True):
                for step_idx in range(resp_len):
                    compact = step_idx > 0
                    t0 = time.perf_counter()
                    raw = make_single_batch(tokens[-1:], 0) if compact else make_single_batch(tokens, 1)
                    data = sm.get_batch(
                        ctx.data_iterator_cls(raw, [[0]]),
                        ["tokens", "total_lengths", "response_lengths", "loss_masks", "multimodal_train_inputs"],
                        a.data_pad_size_multiplier,
                        a.allgather_cp,
                    )
                    logits = m(
                        input_ids=data["tokens"],
                        position_ids=None,
                        attention_mask=None,
                        labels=None,
                        packed_seq_params=data["packed_seq_params"],
                        loss_mask=data["full_loss_masks"],
                    )
                    row = logits[0, 0 if compact else len(tokens) - 1].float().clone()
                    nxt = torch.multinomial(row.softmax(0), 1, generator=gen)
                    lp, _ = sample_calc_lp(row[None], nxt, tp_group, chunk_size=a.log_probs_chunk_size)
                    torch.cuda.synchronize()
                    dt = (time.perf_counter() - t0) * 1000.0
                    if compact:
                        decode_ms += dt
                    else:
                        prefill_ms += dt
                    lps.append(lp.reshape(()))
                    tokens = torch.cat([tokens, nxt])
            full_seqs.append(tokens)
            full_lps.append(torch.stack(lps))
        return full_seqs, full_lps, prefill_ms, decode_ms

    check_kl0 = parse_bool_env("CHECK_KL0", True)
    strict_kl0 = parse_bool_env("STRICT_KL0", True)

    results = []
    step_counter = 0

    for resp_len, b_global in cases:
        assert b_global % world_size == 0, f"b_global={b_global} must be divisible by world_size={world_size}"
        b_local = b_global // world_size
        prompts_local = [all_prompts[rank + world_size * j] for j in range(b_local)]

        rollout_times = []
        prefill_times = []
        decode_times = []
        train_times = []
        peak_vrams = []
        kl0_stats = None

        for rep in range(repeats + 1):
            is_warmup = rep == 0
            dist.barrier()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            if backend == "native_train":
                gen = torch.Generator(device="cuda").manual_seed(9000 + step_counter * 16 + rank)
                seqs = [
                    torch.cat([
                        torch.tensor(p, dtype=torch.long, device="cuda"),
                        torch.randint(100, 150000, (resp_len,), device="cuda", generator=gen),
                    ])
                    for p in prompts_local
                ]
                sampler_lps = None
                r_ms = pre_ms = dec_ms = 0.0
            else:
                t_r0 = time.perf_counter()
                if backend in ("piecewise_graph", "batched_eager"):
                    seqs, sampler_lps, pre_ms, dec_ms = rollout_batched(
                        prompts_local, resp_len, 4242 + step_counter * 16 + rank
                    )
                else:
                    seqs, sampler_lps, pre_ms, dec_ms = rollout_sequential(
                        prompts_local, resp_len, 4242 + step_counter * 16 + rank
                    )
                torch.cuda.synchronize()
                r_ms = (time.perf_counter() - t_r0) * 1000.0

            m.train()
            dist.barrier()
            torch.cuda.synchronize()
            ctx.dsa_bwd_calls.clear()
            captured_train_lps.clear()
            do_check = check_kl0 and (backend != "native_train") and (rep in (0, 1))
            capturing = do_check

            t_t0 = time.perf_counter()
            batch = make_multi_batch(seqs, resp_len)
            it = ctx.data_iterator_cls(batch, [[j] for j in range(b_local)])
            _, norm = sm.train_one_step(a, step_counter, 0, [it], models, opt, sched, b_local, b_global)
            torch.cuda.synchronize()
            t_ms = (time.perf_counter() - t_t0) * 1000.0
            capturing = False
            peak_gib = torch.cuda.max_memory_allocated() / 2**30
            assert len(ctx.dsa_bwd_calls) >= 1, f"Expected >=1 DSA backward call, got {ctx.dsa_bwd_calls}"
            assert 0.0 < float(norm) < math.inf

            vec = torch.tensor([r_ms, pre_ms, dec_ms, t_ms, peak_gib], dtype=torch.float64, device="cuda")
            dist.all_reduce(vec, op=dist.ReduceOp.MAX)
            r_max, pre_max, dec_max, t_max, pk_max = vec.tolist()

            if do_check:
                s_cat = torch.cat(sampler_lps)
                t_cat = torch.cat(captured_train_lps)
                assert s_cat.shape == t_cat.shape == (b_local * resp_len,)
                diffs = int((s_cat.view(torch.int32) != t_cat.view(torch.int32)).sum().item())
                max_abs = float((s_cat - t_cat).abs().max().item())
                kv = torch.tensor([float(diffs), float(s_cat.numel()), max_abs], dtype=torch.float64, device="cuda")
                dist.all_reduce(kv[:2], op=dist.ReduceOp.SUM)
                dist.all_reduce(kv[2:], op=dist.ReduceOp.MAX)
                rep_diffs = int(kv[0].item())
                if kl0_stats is None:
                    kl0_stats = dict(
                        bit_diffs=rep_diffs,
                        total_positions=int(kv[1].item()),
                        max_abs_lp_diff=float(kv[2].item()),
                        checked_reps=[rep],
                    )
                else:
                    kl0_stats["bit_diffs"] += rep_diffs
                    kl0_stats["total_positions"] += int(kv[1].item())
                    kl0_stats["max_abs_lp_diff"] = max(kl0_stats["max_abs_lp_diff"], float(kv[2].item()))
                    kl0_stats["checked_reps"].append(rep)
                if strict_kl0:
                    assert rep_diffs == 0, (
                        f"Strict KL0 check failed on backend={backend} R={resp_len} B={b_global} "
                        f"rep={rep}: bit_diffs={rep_diffs} max_abs={kv[2].item()}"
                    )

            if not is_warmup:
                rollout_times.append(r_max)
                prefill_times.append(pre_max)
                decode_times.append(dec_max)
                train_times.append(t_max)
                peak_vrams.append(pk_max)
            step_counter += 1

        r_med = statistics.median(rollout_times)
        t_med = statistics.median(train_times)
        e2e_med = r_med + t_med
        gen_toks = b_global * resp_len
        rec = dict(
            backend=backend,
            prompt_len=prompt_len,
            response_len=resp_len,
            b_global=b_global,
            b_local=b_local,
            rollout_ms_med=r_med,
            prefill_ms_med=statistics.median(prefill_times),
            decode_ms_med=statistics.median(decode_times),
            train_ms_med=t_med,
            e2e_ms_med=e2e_med,
            peak_gib=max(peak_vrams),
            gen_tokens=gen_toks,
            rollout_tok_per_s=(gen_toks / (r_med / 1000.0)) if r_med > 0 else 0.0,
            e2e_tok_per_s=(gen_toks / (e2e_med / 1000.0)) if e2e_med > 0 else 0.0,
            kl0_check=kl0_stats,
            rollout_trials=rollout_times,
            train_trials=train_times,
        )
        results.append(rec)
        if rank == 0:
            print(
                f"GLM_KL0_E2E backend={backend} R={resp_len:4d} B={b_global:3d} "
                f"roll={r_med:8.1f}ms (pre={rec['prefill_ms_med']:6.1f} dec={rec['decode_ms_med']:7.1f}) "
                f"train={t_med:8.1f}ms e2e={e2e_med:8.1f}ms "
                f"roll_tps={rec['rollout_tok_per_s']:7.1f} e2e_tps={rec['e2e_tok_per_s']:7.1f} "
                f"peak={rec['peak_gib']:5.2f}GiB kl0={kl0_stats}",
                flush=True,
            )

    if rank == 0:
        summary = dict(
            backend=backend,
            preset=os.getenv("KL0_PRESET", "p2"),
            config=asdict(cfg),
            installed_patches=installed_info,
            cases=cases,
            repeats=repeats,
            results=results,
        )
        (ctx.run_dir / f"{backend}_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
        print("GLM_KL0_E2E_DONE", backend, flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
