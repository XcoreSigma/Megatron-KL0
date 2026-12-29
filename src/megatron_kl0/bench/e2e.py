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
import os
from pathlib import Path
import statistics

from megatron_kl0.audit.kl0 import (
    TrainingAuditObserver,
    compare_logprobs,
    merge_kl0_rep_stats,
    reduce_kl0_stats,
)
from megatron_kl0.config import KL0Config, VALID_ROLLOUT_BACKENDS, normalize_rollout_backend, parse_bool_env
from megatron_kl0.installer import install_dsa_backward, install_kl0
from megatron_kl0.integrations.slime import get_slime_loss_module
from megatron_kl0.rollout.backends import get_sample_logprob_fn, run_rollout
from megatron_kl0.training.prompts import build_prompt_pool
from megatron_kl0.training.runtime import attach_dsa_bwd_observer, init_runtime
from megatron_kl0.training.step import make_single_batch, run_train_step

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


def main():
    import torch
    import torch.distributed as dist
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
    a, m = ctx.args, ctx.model
    rank = ctx.rank
    world_size = ctx.world_size
    assert a.tensor_model_parallel_size == 1 and a.rollout_temperature == 1

    if backend != "native_train":
        report = install_kl0(m, cfg, kda_cache_dir=ctx.run_dir / f"kda{rank}")
        installed_info = dict(report)
        sample_calc_lp = get_sample_logprob_fn(cfg, native=False)
    else:
        install_dsa_backward(cfg)
        installed_info = {"mode": "native_train", "dsa_backward": cfg.dsa_backward}
        sample_calc_lp = get_sample_logprob_fn(cfg, native=True)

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

    def make_batch(tokens, count):
        return make_single_batch(tokens, count, rank=rank)

    check_kl0 = parse_bool_env("CHECK_KL0", True)
    strict_kl0 = parse_bool_env("STRICT_KL0", True)

    results = []
    step_counter = 0

    with TrainingAuditObserver(get_slime_loss_module(), capturing=False) as observer:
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

                seed_base = (9000 if backend == "native_train" else 4242) + step_counter * 16 + rank
                rollout_res = run_rollout(
                    ctx,
                    cfg,
                    backend,
                    prompts_local,
                    resp_len,
                    seed_base,
                    sample_calc_lp=sample_calc_lp,
                    make_batch_fn=make_batch,
                )

                dist.barrier()
                torch.cuda.synchronize()
                observer.reset()
                do_check = check_kl0 and (backend != "native_train") and (rep in (0, 1))
                observer.set_capturing(do_check)
                try:
                    train_res = run_train_step(
                        ctx,
                        step_counter,
                        rollout_res.seqs,
                        resp_len,
                        b_global=b_global,
                    )
                finally:
                    observer.set_capturing(False)

                vec = torch.tensor(
                    [
                        rollout_res.rollout_ms,
                        rollout_res.prefill_ms,
                        rollout_res.decode_ms,
                        train_res.train_ms,
                        train_res.peak_gib,
                    ],
                    dtype=torch.float64,
                    device="cuda",
                )
                dist.all_reduce(vec, op=dist.ReduceOp.MAX)
                r_max, pre_max, dec_max, t_max, pk_max = vec.tolist()

                if do_check:
                    s_cat = torch.cat(rollout_res.sampler_logprobs)
                    t_cat = torch.cat(observer.logprobs)
                    assert s_cat.shape == t_cat.shape == (b_local * resp_len,)
                    local_stats = compare_logprobs(s_cat, t_cat)
                    reduced = reduce_kl0_stats(local_stats)
                    kl0_stats = merge_kl0_rep_stats(kl0_stats, reduced, rep)
                    if strict_kl0:
                        assert reduced["bit_diffs"] == 0, (
                            f"Strict KL0 check failed on backend={backend} R={resp_len} B={b_global} "
                            f"rep={rep}: bit_diffs={reduced['bit_diffs']} max_abs={reduced['max_abs_lp_diff']}"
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
