"""Single-framework Megatron strict KL0 rollout + training entrypoint."""
from __future__ import annotations

import json
import os
import torch
import torch.distributed as dist

from glm_kl0 import KL0Config, install_kl0, parse_bool_env
from glm_kl0.cache.sampling import sample_step
from glm_kl0.determinism import dynamic_rows, fixed_moe
from glm_kl0.runtime.dist_setup import attach_dsa_bwd_observer, init_runtime
from glm_kl0.runtime.flex_rollout import run_flex_step
from glm_kl0.runtime.prompts import build_natural_prompts


def main():
    from megatron.core import mpu
    from slime.backends.megatron_utils import loss as loss_module
    from slime.utils.ppo_utils import calculate_log_probs_and_entropy

    cfg = KL0Config.from_env()
    ctx = init_runtime(dsa_backend=cfg.dsa_backward, mem_fraction=cfg.mem_fraction, install_dsa_bwd=False)
    a, m, opt, sched, models, sm = ctx.args, ctx.model, ctx.optimizer, ctx.scheduler, ctx.models, ctx.sm
    assert a.rollout_temperature == 1 and a.tensor_model_parallel_size == 1

    install_kl0(m, cfg, kda_cache_dir=ctx.run_dir / f"kda{ctx.rank}")
    attach_dsa_bwd_observer(ctx)

    n = int(os.getenv("N", "16"))
    steps = int(os.getenv("STEPS", "4"))
    audit = parse_bool_env("AUDIT", False)
    row_stats = parse_bool_env("ROW_STATS", False)
    online_grpo_mode = parse_bool_env("ONLINE_GRPO", False)
    checkpoint_mode = parse_bool_env("CHECKPOINT", False) or bool(os.getenv("RESUME", "").strip())
    checkpoint_step = int(os.getenv("CHECKPOINT_STEP", str(steps)))
    tok = ctx.get_tokenizer()
    grpo_groups = None
    prompts = None
    if online_grpo_mode:
        from glm_kl0.runtime.online_grpo import prepare_groups

        grpo_groups = prepare_groups(
            tok,
            steps,
            prompt_len=int(os.getenv("PROMPT_LIMIT", "2051") or "2051"),
            data_path=a.prompt_data,
        )
    elif parse_bool_env("NATURAL", False):
        prompts = build_natural_prompts(tok, ctx.rank, steps, ctx.save, world_size=ctx.world_size)
    else:
        prompts = [tok.tokenize(json.loads(s)["prompt"][0]["content"])[:80] for s in open(a.prompt_data)]
        raw_limit = os.getenv("PROMPT_LIMIT", "").strip()
        if raw_limit and int(raw_limit) > 0:
            length = int(raw_limit)
            assert 0 < length <= a.seq_length - n
            prompts = [(p * ((length + len(p) - 1) // len(p)))[:length] for p in prompts]

    start_step = 0
    if checkpoint_mode:
        from glm_kl0.runtime.checkpoint import restore_checkpoint

        start_step = restore_checkpoint(ctx)

    initial = ctx.snapshot(m.named_parameters())
    ctx.save("initial", initial)
    print("WEIGHTS_VERIFIED", ctx.rank, flush=True)

    fixed_adv = [-0.866024, 0.866024, 0.866024, -0.866024]

    def make_batch(tokens, count):
        adv_val = fixed_adv[ctx.rank % len(fixed_adv)]
        return dict(
            tokens=[tokens],
            total_lengths=[len(tokens)],
            response_lengths=[count],
            loss_masks=[torch.ones(count, device="cuda", dtype=torch.int)],
            advantages=[torch.full((count,), adv_val, device="cuda")],
            rollout_mask_sums=[count],
        )

    if cfg.triton_det_logprob:
        from glm_kl0.determinism.det_logprob import calculate_log_probs_and_entropy as sample_calc_lp
    else:
        sample_calc_lp = calculate_log_probs_and_entropy

    @torch.no_grad()
    def sample(prompt, seed, marks=None, forced=None, count=None):
        m.eval()
        tokens = torch.tensor(prompt, dtype=torch.long, device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(seed)
        rows = []
        logp = []
        if marks:
            marks[0].record()
        total_gen = n if count is None else count
        for step_idx in range(total_gen):
            compact = cfg.compact_decode and len(tokens) > len(prompt)
            raw = make_batch(tokens[-1:], 0) if compact else make_batch(tokens, 1)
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
            if not marks:
                assert row.isfinite().all() and row.std() > 0
            new = forced[step_idx : step_idx + 1] if forced is not None else torch.multinomial(row.softmax(0), 1, generator=gen)
            value, _ = sample_calc_lp(
                row[None].clone(),
                new,
                mpu.get_tensor_model_parallel_group(),
                chunk_size=a.log_probs_chunk_size,
            )
            logp.append(value.reshape(()) if marks else value.item())
            if not marks:
                rows.append(row)
            tokens = torch.cat([tokens, new])
            if marks:
                marks[step_idx + 1].record()
        if marks:
            return tokens, torch.stack(logp), None
        return tokens, torch.tensor(logp, device="cuda"), torch.stack(rows)

    if parse_bool_env("MATCH_ROWS", False):
        dynamic_rows.install(m)
        raw_sample = sample

        def sample(prompt, seed, marks=None, forced=None, count=None):
            with dynamic_rows.request(len(prompt) + (count if count is not None else n)):
                return raw_sample(prompt, seed, marks, forced, count)

    captured = {}
    if audit:
        orig_step = opt.step

        def before_update(*args, **kw):
            captured["grad"] = ctx.snapshot((k, p.main_grad) for k, p in m.named_parameters() if p.requires_grad)
            return orig_step(*args, **kw)

        opt.step = before_update
        orig_lp = loss_module.get_log_probs_and_entropy

        def observe_lp(logits, **kw):
            from glm_kl0.determinism import resp_logprob, sparse_output

            end = kw["total_lengths"][0] - 1
            count = kw["response_lengths"][0]
            layout = sparse_output.get_active_layout(logits.size(1)) if cfg.sparse_output_layer else None
            row_slice = resp_logprob.extract_rows(logits[0], end - count, end, layout)
            captured.setdefault("rows", []).append(row_slice.detach().float().clone())
            out = orig_lp(logits, **kw)
            captured.setdefault("logp", []).append(out[1]["log_probs"][0].detach().float().clone().flatten())
            return out

        loss_module.get_log_probs_and_entropy = observe_lp

    def train_and_verify(i, tokens, sampled, rows, advantage=None):
        resp_len = len(sampled)
        m.train()
        ctx.dsa_bwd_calls.clear()
        captured.clear()
        batch = make_batch(tokens, resp_len)
        if advantage is not None:
            batch["advantages"][0].fill_(advantage)
        iterator = ctx.data_iterator_cls(batch, [[0]])
        loss, norm = sm.train_one_step(a, i, 0, [iterator], models, opt, sched, 1, ctx.world_size)
        assert len(ctx.dsa_bwd_calls) >= 1 and norm > 0
        result = dict(
            tokens=tokens.tolist(),
            sampler=sampled.tolist(),
            grad_norm=float(norm),
            backward_calls=len(ctx.dsa_bwd_calls),
            padded_lengths=ctx.dsa_bwd_calls.copy(),
        )
        if audit:
            train_lp = torch.cat(captured["logp"])
            assert train_lp.shape == sampled.shape == (resp_len,)
            delta = train_lp - sampled
            result.update(
                trainer=train_lp.tolist(),
                different=int((train_lp.view(torch.int32) != sampled.view(torch.int32)).sum()),
                max_abs=delta.abs().max().item(),
                mean_abs=delta.abs().mean().item(),
            )
            if rows is not None:
                ref = torch.cat(captured["rows"])
                assert ref.shape == rows.shape
                lp = rows.double().log_softmax(-1)
                lq = ref.double().log_softmax(-1)
                result.update(
                    logit_mismatches=int((ref.view(torch.int32) != rows.view(torch.int32)).sum()),
                    max_logit_diff=(ref - rows).abs().max().item(),
                    kl_per_position=(lp.exp() * (lp - lq)).sum(-1).tolist(),
                )
            assert torch.isfinite(train_lp).all() and torch.isfinite(sampled).all()
            result["audit"] = dict(
                grad=captured["grad"],
                updated=ctx.snapshot(m.named_parameters()),
                adam=ctx.optimizer_state(),
                loss={k: float(v) for k, v in loss.items()},
            )
        ctx.save(f"kl{i}", result)
        if row_stats:
            ctx.save(f"rows{i}", fixed_moe.stats)
            fixed_moe.stats.clear()
        print("KL_TEST", ctx.rank, i, {k: v for k, v in result.items() if not isinstance(v, (list, dict))}, flush=True)

    if parse_bool_env("BENCH", False):
        from glm_kl0.bench.timing import run_profile

        run_profile(ctx, sample, make_batch, prompts[:steps], n)
    elif online_grpo_mode:
        from glm_kl0.runtime.online_grpo import draw_group

        for i in range(start_step, steps):
            got, adv = draw_group(ctx, i, grpo_groups, tok, sample, n)
            train_and_verify(i, *got, advantage=adv)
            if checkpoint_mode and (i + 1) == checkpoint_step:
                from glm_kl0.runtime.checkpoint import commit_checkpoint

                commit_checkpoint(ctx, i + 1)
    elif parse_bool_env("FLEX", False):
        for i in range(start_step, steps):
            got = run_flex_step(ctx, i, prompts[i], sample, make_batch)
            train_and_verify(i, *got)
            if checkpoint_mode and (i + 1) == checkpoint_step:
                from glm_kl0.runtime.checkpoint import commit_checkpoint

                commit_checkpoint(ctx, i + 1)
    else:
        for i in range(start_step, steps):
            got = sample_step(
                m,
                sample,
                prompts[i],
                4242 + ctx.rank + ctx.world_size * i,
                n,
                ctx.save,
                i,
                sm=sm,
                data_iterator_cls=ctx.data_iterator_cls,
                args=a,
            )
            train_and_verify(i, *got)
            if checkpoint_mode and (i + 1) == checkpoint_step:
                from glm_kl0.runtime.checkpoint import commit_checkpoint

                commit_checkpoint(ctx, i + 1)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
