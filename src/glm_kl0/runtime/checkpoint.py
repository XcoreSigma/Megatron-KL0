"""Synchronous Megatron torch_dist checkpoints with full RNG and optimizer verification."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random

from glm_kl0.runtime.dist_setup import RuntimeContext


def configure_checkpointing(ctx: RuntimeContext) -> None:
    a = ctx.args
    a.finetune = False
    a.no_load_rng = a.no_load_optim = a.no_save_rng = a.no_save_optim = False
    a.use_checkpoint_opt_param_scheduler = True
    a.override_opt_param_scheduler = False
    assert not a.async_save and a.ckpt_format == "torch_dist" and a.use_distributed_optimizer


def capture_state(ctx: RuntimeContext, step: int) -> dict:
    import numpy as np
    import torch
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    return dict(
        step=step,
        cursor=step * 2,
        consumed=ctx.args.consumed_train_samples,
        model=ctx.snapshot(ctx.model.named_parameters()),
        optim=ctx.optimizer_state(),
        schedule=ctx.scheduler.state_dict(),
        cpu=ctx.digest(torch.get_rng_state()),
        cuda=ctx.digest(torch.cuda.get_rng_state()),
        tracker=ctx.snapshot(get_cuda_rng_tracker().get_states().items()),
        python=hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
        numpy=hashlib.sha256(
            np.random.get_state()[1].tobytes() + repr(np.random.get_state()[2:]).encode()
        ).hexdigest(),
    )


def restore_checkpoint(ctx: RuntimeContext) -> int:
    configure_checkpointing(ctx)
    path = os.getenv("RESUME")
    if not path:
        return 0
    folder = Path(path).resolve()
    manifest = json.loads((folder / "complete.json").read_text())
    assert manifest["steps"] == int(os.environ["STEPS"]) and manifest["world"] == ctx.world_size
    ctx.args.load = str(folder / "checkpoint")
    step, _ = ctx.sm.load_checkpoint(ctx.models, ctx.optimizer, ctx.scheduler, {})
    assert step == manifest["next_step"]
    got = capture_state(ctx, step)
    ctx.save("restored", got)
    wanted = json.loads((folder / f"{ctx.rank}-saved.json").read_text())
    bad = [k for k, v in got.items() if v != wanted[k]]
    print("RESTORE_DIFF", ctx.rank, step, bad, flush=True)
    assert not bad, bad
    return step


def commit_checkpoint(ctx: RuntimeContext, step: int) -> None:
    import torch.distributed as dist

    a = ctx.args
    a.save = str(ctx.run_dir / "checkpoint")
    a.iteration = step
    a.consumed_train_samples = step * a.global_batch_size
    assert ctx.scheduler.num_steps == a.consumed_train_samples
    ctx.save("saved", capture_state(ctx, step))
    dist.barrier()
    ctx.sm.save(step, ctx.models, ctx.optimizer, ctx.scheduler)
    dist.barrier()
    if ctx.rank == 0:
        assert int((ctx.run_dir / "checkpoint/latest_checkpointed_iteration.txt").read_text()) == step
        (ctx.run_dir / "complete.tmp").write_text(
            json.dumps(dict(next_step=step, world=ctx.world_size, steps=int(os.environ["STEPS"])))
        )
        (ctx.run_dir / "complete.tmp").rename(ctx.run_dir / "complete.json")
    dist.barrier()
    print("COMMITTED", ctx.rank, step, flush=True)
