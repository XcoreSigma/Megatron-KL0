"""Distributed Megatron/slime initialization, HF checkpoint loading, and BLAKE3 state hashing."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

import blake3
import torch
import torch.distributed as dist


@dataclass
class RuntimeContext:
    rank: int
    local_rank: int
    world_size: int
    run_dir: Path
    args: Any
    models: list[Any]
    model: Any
    optimizer: Any
    scheduler: Any
    model_config: Any
    sm: Any
    data_iterator_cls: Any
    get_tokenizer: Any
    dsa_bwd_calls: list[int]
    dsa_bwd_kernel: Any
    _hash_stage: torch.Tensor

    def digest(self, tensor: torch.Tensor) -> str:
        raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
        h = blake3.blake3(max_threads=6)
        for part in raw.split(self._hash_stage.numel()):
            buf = self._hash_stage[: part.numel()]
            buf.copy_(part)
            h.update(memoryview(buf.numpy()))
        return h.hexdigest()

    def snapshot(self, values) -> dict[str, str]:
        return {name: self.digest(x) for name, x in values}

    def optimizer_state(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for idx, child in enumerate(getattr(self.optimizer, "chained_optimizers", [self.optimizer])):
            inner = child.optimizer
            if inner is None:
                continue
            for j, group in enumerate(inner.param_groups):
                prefix = f"{idx}.{j}"
                values[prefix + ".lr"] = float(group["lr"])
                if "step" in group:
                    values[prefix + ".step"] = int(group["step"])
                for k, p in enumerate(group["params"]):
                    key = f"{prefix}.{k}."
                    values[key + "main"] = self.digest(p)
                    for name, v in inner.state.get(p, {}).items():
                        values[key + name] = self.digest(v) if torch.is_tensor(v) else v
        for field in ("exp_avg", "exp_avg_sq"):
            assert any(key.endswith("." + field) for key in values), list(values)[:10]
        return values

    def save(self, filename: str, data: Any) -> Path:
        p = self.run_dir / f"{self.rank}-{filename}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False))
        tmp.replace(p)
        return p


def init_runtime(*, dsa_backend: str | None = None, mem_fraction: float | None = None) -> RuntimeContext:
    from megatron.training.global_vars import get_tokenizer
    from slime.backends.megatron_utils import initialize, model as sm
    from slime.backends.megatron_utils.data import DataIterator
    from slime.backends.megatron_utils.hf_to_megatron.common import SafetensorReader
    from slime.utils.arguments import parse_args
    from slime_plugins.models.glm5.ops import sparse_mla

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    run_dir = Path(os.environ["RUN_DIR"])
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(local_rank)
    frac = mem_fraction if mem_fraction is not None else (0.10 if os.getenv("NARROW") == "1" else 0.62)
    torch.cuda.set_per_process_memory_fraction(frac)

    args = parse_args()
    args.rank = rank
    args.local_rank = local_rank
    assert args.deterministic_mode, "KL0 runtime requires --deterministic-mode"

    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    initialize.init(args)
    args.load = args.hf_checkpoint
    print("BUILD", rank, flush=True)
    models, opt, sched = sm.setup_model_and_optimizer(args)

    seen: set[str] = set()
    orig_read = SafetensorReader.get_tensor

    def _trace_read(reader, name):
        seen.add(name)
        return orig_read(reader, name)

    SafetensorReader.get_tensor = _trace_read
    sm.load_checkpoint(models, opt, sched, {})
    SafetensorReader.get_tensor = orig_read
    (run_dir / f"{rank}-read.json").write_text(json.dumps(sorted(seen)))
    print("HF_LOADED", rank, len(seen), flush=True)

    model = models[0]
    model.role = "actor"
    model.train()
    cfg = sm.get_model_config(model)
    cfg.grad_scale_func = opt.scale_loss
    cfg.timers = None
    cfg.finalize_model_grads_func = sm._finalize_model_grads
    assert not args.overlap_grad_reduce and not args.overlap_param_gather
    print("BUILT", rank, sum(p.numel() for p in model.parameters()), flush=True)

    mode = dsa_backend or os.getenv("DSA_BACKEND", os.getenv("MODE", "persistent"))
    assert mode in ("atomic", "blocked", "persistent"), f"Unsupported DSA mode: {mode}"
    native = sparse_mla.sparse_mla_bwd
    if mode == "blocked":
        from glm_kl0.ops.blocked_dsa import blocked

        kernel = blocked
    elif mode == "persistent":
        from glm_kl0.ops.persistent_dsa import persistent

        kernel = persistent
    else:
        kernel = native

    calls: list[int] = []

    def _observe(q, *a, **kw):
        calls.append(q.shape[0])
        return kernel(q, *a, **kw)

    sparse_mla.sparse_mla_bwd = _observe
    print("KERNEL", rank, kernel.__module__, kernel.__name__, flush=True)

    stage = torch.empty(128 * 1024**2, dtype=torch.uint8, pin_memory=True)
    return RuntimeContext(
        rank=rank,
        local_rank=local_rank,
        world_size=dist.get_world_size(),
        run_dir=run_dir,
        args=args,
        models=models,
        model=model,
        optimizer=opt,
        scheduler=sched,
        model_config=cfg,
        sm=sm,
        data_iterator_cls=DataIterator,
        get_tokenizer=get_tokenizer,
        dsa_bwd_calls=calls,
        dsa_bwd_kernel=kernel,
        _hash_stage=stage,
    )
