"""Read disjoint windows of DAPO prompt data without repeating token blocks."""
from __future__ import annotations

import hashlib
from itertools import islice
import json
import os
from pathlib import Path

from glm_kl0.config import parse_bool_env


def build_natural_prompts(tok, rank: int, steps: int, save, *, world_size: int = 4, data_path: str | None = None):
    lengths = (2043, 2051, 2165, 2177)
    rows, meta = [], []
    src = Path(data_path or os.getenv("PROMPT_DATA", "/workspace/data/dapo-math-17k.jsonl"))
    with src.open() as stream:
        for step in range(steps):
            for r in range(world_size):
                window = list(islice(stream, 48))
                if r != rank:
                    continue
                assert len(window) == 48
                texts = [json.loads(line)["prompt"][0]["content"] for line in window]
                count = lengths[
                    (rank + (step // 4 if (parse_bool_env("BENCH", False) or parse_bool_env("MIRROR", False)) else step))
                    % 4
                ]
                seq = tok.tokenize("\n\n".join(texts))
                assert len(seq) >= count
                rows.append(seq[:count])
                meta.append(
                    dict(
                        first_line=(step * world_size + rank) * 48 + 1,
                        lines=48,
                        length=count,
                        sha256=hashlib.sha256("".join(window).encode()).hexdigest(),
                    )
                )
    save("inputs", meta)
    return rows
