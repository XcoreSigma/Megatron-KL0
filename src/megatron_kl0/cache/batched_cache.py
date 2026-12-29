"""Backward-compatibility alias for ``megatron_kl0.rollout.cache.batched_cache``."""
import sys
from megatron_kl0.rollout.cache import batched_cache as _target

sys.modules[__name__] = _target
