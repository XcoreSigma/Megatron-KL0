"""Backward-compatibility alias for ``megatron_kl0.rollout.cache.kda_cache``."""
import sys
from megatron_kl0.rollout.cache import kda_cache as _target

sys.modules[__name__] = _target
