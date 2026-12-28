"""Backward-compatibility alias for ``glm_kl0.rollout.cache.batched_cache_v2``."""
import sys
from glm_kl0.rollout.cache import batched_cache_v2 as _target

sys.modules[__name__] = _target
