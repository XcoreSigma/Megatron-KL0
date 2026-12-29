"""Backward-compatibility alias for ``megatron_kl0.rollout.cache.dsa_pools``."""
import sys
from megatron_kl0.rollout.cache import dsa_pools as _target

sys.modules[__name__] = _target
