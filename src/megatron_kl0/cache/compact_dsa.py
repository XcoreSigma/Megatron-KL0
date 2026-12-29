"""Backward-compatibility alias for ``megatron_kl0.rollout.cache.compact_dsa``."""
import sys
from megatron_kl0.rollout.cache import compact_dsa as _target

sys.modules[__name__] = _target
