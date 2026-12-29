"""Backward-compatibility alias for ``megatron_kl0.rollout.sampling``."""
import sys
from megatron_kl0.rollout import sampling as _target

sys.modules[__name__] = _target
