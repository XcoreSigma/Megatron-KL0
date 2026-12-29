"""Backward-compatibility alias for ``megatron_kl0.rollout.flex_rollout``."""
import sys
from megatron_kl0.rollout import flex_rollout as _target

sys.modules[__name__] = _target
