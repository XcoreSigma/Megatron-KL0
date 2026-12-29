"""Backward-compatibility alias for ``megatron_kl0.training.checkpoint``."""
import sys
from megatron_kl0.training import checkpoint as _target

sys.modules[__name__] = _target
