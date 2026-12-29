"""Backward-compatibility alias for ``megatron_kl0.training.runtime``."""
import sys
from megatron_kl0.training import runtime as _target

sys.modules[__name__] = _target
