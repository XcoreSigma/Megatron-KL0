"""Backward-compatibility alias for ``megatron_kl0.kernels.blocked_dsa``."""
import sys
from megatron_kl0.kernels import blocked_dsa as _target

sys.modules[__name__] = _target
