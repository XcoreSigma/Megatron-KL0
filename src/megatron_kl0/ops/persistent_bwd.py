"""Backward-compatibility alias for ``megatron_kl0.kernels.persistent_bwd``."""
import sys
from megatron_kl0.kernels import persistent_bwd as _target

sys.modules[__name__] = _target
