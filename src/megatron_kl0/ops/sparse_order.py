"""Backward-compatibility alias for ``megatron_kl0.kernels.sparse_order``."""
import sys
from megatron_kl0.kernels import sparse_order as _target

sys.modules[__name__] = _target
