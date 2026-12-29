"""Backward-compatibility alias for ``megatron_kl0.kernels.persistent_dsa``."""
import sys
from megatron_kl0.kernels import persistent_dsa as _target

sys.modules[__name__] = _target
