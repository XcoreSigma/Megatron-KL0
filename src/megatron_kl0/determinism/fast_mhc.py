"""Backward-compatibility alias for ``megatron_kl0.kernels.fast_mhc``."""
import sys
from megatron_kl0.kernels import fast_mhc as _target

sys.modules[__name__] = _target
