"""Backward-compatibility alias for ``megatron_kl0.kernels.causal_kda``."""
import sys
from megatron_kl0.kernels import causal_kda as _target

sys.modules[__name__] = _target
