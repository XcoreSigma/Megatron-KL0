"""Backward-compatibility alias for ``megatron_kl0.kernels.det_logprob``."""
import sys
from megatron_kl0.kernels import det_logprob as _target

sys.modules[__name__] = _target
