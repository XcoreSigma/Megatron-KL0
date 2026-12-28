"""Backward-compatibility alias for ``glm_kl0.kernels.causal_kda``."""
import sys
from glm_kl0.kernels import causal_kda as _target

sys.modules[__name__] = _target
