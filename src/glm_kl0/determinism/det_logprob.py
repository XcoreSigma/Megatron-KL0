"""Backward-compatibility alias for ``glm_kl0.kernels.det_logprob``."""
import sys
from glm_kl0.kernels import det_logprob as _target

sys.modules[__name__] = _target
