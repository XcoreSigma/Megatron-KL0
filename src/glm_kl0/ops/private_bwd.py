"""Backward-compatibility alias for ``glm_kl0.kernels.private_bwd``."""
import sys
from glm_kl0.kernels import private_bwd as _target

sys.modules[__name__] = _target
