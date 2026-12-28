"""Backward-compatibility alias for ``glm_kl0.kernels.fast_dsa``."""
import sys
from glm_kl0.kernels import fast_dsa as _target

sys.modules[__name__] = _target
