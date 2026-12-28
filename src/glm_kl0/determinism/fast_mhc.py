"""Backward-compatibility alias for ``glm_kl0.kernels.fast_mhc``."""
import sys
from glm_kl0.kernels import fast_mhc as _target

sys.modules[__name__] = _target
