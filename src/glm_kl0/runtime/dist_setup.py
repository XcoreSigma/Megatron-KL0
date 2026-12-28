"""Backward-compatibility alias for ``glm_kl0.training.runtime``."""
import sys
from glm_kl0.training import runtime as _target

sys.modules[__name__] = _target
