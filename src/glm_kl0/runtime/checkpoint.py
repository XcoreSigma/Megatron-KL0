"""Backward-compatibility alias for ``glm_kl0.training.checkpoint``."""
import sys
from glm_kl0.training import checkpoint as _target

sys.modules[__name__] = _target
