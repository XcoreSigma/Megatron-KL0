"""Backward-compatibility alias for ``glm_kl0.training.sparse_output``."""
import sys
from glm_kl0.training import sparse_output as _target

sys.modules[__name__] = _target
