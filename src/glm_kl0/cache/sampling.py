"""Backward-compatibility alias for ``glm_kl0.rollout.sampling``."""
import sys
from glm_kl0.rollout import sampling as _target

sys.modules[__name__] = _target
