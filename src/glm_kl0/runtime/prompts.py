"""Backward-compatibility alias for ``glm_kl0.training.prompts``."""
import sys
from glm_kl0.training import prompts as _target

sys.modules[__name__] = _target
