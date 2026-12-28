"""Backward-compatibility alias for ``glm_kl0.training.online_grpo``."""
import sys
from glm_kl0.training import online_grpo as _target

sys.modules[__name__] = _target
