"""Backward-compatibility alias for ``glm_kl0.training.resp_logprob``."""
import sys
from glm_kl0.training import resp_logprob as _target

sys.modules[__name__] = _target
