"""Backward-compatibility alias for ``megatron_kl0.training.resp_logprob``."""
import sys
from megatron_kl0.training import resp_logprob as _target

sys.modules[__name__] = _target
