"""Backward-compatibility alias for ``megatron_kl0.training.prompts``."""
import sys
from megatron_kl0.training import prompts as _target

sys.modules[__name__] = _target
