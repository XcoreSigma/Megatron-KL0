"""Backward-compatibility alias for ``megatron_kl0.training.sparse_output``."""
import sys
from megatron_kl0.training import sparse_output as _target

sys.modules[__name__] = _target
