"""Backward-compatibility alias for ``megatron_kl0.rollout.graph_decode``."""
import sys
from megatron_kl0.rollout import graph_decode as _target

sys.modules[__name__] = _target
