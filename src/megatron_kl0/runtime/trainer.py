"""Backward-compatibility alias for ``megatron_kl0.training.trainer``."""
import sys
from megatron_kl0.training import trainer as _target

if __name__ == "__main__":
    _target.main()
else:
    sys.modules[__name__] = _target
