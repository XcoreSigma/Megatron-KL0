"""Redirect legacy imports to megatron_kl0 without duplicating global state."""
from importlib import import_module
from importlib.machinery import PathFinder
import sys

import megatron_kl0


class _AliasLoader:
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name = module.__name__
        sys.modules[name] = import_module("megatron_kl0" + name.removeprefix("glm_kl0"))

    def get_code(self, fullname):
        # python -m requests code directly, bypassing exec_module.
        return self.loader.get_code(fullname)


class _LegacyFinder:
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith("glm_kl0."):
            return None
        # The aliased parent's __path__ points at the real package. Keep its
        # file and package metadata, but never execute a second copy on import.
        spec = PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _AliasLoader(spec.loader)
        return spec


# Only legacy users need this hook. Eagerly importing every submodule would
# require CUDA and the entire training stack just to read KL0Config.
sys.meta_path.insert(0, _LegacyFinder())
sys.modules[__name__] = megatron_kl0
