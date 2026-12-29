"""The old namespace must share state with Megatron-KL0 in either import order."""
import subprocess
import sys
import unittest


class TestPackageRename(unittest.TestCase):
    def test_import_order_and_shared_state(self):
        for first, second in (("glm_kl0", "megatron_kl0"), ("megatron_kl0", "glm_kl0")):
            with self.subTest(first=first):
                subprocess.run([sys.executable, "-c", """
from importlib import import_module, util
import sys

first, second = sys.argv[1:]
for suffix in ("", ".config", ".installer", ".audit.kl0", ".rollout.backends",
               ".determinism.fla_autotune", ".runtime.dist_setup", ".ops.causal_kda"):
    left = import_module(first + suffix)
    right = import_module(second + suffix)
    assert left is right, suffix
    assert left.__spec__.name.startswith("megatron_kl0"), left.__spec__
from glm_kl0 import KL0Config, install_kl0
import megatron_kl0
assert KL0Config is megatron_kl0.KL0Config
assert install_kl0 is megatron_kl0.install_kl0
assert import_module("glm_kl0.runtime.dist_setup") is import_module("megatron_kl0.training.runtime")
assert util.find_spec("glm_kl0.missing") is None
assert "torch" not in sys.modules
""", first, second], check=True)

    def test_legacy_cli_modules(self):
        subprocess.run([sys.executable, "-c", """
import importlib.util
import runpy
from unittest.mock import Mock, patch
import megatron_kl0.training as training

for name in ("glm_kl0.training.trainer", "glm_kl0.bench.e2e"):
    spec = importlib.util.find_spec(name)
    assert spec.loader.get_code(name).co_filename == spec.origin
fake = Mock()
with patch.object(training, "trainer", fake, create=True):
    runpy.run_module("glm_kl0.runtime.trainer", run_name="__main__")
fake.main.assert_called_once_with()
"""], check=True)
