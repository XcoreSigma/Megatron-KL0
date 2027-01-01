"""Pure-Python tests for KL0Config parsing, validation, and package syntax integrity."""
import ast
from dataclasses import fields
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from megatron_kl0.config import (
    COMPAT_MOE_DISPATCHER,
    COMPAT_MOE_EXPERT_GEMM,
    DEFAULT_MOE_DISPATCHER,
    DEFAULT_MOE_EXPERT_GEMM,
    KL0Config,
    compute_cache_fingerprint,
    configure_deepgemm_jit_cache,
    configure_kl0_caches,
    extract_model_cache_signature,
)


class TestConfigAndIntegrity(unittest.TestCase):
    def test_defaults_valid(self):
        cfg = KL0Config().validate()
        self.assertEqual(cfg.dsa_backward, "persistent")
        self.assertEqual(cfg.train_moe_pad, "floor")
        self.assertEqual(cfg.rollout_moe_pad, "active")
        self.assertTrue(cfg.response_only_logprob)
        self.assertTrue(cfg.pin_fla_autotune)
        self.assertTrue(cfg.fast_mhc)
        self.assertTrue(cfg.fast_dsa)
        self.assertTrue(cfg.fast_moe_pad)
        self.assertTrue(cfg.piecewise_graph_decode)
        self.assertTrue(cfg.moe_mask_dummy)
        self.assertEqual(cfg.moe_dispatcher, DEFAULT_MOE_DISPATCHER)
        self.assertEqual(cfg.moe_expert_gemm, DEFAULT_MOE_EXPERT_GEMM)
        self.assertEqual(cfg.moe_dispatcher, "deepep")
        self.assertEqual(cfg.moe_expert_gemm, "deepgemm")

    def test_legacy_positional_argument_order_preserved(self):
        # Positional construction from a363422 must keep all legacy slots intact
        # and leave newly appended pin_fla_autotune enabled by default.
        cfg = KL0Config("persistent", 132, 512, 1200, True, True, False)
        self.assertEqual(cfg.dsa_backward, "persistent")
        self.assertEqual(cfg.persistent_ctas, 132)
        self.assertEqual(cfg.persistent_threads, 512)
        self.assertEqual(cfg.persistent_workspace_mib, 1200)
        self.assertTrue(cfg.check_dsa_indices)
        self.assertTrue(cfg.causal_kda)
        self.assertFalse(cfg.stable_dsa_index)
        self.assertTrue(cfg.pin_fla_autotune)

        legacy_prefix = [
            "dsa_backward",
            "persistent_ctas",
            "persistent_threads",
            "persistent_workspace_mib",
            "check_dsa_indices",
            "causal_kda",
            "stable_dsa_index",
            "tiled_linear",
            "tiled_mhc",
            "tiled_router",
            "tiled_indexer",
            "disable_bf16_reduced_precision",
            "train_moe_pad",
            "rollout_moe_pad",
            "moe_capacity_rows",
            "response_only_logprob",
            "sparse_output_layer",
            "triton_det_logprob",
            "fast_mhc",
            "fast_dsa",
            "fast_moe_pad",
            "piecewise_graph_decode",
            "moe_mask_dummy",
            "cache_tile",
            "compact_decode",
            "reuse_kda_bounds",
            "rollout_backend",
            "mem_fraction",
            "triton_pin_mode",
        ]
        actual_names = [f.name for f in fields(KL0Config)]
        self.assertEqual(actual_names[: len(legacy_prefix)], legacy_prefix)
        self.assertEqual(
            actual_names[len(legacy_prefix) :],
            ["pin_fla_autotune", "moe_dispatcher", "moe_expert_gemm"],
        )

    def test_env_overrides(self):
        env = {
            "DSA_BACKEND": "blocked",
            "TRAIN_PAD": "fixed",
            "MOE_PAD": "bucket",
            "EXPERT_ROWS": "4096",
            "RESP_ONLY_LP": "0",
            "CAUSAL_DIAG": "false",
            "PIN_FLA_AUTOTUNE": "0",
            "FAST_MHC": "0",
            "FAST_DSA": "0",
            "PIECEWISE_GRAPH": "0",
            "FAST_MOE_PAD": "0",
            "MOE_MASK_DUMMY": "0",
            "MOE_DISPATCHER": "DeepEP",
            "MOE_EXPERT_GEMM": "DeepGEMM",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = KL0Config.from_env()
        self.assertEqual(cfg.dsa_backward, "blocked")
        self.assertEqual(cfg.train_moe_pad, "fixed")
        self.assertEqual(cfg.rollout_moe_pad, "bucket")
        self.assertEqual(cfg.moe_capacity_rows, 4096)
        self.assertFalse(cfg.response_only_logprob)
        self.assertFalse(cfg.causal_kda)
        self.assertFalse(cfg.pin_fla_autotune)
        self.assertFalse(cfg.fast_mhc)
        self.assertFalse(cfg.fast_dsa)
        self.assertFalse(cfg.piecewise_graph_decode)
        self.assertFalse(cfg.fast_moe_pad)
        self.assertFalse(cfg.moe_mask_dummy)
        self.assertEqual(cfg.moe_dispatcher, "deepep")
        self.assertEqual(cfg.moe_expert_gemm, "deepgemm")

    def test_presets_and_env(self):
        default_cfg = KL0Config.preset("default")
        self.assertTrue(
            default_cfg.fast_mhc
            and default_cfg.fast_dsa
            and default_cfg.fast_moe_pad
            and default_cfg.triton_det_logprob
        )
        self.assertEqual(default_cfg.rollout_backend, "piecewise_graph")
        self.assertEqual(default_cfg.moe_dispatcher, DEFAULT_MOE_DISPATCHER)
        self.assertEqual(default_cfg.moe_expert_gemm, DEFAULT_MOE_EXPERT_GEMM)

        compat = KL0Config.preset("compat")
        self.assertFalse(compat.fast_mhc)
        self.assertFalse(compat.fast_dsa)
        self.assertFalse(compat.fast_moe_pad)
        self.assertFalse(compat.triton_det_logprob)
        self.assertFalse(compat.piecewise_graph_decode)
        self.assertFalse(compat.moe_mask_dummy)
        self.assertEqual(compat.rollout_backend, "seq")
        self.assertEqual(compat.moe_dispatcher, COMPAT_MOE_DISPATCHER)
        self.assertEqual(compat.moe_expert_gemm, COMPAT_MOE_EXPERT_GEMM)

        clean_moe_keys = ("KL0_PRESET", "ROLLOUT_BACKEND", "MOE_DISPATCHER", "MOE_EXPERT_GEMM", "PIECEWISE_GRAPH")

        with patch.dict(os.environ, {}, clear=False):
            for k in clean_moe_keys:
                os.environ.pop(k, None)
            cfg_default_env = KL0Config.from_env()
        self.assertEqual(cfg_default_env.moe_dispatcher, "deepep")
        self.assertEqual(cfg_default_env.moe_expert_gemm, "deepgemm")

        # Single-flag overrides on top of default preset.
        with patch.dict(os.environ, {"MOE_DISPATCHER": "alltoall"}, clear=False):
            for k in ("KL0_PRESET", "ROLLOUT_BACKEND", "MOE_EXPERT_GEMM"):
                os.environ.pop(k, None)
            cfg_only_disp = KL0Config.from_env()
        self.assertEqual((cfg_only_disp.moe_dispatcher, cfg_only_disp.moe_expert_gemm), ("alltoall", "deepgemm"))

        with patch.dict(os.environ, {"MOE_EXPERT_GEMM": "te"}, clear=False):
            for k in ("KL0_PRESET", "ROLLOUT_BACKEND", "MOE_DISPATCHER"):
                os.environ.pop(k, None)
            cfg_only_gemm = KL0Config.from_env()
        self.assertEqual((cfg_only_gemm.moe_dispatcher, cfg_only_gemm.moe_expert_gemm), ("deepep", "te"))

        with patch.dict(os.environ, {"KL0_PRESET": "compat", "MEM_FRACTION": "0.75"}, clear=False):
            for k in ("ROLLOUT_BACKEND", "MOE_DISPATCHER", "MOE_EXPERT_GEMM"):
                os.environ.pop(k, None)
            cfg = KL0Config.from_env()
        self.assertFalse(cfg.fast_mhc)
        self.assertFalse(cfg.triton_det_logprob)
        self.assertEqual(cfg.rollout_backend, "seq")
        self.assertEqual((cfg.moe_dispatcher, cfg.moe_expert_gemm), ("alltoall", "te"))
        self.assertAlmostEqual(cfg.mem_fraction, 0.75)

        # Single-flag override on top of compat preset.
        with patch.dict(os.environ, {"KL0_PRESET": "compat", "MOE_DISPATCHER": "deepep"}, clear=False):
            for k in ("ROLLOUT_BACKEND", "MOE_EXPERT_GEMM"):
                os.environ.pop(k, None)
            cfg_compat_ep = KL0Config.from_env()
        self.assertEqual((cfg_compat_ep.moe_dispatcher, cfg_compat_ep.moe_expert_gemm), ("deepep", "te"))

        # native_train defaults to alltoall + te, honors explicit MOE_DISPATCHER=deepep, rejects deepgemm.
        with patch.dict(os.environ, {"ROLLOUT_BACKEND": "native_train"}, clear=False):
            for k in ("KL0_PRESET", "MOE_DISPATCHER", "MOE_EXPERT_GEMM"):
                os.environ.pop(k, None)
            cfg_native = KL0Config.from_env()
        self.assertEqual(cfg_native.rollout_backend, "native_train")
        self.assertEqual((cfg_native.moe_dispatcher, cfg_native.moe_expert_gemm), ("alltoall", "te"))

        with patch.dict(os.environ, {"ROLLOUT_BACKEND": "native_train", "MOE_DISPATCHER": "deepep"}, clear=False):
            for k in ("KL0_PRESET", "MOE_EXPERT_GEMM"):
                os.environ.pop(k, None)
            cfg_native_ep = KL0Config.from_env()
        self.assertEqual((cfg_native_ep.moe_dispatcher, cfg_native_ep.moe_expert_gemm), ("deepep", "te"))

        with patch.dict(os.environ, {"ROLLOUT_BACKEND": "native_train", "MOE_EXPERT_GEMM": "deepgemm"}, clear=False):
            os.environ.pop("KL0_PRESET", None)
            with self.assertRaisesRegex(ValueError, "MOE_EXPERT_GEMM=te"):
                KL0Config.from_env()

        with patch.dict(os.environ, {"PIECEWISE_GRAPH": "0", "ROLLOUT_BACKEND": ""}, clear=False):
            for k in ("KL0_PRESET", "MOE_DISPATCHER", "MOE_EXPERT_GEMM"):
                os.environ.pop(k, None)
            cfg_eager = KL0Config.from_env()
        self.assertEqual(cfg_eager.rollout_backend, "batched_eager")
        self.assertEqual((cfg_eager.moe_dispatcher, cfg_eager.moe_expert_gemm), ("deepep", "deepgemm"))

        with self.assertRaises(ValueError):
            KL0Config.preset("nonexistent")
        with self.assertRaises(ValueError):
            KL0Config.preset("p2")

    def test_native_constructor_matches_env_and_preserves_explicit_overrides(self):
        for kwargs, env in [
            ({}, {}),
            ({"moe_dispatcher": "deepep"}, {"MOE_DISPATCHER": "deepep"}),
            ({"moe_expert_gemm": "te"}, {"MOE_EXPERT_GEMM": "te"}),
        ]:
            with self.subTest(kwargs=kwargs), patch.dict(
                os.environ, {"ROLLOUT_BACKEND": "native_train", **env}, clear=True
            ):
                cfg = KL0Config(rollout_backend="native_train", **kwargs).validate()
                self.assertEqual(cfg, KL0Config.from_env())
                self.assertEqual(cfg.moe_dispatcher, kwargs.get("moe_dispatcher", "alltoall"))
                self.assertEqual(cfg.moe_expert_gemm, "te")

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            KL0Config(dsa_backward="unknown").validate()
        with self.assertRaises(ValueError):
            KL0Config(train_moe_pad="bad").validate()
        with self.assertRaises(ValueError):
            KL0Config(cache_tile=0).validate()
        with self.assertRaises(ValueError):
            KL0Config(rollout_backend="bad").validate()
        with self.assertRaises(ValueError):
            KL0Config(mem_fraction=1.5).validate()
        with self.assertRaises(ValueError):
            KL0Config(moe_dispatcher="hybridep").validate()
        with self.assertRaises(ValueError):
            KL0Config(moe_expert_gemm="cutlass").validate()
        with self.assertRaisesRegex(ValueError, "MOE_EXPERT_GEMM=te"):
            KL0Config(rollout_backend="native_train", moe_expert_gemm="deepgemm").validate()
        with self.assertRaises(ValueError):
            KL0Config(moe_expert_gemm="deepgemm", train_moe_pad="native").validate()
        with self.assertRaises(ValueError):
            KL0Config(moe_expert_gemm="deepgemm", rollout_moe_pad="native").validate()
        with self.assertRaises(ValueError):
            KL0Config(moe_expert_gemm="deepgemm", train_moe_pad="fixed", moe_capacity_rows=100).validate()

    def test_deepgemm_jit_cache_configuration_reuse_and_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1. Explicit DG_JIT_CACHE_DIR in default reuse mode is respected & created.
            explicit = td_path / "shared_dg_cache"
            env = {"DG_JIT_CACHE_DIR": str(explicit)}
            with patch.dict(os.environ, env, clear=False):
                os.environ.pop("MEGATRON_KL0_DEEPGEMM_CACHE_MODE", None)
                info = configure_deepgemm_jit_cache()
                self.assertEqual(Path(info["path"]).resolve(), explicit.resolve())
                self.assertEqual(info["mode"], "explicit")
                self.assertTrue(info["reusable"])
                self.assertEqual(Path(os.environ["DG_JIT_CACHE_DIR"]).resolve(), explicit.resolve())
                self.assertEqual(Path(os.environ["SGLANG_DG_CACHE_DIR"]).resolve(), explicit.resolve())
                self.assertTrue(explicit.is_dir())

            # 2. Unset DG_JIT_CACHE_DIR in reuse mode uses XDG_CACHE_HOME/megatron-kl0/deepgemm_jit.
            xdg = td_path / "xdg"
            with patch.dict(os.environ, {"XDG_CACHE_HOME": str(xdg)}, clear=False):
                os.environ.pop("DG_JIT_CACHE_DIR", None)
                os.environ.pop("SGLANG_DG_CACHE_DIR", None)
                os.environ.pop("MEGATRON_KL0_DEEPGEMM_CACHE_MODE", None)
                info = configure_deepgemm_jit_cache()
                expected = (xdg / "megatron-kl0" / "deepgemm_jit").resolve()
                self.assertEqual(Path(info["path"]).resolve(), expected)
                self.assertEqual(info["mode"], "default_reusable")
                self.assertTrue(info["reusable"])
                self.assertEqual(Path(os.environ["DG_JIT_CACHE_DIR"]).resolve(), expected)
                self.assertEqual(Path(os.environ["SGLANG_DG_CACHE_DIR"]).resolve(), expected)

            # 3. Isolated mode with unset DG_JIT_CACHE_DIR creates a fresh 0o700 dir under isolated_root.
            iso_root = td_path / "run_iso"
            with patch.dict(os.environ, {"MEGATRON_KL0_DEEPGEMM_CACHE_MODE": "isolated"}, clear=False):
                os.environ.pop("DG_JIT_CACHE_DIR", None)
                info = configure_deepgemm_jit_cache(isolated_root=iso_root)
                iso_dir = Path(info["path"])
                self.assertFalse(info["reusable"])
                self.assertEqual(info["mode"], "isolated")
                self.assertTrue(str(iso_dir.resolve()).startswith(str(iso_root.resolve())))
                self.assertEqual(stat.S_IMODE(iso_dir.stat().st_mode), 0o700)

            # 4. Isolated mode with explicit empty dir succeeds; non-empty dir fails closed!
            empty_iso = td_path / "empty_iso"
            empty_iso.mkdir()
            with patch.dict(
                os.environ,
                {"DG_JIT_CACHE_DIR": str(empty_iso), "MEGATRON_KL0_DEEPGEMM_CACHE_MODE": "isolated"},
                clear=False,
            ):
                info = configure_deepgemm_jit_cache()
                self.assertEqual(Path(info["path"]).resolve(), empty_iso.resolve())
                self.assertEqual(info["mode"], "explicit_isolated")
                self.assertFalse(info["reusable"])
            (empty_iso / "stale.cubin").write_text("x")
            with patch.dict(
                os.environ,
                {"DG_JIT_CACHE_DIR": str(empty_iso), "MEGATRON_KL0_DEEPGEMM_CACHE_MODE": "isolated"},
                clear=False,
            ):
                with self.assertRaisesRegex(RuntimeError, "empty"):
                    configure_deepgemm_jit_cache()

            # 5. File path instead of directory fails closed with actionable hint.
            file_path = td_path / "not_a_dir"
            file_path.write_text("x")
            with patch.dict(os.environ, {"DG_JIT_CACHE_DIR": str(file_path)}, clear=False):
                os.environ.pop("MEGATRON_KL0_DEEPGEMM_CACHE_MODE", None)
                with self.assertRaisesRegex(RuntimeError, "MOE_EXPERT_GEMM=te"):
                    configure_deepgemm_jit_cache()

            # 6. Invalid mode fails closed.
            with patch.dict(os.environ, {"MEGATRON_KL0_DEEPGEMM_CACHE_MODE": "bad"}, clear=False):
                with self.assertRaisesRegex(ValueError, "MEGATRON_KL0_DEEPGEMM_CACHE_MODE"):
                    configure_deepgemm_jit_cache()

    def test_kl0_multi_cache_fingerprint_isolation_and_reuse(self):
        import json
        import types

        args_a = types.SimpleNamespace(
            num_layers=8,
            hidden_size=4096,
            num_experts=128,
            moe_router_topk=8,
            expert_model_parallel_size=8,
            bf16=True,
        )
        args_b = types.SimpleNamespace(
            num_layers=16,
            hidden_size=4096,
            num_experts=128,
            moe_router_topk=8,
            expert_model_parallel_size=8,
            bf16=True,
        )
        # Canonical num_moe_experts vs num_experts equivalence
        model_a = types.SimpleNamespace(
            config=types.SimpleNamespace(
                num_layers=8,
                hidden_size=4096,
                num_moe_experts=128,
                moe_router_topk=8,
                expert_model_parallel_size=8,
                bf16=True,
            )
        )
        self.assertEqual(
            extract_model_cache_signature(args=args_a),
            extract_model_cache_signature(model=model_a),
        )

        fp_a1, _ = compute_cache_fingerprint(args=args_a, config=KL0Config())
        fp_a2, _ = compute_cache_fingerprint(model=model_a, config=KL0Config())
        fp_b, _ = compute_cache_fingerprint(args=args_b, config=KL0Config())
        fp_ver, _ = compute_cache_fingerprint(
            args=args_a,
            config=KL0Config(),
            versions_override={"triton": "9.9.9"},
        )
        self.assertEqual(fp_a1, fp_a2)
        self.assertNotEqual(fp_a1, fp_b)
        self.assertNotEqual(fp_a1, fp_ver)

        # Kernel source mutation changes fingerprint
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_pkg = td_path / "pkg"
            (fake_pkg / "kernels").mkdir(parents=True)
            (fake_pkg / "kernels" / "deepgemm_moe.py").write_text("v1\n")
            fp_src1, _ = compute_cache_fingerprint(args=args_a, pkg_root=fake_pkg)
            (fake_pkg / "kernels" / "deepgemm_moe.py").write_text("v2\n")
            fp_src2, _ = compute_cache_fingerprint(args=args_a, pkg_root=fake_pkg)
            self.assertNotEqual(fp_src1, fp_src2)

            # Reuse mode populates all 6 caches under <root>/<fingerprint>/ + manifest + lib stamp
            cache_root = td_path / "reuse_root"
            clean_keys = (
                "MEGATRON_KL0_CACHE_MODE",
                "MEGATRON_KL0_CACHE_ROOT",
                "MEGATRON_KL0_DEEPGEMM_CACHE_MODE",
                "TRITON_CACHE_DIR",
                "TILELANG_CACHE_DIR",
                "TILELANG_KERNEL_CACHE_USE_LIB_STAMP",
                "DG_JIT_CACHE_DIR",
                "SGLANG_DG_CACHE_DIR",
                "CUDA_CACHE_PATH",
                "TORCH_EXTENSIONS_DIR",
                "TORCHINDUCTOR_CACHE_DIR",
                "FLASHINFER_WORKSPACE_BASE",
                "MEGATRON_KL0_KDA_CACHE_DIR",
            )
            with patch.dict(os.environ, {}, clear=False):
                for k in clean_keys:
                    os.environ.pop(k, None)
                # Simulate transitive SGLang import hijacking TRITON/TILELANG/CUDA to ~/.cache/sglang/*
                sglang_hijack = td_path / "fake_home" / ".cache" / "sglang"
                os.environ["TRITON_CACHE_DIR"] = str(sglang_hijack / "triton")
                os.environ["TILELANG_CACHE_DIR"] = str(sglang_hijack / "tilelang")
                os.environ["CUDA_CACHE_PATH"] = str(sglang_hijack / "nv")
                info_a = configure_kl0_caches(args=args_a, config=KL0Config(), cache_root=cache_root)
                self.assertTrue(info_a["reusable"])
                self.assertEqual(info_a["mode"], "explicit_reuse")
                self.assertEqual(info_a["fingerprint"], fp_a1)
                self.assertEqual(os.environ["TILELANG_KERNEL_CACHE_USE_LIB_STAMP"], "1")
                self.assertEqual(os.environ["SGLANG_DG_CACHE_DIR"], os.environ["DG_JIT_CACHE_DIR"])
                for sub in ("triton", "tilelang", "deepgemm", "cuda", "torch_ext", "inductor", "flashinfer", "kda"):
                    self.assertTrue(Path(info_a["paths"][sub]).is_dir())
                    self.assertTrue(str(info_a["paths"][sub]).startswith(str(cache_root / fp_a1)))
                manifest = json.loads(Path(info_a["manifest"]).read_text())
                self.assertEqual(manifest["fingerprint"], fp_a1)

                # Different model gets a distinct fingerprinted directory
                for k in clean_keys:
                    os.environ.pop(k, None)
                info_b = configure_kl0_caches(args=args_b, config=KL0Config(), cache_root=cache_root)
                self.assertNotEqual(info_b["root"], info_a["root"])

                # Isolated mode with empty explicit root succeeds; non-empty fails closed!
                iso_empty = td_path / "iso_empty"
                iso_empty.mkdir()
                for k in clean_keys:
                    os.environ.pop(k, None)
                info_iso = configure_kl0_caches(
                    args=args_a,
                    cache_mode="isolated",
                    cache_root=iso_empty,
                )
                self.assertFalse(info_iso["reusable"])
                self.assertEqual(info_iso["mode"], "explicit_isolated")
                # Now iso_empty contains <fp>, so a second isolated call on the same dir fails closed
                with self.assertRaisesRegex(RuntimeError, "empty"):
                    configure_kl0_caches(
                        args=args_a,
                        cache_mode="isolated",
                        cache_root=iso_empty,
                    )

                # Isolated mode with unset cache_root creates a private 0o700 dir under isolated_root
                iso_parent = td_path / "iso_parent"
                for k in clean_keys:
                    os.environ.pop(k, None)
                info_priv = configure_kl0_caches(
                    args=args_a,
                    cache_mode="isolated",
                    isolated_root=iso_parent,
                )
                self.assertFalse(info_priv["reusable"])
                self.assertEqual(stat.S_IMODE(Path(info_priv["root"]).stat().st_mode), 0o700)

    def test_all_python_sources_parse_cleanly(self):
        repo_root = Path(__file__).resolve().parent.parent
        py_files = list((repo_root / "src").rglob("*.py")) + list((repo_root / "tests").rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 20)
        checked_mods = (
            "torch",
            "os",
            "F",
            "tl",
            "triton",
            "dist",
            "math",
            "json",
            "re",
            "time",
            "np",
            "Path",
            "blake3",
            "sys",
            "functools",
        )
        for path in py_files:
            tree = ast.parse(path.read_text(), filename=str(path))
            imports: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.add(alias.asname or alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        imports.add(alias.asname or alias.name)
            used = {
                node.value.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in checked_mods
            }
            missing = sorted(used - imports)
            self.assertEqual(missing, [], f"{path} references {missing} without importing them")

    def test_markdown_local_links_valid(self):
        import re

        repo_root = Path(__file__).resolve().parent.parent
        link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
        broken = []
        for md in sorted(repo_root.rglob("*.md")):
            for match in link_re.finditer(md.read_text()):
                href = match.group(1).split("#")[0].strip()
                if not href or href.startswith(("http://", "https://", "mailto:")):
                    continue
                if not (md.parent / href).resolve().exists():
                    broken.append((str(md.relative_to(repo_root)), href))
        self.assertEqual(broken, [], f"Broken markdown links found: {broken}")


if __name__ == "__main__":
    unittest.main()
