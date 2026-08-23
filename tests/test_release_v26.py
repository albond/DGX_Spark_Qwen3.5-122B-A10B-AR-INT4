#!/usr/bin/env python3
"""Regression tests for the v2.6 maintenance fixes."""

import importlib.util
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
FLA_PATCH_PATH = (
    REPO_ROOT / "patches/06-fla-shape-warning/patch_fla_shape_warning.py"
)


def load_fla_patch_module():
    spec = importlib.util.spec_from_file_location("patch_fla_shape_warning", FLA_PATCH_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {FLA_PATCH_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FlaWarningPatchTests(unittest.TestCase):
    def setUp(self):
        self.patch = load_fla_patch_module()

    def test_known_warning_is_removed_without_touching_surrounding_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunk.py"
            path.write_text(
                "import warnings\n\nBEFORE = True\n"
                + self.patch.CHUNK_WARNING
                + "AFTER = True\n",
                encoding="utf-8",
            )

            self.assertTrue(self.patch.patch_file(path, self.patch.CHUNK_WARNING))
            patched = path.read_text(encoding="utf-8")
            self.assertIn("BEFORE = True", patched)
            self.assertIn("AFTER = True", patched)
            self.assertNotIn(self.patch.WARNING_TEXT, patched)
            self.assertNotIn("import warnings", patched)
            self.assertFalse(self.patch.patch_file(path, self.patch.CHUNK_WARNING))

    def test_unknown_warning_shape_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunk.py"
            path.write_text(
                f'import warnings\nwarnings.warn("{self.patch.WARNING_TEXT}: changed")\n',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RuntimeError, "Unexpected warning implementation"):
                self.patch.patch_file(path, self.patch.CHUNK_WARNING)


class ReleaseContractTests(unittest.TestCase):
    def test_stable_cuda_package_set_is_pinned(self):
        installer = (REPO_ROOT / "install.sh").read_text(encoding="utf-8")
        # The release version moved to the current release's own contract
        # test; what this one guards is the dependency set v2.6 pinned, which
        # later releases inherit unchanged.
        expected = (
            'TORCH_VERSION="2.12.0+cu130"',
            'TORCHVISION_VERSION="0.27.0+cu130"',
            'TORCHAUDIO_VERSION="2.11.0+cu130"',
            'TRITON_VERSION="3.7.0"',
            'TORCH_INDEX_URL="https://download.pytorch.org/whl/cu130"',
            'FASTAPI_VERSION="0.136.1"',
            'STARLETTE_VERSION="0.52.1"',
            'PROMETHEUS_INSTRUMENTATOR_VERSION="7.1.0"',
            'FLASHINFER_VERSION="0.6.11"',
            'FLASHINFER_JIT_VERSION="0.6.11+cu130"',
        )
        for value in expected:
            self.assertIn(value, installer)
        self.assertNotIn('TORCH_NIGHTLY_DATE=', installer)
        self.assertIn("libtorch_cuda.so", installer)
        self.assertIn("import vllm._C", installer)
        self.assertIn("--build-images-only", installer)
        self.assertIn("Pinned FlashInfer wheels ready.", installer)
        self.assertIn("sha256sum -c", installer)

    def test_dependency_override_rewrites_known_upstream_shape(self):
        installer = (REPO_ROOT / "install.sh").read_text(encoding="utf-8")
        blocks = re.findall(r"<<'PYEOF'\n(.*?)\nPYEOF", installer, flags=re.DOTALL)
        patcher = next(block for block in blocks if "fastapi_version =" in block)
        upstream_fragment = """RUN --mount=type=bind,source=wheels,target=/workspace/wheels \\
    if [ "$PRE_TRANSFORMERS" = "1" ]; then \\
        echo "transformers>=5.0.0" > /tmp/tf-override.txt && \\
        uv pip install /workspace/wheels/*.whl --override /tmp/tf-override.txt; \\
    else \\
        uv pip install /workspace/wheels/*.whl; \\
    fi
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \\
    uv pip install ray[default] fastsafetensors
"""

        with tempfile.TemporaryDirectory() as tmp:
            dockerfile = Path(tmp) / "Dockerfile"
            dockerfile.write_text(upstream_fragment, encoding="utf-8")
            argv = [
                "patcher",
                str(dockerfile),
                "0.136.1",
                "0.52.1",
                "7.1.0",
            ]
            with mock.patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                exec(compile(patcher, "install.sh:dependency-guard", "exec"), {})

            patched = dockerfile.read_text(encoding="utf-8")
            self.assertEqual(patched.count("torch==${PINNED_TORCH}"), 2)
            self.assertEqual(patched.count("fastapi[standard]==0.136.1"), 2)
            self.assertEqual(patched.count("starlette==0.52.1"), 2)
            self.assertEqual(
                patched.count("prometheus-fastapi-instrumentator==7.1.0"), 2
            )
            self.assertNotIn("uv pip install /workspace/wheels/*.whl;", patched)

    def test_reasoning_documentation_covers_both_modes(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("--reasoning-parser qwen3", readme)
        self.assertIn('"chat_template_kwargs":{"enable_thinking":false}', readme)
        self.assertIn("does not turn\nthinking on or off", readme)

    def test_manual_hybrid_build_has_actionable_mtp_follow_up(self):
        builder = (
            REPO_ROOT / "patches/01-hybrid-int4-fp8/build-hybrid-checkpoint.py"
        ).read_text(encoding="utf-8")
        self.assertIn("model_extra_tensors.safetensors", builder)
        self.assertIn("NEXT STEP REQUIRED for MTP speculative decoding", builder)
        self.assertIn("02-mtp-speculative/add-mtp-weights.py", builder)

    def test_mtp_helper_copies_shard_and_registers_only_mtp_tensors(self):
        helper = REPO_ROOT / "patches/02-mtp-speculative/add-mtp-weights.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            target = root / "target"
            source.mkdir()
            target.mkdir()

            payload = b"small MTP fixture"
            (source / "model_extra_tensors.safetensors").write_bytes(payload)
            (source / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.layers.0.mtp.embed_tokens.weight": "model_extra_tensors.safetensors",
                            "model.layers.0.mtp.norm.weight": "model_extra_tensors.safetensors",
                            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )
            (target / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": 1},
                        "weight_map": {
                            "model.embed_tokens.weight": "model-00001-of-00001.safetensors"
                        },
                    }
                ),
                encoding="utf-8",
            )

            completed = subprocess.run(
                [
                    sys.executable,
                    str(helper),
                    "--source",
                    str(source),
                    "--target",
                    str(target),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertIn("Found 2 MTP tensors", completed.stdout)
            self.assertEqual(
                (target / "model_extra_tensors.safetensors").read_bytes(), payload
            )
            result = json.loads(
                (target / "model.safetensors.index.json").read_text(encoding="utf-8")
            )
            self.assertEqual(result["metadata"], {"total_size": 1})
            self.assertEqual(
                result["weight_map"]["model.layers.0.mtp.embed_tokens.weight"],
                "model_extra_tensors.safetensors",
            )
            self.assertEqual(
                result["weight_map"]["model.layers.0.mtp.norm.weight"],
                "model_extra_tensors.safetensors",
            )
            self.assertNotIn(
                "model.layers.0.self_attn.q_proj.weight", result["weight_map"]
            )


if __name__ == "__main__":
    unittest.main()
