#!/usr/bin/env python3
"""The INT8 LM head patch has to recognise more than one vLLM release.

vLLM 0.19 computes the head inside _get_logits with

    logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)

while 0.27 routes it through a helper that also honours head_dtype:

    logits = self._apply_head(lm_head, hidden_states, embedding_bias)

The anchor text therefore differs, and so does the line the patched method has
to fall back to when the shared-weight kernel declines a batch. An unrecognised
form must abort rather than leave the file untouched and the caller believing
the optimisation is active.
"""

import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
INT8_PATCH_PATH = REPO_ROOT / "patches/03-int8-lm-head/patch_int8_lmhead.py"

STUB = '''import torch


class LogitsProcessor:
    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        # Get the logits for the next tokens.
        {call}

        # Gather logits for TP
        if lm_head.tp_size > 1:
            logits = self._gather_logits(logits)
        return logits
'''

CALL_019 = "logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)"
CALL_027 = "logits = self._apply_head(lm_head, hidden_states, embedding_bias)"

# A file already carrying the v1 patch. Its body no longer shows either call
# site, so the release has to be recognised some other way; _apply_head being
# defined is what separates 0.27 from 0.19 here.
V1_STUB = '''import torch


class LogitsProcessor:
    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        # DGX_SPARK_INT8_LMHEAD: Fused INT8 GEMV via Triton
        if not hasattr(self, "_int8_initialized"):
            self._int8_initialized = True
        if hasattr(lm_head, "_ww_int8"):
            return self._int8_gemv(lm_head, hidden_states, embedding_bias)

        logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)

        # Gather logits for TP
        if lm_head.tp_size > 1:
            logits = self._gather_logits(logits)
        return logits
{apply_head}'''

APPLY_HEAD = '''
    def _apply_head(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """Project hidden states through the lm_head, honoring head_dtype."""
        return lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)
'''


def load_int8_patch_module():
    spec = importlib.util.spec_from_file_location("patch_int8_lmhead", INT8_PATCH_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {INT8_PATCH_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Int8LmHeadVersionTests(unittest.TestCase):
    def _apply_to(self, call):
        """Patch a stub logits_processor and hand back its new contents."""
        return self._apply_source(STUB.format(call=call))

    def _apply_source(self, source):
        patch = load_int8_patch_module()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target = Path(tmp.name) / "logits_processor.py"
        target.write_text(source)
        patch.TARGET = str(target)
        with redirect_stdout(io.StringIO()):
            patch.apply()
        return patch, target, target.read_text()

    def test_patches_the_019_form(self):
        _, _, out = self._apply_to(CALL_019)
        self.assertIn("DGX_SPARK_INT8_LMHEAD_V2", out)
        self.assertEqual(out.count(CALL_019), 1, "0.19 fallback call must survive exactly once")
        compile(out, "logits_processor.py", "exec")

    def test_patches_the_027_form(self):
        _, _, out = self._apply_to(CALL_027)
        self.assertIn("DGX_SPARK_INT8_LMHEAD_V2", out)
        self.assertEqual(out.count(CALL_027), 1, "0.27 fallback must go through _apply_head")
        self.assertNotIn(CALL_019, out, "0.27 must not fall back past _apply_head")
        compile(out, "logits_processor.py", "exec")

    def test_reapplying_is_a_no_op(self):
        for call in (CALL_019, CALL_027):
            with self.subTest(call=call):
                patch, target, first = self._apply_to(call)
                with redirect_stdout(io.StringIO()):
                    patch.apply()
                self.assertEqual(target.read_text(), first)

    def test_replaces_v1_on_the_019_form(self):
        _, _, out = self._apply_source(V1_STUB.format(apply_head=""))
        self.assertIn("DGX_SPARK_INT8_LMHEAD_V2", out)
        self.assertNotIn("DGX_SPARK_INT8_LMHEAD:", out, "the v1 block must be gone")
        self.assertEqual(out.count(CALL_019), 1, "0.19 fallback call must survive exactly once")
        compile(out, "logits_processor.py", "exec")

    def test_replaces_v1_on_the_027_form(self):
        _, _, out = self._apply_source(V1_STUB.format(apply_head=APPLY_HEAD))
        self.assertIn("DGX_SPARK_INT8_LMHEAD_V2", out)
        self.assertNotIn("DGX_SPARK_INT8_LMHEAD:", out, "the v1 block must be gone")
        self.assertEqual(out.count(CALL_027), 1, "0.27 fallback must go through _apply_head")
        self.assertNotIn(CALL_019, out, "replacing v1 must not restore a pre-0.27 fallback")
        compile(out, "logits_processor.py", "exec")

    def test_head_dtype_other_than_the_model_dtype_is_left_to_apply_head(self):
        """0.27 can run an fp32 head; the INT8 path emits fp16, so it must decline."""
        for call in (CALL_019, CALL_027):
            with self.subTest(call=call):
                _, _, out = self._apply_to(call)
                self.assertIn("head_dtype in (None, hidden_states.dtype)", out)

    def test_unknown_form_aborts(self):
        patch = load_int8_patch_module()
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "logits_processor.py"
            target.write_text(STUB.format(call="logits = some_future_api(lm_head, hidden_states)"))
            patch.TARGET = str(target)
            before = target.read_text()
            with redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    patch.apply()
            self.assertNotEqual(raised.exception.code, 0)
            self.assertEqual(target.read_text(), before, "a failed match must not edit the file")


if __name__ == "__main__":
    unittest.main()
