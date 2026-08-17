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
        patch = load_int8_patch_module()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target = Path(tmp.name) / "logits_processor.py"
        target.write_text(STUB.format(call=call))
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
