#!/usr/bin/env python3
"""EXP-19: INT8 LM Head v2 — Batched 2D Triton GEMV.

v1 problem: Python `for b in range(batch)` launched kernel once per token.
  228 launches/128 tokens = 5 per step. Each reads 485MB weights.
  Total: 11.34ms/step at 49% BW.

v2 fix: Single 2D kernel launch (row_blocks × batch). Reads weights ONCE.
  Autotuned BLOCK_M/BLOCK_K. No Python loop.
  Expected: ~3ms/step → save 8ms → 105+ tok/s.
"""

import os, sys


def _find_target():
    """Locate logits_processor.py in whichever vLLM is importable.

    The in-image path is still tried first so nothing changes for the Docker
    build. Asking the installed vLLM where it lives additionally covers
    virtualenvs and Python versions other than 3.12.
    """
    fixed = "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/logits_processor.py"
    if os.path.exists(fixed):
        return fixed
    try:
        import vllm
    except Exception:
        # A broken or CPU-only install raises more than ImportError; fall back
        # to the fixed path so apply() reports it instead of a traceback.
        return fixed
    found = os.path.join(os.path.dirname(vllm.__file__),
                         "model_executor", "layers", "logits_processor.py")
    return found if os.path.exists(found) else fixed


TARGET = _find_target()

# _get_logits calls the head differently depending on the vLLM release. 0.19
# calls the quant method directly; 0.27 routes through _apply_head, which also
# honours head_dtype, so the fallback has to keep going through it.
FALLBACK_BY_VERSION = {
    "0.19": "logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)",
    "0.27": "logits = self._apply_head(lm_head, hidden_states, embedding_bias)",
}


def apply():
    if not os.path.exists(TARGET):
        print(f"FAIL: {TARGET} not found"); sys.exit(1)

    with open(TARGET) as f:
        content = f.read()

    if "DGX_SPARK_INT8_LMHEAD_V2" in content:
        print("SKIP: INT8 LM Head v2 already applied"); return

    # Remove v1 marker if present (we're replacing it)
    if "DGX_SPARK_INT8_LMHEAD" in content and "DGX_SPARK_INT8_LMHEAD_V2" not in content:
        print("NOTE: Replacing v1 INT8 LM Head with v2")

    old = '''    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        # Get the logits for the next tokens.
        logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)'''

    old_027 = '''    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        # Get the logits for the next tokens.
        logits = self._apply_head(lm_head, hidden_states, embedding_bias)'''

    # Also handle v1 patch (replace the entire v1 block)
    old_v1_start = '''    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        # DGX_SPARK_INT8_LMHEAD: Fused INT8 GEMV via Triton'''

    new = '''    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        # DGX_SPARK_INT8_LMHEAD_V2: Batched 2D INT8 GEMV — single kernel launch
        if not hasattr(self, '_int8v2_initialized'):
            self._int8v2_initialized = True
            w = lm_head.weight.data
            # vLLM 0.27 can run the head in a dtype other than the model's
            # (--hf-overrides '{"head_dtype": "float32"}'). This path emits
            # float16, so leave the head unquantized when that is requested and
            # let _apply_head serve it.
            head_dtype = getattr(self, 'head_dtype', None)
            if (w.dtype in (torch.bfloat16, torch.float16) and w.shape[0] > 100000
                    and head_dtype in (None, hidden_states.dtype)):
                scales = w.float().abs().amax(dim=1) / 127.0
                scales = scales.clamp(min=1e-12)
                w_int8 = (w.float() / scales.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
                lm_head._ww_int8 = w_int8
                lm_head._ww_scales = scales.to(torch.float16)
                orig_size = w.numel() * w.element_size()
                lm_head.weight.data = torch.empty(0, device=w.device, dtype=w.dtype)
                import sys as _sys
                print(f"DGX_SPARK_V2: LM Head -> INT8 Batched Triton ({list(w_int8.shape)}, saved {orig_size//1024//1024}MB)", file=_sys.stderr, flush=True)
                import triton
                import triton.language as tl
                # Backport from community PR (DGX Spark forum): autotune
                # picks BLOCK_M/BLOCK_K/num_warps/num_stages for SM121 instead
                # of the hardcoded 128/256/4/2. Arithmetic is byte-identical;
                # only the kernel-launch parameters change. ~6s once-per-process
                # autotune cost (per unique NUM_BATCH × 8 configs), then steady
                # state. Measured on Qwen3.5-122B/Spark: +0.4 to +2.6% across
                # prompt classes (avg +1.2%), no quality change.
                _AUTOTUNE_CONFIGS = [
                    triton.Config({'BLOCK_M': 64,  'BLOCK_K': 256}, num_warps=4, num_stages=3),
                    triton.Config({'BLOCK_M': 128, 'BLOCK_K': 128}, num_warps=4, num_stages=3),
                    triton.Config({'BLOCK_M': 128, 'BLOCK_K': 256}, num_warps=4, num_stages=2),  # = v2 baseline
                    triton.Config({'BLOCK_M': 128, 'BLOCK_K': 256}, num_warps=4, num_stages=3),
                    triton.Config({'BLOCK_M': 128, 'BLOCK_K': 256}, num_warps=8, num_stages=2),
                    triton.Config({'BLOCK_M': 128, 'BLOCK_K': 512}, num_warps=8, num_stages=2),
                    triton.Config({'BLOCK_M': 256, 'BLOCK_K': 128}, num_warps=8, num_stages=3),
                    triton.Config({'BLOCK_M': 256, 'BLOCK_K': 256}, num_warps=8, num_stages=2),
                ]
                @triton.autotune(configs=_AUTOTUNE_CONFIGS, key=['M', 'K', 'NUM_BATCH'])
                @triton.jit
                def _k_v2(out_ptr, w_ptr, x_ptr, s_ptr, M, K,
                          stride_ob, stride_xb, NUM_BATCH: tl.constexpr,
                          BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
                    # 1D grid: each block processes ALL batch elements
                    # Weight tile loaded ONCE, reused for all batch inputs
                    pid_m = tl.program_id(0)
                    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                    rmask = rows < M
                    # One accumulator per batch element (unrolled by compiler)
                    acc0 = tl.zeros((BLOCK_M,), dtype=tl.float32)
                    acc1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
                    acc2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
                    acc3 = tl.zeros((BLOCK_M,), dtype=tl.float32)
                    for ks in range(0, K, BLOCK_K):
                        co = ks + tl.arange(0, BLOCK_K)
                        km = co < K
                        # Load weight tile ONCE
                        w = tl.load(w_ptr + rows[:, None] * K + co[None, :],
                                    mask=rmask[:, None] & km[None, :], other=0).to(tl.float32)
                        # Reuse weight tile for each batch element
                        x0 = tl.load(x_ptr + 0 * stride_xb + co, mask=km, other=0.0).to(tl.float32)
                        acc0 += tl.sum(w * x0[None, :], axis=1)
                        if NUM_BATCH > 1:
                            x1 = tl.load(x_ptr + 1 * stride_xb + co, mask=km, other=0.0).to(tl.float32)
                            acc1 += tl.sum(w * x1[None, :], axis=1)
                        if NUM_BATCH > 2:
                            x2 = tl.load(x_ptr + 2 * stride_xb + co, mask=km, other=0.0).to(tl.float32)
                            acc2 += tl.sum(w * x2[None, :], axis=1)
                        if NUM_BATCH > 3:
                            x3 = tl.load(x_ptr + 3 * stride_xb + co, mask=km, other=0.0).to(tl.float32)
                            acc3 += tl.sum(w * x3[None, :], axis=1)
                    # Scale and store
                    s = tl.load(s_ptr + rows, mask=rmask, other=1.0).to(tl.float32)
                    tl.store(out_ptr + 0 * stride_ob + rows, (acc0 * s).to(tl.float16), mask=rmask)
                    if NUM_BATCH > 1:
                        tl.store(out_ptr + 1 * stride_ob + rows, (acc1 * s).to(tl.float16), mask=rmask)
                    if NUM_BATCH > 2:
                        tl.store(out_ptr + 2 * stride_ob + rows, (acc2 * s).to(tl.float16), mask=rmask)
                    if NUM_BATCH > 3:
                        tl.store(out_ptr + 3 * stride_ob + rows, (acc3 * s).to(tl.float16), mask=rmask)
                lm_head._ww_kernel_v2 = _k_v2

        if hasattr(lm_head, '_ww_int8'):
            M, K = lm_head._ww_int8.shape
            x = hidden_states.view(-1, K)
            batch = x.shape[0]
            out = torch.empty(batch, M, dtype=torch.float16, device=x.device)
            # Autotune-aware grid: BLOCK_M is chosen by autotuner per (M,K,NUM_BATCH).
            grid = lambda meta: ((M + meta['BLOCK_M'] - 1) // meta['BLOCK_M'],)
            if batch <= 4:
                # Small batch (decode): shared-weight kernel reads weights ONCE
                nb = batch
                lm_head._ww_kernel_v2[grid](
                    out, lm_head._ww_int8, x.to(torch.float16),
                    lm_head._ww_scales, M, K,
                    out.stride(0), x.stride(0), NUM_BATCH=nb)
            else:
                # Large batch (prefill/profile): fall back to per-row loop
                for b in range(batch):
                    lm_head._ww_kernel_v2[grid](
                        out[b:b+1], lm_head._ww_int8, x[b:b+1].to(torch.float16),
                        lm_head._ww_scales, M, K,
                        M, K, NUM_BATCH=1)
            logits = out.view(hidden_states.shape[:-1] + (M,))
            if embedding_bias is not None:
                logits = logits + embedding_bias
            return logits

        __FALLBACK__'''

    # Which release is this? _apply_head arrived in 0.27, and wherever it
    # exists the patched method has to fall back through it. Test for the
    # method itself, not just the call site: a file still carrying the v1
    # patch no longer shows the 0.27 call but is still a 0.27 file.
    if old_027 in content or "def _apply_head(" in content:
        version = "0.27"
    elif old in content or old_v1_start in content:
        version = "0.19"
    else:
        print("FAIL: _get_logits not recognised — neither the 0.19 nor the 0.27 form")
        print("      Patches are version specific; re-check against your vLLM.")
        sys.exit(1)
    new = new.replace("__FALLBACK__", FALLBACK_BY_VERSION[version])
    print(f"NOTE: patching the vLLM {version}.x form of _get_logits")

    # Try replacing v1 first. Whatever the release, a v1 block ends on the 0.19
    # fallback line, so that stays the search string; the line written back in
    # its place is the one the detected version needs.
    if old_v1_start in content:
        # Find end of v1 block — it ends before the next method or at the fallback line
        idx_start = content.index(old_v1_start)
        # Find the fallback logits line that ends the v1 block
        fallback = "        logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)"
        # Find the LAST occurrence of fallback after our start (v1 adds it at the end)
        remaining = content[idx_start:]
        last_fallback = remaining.rfind(fallback)
        if last_fallback >= 0:
            idx_end = idx_start + last_fallback + len(fallback)
            content = content[:idx_start] + new + content[idx_end:]
            with open(TARGET, "w") as f:
                f.write(content)
            print("OK: INT8 LM Head v2 patch applied (replaced v1)")
            return

    # Try clean apply (no v1)
    anchor = old_027 if version == "0.27" else old
    if anchor in content:
        content = content.replace(anchor, new)
        with open(TARGET, "w") as f:
            f.write(content)
        print("OK: INT8 LM Head v2 patch applied (clean)")
    else:
        print(f"FAIL: the vLLM {version}.x _get_logits body did not match")
        print("      Patches are version specific; re-check against your vLLM.")
        sys.exit(1)


if __name__ == "__main__":
    apply()
