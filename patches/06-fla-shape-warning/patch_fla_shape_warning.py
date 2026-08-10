#!/usr/bin/env python3
"""Backport the vLLM fix for false FLA tensor-layout warnings.

Short prompts legitimately have fewer sequence tokens than attention heads.
The removed checks treated that normal case as evidence of a head-first tensor
layout even though the tensors are already in the expected [B, T, H, ...]
format. The upstream fix removes only the warning heuristics; no computation is
changed.
"""

import argparse
from pathlib import Path


WARNING_TEXT = "Input tensor shape suggests potential format mismatch"

CHUNK_WARNING = """    if q.shape[1] < q.shape[2]:
        warnings.warn(
            f"Input tensor shape suggests potential format mismatch: seq_len ({q.shape[1]}) < num_heads ({q.shape[2]}). "
            "This may indicate the inputs were passed in head-first format [B, H, T, ...] "
            "Please verify your input tensor format matches the expected shape [B, T, H, ...].",
            stacklevel=2,
        )
"""

CUMSUM_WARNING = """    if not head_first and g.shape[1] < g.shape[2]:
        warnings.warn(
            f"Input tensor shape suggests potential format mismatch: seq_len ({g.shape[1]}) < num_heads ({g.shape[2]}). "
            "This may indicate the inputs were passed in head-first format [B, H, T, ...] "
            "when head_first=False was specified. "
            "Please verify your input tensor format matches the expected shape [B, T, H, ...].",
            stacklevel=2,
        )
"""


def patch_file(path: Path, warning_block: str) -> bool:
    """Remove one known false-positive warning block from a vLLM source file."""
    source = path.read_text(encoding="utf-8")

    if warning_block not in source:
        if WARNING_TEXT in source:
            raise RuntimeError(f"Unexpected warning implementation in {path}")
        return False

    if source.count(warning_block) != 1:
        raise RuntimeError(f"Expected exactly one known warning block in {path}")

    patched = source.replace(warning_block, "", 1)
    if "warnings." not in patched:
        if patched.count("import warnings\n") != 1:
            raise RuntimeError(f"Expected exactly one warnings import in {path}")
        patched = patched.replace("import warnings\n", "", 1)

    if WARNING_TEXT in patched:
        raise RuntimeError(f"Warning text remained after patching {path}")

    path.write_text(patched, encoding="utf-8")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Remove false FLA short-sequence tensor-layout warnings"
    )
    parser.add_argument(
        "--vllm-root",
        type=Path,
        required=True,
        help="Path to the installed vllm Python package",
    )
    args = parser.parse_args()

    ops_dir = args.vllm_root / "model_executor/layers/fla/ops"
    targets = (
        (ops_dir / "chunk.py", CHUNK_WARNING),
        (ops_dir / "cumsum.py", CUMSUM_WARNING),
    )

    changed = 0
    for path, warning_block in targets:
        if not path.is_file():
            raise FileNotFoundError(f"vLLM FLA source file not found: {path}")
        if patch_file(path, warning_block):
            changed += 1
            print(f"Patched {path}")
        else:
            print(f"Already patched {path}")

    print(f"FLA warning backport complete: {changed} file(s) changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
