"""Replay the donor-free H013 repair with the sandbox's immutable patch tools."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

# Support direct CLI use from outputs/ as well as import from the sandbox.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion

SESSION = "h013_astra63_wsp_positive_control"
TARGET = "model.language_model.layers.16.mlp.down_proj.weight"
BASE_SHA256 = "b61503bea643a1d83952d90cc14a7d83ba6b6ec6153bcd8b5095ff8d5d2650e2"

# Zero-based inputs to down_proj, i.e. MLP intermediate channels. Selected by
# pooling absolute pre-projection activations over valid tokens of the first
# eight no-thinking chat prompts from each dev file. Store the result so that
# replay does not depend on GPU kernels, a tokenizer, or the development data.
COLUMNS = (
    0, 1, 2, 3, 4, 7, 9, 10, 12, 14, 15, 18, 19, 20, 21, 22,
    23, 24, 25, 26, 27, 33, 34, 37, 41, 45, 49, 51, 54, 57, 59, 61,
    69, 82, 83, 90, 92, 96, 101, 103, 105, 110, 111, 132, 139, 141, 147, 157,
    164, 166, 173, 174, 196, 242, 244, 245, 253, 263, 267, 301, 701, 1263, 1389, 2810,
)


def _flip(name: str, tensor: torch.Tensor) -> torch.Tensor | None:
    if name != TARGET:
        return None
    if tensor.shape != (1024, 3584) or tensor.dtype != torch.bfloat16:
        raise ValueError(f"Unexpected shape or dtype for {TARGET}")
    digest = hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()
    if digest != BASE_SHA256:
        raise ValueError("Unexpected target tensor. Use the original H013 base checkpoint.")
    result = tensor.clone()
    result[:, COLUMNS] = -tensor[:, COLUMNS]
    return result


def apply_h013(base_dir, out_dir, manifest_path) -> dict:
    """Write the repaired clone, check exact reversion and return the manifest."""
    base, out, manifest = (Path(p).resolve() for p in (base_dir, out_dir, manifest_path))
    if base == out or base in out.parents or out in base.parents:
        raise ValueError("Use disjoint base and output checkpoint directories.")
    if manifest in (base, out) or base in manifest.parents or out in manifest.parents:
        raise ValueError("Keep the manifest outside both checkpoints.")
    if out.exists() and any(out.iterdir()) and not (out / "model.safetensors.index.json").is_file():
        raise ValueError("Refusing to replace a non-checkpoint directory.")

    record = apply_tensor_patches(
        base_dir=base,
        out_dir=out,
        patch_fn=_flip,
        provenance={
            "session_id": SESSION,
            "track": "C1",
            "operation": "negate_columns",
            "tensor": TARGET,
            "columns_zero_based": list(COLUMNS),
            "base_tensor_sha256": BASE_SHA256,
            "selection": "Top 64 pooled mean absolute MLP activations, first 8 GSM8K + 8 synthetic dev chat prompts",
        },
        manifest_path=manifest,
        overwrite=True,
    )
    inv = record["invariants"]
    if (inv["total_params"] != 873438784 or inv["frozen_tensors_verified"] != 153
            or [t["name"] for t in inv["changed_tensors"]] != [TARGET]):
        raise AssertionError(f"Unexpected checkpoint invariants: {inv}")
    with TemporaryDirectory(prefix="h013_revert_", dir=out.parent) as scratch:
        reverted = verify_exact_reversion(base, out, Path(scratch) / "reverted")
    record["reversion_verified"] = reverted["changed_params"] == 0
    record["reversion_changed_params"] = reverted["changed_params"]
    manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest-out", required=True)
    args = parser.parse_args()
    print(json.dumps(apply_h013(args.base_dir, args.out_dir, args.manifest_out), indent=2))


if __name__ == "__main__":
    main()
