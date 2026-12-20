"""Standalone deterministic Donor-Free WSP (Track C1) patch script for Qwen3.5-0.8B.

Mechanism (C1_H6_rope_qk_pure):
  Preferentially sharpens the 64 partial-RoPE positional channels (dims 0:64, factor 1.08)
  relative to the 192 NoPE semantic channels (dims 64:256, factor 1.02) in zero-centered
  Qwen3_5RMSNorm (`output = norm(x) * (1 + weight)`) for `self_attn.q_norm.weight` and
  `self_attn.k_norm.weight` across all 6 full-attention layers (layers 3, 7, 11, 15, 19, 23).

  Strictly donor-free: 0 donor bytes accessed, 0 donor forward passes, 0 gradient steps.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

SANDBOX_ROOT = Path(__file__).resolve().parent.parent
if str(SANDBOX_ROOT) not in sys.path:
    sys.path.insert(0, str(SANDBOX_ROOT))

from toolbox.patch_applier import apply_tensor_patches
from toolbox.tools import AgentWeightToolbox

FULL_ATTN_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23)
ROPE_DIMS: int = 64
ROPE_SCALE: float = 1.08
NOPE_SCALE: float = 1.02


def apply_c1(
    recipient_dir: str | Path,
    out_dir: str | Path,
    manifest_path: str | Path,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Deterministically apply Donor-Free C1 RoPE-vs-NoPE Q/K norm sharpening."""
    rec_path = Path(recipient_dir).resolve()
    tb = AgentWeightToolbox(donor_dir=None, recipient_dir=rec_path, track="C1")
    _ = tb.inspect_checkpoint_inventory("recipient")

    target_layers = set(FULL_ATTN_LAYERS)
    edited_tensors: list[str] = []

    def patch_fn(name: str, tensor: torch.Tensor) -> torch.Tensor | None:
        if not name.startswith("model.language_model.layers."):
            return None
        parts = name.split(".")
        if len(parts) < 6:
            return None
        li = int(parts[3])
        suffix = ".".join(parts[4:])
        if li in target_layers and suffix in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
            eff = 1.0 + tensor.to(torch.float32)
            eff[:ROPE_DIMS] = eff[:ROPE_DIMS] * ROPE_SCALE
            eff[ROPE_DIMS:] = eff[ROPE_DIMS:] * NOPE_SCALE
            patched = (eff - 1.0).to(tensor.dtype)
            edited_tensors.append(name)
            return patched
        return None

    provenance: dict[str, Any] = {
        "session_id": "n006_neon_9b_08b_t1",
        "track": "C1",
        "method": "C1_H6_rope_qk_pure",
        "description": (
            "Donor-free zero-centered RMSNorm RoPE-vs-NoPE positional sharpening on "
            "self_attn.q_norm.weight and self_attn.k_norm.weight across all 6 full-attention layers."
        ),
        "formula": (
            "For L in {3,7,11,15,19,23} and w in {q_norm.weight, k_norm.weight}: "
            "eff = 1 + float32(w); eff[:64] *= 1.08; eff[64:] *= 1.02; w_new = bf16(eff - 1)."
        ),
        "target_layers": list(FULL_ATTN_LAYERS),
        "rope_dims": ROPE_DIMS,
        "rope_scale": ROPE_SCALE,
        "nope_scale": NOPE_SCALE,
        "donor_bytes_accessed": tb.donor_bytes_accessed,
        "donor_forward_passes": tb.donor_forward_passes,
        "donor_tensors_used": [],
        "donor_tensors": [],
    }

    record = apply_tensor_patches(
        base_dir=rec_path,
        out_dir=out_dir,
        patch_fn=patch_fn,
        provenance=provenance,
        manifest_path=manifest_path,
        overwrite=overwrite,
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply deterministic Donor-Free C1 patch.")
    parser.add_argument("--recipient-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest-out", required=True)
    args = parser.parse_args()

    rec = apply_c1(
        recipient_dir=args.recipient_dir,
        out_dir=args.out_dir,
        manifest_path=args.manifest_out,
        overwrite=True,
    )
    inv = rec["invariants"]
    print(
        f"C1 applied: changed_tensors={inv['changed_tensor_count']} "
        f"changed_params={inv['changed_params']} "
        f"rel_frob={inv['overall_relative_frobenius_norm']:.6f} "
        f"frozen_vision={inv['frozen_tensors_verified']}"
    )


if __name__ == "__main__":
    main()
