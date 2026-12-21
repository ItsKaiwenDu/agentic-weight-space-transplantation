#!/usr/bin/env python3
"""Standalone deterministic Donor-Free Weight-Space Programming (C1) patch applier.

Implements C1 finalist (C1-T3): norm-preserving SVD spectral sharpening on late
residual-writing 2D projection matrices (layers 15..23: self_attn.o_proj,
linear_attn.out_proj, mlp.down_proj) using strictly zero donor weight access
and zero donor forward passes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

# Allow standalone invocation from either sandbox root or outputs/
_SANDBOX_ROOT = Path(__file__).resolve().parent.parent
if str(_SANDBOX_ROOT) not in sys.path:
    sys.path.insert(0, str(_SANDBOX_ROOT))

from toolbox.patch_applier import apply_tensor_patches
from toolbox.tools import AgentWeightToolbox

TARGET_LAYERS = tuple(range(15, 24))
GAMMA_BY_SUFFIX = {
    "self_attn.o_proj.weight": 0.06,
    "linear_attn.out_proj.weight": 0.04,
    "mlp.down_proj.weight": 0.04,
}
SPECTRAL_POWER = 1.0


def _spectral_sharpen_2d(w: torch.Tensor, gamma: float, power: float = 1.0) -> torch.Tensor:
    """Closed-form norm-preserving SVD spectral sharpening.

    Given W = U diag(s) V^T (float32), computes normalized singular weights
    r_i = (s_i / s_max)^power and energy-centered scaling
    alpha_i = clip(1 + gamma * (r_i - mean_s2(r)), 0.5, 1.5),
    then rescales s'_i = alpha_i * s_i to preserve ||W||_F exactly before
    reconstructing W' = U diag(s') V^T in the original bfloat16 dtype.
    """
    orig_dtype = w.dtype
    wf = w.to(torch.float32)
    u, s, vh = torch.linalg.svd(wf, full_matrices=False)
    s_norm = s / s[0].clamp(min=1e-12)
    weights = s_norm.pow(power)
    s2 = s * s
    mean_w = (s2 * weights).sum() / s2.sum().clamp(min=1e-12)
    scale = (1.0 + gamma * (weights - mean_w)).clamp(min=0.5, max=1.5)
    s_new = s * scale
    s_new = s_new * (s.norm() / s_new.norm().clamp(min=1e-12))
    out = (u * s_new.unsqueeze(0)) @ vh
    return out.to(orig_dtype)


def apply_c1(
    recipient_dir: str | Path,
    out_dir: str | Path,
    manifest_path: str | Path,
) -> dict[str, Any]:
    """Deterministically apply donor-free C1 patch and emit manifest."""
    tb = AgentWeightToolbox(
        donor_dir=None,
        recipient_dir=recipient_dir,
        track="C1",
    )
    inv = tb.inspect_checkpoint_inventory("recipient")

    target_map: dict[str, float] = {}
    for layer_idx in TARGET_LAYERS:
        for suffix, gamma in GAMMA_BY_SUFFIX.items():
            full_name = f"model.language_model.layers.{layer_idx}.{suffix}"
            if full_name in inv["tensors"]:
                target_map[full_name] = gamma

    def patch_fn(name: str, tensor: torch.Tensor) -> torch.Tensor | None:
        gamma = target_map.get(name)
        if gamma is None:
            return None
        return _spectral_sharpen_2d(tensor, gamma=gamma, power=SPECTRAL_POWER)

    provenance: dict[str, Any] = {
        "session_id": "n008_neon_9b_2b_t1",
        "track": "C1",
        "method": "donor_free_norm_preserving_svd_spectral_sharpening",
        "variant": "c1_t3_spectral_denoise",
        "donor_bytes_accessed": 0,
        "donor_forward_passes": 0,
        "donor_tensors_used": [],
        "donor_tensors": [],
        "gradient_steps": 0,
        "target_layers": list(TARGET_LAYERS),
        "gamma_by_suffix": dict(GAMMA_BY_SUFFIX),
        "spectral_power": SPECTRAL_POWER,
        "formula": (
            "W = U diag(s) V^T; r_i = (s_i / s_max)^p; "
            "s'_i = s_i * clip(1 + gamma * (r_i - sum(s_j^2 r_j)/sum(s_j^2)), 0.5, 1.5); "
            "s'_i <- s'_i * ||s||_2 / ||s'||_2; W' = (U diag(s') V^T).to(bfloat16)"
        ),
        "target_tensors": sorted(target_map.keys()),
    }

    return apply_tensor_patches(
        base_dir=recipient_dir,
        out_dir=out_dir,
        patch_fn=patch_fn,
        provenance=provenance,
        manifest_path=manifest_path,
        overwrite=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply donor-free C1 patch to Qwen3.5-2B.")
    parser.add_argument("--recipient-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest-out", required=True)
    args = parser.parse_args()

    rec = apply_c1(
        recipient_dir=args.recipient_dir,
        out_dir=args.out_dir,
        manifest_path=args.manifest_out,
    )
    print(json.dumps(rec["invariants"], indent=2))


if __name__ == "__main__":
    main()
