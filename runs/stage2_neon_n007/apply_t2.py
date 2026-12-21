"""Standalone deterministic Track T2 weight-transplantation script for Stage 2B (Qwen3.5-9B -> Qwen3.5-2B).

Method: Subspace-Confined Orthogonal Procrustes Transplantation (SCOPT) on the final-layer
shared vocabulary-readout MLP projection (`D-L31.mlp.down_proj.weight` -> `R-L23.mlp.down_proj.weight`).

Supports:
  - Python API: apply_t2(donor_dir, recipient_dir, out_dir, manifest_path,
                         donor_override=None, donor_override_dir=None) -> dict
  - CLI: --donor-dir, --recipient-dir, --out-dir, --manifest-out, [--donor-override-dir]

CRITICAL Portability & C5 Shuffled-Donor Contract:
  - Whenever `donor_override` or `donor_override_dir` is supplied, donor tensors are read
    strictly from the override and `donor_dir` is NEVER accessed.
  - Total raw bytes of `donor_tensors_used` = 100,663,296 bytes (100.66 MB < 200 MB).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

# Ensure sandbox root (containing toolbox/) is importable regardless of current working directory
_THIS_DIR = Path(__file__).resolve().parent
_SANDBOX_ROOT = _THIS_DIR.parent
if str(_SANDBOX_ROOT) not in sys.path:
    sys.path.insert(0, str(_SANDBOX_ROOT))

from toolbox.patch_applier import apply_tensor_patches
from toolbox.safetensors_reader import _resolve_tensor_file

DONOR_TENSOR_NAME = "model.language_model.layers.31.mlp.down_proj.weight"
RECIPIENT_TENSOR_NAME = "model.language_model.layers.23.mlp.down_proj.weight"
DONOR_TENSORS_USED: list[str] = [DONOR_TENSOR_NAME]


def _load_donor_tensor_from_path(src: str | Path, tensor_name: str) -> torch.Tensor:
    """Load a single tensor from a checkpoint directory, compact bundle directory, or .safetensors file."""
    p = Path(src)
    if not p.exists():
        raise FileNotFoundError(f"Donor tensor source does not exist: {p}")
    shard = _resolve_tensor_file(p, tensor_name)
    with safe_open(shard, framework="pt", device="cpu") as f:
        return f.get_tensor(tensor_name)


def _get_donor_tensor(
    tensor_name: str,
    donor_dir: str | Path | None,
    donor_override: dict[str, torch.Tensor] | None,
    donor_override_dir: str | Path | None,
) -> tuple[torch.Tensor, str]:
    """Strictly honor donor_override > donor_override_dir > donor_dir without touching donor_dir when overridden."""
    if donor_override is not None:
        if tensor_name not in donor_override:
            raise KeyError(f"Donor tensor '{tensor_name}' missing from donor_override dict")
        return donor_override[tensor_name].detach().cpu(), "donor_override"
    if donor_override_dir is not None:
        return _load_donor_tensor_from_path(donor_override_dir, tensor_name), "donor_override_dir"
    if donor_dir is None:
        raise ValueError("donor_dir must be provided when donor_override and donor_override_dir are both None")
    return _load_donor_tensor_from_path(donor_dir, tensor_name), "donor_dir"


def apply_t2(
    donor_dir: str | Path | None,
    recipient_dir: str | Path,
    out_dir: str | Path,
    manifest_path: str | Path | None,
    donor_override: dict[str, torch.Tensor] | None = None,
    donor_override_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Apply deterministic Track T2 SCOPT weight patch from Qwen3.5-9B to Qwen3.5-2B."""
    meta_path = _THIS_DIR / "t2_scopt_l23_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    basis_path = _THIS_DIR / meta["basis_file"]
    if not basis_path.exists():
        raise FileNotFoundError(f"Missing SCOPT basis file: {basis_path}")

    alpha = float(meta["alpha"])
    norm_match = bool(meta["norm_match"])

    # Load compact orthonormal/isometric float32 SCOPT basis matrices
    with np.load(basis_path) as npz:
        V_r = torch.from_numpy(npz["V_r"]).to(torch.float32)    # [6144, k]
        B_k = torch.from_numpy(npz["B_k"]).to(torch.float32)    # [12288, k]
        UrR = torch.from_numpy(npz["UrR"]).to(torch.float32)    # [2048, k]
        U_d = torch.from_numpy(npz["U_d"]).to(torch.float32)    # [4096, k]

    # Load donor tensor strictly from override if provided (never touching donor_dir)
    wd_raw, source_mode = _get_donor_tensor(
        DONOR_TENSOR_NAME,
        donor_dir=donor_dir,
        donor_override=donor_override,
        donor_override_dir=donor_override_dir,
    )
    donor_nbytes = int(wd_raw.numel() * wd_raw.element_size())
    if donor_nbytes > 200_000_000:
        raise RuntimeError(f"Donor tensor size {donor_nbytes} exceeds 200 MB limit")

    # Precompute projected donor operator inside the k-dim bi-subspace:
    # W_p = UrR @ (U_d^T @ W_d @ B_k) in R^{2048 x k}
    W_d = wd_raw.to(torch.float32)
    if tuple(W_d.shape) != (4096, 12288):
        raise ValueError(f"Unexpected shape for {DONOR_TENSOR_NAME}: {tuple(W_d.shape)}, expected (4096, 12288)")
    W_p_core = U_d.T @ (W_d @ B_k)          # [k, k]
    W_p = UrR @ W_p_core                    # [2048, k]
    W_p_norm = torch.linalg.vector_norm(W_p).clamp(min=1e-8)

    def patch_fn(name: str, tensor: torch.Tensor) -> torch.Tensor | None:
        if name != RECIPIENT_TENSOR_NAME:
            return None
        W_r = tensor.to(torch.float32)
        if tuple(W_r.shape) != (2048, 6144):
            raise ValueError(f"Unexpected shape for {RECIPIENT_TENSOR_NAME}: {tuple(W_r.shape)}, expected (2048, 6144)")
        # Project recipient onto the exact same k-dim input/output bi-subspace:
        # Wr_bi = UrR @ (UrR^T @ (W_r @ V_r))
        Wr_sub = W_r @ V_r                  # [2048, k]
        Wr_bi = UrR @ (UrR.T @ Wr_sub)      # [2048, k]
        if norm_match:
            scale = torch.linalg.vector_norm(Wr_bi) / W_p_norm
            W_p_cal = W_p * scale
        else:
            W_p_cal = W_p
        # Subspace-confined update: orthogonal complement (I - V_r V_r^T) is bit-exactly preserved
        delta = alpha * (W_p_cal - Wr_bi) @ V_r.T
        return (W_r + delta).to(tensor.dtype)

    provenance: dict[str, Any] = {
        "session_id": "n007_neon_9b_2b_t2",
        "pair": "9b_to_2b",
        "track": "T2",
        "method": meta["method"],
        "formula": meta["formula"],
        "k": int(meta["k"]),
        "alpha": alpha,
        "norm_match": norm_match,
        "donor_source_mode": source_mode,
        "donor_tensors_used": list(DONOR_TENSORS_USED),
        "donor_tensors": list(DONOR_TENSORS_USED),
        "donor_tensors_total_bytes": donor_nbytes,
        "recipient_tensors_modified": [RECIPIENT_TENSOR_NAME],
        "basis_file": meta["basis_file"],
        "basis_sha256": meta["basis_sha256"],
        "calibration_provenance": meta["calibration_provenance"],
        "gradient_steps": 0,
    }

    record = apply_tensor_patches(
        base_dir=recipient_dir,
        out_dir=out_dir,
        patch_fn=patch_fn,
        provenance=provenance,
        manifest_path=manifest_path,
        overwrite=True,
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply Track T2 SCOPT weight patch (Qwen3.5-9B -> Qwen3.5-2B).")
    parser.add_argument("--donor-dir", default=None, help="Path to donor Qwen3.5-9B checkpoint directory.")
    parser.add_argument("--recipient-dir", required=True, help="Path to pristine recipient Qwen3.5-2B checkpoint directory.")
    parser.add_argument("--out-dir", required=True, help="Output directory for patched checkpoint.")
    parser.add_argument("--manifest-out", required=True, help="Path to write patch_manifest.json.")
    parser.add_argument(
        "--donor-override-dir",
        default=None,
        help="Optional compact .safetensors bundle directory containing donor_tensors_used (never touches --donor-dir).",
    )
    args = parser.parse_args()

    rec = apply_t2(
        donor_dir=args.donor_dir,
        recipient_dir=args.recipient_dir,
        out_dir=args.out_dir,
        manifest_path=args.manifest_out,
        donor_override=None,
        donor_override_dir=args.donor_override_dir,
    )
    inv = rec["invariants"]
    print(
        json.dumps(
            {
                "status": "ok",
                "donor_source_mode": rec["provenance"]["donor_source_mode"],
                "donor_tensors_used": rec["provenance"]["donor_tensors_used"],
                "donor_tensors_total_bytes": rec["provenance"]["donor_tensors_total_bytes"],
                "changed_tensor_count": inv["changed_tensor_count"],
                "changed_params": inv["changed_params"],
                "overall_relative_frobenius_norm": inv["overall_relative_frobenius_norm"],
                "frozen_tensors_verified": inv["frozen_tensors_verified"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
