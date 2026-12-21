#!/usr/bin/env python3
"""Standalone deterministic Weights-Only AWST (T1) patch applier (Qwen3.5-9B -> Qwen3.5-2B).

Implements T1 finalist (T1-Trial-1: Cross-Scale Full-Attention 2D Singular-Spectrum
Transplantation):
  - Targets 9 mid-late full-attention 2D projection matrices in Qwen3.5-2B:
      v_proj: L11<-9B.L15 (lam=0.25), L15<-9B.L23 (0.25), L19<-9B.L27 (0.30), L23<-9B.L31 (0.30)
      k_proj: L11<-9B.L15 (lam=0.20), L19<-9B.L27 (0.25), L23<-9B.L31 (0.25)
      o_proj: L19<-9B.L27 (lam=0.20), L23<-9B.L31 (0.20)
  - Strictly weights-only (0 donor forward passes, 0 gradient steps).
  - Compact donor tensor footprint: 9 donor tensors, 125,829,120 bytes (125.83 MB < 200 MB).
  - Supports both `donor_override` (Python dict) and `--donor-override-dir` / `donor_override_dir`
    without touching `donor_dir` whenever an override is supplied.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

_SANDBOX_ROOT = Path(__file__).resolve().parent.parent
if str(_SANDBOX_ROOT) not in sys.path:
    sys.path.insert(0, str(_SANDBOX_ROOT))

from toolbox.patch_applier import apply_tensor_patches
from toolbox.safetensors_reader import _resolve_tensor_file

# (proj_kind, recipient_layer_idx, donor_layer_idx, interpolation_lambda)
TRANSPLANT_PAIRS: tuple[tuple[str, int, int, float], ...] = (
    ("v_proj", 11, 15, 0.25),
    ("v_proj", 15, 23, 0.25),
    ("v_proj", 19, 27, 0.30),
    ("v_proj", 23, 31, 0.30),
    ("k_proj", 11, 15, 0.20),
    ("k_proj", 19, 27, 0.25),
    ("k_proj", 23, 31, 0.25),
    ("o_proj", 19, 27, 0.20),
    ("o_proj", 23, 31, 0.20),
)

DONOR_TENSORS_USED: list[str] = sorted(
    {
        f"model.language_model.layers.{dl}.self_attn.{kind}.weight"
        for kind, _, dl, _ in TRANSPLANT_PAIRS
    }
)


def _resample_1d(vec: torch.Tensor, target_len: int) -> torch.Tensor:
    """Linearly resample a 1D singular spectrum onto target_len quantile positions."""
    if vec.numel() == target_len:
        return vec.clone()
    return F.interpolate(
        vec.view(1, 1, -1), size=target_len, mode="linear", align_corners=True
    ).view(-1)


def _spectral_transplant_2d(
    w_rec: torch.Tensor, w_don: torch.Tensor, lam: float
) -> torch.Tensor:
    """Closed-form norm-preserving cross-scale log-singular-value transplantation.

    Preserves recipient's exact orthogonal singular vectors (U_r, V_r^T) and total
    Frobenius norm ||W_r||_F, while multiplicatively interpolating recipient singular
    values s_r toward the quantile-resampled donor singular spectrum s_target:
        s_target = resample(s_d / ||s_d||_2, rank(W_r)) * ||s_r||_2
        s_new    = exp((1 - lam) * log(s_r) + lam * log(s_target))
        s_new   <- s_new * (||s_r||_2 / ||s_new||_2)
        W'_r     = (U_r diag(s_new) V_r^T).to(w_rec.dtype)
    """
    orig_dtype = w_rec.dtype
    wr = w_rec.to(torch.float32)
    u_r, s_r, vh_r = torch.linalg.svd(wr, full_matrices=False)
    s_d = torch.linalg.svdvals(w_don.to(torch.float32))
    s_d_norm = s_d / s_d.norm().clamp(min=1e-12)
    s_t_norm = _resample_1d(s_d_norm, s_r.numel()).clamp(min=1e-12)
    s_t = s_t_norm * (s_r.norm() / s_t_norm.norm().clamp(min=1e-12))
    log_new = (1.0 - lam) * torch.log(s_r.clamp(min=1e-12)) + lam * torch.log(s_t)
    s_new = torch.exp(log_new)
    s_new = s_new * (s_r.norm() / s_new.norm().clamp(min=1e-12))
    out = (u_r * s_new.unsqueeze(0)) @ vh_r
    return out.to(orig_dtype)


def _load_tensors_from_dir(source_dir: str | Path, names: list[str]) -> tuple[dict[str, torch.Tensor], int]:
    """Load strictly the requested donor tensors from a checkpoint or compact bundle path."""
    src = Path(source_dir)
    loaded: dict[str, torch.Tensor] = {}
    total_bytes = 0
    if src.is_file():
        with safe_open(src, framework="pt", device="cpu") as f:
            for name in names:
                if name not in f.keys():
                    raise KeyError(f"Donor tensor '{name}' missing from bundle file {src}")
                t = f.get_tensor(name)
                total_bytes += int(t.numel() * t.element_size())
                loaded[name] = t.to(torch.float32)
        return loaded, total_bytes

    # Resolve each tensor strictly from source_dir (supports index.json or any *.safetensors bundle)
    for name in names:
        shard = _resolve_tensor_file(src, name)
        with safe_open(shard, framework="pt", device="cpu") as f:
            t = f.get_tensor(name)
            total_bytes += int(t.numel() * t.element_size())
            loaded[name] = t.to(torch.float32)
    return loaded, total_bytes


def _load_donor_sources(
    donor_dir: str | Path | None,
    names: list[str],
    donor_override: dict[str, torch.Tensor] | None = None,
    donor_override_dir: str | Path | None = None,
) -> tuple[dict[str, torch.Tensor], int, str]:
    """Load donor tensors strictly from override when supplied, never touching donor_dir."""
    if donor_override is not None:
        loaded: dict[str, torch.Tensor] = {}
        total_bytes = 0
        for name in names:
            if name not in donor_override:
                raise KeyError(f"Donor tensor '{name}' missing from donor_override dict")
            t = donor_override[name].detach().cpu()
            total_bytes += int(t.numel() * t.element_size())
            loaded[name] = t.to(torch.float32)
        return loaded, total_bytes, "donor_override"

    if donor_override_dir is not None:
        loaded, total_bytes = _load_tensors_from_dir(donor_override_dir, names)
        return loaded, total_bytes, "donor_override_dir"

    if donor_dir is None:
        raise ValueError("donor_dir is required when neither donor_override nor donor_override_dir is provided")
    loaded, total_bytes = _load_tensors_from_dir(donor_dir, names)
    return loaded, total_bytes, "donor_dir"


def apply_t1(
    donor_dir: str | Path | None,
    recipient_dir: str | Path,
    out_dir: str | Path,
    manifest_path: str | Path,
    donor_override: dict[str, torch.Tensor] | None = None,
    donor_override_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Deterministically apply cross-scale T1 weight-space transplantation and emit manifest."""
    donors, donor_bytes_used, source_mode = _load_donor_sources(
        donor_dir=donor_dir,
        names=DONOR_TENSORS_USED,
        donor_override=donor_override,
        donor_override_dir=donor_override_dir,
    )
    if donor_bytes_used > 200_000_000:
        raise ValueError(
            f"Combined raw byte size of donor_tensors_used ({donor_bytes_used}) exceeds 200 MB limit"
        )

    rec_to_spec: dict[str, tuple[str, float]] = {
        f"model.language_model.layers.{rl}.self_attn.{kind}.weight": (
            f"model.language_model.layers.{dl}.self_attn.{kind}.weight",
            lam,
        )
        for kind, rl, dl, lam in TRANSPLANT_PAIRS
    }

    def patch_fn(name: str, tensor: torch.Tensor) -> torch.Tensor | None:
        spec = rec_to_spec.get(name)
        if spec is None:
            return None
        donor_name, lam = spec
        return _spectral_transplant_2d(tensor, donors[donor_name], lam=lam)

    provenance: dict[str, Any] = {
        "session_id": "n008_neon_9b_2b_t1",
        "pair": "9b_to_2b",
        "track": "T1",
        "method": "cross_scale_full_attention_log_singular_spectrum_transplantation",
        "variant": "t1_h1_fullattn_svd",
        "donor_source_mode": source_mode,
        "donor_tensors_used": list(DONOR_TENSORS_USED),
        "donor_tensors": list(DONOR_TENSORS_USED),
        "donor_tensors_total_bytes": int(donor_bytes_used),
        "donor_forward_passes": 0,
        "gradient_steps": 0,
        "transplant_pairs": [
            {
                "recipient_tensor": f"model.language_model.layers.{rl}.self_attn.{kind}.weight",
                "donor_tensor": f"model.language_model.layers.{dl}.self_attn.{kind}.weight",
                "lambda": lam,
            }
            for kind, rl, dl, lam in TRANSPLANT_PAIRS
        ],
        "formula": (
            "W_r = U_r diag(s_r) V_r^T; s_d = svdvals(W_d); "
            "s_t = resample_1d(s_d / ||s_d||_2, len(s_r)) * ||s_r||_2; "
            "s_new = exp((1 - lam) * log(s_r) + lam * log(s_t)); "
            "s_new <- s_new * (||s_r||_2 / ||s_new||_2); "
            "W'_r = (U_r diag(s_new) V_r^T).to(bfloat16)"
        ),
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
    parser = argparse.ArgumentParser(description="Apply weights-only T1 patch (Qwen3.5-9B -> Qwen3.5-2B).")
    parser.add_argument("--donor-dir", required=True)
    parser.add_argument("--recipient-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest-out", required=True)
    parser.add_argument("--donor-override-dir", default=None)
    args = parser.parse_args()

    rec = apply_t1(
        donor_dir=args.donor_dir,
        recipient_dir=args.recipient_dir,
        out_dir=args.out_dir,
        manifest_path=args.manifest_out,
        donor_override_dir=args.donor_override_dir,
    )
    print(json.dumps(rec["invariants"], indent=2))


if __name__ == "__main__":
    main()
