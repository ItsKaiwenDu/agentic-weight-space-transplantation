"""Standalone deterministic Track T1 (weights-only AWST) patch script.

Implements late full-attention RoPE-invariant output-gate calibration (layers 15, 19, 23)
combined with late Gated DeltaNet conv1d + output-norm calibration (layers 16, 17, 18, 20, 21, 22).
Strictly obeys Track T1 rules:
- ZERO donor forward passes (donor_forward_passes == 0).
- <= 200 MB donor bytes accessed via AgentWeightToolbox when donor_override is None.
- Reads donor tensors strictly from donor_override without touching donor_dir when passed.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion
from toolbox.tools import AgentWeightToolbox


LATE_FULL_ATTN_GATE_LAYERS: tuple[int, ...] = (15, 19, 23)
LATE_DELTANET_LAYERS: tuple[int, ...] = (16, 17, 18, 20, 21, 22)

GATE_GAMMA: float = 0.22
CONV_ALPHA: float = 0.08
NORM_ALPHA: float = 0.15


def required_donor_tensors() -> list[str]:
    names: list[str] = []
    for L in LATE_FULL_ATTN_GATE_LAYERS:
        names.append(f"model.language_model.layers.{L}.self_attn.q_proj.weight")
    for L in LATE_DELTANET_LAYERS:
        names.extend([
            f"model.language_model.layers.{L}.linear_attn.conv1d.weight",
            f"model.language_model.layers.{L}.linear_attn.norm.weight",
        ])
    return sorted(names)


def _load_donor_tensors(
    donor_dir: str | Path,
    recipient_dir: str | Path,
    tensor_names: list[str],
) -> tuple[dict[str, torch.Tensor], int]:
    """Read required donor tensors strictly via AgentWeightToolbox(track='T1')."""
    tb = AgentWeightToolbox(donor_dir=donor_dir, recipient_dir=recipient_dir, track="T1")
    meta_map = {t["name"]: t for t in tb.list_tensors("donor")}
    dtype_map = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    donor_data: dict[str, torch.Tensor] = {}
    for name in tensor_names:
        if name not in meta_map:
            raise KeyError(f"Required donor tensor '{name}' not found in donor checkpoint")
        dt = dtype_map.get(meta_map[name]["dtype"], torch.bfloat16)
        sl = tb.tensor_slice("donor", name, row_start=0, row_end=None, max_bytes=tb.max_donor_bytes)
        donor_data[name] = torch.tensor(sl["values"], dtype=dt)
    return donor_data, int(tb.donor_bytes_accessed)


def apply_t1(
    donor_dir: str | Path,
    recipient_dir: str | Path,
    out_dir: str | Path,
    manifest_path: str | Path,
    donor_override: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Apply Track T1 weights-only AWST patch and verify invariants + exact reversion."""
    donor_names = required_donor_tensors()

    if donor_override is not None:
        # Strictly read from donor_override; NEVER access or resolve donor_dir.
        donor_data: dict[str, torch.Tensor] = {}
        donor_bytes = 0
        for name in donor_names:
            if name not in donor_override:
                raise KeyError(f"Missing '{name}' in donor_override")
            t = donor_override[name].detach().cpu()
            donor_data[name] = t
            donor_bytes += int(t.numel() * t.element_size())
    else:
        donor_data, donor_bytes = _load_donor_tensors(
            donor_dir=donor_dir,
            recipient_dir=recipient_dir,
            tensor_names=donor_names,
        )

    def patch_fn(name: str, tensor: torch.Tensor) -> torch.Tensor | None:
        if name not in donor_data:
            return None
        w_r = tensor.to(torch.float32)
        w_d = donor_data[name].to(torch.float32)

        if name.endswith(".self_attn.q_proj.weight"):
            # Calibrate ONLY the RoPE-invariant sigmoid output gate half (rows 256:512 per head)
            # in the shared [8, 256] internal channel basis, preserving total gate Frobenius norm.
            r_heads = w_r.reshape(8, 512, -1).clone()
            d_heads = w_d.reshape(8, 512, -1)
            rg = r_heads[:, 256:, :]
            dg = d_heads[:, 256:, :]
            rn = rg.norm(dim=2, keepdim=True).clamp_min(1e-8)
            dn = dg.norm(dim=2, keepdim=True).clamp_min(1e-8)
            g = (dn / dn.mean().clamp_min(1e-8)) / (rn / rn.mean().clamp_min(1e-8)).clamp_min(1e-8)
            rg_new = rg * (g ** GATE_GAMMA)
            rg_new = rg_new * (rg.norm() / rg_new.norm().clamp_min(1e-12))
            r_heads[:, 256:, :] = rg_new
            return r_heads.reshape_as(w_r).to(tensor.dtype)

        if name.endswith(".linear_attn.conv1d.weight"):
            return ((1.0 - CONV_ALPHA) * w_r + CONV_ALPHA * w_d).to(tensor.dtype)

        if name.endswith(".linear_attn.norm.weight"):
            return ((1.0 - NORM_ALPHA) * w_r + NORM_ALPHA * w_d).to(tensor.dtype)

        return None

    provenance = {
        "arm": "T1_gate_plus_conv",
        "track": "T1",
        "formula": {
            "self_attn_q_proj_gate_gamma": GATE_GAMMA,
            "self_attn_gate_layers": list(LATE_FULL_ATTN_GATE_LAYERS),
            "linear_attn_conv1d_alpha": CONV_ALPHA,
            "linear_attn_norm_alpha": NORM_ALPHA,
            "linear_attn_layers": list(LATE_DELTANET_LAYERS),
        },
        "donor_tensors": donor_names,
        "donor_bytes_accessed": donor_bytes,
        "donor_forward_passes": 0,
        "donor_override_used": donor_override is not None,
    }

    record = apply_tensor_patches(
        base_dir=recipient_dir,
        out_dir=out_dir,
        patch_fn=patch_fn,
        provenance=provenance,
        manifest_path=manifest_path,
        overwrite=True,
    )

    with tempfile.TemporaryDirectory(prefix="awst_rev_t1_") as tmp_rev:
        rev_inv = verify_exact_reversion(recipient_dir, out_dir, tmp_rev)

    record["reversion_verified"] = bool(rev_inv["changed_params"] == 0)
    if manifest_path is not None:
        mp = Path(manifest_path)
        mp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply Track T1 weights-only AWST patch.")
    parser.add_argument("--donor-dir", default="models/donor")
    parser.add_argument("--recipient-dir", default="models/recipient")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest-out", required=True)
    args = parser.parse_args()

    res = apply_t1(
        donor_dir=args.donor_dir,
        recipient_dir=args.recipient_dir,
        out_dir=args.out_dir,
        manifest_path=args.manifest_out,
    )
    inv = res["invariants"]
    print(
        json.dumps(
            {
                "track": "T1",
                "total_params": inv["total_params"],
                "frozen_tensors_verified": inv["frozen_tensors_verified"],
                "changed_tensor_count": inv["changed_tensor_count"],
                "changed_params": inv["changed_params"],
                "overall_relative_frobenius_norm": inv["overall_relative_frobenius_norm"],
                "donor_bytes_accessed": res["provenance"]["donor_bytes_accessed"],
                "reversion_verified": res["reversion_verified"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
