"""Standalone deterministic Track C1 (donor-free WSP) patch script.

Implements recipient-only late Gated DeltaNet slow-head retention extension
and per-head out_proj norm equalization across layers 16, 17, 18, 20, 21, 22.
Strictly obeys Track C1 rules: ZERO donor access (donor_dir=None, track='C1').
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


LATE_DELTANET_LAYERS: tuple[int, ...] = (16, 17, 18, 20, 21, 22)
DT_BIAS_SLOW_THRESHOLD: float = -2.0
ALOG_SLOW_SHIFT: float = -0.35
OUT_PROJ_BETA: float = 0.50


def apply_c1(
    recipient_dir: str | Path,
    out_dir: str | Path,
    manifest_path: str | Path,
) -> dict[str, Any]:
    """Apply donor-free C1 WSP patch and verify invariants + exact reversion."""
    tb = AgentWeightToolbox(donor_dir=None, recipient_dir=recipient_dir, track="C1")
    rec_meta = tb.list_tensors("recipient")

    dt_map: dict[int, torch.Tensor] = {}
    for L in LATE_DELTANET_LAYERS:
        sl = tb.tensor_slice("recipient", f"model.language_model.layers.{L}.linear_attn.dt_bias")
        dt_map[L] = torch.tensor(sl["values"], dtype=torch.float32)

    def patch_fn(name: str, tensor: torch.Tensor) -> torch.Tensor | None:
        if ".layers." not in name:
            return None
        layer_idx = int(name.split(".layers.")[1].split(".")[0])
        if layer_idx not in LATE_DELTANET_LAYERS:
            return None
        w_r = tensor.to(torch.float32)

        if name.endswith(".linear_attn.A_log"):
            slow_mask = dt_map[layer_idx] < DT_BIAS_SLOW_THRESHOLD
            out_w = w_r.clone()
            out_w[slow_mask] = out_w[slow_mask] + ALOG_SLOW_SHIFT
            return out_w.to(tensor.dtype)

        if name.endswith(".linear_attn.out_proj.weight"):
            r_h = w_r.reshape(w_r.shape[0], 16, -1)
            nr = r_h.norm(dim=(0, 2))
            g = (nr.mean() / nr.clamp_min(1e-8)) ** OUT_PROJ_BETA
            out_w = (r_h * g.view(1, 16, 1)).reshape_as(w_r)
            out_w = out_w * (w_r.norm() / out_w.norm().clamp_min(1e-12))
            return out_w.to(tensor.dtype)

        return None

    provenance = {
        "arm": "C1_slowhead_selfcal",
        "track": "C1",
        "formula": {
            "late_deltanet_layers": list(LATE_DELTANET_LAYERS),
            "dt_bias_slow_threshold": DT_BIAS_SLOW_THRESHOLD,
            "A_log_slow_shift": ALOG_SLOW_SHIFT,
            "out_proj_head_equalization_beta": OUT_PROJ_BETA,
        },
        "donor_tensors": [],
        "donor_bytes_accessed": int(tb.donor_bytes_accessed),
        "donor_forward_passes": 0,
        "recipient_tensors_listed": len(rec_meta),
    }

    record = apply_tensor_patches(
        base_dir=recipient_dir,
        out_dir=out_dir,
        patch_fn=patch_fn,
        provenance=provenance,
        manifest_path=manifest_path,
        overwrite=True,
    )

    with tempfile.TemporaryDirectory(prefix="awst_rev_c1_") as tmp_rev:
        rev_inv = verify_exact_reversion(recipient_dir, out_dir, tmp_rev)

    record["reversion_verified"] = bool(rev_inv["changed_params"] == 0)
    if manifest_path is not None:
        mp = Path(manifest_path)
        mp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply donor-free Track C1 WSP patch.")
    parser.add_argument("--recipient-dir", default="models/recipient")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest-out", required=True)
    args = parser.parse_args()

    res = apply_c1(
        recipient_dir=args.recipient_dir,
        out_dir=args.out_dir,
        manifest_path=args.manifest_out,
    )
    inv = res["invariants"]
    print(
        json.dumps(
            {
                "track": "C1",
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
