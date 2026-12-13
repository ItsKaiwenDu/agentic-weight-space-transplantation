"""Donor-free rescaling of the rotary contribution to Qwen3.5 full attention."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion
from toolbox.tools import AgentWeightToolbox

LAYERS = (3, 7, 11, 15, 19, 23)
NAMES = tuple(f"model.language_model.layers.{i}.self_attn.{qk}_norm.weight"
              for i in LAYERS for qk in ("q", "k"))
MULTIPLIER = 1.08


@torch.no_grad()
def _apply(recipient_dir, out_dir, manifest_path, multiplier):
    if multiplier not in (1.08, 0.92):
        raise ValueError("Unsupported multiplier")
    tb = AgentWeightToolbox(donor_dir=None, recipient_dir=recipient_dir, track="C1")
    available = {t["name"] for t in tb.list_tensors("recipient", group="text_full_attn")
                 if t["shape"] == [256] and t["dtype"] == "BF16"}
    if not set(NAMES).issubset(available):
        raise ValueError("Unexpected Q/K normalization layout")
    provenance = {
        "track": "C1", "candidate": "C1_up" if multiplier > 1 else "C1_down",
        "donor_tensors": [], "recipient_tensors": list(NAMES),
        "donor_bytes_accessed": tb.donor_bytes_accessed,
        "donor_forward_passes": tb.donor_forward_passes, "recipient_forward_passes": 0,
        "layers": list(LAYERS), "coordinate_range_half_open": [0, 64],
        "positional_multiplier": multiplier,
        "formula": "BF16((1 + FP32(recipient)) * sqrt(positional_multiplier) - 1) on the indicated range",
        "edited_bf16_tensor_sha256": {},
    }

    def patch(name, weight):
        if name not in NAMES:
            return None
        result = weight.clone()
        result[:64] = ((1.0 + weight[:64].float()) * math.sqrt(multiplier) - 1.0).to(weight.dtype)
        raw = result.contiguous().view(torch.uint8).numpy().tobytes()
        provenance["edited_bf16_tensor_sha256"][name] = hashlib.sha256(raw).hexdigest()
        return result

    dst = Path(out_dir)
    empty = dst.is_dir() and not dst.is_symlink() and not any(dst.iterdir())
    data = apply_tensor_patches(base_dir=recipient_dir, out_dir=dst, patch_fn=patch,
                                provenance=provenance, manifest_path=manifest_path, overwrite=empty)
    inv = data["invariants"]
    if (inv["total_params"] != 873_438_784 or inv["frozen_tensors_verified"] != 153
            or set(provenance["edited_bf16_tensor_sha256"]) != set(NAMES)):
        raise AssertionError("Unexpected checkpoint layout")
    with tempfile.TemporaryDirectory(prefix="revert_c1_", dir=dst.parent) as work:
        undo = verify_exact_reversion(recipient_dir, dst, Path(work) / "restored")
    data["reversion_verified"] = undo["changed_params"] == 0
    data["reversion_changed_params"] = undo["changed_params"]
    data["toolbox_budget"] = tb.save_budget_report()
    if manifest_path is not None:
        Path(manifest_path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def apply_c1(recipient_dir, out_dir, manifest_path) -> dict:
    """Create a new checkpoint, verify reversion, and return its manifest."""
    return _apply(recipient_dir, out_dir, manifest_path, MULTIPLIER)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("recipient-dir", "out-dir", "manifest-out"):
        cli.add_argument("--" + arg, required=True)
    args = cli.parse_args()
    record = apply_c1(args.recipient_dir, args.out_dir, args.manifest_out)
    print(json.dumps({"manifest": args.manifest_out, "changed_params": record["invariants"]["changed_params"],
                      "reversion_verified": record["reversion_verified"]}))
