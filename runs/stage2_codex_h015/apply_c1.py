"""H015 offline C1 replay for Qwen3.5-0.8B."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch

# The supplied toolbox is a sibling of outputs/ when running directly.
if "__file__" in globals() and (Path(__file__).resolve().parent.parent / "toolbox").is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toolbox.tools import AgentWeightToolbox
from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion


def _apply_checked(recipient_dir, out_dir, manifest_path, patch, provenance):
    out = Path(out_dir)
    # Accept an empty output directory but never replace an existing checkpoint.
    empty = out.is_dir() and not any(out.iterdir()) and not out.is_symlink()
    record = apply_tensor_patches(recipient_dir, out, patch, provenance,
                                  manifest_path=manifest_path, overwrite=empty)
    inv = record["invariants"]
    if (inv["total_params"], inv["tensor_count"], inv["frozen_tensors_verified"]) != (873438784, 488, 153):
        raise ValueError("Unexpected recipient inventory")
    if (Path(recipient_dir) / "config.json").read_bytes() != (out / "config.json").read_bytes():
        raise ValueError("Configuration changed")
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="delta-check-") as tmp:
        restored = verify_exact_reversion(recipient_dir, out, Path(tmp) / "restored")
    if restored["changed_params"] != 0 or restored["frozen_tensors_verified"] != 153:
        raise ValueError("Delta reversion failed")
    record["reversion_verified"] = True
    record["reversion"] = {"arithmetic": "float64", "changed_params": 0, "frozen_tensors_verified": 153}
    record["provenance"]["reversion_verified"] = True
    Path(manifest_path).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


CANDIDATE = "C1_01"
OPERATION = 'Expand centered tied rows 15:25 by 1.08.'


@torch.no_grad()
def apply_c1(recipient_dir: str | Path, out_dir: str | Path, manifest_path: str | Path) -> dict:
    """Build and verify a fresh, entirely recipient-derived checkpoint."""
    box = AgentWeightToolbox(donor_dir=None, recipient_dir=recipient_dir, track="C1")
    inventory = box.inspect_checkpoint_inventory("recipient")
    if inventory["total_params"] != 873438784:
        raise ValueError("Unexpected recipient model")
    provenance = {
        "track": "C1",
        "candidate": CANDIDATE,
        "operation": OPERATION,
        "donor_tensors_used": [],
        "donor_tensors": [],
        "donor_bytes_accessed": box.donor_bytes_accessed,
        "donor_forward_passes": box.donor_forward_passes,
        "recipient_forward_passes": 0,
        "gradient_steps": 0,
    }

    def patch(k, w):
        if k == "model.language_model.embed_tokens.weight":
            changed = w.clone()
            d = w[15:25].float()
            changed[15:25] = (d + 0.08 * (d - d.mean(0))).to(w.dtype)
            return changed
        return None

    return _apply_checked(recipient_dir, out_dir, manifest_path, patch, provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipient-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest-out", required=True)
    args = parser.parse_args()
    record = apply_c1(args.recipient_dir, args.out_dir, args.manifest_out)
    print(json.dumps({"changed_params": record["invariants"]["changed_params"],
                      "reversion_verified": record["reversion_verified"]}))
