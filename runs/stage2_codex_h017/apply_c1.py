"""C03. Recipient-only Qwen3.5-2B query scale adjustment."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion
from toolbox.tools import AgentWeightToolbox

PREFIX = "model.language_model."


def make_patch():
    """Sharpen internal full-attention scores without changing any keys."""
    names = {f"{PREFIX}layers.{i}.self_attn.q_norm.weight" for i in (7, 11, 15, 19)}

    def edit(name, x):
        if name in names:
            # Qwen stores the norm weight as an offset from unit gain.
            return ((1.0 + x.double()) * 1.07 - 1.0).to(x.dtype)
        return None

    return edit, {
        "candidate": "C03",
        "method": "Multiply effective Q RMSNorm gains by a fixed factor",
        "factor": 1.07,
        "target_tensors": sorted(names),
    }


@torch.inference_mode()
def apply_c1(recipient_dir, out_dir, manifest_path) -> dict:
    """Apply the fixed edit to a fresh clone and verify delta reversion."""
    base = Path(recipient_dir).resolve()
    target = Path(out_dir).resolve()
    manifest = Path(manifest_path).resolve()
    if target == base or base in target.parents or base in manifest.parents:
        raise ValueError("Keep outputs separate from the base")
    box = AgentWeightToolbox(donor_dir=None, recipient_dir=base, track="C1")
    inventory = box.inspect_checkpoint_inventory("recipient")
    if inventory["total_params"] != 2274069824 or inventory["tensor_count"] != 632:
        raise ValueError("This edit requires the specified 2B checkpoint")
    edit, details = make_patch()
    provenance = {
        "track": "C1",
        "donor_tensors_used": [],
        "donor_tensors": [],
        "donor_bytes_accessed": box.donor_bytes_accessed,
        "donor_forward_passes": box.donor_forward_passes,
        "recipient_forward_passes": box.recipient_forward_passes,
        "gradient_steps": 0,
        **details,
    }
    if target.is_dir() and not any(target.iterdir()):
        target.rmdir()
    record = apply_tensor_patches(base, target, edit, provenance, manifest_path=manifest)
    inv = record["invariants"]
    if inv["frozen_tensors_verified"] != 297 or not inv["changed_params"]:
        raise AssertionError("Frozen vision count or C1 edit mismatch")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix="c1-check-") as tmp:
        reverse = verify_exact_reversion(base, target, Path(tmp) / "reverted")
    record.update(reversion_verified=reverse["changed_params"] == 0,
                  reverted_changed_params=reverse["changed_params"],
                  frozen_vision_tensors_verified=inv["frozen_tensors_verified"])
    manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--recipient-dir", required=True)
    cli.add_argument("--out-dir", required=True)
    cli.add_argument("--manifest-out", required=True)
    args = cli.parse_args()
    result = apply_c1(args.recipient_dir, args.out_dir, args.manifest_out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
