"""Replay C01 for h008_astra63_t1_s1. Requires the supplied toolbox and local weights."""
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

EMB = 'model.language_model.embed_tokens.weight'


def commit(recipient_dir, out_dir, manifest_path, edit, prov, toolbox):
    """Clone, patch, enforce storage invariants, and test fp64 delta reversal."""
    out = Path(out_dir).resolve()
    base = Path(recipient_dir).resolve()
    manifest = Path(manifest_path).resolve()
    for original in (base, toolbox.donor_dir):
        if original is not None and any(
            dest == original or original in dest.parents for dest in (out, manifest)
        ):
            raise ValueError("Output paths must be outside the input checkpoints")

    def cast_edit(name, weight):
        value = edit(name, weight)
        if value is None:
            return None
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite patch in {name}")
        return value.to(dtype=weight.dtype).contiguous()

    result = apply_tensor_patches(base, out, cast_edit, prov, manifest_path=manifest)
    inv = result["invariants"]
    if inv["total_params"] != 873438784 or inv["frozen_tensors_verified"] != 153:
        raise AssertionError("Unexpected parameter or frozen tensor count")
    with tempfile.TemporaryDirectory(prefix="reversion_", dir=out.parent) as tmp:
        rev = verify_exact_reversion(base, out, Path(tmp) / "restored")
        if rev["changed_params"] or rev["frozen_tensors_verified"] != 153:
            raise AssertionError("Failed exact reversion")

    result.update(
        reversion_verified=True,
        reverted_changed_params=rev["changed_params"],
        donor_bytes_accessed=toolbox.donor_bytes_accessed,
        donor_forward_passes=toolbox.donor_forward_passes,
        recipient_forward_passes=toolbox.recipient_forward_passes,
    )
    manifest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def layout(prov):
    # IDs for six alignment cues and three forms of the step heading.
    factors = {
        9772: 0.78, 47808: 0.78, 6403: 0.78, 5117: 0.78,
        49222: 0.78, 11795: 0.78, 8046: 0.84, 14392: 0.84, 2923: 0.84,
    }
    prov.update(
        recipient_tensors=[EMB], row_factors=factors,
        formula="Scale linked heading/layout rows by group"
    )

    def patch(k, w):
        if k == EMB:
            y = w.clone()
            for i, a in factors.items():
                y[i] = (w[i].float() * a).to(w.dtype)
            return y

    return patch


@torch.no_grad()
def apply_c1(recipient_dir, out_dir, manifest_path) -> dict:
    """Write a fresh checkpoint and a manifest, then return the verified record."""
    prov = {"session_id": "h008_astra63_t1_s1", "track": "C1", "candidate": "C01",
            "method": "layout", "donor_tensors": []}
    tb = AgentWeightToolbox(donor_dir=None, recipient_dir=recipient_dir, track="C1")
    edit = layout(prov)
    return commit(recipient_dir, out_dir, manifest_path, edit, prov, tb)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipient-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest-out", dest="manifest_path", required=True)
    args = parser.parse_args()
    result = apply_c1(**vars(args))
    print(json.dumps({"candidate": "C01", "changed_params": result["invariants"]["changed_params"],
                      "reversion_verified": result["reversion_verified"],
                      "donor_bytes_accessed": result["donor_bytes_accessed"]}))


if __name__ == "__main__":
    main()
