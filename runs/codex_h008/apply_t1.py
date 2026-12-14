"""Replay T03 for h008_astra63_t1_s1. Requires the supplied toolbox and local weights."""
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


def donor_reader(toolbox, override, provenance):
    """Only the specified rows of the shared embedding are needed."""
    provenance["donor_tensors"] = [EMB]
    provenance["donor_row_ranges"] = {EMB: []}
    if override is not None:
        donor = override[EMB]
        if donor.shape != (248320, 2048) or donor.dtype != torch.bfloat16:
            raise ValueError("Expected the donor's full bfloat16 embedding table")

    def get(key, start, stop):
        if key != EMB or not 0 <= start < stop <= 248320:
            raise ValueError("Unexpected donor request")
        provenance["donor_row_ranges"][key].append([start, stop])
        if override is not None:
            return donor[start:stop].detach().to(device="cpu", dtype=torch.float32)
        block = toolbox.tensor_slice(
            "donor", key, row_start=start, row_end=stop, max_bytes=65536
        )
        return torch.tensor(block["values"], dtype=torch.float32)

    return get


def spd_power(x, p):
    vals, vec = torch.linalg.eigh((x + x.T) * 0.5)
    return (vec * vals.clamp_min(1.e-12).pow(p)) @ vec.T


def framing(get, prov, mix=0.5):
    ids = [2923, 8046, 14392, 9772, 47808, 6403, 5117, 49222, 11795]
    labels = ["Ġstep", "Step", "ĠStep", "Align", "ĠAlign", "align", "Ġalign",
              "Ġvertically", "Ġvertical"]
    d = torch.cat([get(EMB, i, i + 1) for i in ids]).double()
    prov.update(
        rows=ids, token_labels=labels, mix=mix,
        formula=("Transport the normalized layout-row Gram and jointly match "
                 "the change in cross-group coupling by radial scaling.")
    )

    def patch(k, w):
        if k != EMB:
            return
        r = w[ids].double()
        x = torch.nn.functional.normalize(r)
        y = torch.nn.functional.normalize(d)
        g = x @ x.T
        h = y @ y.T
        # The first three rows represent headings, the remaining six layout cues.
        ratio = h[:3, 3:].norm() / g[:3, 3:].norm()
        gain = ((1 - mix) + mix * ratio).sqrt()
        z = spd_power((1 - mix) * g + mix * h, .5) @ spd_power(g, -.5) @ x
        proj = z * r.norm(dim=1, keepdim=True) * gain
        prov.update(cross_norm_ratio=float(ratio), radial_gain=float(gain))
        out = w.clone()
        out[ids] = proj.to(w.dtype)
        return out

    return patch


@torch.no_grad()
def apply_t1(
    donor_dir, recipient_dir, out_dir, manifest_path,
    donor_override: dict[str, torch.Tensor] | None = None,
) -> dict:
    """Write a fresh checkpoint and a manifest, then return the verified record."""
    prov = {"session_id": "h008_astra63_t1_s1", "track": "T1", "candidate": "T03",
            "method": "framing", "donor_tensors": []}

    if donor_override is None:
        tb = AgentWeightToolbox(donor_dir=donor_dir, recipient_dir=recipient_dir, track="T1")
        prov["donor_source"] = "toolbox"
    else:
        # Recipient-only toolbox, so the donor path can be inaccessible or even non-pathlike.
        tb = AgentWeightToolbox(donor_dir=None, recipient_dir=recipient_dir, track="C1")
        prov["donor_source"] = "override"
    get = donor_reader(tb, donor_override, prov)
    edit = framing(get, prov, mix=0.5)
    return commit(recipient_dir, out_dir, manifest_path, edit, prov, tb)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor-dir", required=True)
    parser.add_argument("--recipient-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest-out", dest="manifest_path", required=True)
    args = parser.parse_args()
    result = apply_t1(**vars(args))
    print(json.dumps({"candidate": "T03", "changed_params": result["invariants"]["changed_params"],
                      "reversion_verified": result["reversion_verified"],
                      "donor_bytes_accessed": result["donor_bytes_accessed"]}))


if __name__ == "__main__":
    main()
