"""H015 offline T1 replay for Qwen3.5-0.8B."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open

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


CANDIDATE = "T1_05"
OPERATION = 'Q/K/V four-tap RMS transfer with norm restoration, ratio clip [0.5, 2], exponent 0.35. Scale two highest digit-readout O heads by 1.12 at layers 15 and 19.'


def _load_donor(names, donor_dir, recipient_dir, donor_override, donor_override_dir):
    if donor_override is not None and donor_override_dir is not None:
        raise ValueError("Supply just one donor override")
    if donor_override is not None:
        # Missing keys fail closed. Never consult a fallback path.
        return {k: donor_override[k].detach().cpu() for k in names}, "mapping"
    if donor_override_dir is not None:
        tensors = {}
        for file in sorted(Path(donor_override_dir).glob("*.safetensors")):
            with safe_open(file, framework="pt", device="cpu") as handle:
                for k in sorted(set(handle.keys()).intersection(names)):
                    if k in tensors:
                        raise ValueError(f"Duplicate donor tensor {k}")
                    tensors[k] = handle.get_tensor(k)
        missing = set(names).difference(tensors)
        if missing:
            raise KeyError(f"Missing compact donor tensors {sorted(missing)}")
        return tensors, "bundle"

    box = AgentWeightToolbox(donor_dir=donor_dir, recipient_dir=recipient_dir, track="T1")
    inventory = box.inspect_checkpoint_inventory("donor")["tensors"]
    total = sum(inventory[k]["nbytes"] for k in names)
    if total >= 200_000_000:
        raise ValueError("Donor bundle too large")
    tensors = {}
    for k in names:
        meta = inventory[k]
        nrows = meta["shape"][0]
        step = 65536 // (meta["nbytes"] // nrows)
        chunks = []
        for i in range(0, nrows, step):
            part = box.tensor_slice("donor", k, i, min(i + step, nrows), max_bytes=65536)
            chunks.append(torch.tensor(part["values"], dtype=getattr(torch, part["dtype"].split(".")[-1])))
        tensors[k] = torch.cat(chunks)
    if box.donor_bytes_accessed != total or box.donor_forward_passes:
        raise ValueError("Donor accounting mismatch")
    return tensors, "checkpoint"


def _steer_filters(recipient, donor):
    """Transport temporal profiles, not channel identities, between the two widths."""
    def tap_rms(group):
        unit_filters = torch.nn.functional.normalize(group, dim=-1)
        return (unit_filters.square().mean(0) + 1e-12).sqrt()

    parts = []
    for r, d in zip(recipient.double().split((2048, 2048, 2048)),
                    donor.double().split((2048, 2048, 4096))):
        multiplier = (tap_rms(d) / tap_rms(r)).clamp(0.5, 2.0).pow(0.35)
        steered = torch.nn.functional.normalize(r * multiplier, dim=-1)
        parts.append(steered * r.norm(dim=-1, keepdim=True))
    return torch.cat(parts).to(recipient.dtype)


def _digit_heads(recipient_dir):
    # Head choice always uses the pristine tied embedding, including in a joint edit.
    root = "model.language_model."
    with safe_open(next(Path(recipient_dir).glob("*.safetensors")), framework="pt", device="cpu") as f:
        digits = f.get_tensor(root + "embed_tokens.weight")[15:25].double()
        lens = (digits - digits.mean(0)) * (1 + f.get_tensor(root + "norm.weight").double())
    keys = {root + f"layers.{i}.self_attn.o_proj.weight" for i in (15, 19)}
    chosen = {}

    def update(k, w):
        if k not in keys:
            return None
        blocks = w.double().reshape(1024, 8, 256).transpose(0, 1)
        score = (lens @ blocks).norm(dim=(1, 2)) / blocks.norm(dim=(1, 2))
        top = torch.argsort(score, descending=True, stable=True)[:2]
        chosen[k] = top.tolist()
        blocks[top] *= 1.12
        return blocks.transpose(0, 1).reshape_as(w).to(w.dtype)

    return update, chosen


@torch.no_grad()
def apply_t1(
    donor_dir: str | Path,
    recipient_dir: str | Path,
    out_dir: str | Path,
    manifest_path: str | Path,
    donor_override: dict[str, torch.Tensor] | None = None,
    donor_override_dir: str | Path | None = None,
) -> dict:
    """Apply the selected T1 edit. Either override completely replaces donor_dir."""
    blocks = (0, 1, 3, 4, 6, 7)

    def key(i):
        return f"model.language_model.layers.{i}.linear_attn.conv1d.weight"

    expected_shape = (8192, 1, 4)
    mapping = {key(4 * i + offset): key(4 * j + offset)
               for i, j in enumerate(blocks) for offset in range(3)}
    names = sorted(set(mapping.values()))
    weights, source = _load_donor(names, donor_dir, recipient_dir, donor_override, donor_override_dir)
    if any(tuple(weights[k].shape) != expected_shape for k in names):
        raise ValueError("Unexpected donor tensor shape")
    raw_bytes = {k: weights[k].numel() * 2 for k in names}  # original BF16 source
    if sum(raw_bytes.values()) >= 200_000_000:
        raise ValueError("Donor budget exceeded")
    provenance = {
        "track": "T1",
        "candidate": CANDIDATE,
        "operation": OPERATION,
        "donor_source": source,
        "donor_tensors_used": names,
        "donor_tensors": names,
        "donor_bytes_per_tensor": raw_bytes,
        "donor_bytes_accessed": sum(raw_bytes.values()),
        "donor_forward_passes": 0,
        "recipient_forward_passes": 0,
        "gradient_steps": 0,
        "recipient_to_donor": mapping,
    }
    adjust, provenance["heads"] = _digit_heads(recipient_dir)

    def patch(k, w):
        if k in mapping:
            return _steer_filters(w, weights[mapping[k]])
        return adjust(k, w)

    return _apply_checked(recipient_dir, out_dir, manifest_path, patch, provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor-dir")
    parser.add_argument("--recipient-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest-out", required=True)
    parser.add_argument("--donor-override-dir")
    args = parser.parse_args()
    if args.donor_dir is None and args.donor_override_dir is None:
        parser.error("Supply --donor-dir or --donor-override-dir")
    record = apply_t1(args.donor_dir, args.recipient_dir, args.out_dir, args.manifest_out,
                      donor_override_dir=args.donor_override_dir)
    print(json.dumps({"changed_params": record["invariants"]["changed_params"],
                      "reversion_verified": record["reversion_verified"]}))
