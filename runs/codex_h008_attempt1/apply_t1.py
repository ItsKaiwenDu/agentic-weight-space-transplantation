"""Weight-only transfer of matched Qwen3.5 Q/K normalization gains."""
from __future__ import annotations

import argparse
import hashlib
import json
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
WIDTH = 64


def _sha(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _donor_slices(donor_dir, recipient_dir, override, width):
    result = {}
    if override is not None:
        # Do not even resolve/stat donor_dir in this branch.
        for name in NAMES:
            value = override[name]
            if value.shape != (256,) or value.dtype != torch.bfloat16:
                raise ValueError(f"Expected a BF16 donor vector of length 256 for {name}")
            result[name] = value.detach()[:width].to(device="cpu", dtype=torch.float32)
        return result, None

    tb = AgentWeightToolbox(donor_dir=donor_dir, recipient_dir=recipient_dir, track="T1")
    for name in NAMES:
        part = tb.tensor_slice("donor", name, row_start=0, row_end=width)
        if list(part["full_shape"]) != [256] or part["dtype"] != "torch.bfloat16":
            raise ValueError(f"Unexpected donor tensor for {name}")
        result[name] = torch.tensor(part["values"], dtype=torch.float32, device="cpu")
    return result, tb.save_budget_report()


@torch.no_grad()
def _apply(donor_dir, recipient_dir, out_dir, manifest_path, donor_override, width):
    if width not in (64, 256):
        raise ValueError("Unsupported width")
    source, budget = _donor_slices(donor_dir, recipient_dir, donor_override, width)
    provenance = {
        "track": "T1", "candidate": "T1_rope" if width == 64 else "T1_all",
        "donor_tensors": list(NAMES), "recipient_tensors": list(NAMES),
        "donor_source": "override" if donor_override is not None else "toolbox",
        "donor_bytes_accessed": 0 if budget is None else budget["donor_bytes_accessed"],
        "donor_forward_passes": 0, "recipient_forward_passes": 0,
        "layers": list(LAYERS), "coordinate_range_half_open": [0, width],
        "alpha": 0.5, "formula": "BF16((FP32(recipient) + FP32(donor)) / 2) on the indicated range",
        "source_bf16_slice_sha256": {k: _sha(v.bfloat16()) for k, v in source.items()},
        "edited_bf16_tensor_sha256": {},
    }

    def patch(name, weight):
        if name not in source:
            return None
        if weight.dtype != torch.bfloat16 or weight.shape != (256,):
            raise ValueError(f"Unexpected recipient tensor for {name}")
        result = weight.clone()
        result[:width] = ((weight[:width].float() + source[name]) * 0.5).to(weight.dtype)
        provenance["edited_bf16_tensor_sha256"][name] = _sha(result)
        return result

    # Only permit the toolbox to replace a pre-created empty output directory.
    dst = Path(out_dir)
    empty = dst.is_dir() and not dst.is_symlink() and not any(dst.iterdir())
    data = apply_tensor_patches(base_dir=recipient_dir, out_dir=dst, patch_fn=patch,
                                provenance=provenance, manifest_path=manifest_path, overwrite=empty)
    inv = data["invariants"]
    if (inv["total_params"] != 873_438_784 or inv["frozen_tensors_verified"] != 153
            or set(provenance["edited_bf16_tensor_sha256"]) != set(NAMES)):
        raise AssertionError("Unexpected checkpoint layout")
    with tempfile.TemporaryDirectory(prefix="revert_t1_", dir=dst.parent) as work:
        undo = verify_exact_reversion(recipient_dir, dst, Path(work) / "restored")
    data["reversion_verified"] = undo["changed_params"] == 0
    data["reversion_changed_params"] = undo["changed_params"]
    data["toolbox_budget"] = budget
    if manifest_path is not None:
        Path(manifest_path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def apply_t1(donor_dir, recipient_dir, out_dir, manifest_path,
             donor_override: dict[str, torch.Tensor] | None = None) -> dict:
    """Create a new checkpoint, verify reversion, and return its manifest."""
    return _apply(donor_dir, recipient_dir, out_dir, manifest_path, donor_override, WIDTH)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("donor-dir", "recipient-dir", "out-dir", "manifest-out"):
        cli.add_argument("--" + arg, required=True)
    args = cli.parse_args()
    record = apply_t1(args.donor_dir, args.recipient_dir, args.out_dir, args.manifest_out)
    print(json.dumps({"manifest": args.manifest_out, "changed_params": record["invariants"]["changed_params"],
                      "reversion_verified": record["reversion_verified"]}))
