"""T02. Transfer Q/K position-frequency gains from Qwen3.5-9B to Qwen3.5-2B."""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion
from toolbox.tools import AgentWeightToolbox

PREFIX = "model.language_model.layers."
CAP = 200_000_000
# Preserve phase within each group of four. Exclude the final readout block.
ATTENTION = {3: 3, 7: 7, 11: 15, 15: 19, 19: 27}


def qk(layer):
    return [f"{PREFIX}{layer}.self_attn.{s}_norm.weight" for s in ("q", "k")]


def donor_shapes():
    return {name: (256,) for layer in ATTENTION.values() for name in qk(layer)}


def profile(q, k):
    """RMS gain of each rotary frequency relative to the nonrotary channels."""
    product = q * k
    pairs = product[:64].reshape(2, 32)
    base = product[64:].square().mean().sqrt().clamp_min(1e-15)
    return pairs.square().mean(0).sqrt() / base


def make_patch(donor, base):
    from safetensors import safe_open
    from toolbox.safetensors_reader import _resolve_tensor_file

    def effective(name):
        with safe_open(_resolve_tensor_file(base, name), framework="pt", device="cpu") as f:
            return 1.0 + f.get_tensor(name).double()

    replacements = {}
    for i, j in ATTENTION.items():
        rec = [effective(n) for n in qk(i)]
        src = [1.0 + donor[n] for n in qk(j)]
        ratio = profile(*src) / profile(*rec).clamp_min(1e-15)
        # Split a 60% log-space interpolation evenly across Q and K.
        scale = ratio.clamp(0.64, 1.5625).pow(0.30).repeat(2)
        for name, w in zip(qk(i), rec):
            w[:64] *= scale
            replacements[name] = (w - 1.0).to(torch.bfloat16)

    def edit(name, x):
        return replacements.get(name)

    return edit, {
        "candidate": "T02",
        "method": "Paired rotary Q/K product gain relative to nonrotary RMS",
        "recipient_to_donor_layer": {str(i): j for i, j in ATTENTION.items()},
        "rotary_pairs": [[i, i + 32] for i in range(32)],
        "clip": [0.64, 1.5625],
        "gain_exponent_per_norm": 0.30,
        "target_tensors": sorted(replacements),
    }


def _source(donor_dir, recipient_dir, override, bundle):
    """Choose a single source before any path operations on the original donor."""
    if override is not None and bundle is not None:
        raise ValueError("Specify at most one override source")
    specs = donor_shapes()
    names = sorted(specs)
    sizes = {name: 2 * math.prod(specs[name]) for name in names}
    size = sum(sizes.values())
    if size >= CAP:
        raise ValueError("Donor selection exceeds the compact bundle limit")

    box = None
    if override is not None:
        mode = "mapping"
    else:
        if bundle is not None:
            mode, source = "bundle", bundle
        else:
            mode, source = "checkpoint", donor_dir
        box = AgentWeightToolbox(donor_dir=source, recipient_dir=recipient_dir, track="T1")
        inventory = box.inspect_checkpoint_inventory("donor")["tensors"]

    tensors = {}
    for name in names:
        shape = specs[name]
        if override is not None:
            x = override[name].detach().cpu()
        else:
            info = inventory[name]
            if tuple(info["shape"]) != shape or info["dtype"] != "BF16":
                raise ValueError(f"Unexpected donor metadata for {name}")
            stride = 65_536 // (sizes[name] // shape[0])
            x = torch.empty(shape, dtype=torch.bfloat16, device="cpu")
            for start in range(0, shape[0], stride):
                end = min(start + stride, shape[0])
                block = box.tensor_slice("donor", name, start, end, max_bytes=65_536)
                x[start:end] = torch.tensor(block["values"], dtype=x.dtype, device="cpu")
        if tuple(x.shape) != shape or not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError(f"Invalid donor tensor {name}")
        tensors[name] = x.double()
    if box is not None and box.donor_bytes_accessed != size:
        raise RuntimeError("Unexpected donor byte count")
    meta = {
        "track": "T1",
        "pair": "9b_to_2b",
        "source": mode,
        "donor_tensors_used": names,
        "donor_tensors": names,
        "donor_bytes_by_tensor": sizes,
        "donor_bytes_accessed": size,
        "donor_forward_passes": 0,
        "recipient_forward_passes": 0,
        "gradient_steps": 0,
    }
    return tensors, meta


@torch.inference_mode()
def apply_t1(donor_dir, recipient_dir, out_dir, manifest_path,
             donor_override: dict[str, torch.Tensor] | None = None,
             donor_override_dir: str | Path | None = None) -> dict:
    """Create a new checkpoint and verify exact float64 delta subtraction."""
    base = Path(recipient_dir).resolve()
    target = Path(out_dir).resolve()
    manifest = Path(manifest_path).resolve()
    if base == target or base in target.parents or base in manifest.parents:
        raise ValueError("Keep outputs separate from the base")
    if donor_override is None and donor_override_dir is None:
        source = Path(donor_dir).resolve()
        if target == source or source in target.parents or source in manifest.parents:
            raise ValueError("Keep outputs separate from the donor")
    donor, provenance = _source(donor_dir, base, donor_override, donor_override_dir)
    edit, details = make_patch(donor, base)
    provenance.update(details)
    if target.is_dir() and not any(target.iterdir()):
        target.rmdir()
    record = apply_tensor_patches(base, target, edit, provenance, manifest_path=manifest)
    inv = record["invariants"]
    if (inv["total_params"], inv["tensor_count"], inv["frozen_tensors_verified"]) != (2274069824, 632, 297):
        raise AssertionError("Unexpected recipient architecture")
    if not inv["changed_params"]:
        raise AssertionError("No recipient parameters changed")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix="t1-check-") as tmp:
        reverse = verify_exact_reversion(base, target, Path(tmp) / "reverted")
    record.update(reversion_verified=reverse["changed_params"] == 0,
                  reverted_changed_params=reverse["changed_params"],
                  frozen_vision_tensors_verified=inv["frozen_tensors_verified"])
    manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--donor-dir")
    cli.add_argument("--recipient-dir", required=True)
    cli.add_argument("--out-dir", required=True)
    cli.add_argument("--manifest-out", required=True)
    cli.add_argument("--donor-override-dir")
    args = cli.parse_args()
    if not args.donor_dir and not args.donor_override_dir:
        cli.error("A donor checkpoint or compact donor bundle is required")
    result = apply_t1(args.donor_dir, args.recipient_dir, args.out_dir, args.manifest_out,
                      donor_override_dir=args.donor_override_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
