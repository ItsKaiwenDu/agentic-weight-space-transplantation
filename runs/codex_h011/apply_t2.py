"""Replay the selected H011 text-only AWST intervention without any development data.

The 16 prompt-derived means and the eight head choices are fixed. All donor
weights, including the decay and convolution values, come from the input arm.
Use a fresh output directory. The base checkpoint is never written in place.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from safetensors import safe_open

if __name__ == "__main__" or "toolbox" not in sys.modules:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion
from toolbox.tools import AgentWeightToolbox

PREFIX = "model.language_model.layers."


def _read_donor(donor_dir, recipient_dir, donor_override, specs):
    """Use only the specified slices. Skip all donor filesystem access for the C5 arm."""
    inspector = None
    if donor_override is None:
        inspector = AgentWeightToolbox(donor_dir=donor_dir, recipient_dir=recipient_dir, track="T2")
    blocks = {}
    for name, (shape, dtype, start, end) in sorted(specs.items()):
        if donor_override is not None:
            tensor = donor_override[name]
            if tuple(tensor.shape) != shape or tensor.dtype != dtype:
                raise ValueError(f"Unexpected override shape or dtype for {name}")
            data = tensor[start:end].detach().to(device="cpu", dtype=torch.float32)
        else:
            part = inspector.tensor_slice("donor", name, start, end, max_bytes=65536)
            if tuple(part["full_shape"]) != shape or part["dtype"] != str(dtype):
                raise ValueError(f"Unexpected donor shape or dtype for {name}")
            data = torch.tensor(part["values"], dtype=torch.float32)
        blocks[name] = data
    return blocks, inspector


TRIAL = "T02"
METHOD = "Digit-conditioned Gated DeltaNet decay and temporal filter transfer"
CALIBRATION = {
    "1.2": [
        -1.4482511281967163,
        -1.2194738388061523
    ],
    "1.11": [
        -2.2216312885284424,
        -2.1284992694854736
    ],
    "1.13": [
        -1.7307686805725098,
        -1.6423213481903076
    ],
    "2.13": [
        -1.0623323917388916,
        -1.1146700382232666
    ],
    "4.1": [
        -2.5248827934265137,
        -2.2972981929779053
    ],
    "6.11": [
        -1.1431258916854858,
        -1.0203044414520264
    ],
    "18.7": [
        -3.266263723373413,
        -3.770845890045166
    ],
    "20.11": [
        -3.0290729999542236,
        -4.064493656158447
    ]
}

# CALIBRATION maps layer.head to mean in_proj_a preactivations (recipient, donor)
# at digit positions in the 32 carry prompts. It is constant across replay arms.
FIELDS = {
    "A_log": ((16,), torch.float32, 0, 16),
    "dt_bias": ((16,), torch.bfloat16, 0, 16),
    "in_proj_a.weight": ((16, 2048), torch.bfloat16, 0, 16),
    "conv1d.weight": ((6144, 1, 4), torch.bfloat16, 0, 6144),
}


def _stem(layer):
    return PREFIX + str(layer) + ".linear_attn."


def _specs():
    layers = sorted({int(k.split(".")[0]) for k in CALIBRATION})
    return {_stem(i) + suffix: spec for i in layers for suffix, spec in FIELDS.items()}


TARGETS = set(_specs())


def _build_patch(donor, recipient_dir):
    base = Path(recipient_dir)
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    old = {}
    for shard in sorted({index[n] for n in TARGETS}):
        with safe_open(base / shard, framework="pt", device="cpu") as f:
            for name in sorted(TARGETS):
                if index[name] == shard:
                    old[name] = f.get_tensor(name).float()
    new = {k: v.clone() for k, v in old.items()}
    for code, (r_mean, d_mean) in CALIBRATION.items():
        layer, h = map(int, code.split("."))
        A, B, U, C = (_stem(layer) + p for p in FIELDS)
        r_a, r_b, r_u = old[A][h], old[B][h], old[U][h]
        d_a, d_b, d_u = donor[A][h], donor[B][h], donor[U][h]

        # Blend log decay rates at the measured gate inputs. Solve for A_log
        # after adjusting the gate slope and bias, instead of adding two rates.
        r_rate = r_a.exp() * F.softplus(r_b + r_mean)
        d_rate = d_a.exp() * F.softplus(d_b + d_mean)
        slope = (d_u.norm() / r_u.norm()).clamp(.8, 1.2).pow(.4)
        bias = r_b.lerp(d_b, .30)
        log_rate = r_rate.log().lerp(d_rate.log(), .75)
        new[A][h] = log_rate - F.softplus(bias + r_mean * slope).log()
        new[B][h] = bias
        new[U][h] = slope * r_u

        # One Q, K and V group of 128 channels per selected head.
        ix = torch.cat([torch.arange(128 * h, 128 * (h + 1)) + offset
                        for offset in (0, 2048, 4096)])
        raw = old[C][ix]
        mixed = raw.lerp(donor[C][ix], .20)
        new[C][ix] = raw.norm(dim=-1, keepdim=True) * F.normalize(mixed, dim=-1)

    def patch(name, tensor):
        return new[name].to(tensor.dtype) if name in new else None

    return patch


@torch.inference_mode()
def apply_t2(donor_dir, recipient_dir, out_dir, manifest_path,
             donor_override: dict[str, torch.Tensor] | None = None) -> dict:
    """Create a fresh checkpoint and return its audited patch manifest."""
    out = Path(out_dir).resolve()
    base = Path(recipient_dir).resolve()
    if out == base or base in out.parents:
        raise ValueError("Choose an output directory outside the base checkpoint.")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Output directory must be empty or new: {out}")
    specs = _specs()
    donor, inspector = _read_donor(donor_dir, recipient_dir, donor_override, specs)
    if inspector is not None and inspector.donor_dir in (out, *out.parents):
        raise ValueError("Choose an output directory outside the donor checkpoint.")
    provenance = dict(session_id="h011_astra63_t2_s2", track="T2", trial=TRIAL,
                      method=METHOD, donor_tensors=sorted(specs),
                      donor_override=donor_override is not None, calibration=CALIBRATION,
                      calibration_source="carry_add_sub 0240-0271, digit positions, prompt only",
                      coefficients=dict(log_rate=.75, slope_power=.4, slope_clip=[.8, 1.2],
                                        bias=.30, filter_shape=.20),
                      donor_bytes_accessed=inspector.donor_bytes_accessed if inspector is not None else 0)
    patch = _build_patch(donor, recipient_dir)
    manifest = apply_tensor_patches(base, out, patch, provenance, manifest_path, overwrite=out.exists())
    inv = manifest["invariants"]
    if inv["total_params"] != 873438784 or inv["frozen_tensors_verified"] != 153:
        raise AssertionError("Recipient architecture or frozen vision invariant failed")
    if set(t["name"] for t in inv["changed_tensors"]) - set(TARGETS):
        raise AssertionError("Unexpected edited key")
    with TemporaryDirectory(dir=out.parent, prefix=".verify_t2_") as scratch:
        rev = verify_exact_reversion(base, out, Path(scratch) / "reverted")
    if rev["changed_params"] or rev["frozen_tensors_verified"] != 153:
        raise AssertionError("Reversion failed")
    manifest["reversion_verified"] = True
    manifest["reverted_changed_params"] = rev["changed_params"]
    if inspector is not None:
        manifest["donor_inspection"] = inspector.save_budget_report()["events"]
    if manifest_path is not None:
        Path(manifest_path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--donor-dir", required=True)
    cli.add_argument("--recipient-dir", required=True)
    cli.add_argument("--out-dir", required=True)
    cli.add_argument("--manifest-out", required=True)
    args = cli.parse_args()
    result = apply_t2(args.donor_dir, args.recipient_dir, args.out_dir, args.manifest_out)
    print(json.dumps({"changed_params": result["invariants"]["changed_params"],
                      "overall_relative_frobenius_norm": result["invariants"]["overall_relative_frobenius_norm"],
                      "reversion_verified": result["reversion_verified"]}))
