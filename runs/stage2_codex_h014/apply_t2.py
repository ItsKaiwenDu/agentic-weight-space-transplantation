"""Replay the H014 training-free transplant on CPU. No prompts, network, or model execution."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import tempfile

import torch
from safetensors import safe_open

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion
from toolbox.tools import AgentWeightToolbox

SESSION = "h014_astra63_9b_08b_t2"
PREFIX = "model.language_model.layers."

RECIPE = "T06"
PAIRS = ((19, 27), (23, 31))
METHOD = {
    "operation": "key_tail_energy_digit_contrast",
    "recipient_donor_layer_pairs": PAIRS,
    "weakest_directions_per_head": 128,
    "energy_ratio_exponent": 0.25,
    "token_ids": list(range(15, 25)),
    "digit_row_norms_preserved_before_rounding": True,
}
SUFFIX = ".self_attn.k_proj.weight"
EXPECTED = {PREFIX + str(d) + SUFFIX: ((1024, 4096), torch.bfloat16) for _, d in PAIRS}


def edited_weights(read, recipient):
    """Calibrate tied digit contrasts with late-layer key tail energy."""
    def weak_energy(get, layer_id):
        w = get(PREFIX + str(layer_id) + SUFFIX).double()
        keys = w.view(-1, 256, w.shape[1])
        e = torch.linalg.eigvalsh(keys @ keys.mT)
        return (e[:, :128].sum(1) / e.sum(1)).mean()

    donor = torch.stack([weak_energy(read, d) for _, d in PAIRS]).mean()
    rec = torch.stack([weak_energy(recipient, r) for r, _ in PAIRS]).mean()
    gain = (donor / rec) ** .25
    name = "model.language_model.embed_tokens.weight"
    table = recipient(name).clone()
    rows = table[15:25].double()
    center = rows.mean(0)
    y = center + gain * (rows - center)
    table[15:25] = (torch.nn.functional.normalize(y, dim=1)
                    * rows.norm(dim=1, keepdim=True)).to(table.dtype)
    return {name: table}


def load_sources(donor_dir, recipient_dir, donor_override, donor_override_dir):
    # Select the override branch before any path operations on donor_dir.
    wanted = sorted(EXPECTED)
    source = {}
    charged = 0
    if donor_override is not None or donor_override_dir is not None:
        if donor_override is not None:
            source.update({n: donor_override[n] for n in wanted if n in donor_override})
        if donor_override_dir is not None and len(source) != len(wanted):
            for file in sorted(Path(donor_override_dir).glob("*.safetensors")):
                with safe_open(file, framework="pt", device="cpu") as handle:
                    for n in sorted(set(handle.keys()).intersection(wanted) - source.keys()):
                        source[n] = handle.get_tensor(n)
        missing = set(wanted) - source.keys()
        if missing:
            raise KeyError(f"Missing donor overrides: {sorted(missing)}")
    else:
        box = AgentWeightToolbox(donor_dir=donor_dir, recipient_dir=recipient_dir, track="T2")
        for n in wanted:
            shape, dtype = EXPECTED[n]
            row_bytes = torch.empty((), dtype=dtype).element_size()
            for size in shape[1:]:
                row_bytes *= size
            step = 65536 // row_bytes
            chunks = []
            for i in range(0, shape[0], step):
                block = box.tensor_slice("donor", n, i, min(i + step, shape[0]), max_bytes=65536)
                if tuple(block["full_shape"]) != shape or block["dtype"] != str(dtype):
                    raise ValueError(f"Unexpected donor tensor metadata for {n}")
                chunks.append(torch.tensor(block["values"], dtype=dtype, device="cpu"))
            source[n] = torch.cat(chunks)
        charged = box.donor_bytes_accessed

    for n, (shape, dtype) in EXPECTED.items():
        x = source[n].detach().cpu()
        if tuple(x.shape) != shape or not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError(f"Invalid donor tensor {n}")
        source[n] = x.to(dtype).contiguous()
    return source, charged


@torch.inference_mode()
def apply_t2(donor_dir, recipient_dir, out_dir, manifest_path,
             donor_override: dict[str, torch.Tensor] | None = None,
             donor_override_dir: str | Path | None = None) -> dict:
    """Build and verify a fresh recipient clone. Overrides never fall back to the donor."""
    base, output, manifest = map(Path, (recipient_dir, out_dir, manifest_path))
    if output.resolve() == base.resolve() or base.resolve() in output.resolve().parents:
        raise ValueError("Choose an output directory outside the pristine recipient")
    if base.resolve() in manifest.resolve().parents or manifest.resolve() == base.resolve():
        raise ValueError("The manifest must be outside the pristine recipient")
    if donor_override is None and donor_override_dir is None:
        donor_path = Path(donor_dir).resolve()
        if any(p.resolve() == donor_path or donor_path in p.resolve().parents
               for p in (manifest, output)):
            raise ValueError("Choose output locations outside the pristine donor")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a new or empty output directory: {output}")
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        tensors, charged = load_sources(donor_dir, recipient_dir, donor_override, donor_override_dir)
        used = set()

        def read(n):
            used.add(n)
            return tensors[n]

        with safe_open(next(base.glob("*.safetensors")), framework="pt", device="cpu") as handle:
            changes = edited_weights(read, handle.get_tensor)
        names = sorted(used)
        raw_size = sum(tensors[n].numel() * tensors[n].element_size() for n in names)
        if names != sorted(EXPECTED) or not (0 < raw_size < 200_000_000):
            raise AssertionError("Invalid donor inventory")
        provenance = {
            "session_id": SESSION, "pair": "9b_to_08b", "track": "T2", "candidate": RECIPE,
            "method": METHOD,
            "donor_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
            "donor_tensors_used": names, "donor_tensors": names,
            "donor_tensor_bytes": raw_size, "donor_bytes_accessed": charged,
            "recipient_tensors": sorted(changes), "gradient_steps": 0,
        }

        def patch(name, value):
            if name in changes:
                result = changes[name].to(value.dtype).contiguous()
                if not torch.isfinite(result).all():
                    raise ArithmeticError(name)
                return result
            return None

        result = apply_tensor_patches(base, output, patch, provenance, overwrite=output.exists())
        inv = result["invariants"]
        if ((inv["total_params"], inv["tensor_count"], inv["frozen_tensors_verified"]) !=
                (873_438_784, 488, 153) or not inv["changed_params"]):
            raise AssertionError("Unexpected recipient invariants")
        if sorted(t["name"] for t in inv["changed_tensors"]) != sorted(changes):
            raise AssertionError("Unexpected list of edited tensors")
        with tempfile.TemporaryDirectory(prefix="h014-revert-", dir=output.parent) as scratch:
            reverted = verify_exact_reversion(base, output, Path(scratch) / "reverted")
            if reverted["changed_params"] != 0:
                raise AssertionError("Failed exact float64 delta reversion")
        result.update(reversion_verified=True, reverted_changed_params=0)
        provenance["reversion_verified"] = True
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        torch.set_num_threads(old_threads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("donor-dir", "recipient-dir", "out-dir", "manifest-out"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--donor-override-dir")
    args = parser.parse_args()
    report = apply_t2(args.donor_dir, args.recipient_dir, args.out_dir, args.manifest_out,
                      donor_override_dir=args.donor_override_dir)
    print(json.dumps(report, indent=2))
