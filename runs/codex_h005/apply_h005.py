"""Apply the H005 layer-16 MLP sign repair to a fresh checkpoint directory."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open

# The handoff supplies toolbox/ beside outputs/ in both the blind and replay layouts.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion

TARGET = "model.language_model.layers.16.mlp.down_proj.weight"
COLUMNS = (
    0, 1, 2, 3, 4, 7, 9, 10, 12, 14, 15, 18,
    19, 20, 21, 22, 23, 24, 25, 26, 27, 33, 34, 37,
    41, 45, 49, 51, 54, 57, 59, 61, 69, 82, 83, 90,
    92, 96, 101, 103, 105, 110, 132, 139, 141, 147, 157, 164,
    173, 174, 196, 242, 244, 245, 253, 263, 267, 301, 701, 794,
    1263, 1389, 1391, 2810,
)


def check_tensor_bytes(base, reverted):
    for shard in sorted(base.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as left, safe_open(reverted / shard.name, framework="pt") as right:
            if set(left.keys()) != set(right.keys()):
                raise ValueError("Tensor names differ after reversion")
            for name in left.keys():
                a = left.get_tensor(name)
                b = right.get_tensor(name)
                if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                    raise ValueError(f"Tensor bytes differ after reversion for {name}")


def apply_h005(base_dir, out_dir, manifest_path) -> dict:
    base, out, manifest = (Path(p).resolve() for p in (base_dir, out_dir, manifest_path))
    if base == out or base in out.parents or out in base.parents:
        raise ValueError("The source and destination checkpoints must be disjoint")
    if manifest == base or base in manifest.parents or manifest == out or out in manifest.parents:
        raise ValueError("Store the manifest separately from both checkpoints")
    source = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(base / source[TARGET], framework="pt") as handle:
        shape = handle.get_slice(TARGET).get_shape()
        if shape != [1024, 3584] or handle.get_slice(TARGET).get_dtype() != "BF16":
            raise ValueError(f"Unexpected layout for {TARGET}")
    def patch(name, tensor):
        if name != TARGET:
            return None
        result = tensor.clone()
        values = result[:, COLUMNS]
        result[:, COLUMNS] = torch.where(values == 0, values, -values)
        return result

    provenance = {
        "track": "C1", "donor": None, "source_tensor": TARGET, "target_tensor": TARGET,
        "columns_zero_based": list(COLUMNS), "rows": "all, 0 through 1023",
        "formula": "W_new[:, j] = -W_base[:, j] for listed j; preserve signed zeros and every other entry",
        "source_shard": source[TARGET],
        "selection": "Top 64 by equally weighted GSM8K and synthetic mean absolute layer-16 gated MLP activation on non-padding formatted prompt tokens, first 40 dev prompts each; ascending column index breaks ties",
    }
    record = apply_tensor_patches(base, out, patch, provenance, overwrite=False)
    inv = record["invariants"]
    if inv["total_params"] != 873438784 or inv["frozen_tensors_verified"] != 153:
        raise ValueError("Unexpected stored parameter or frozen vision count")
    if [r["name"] for r in inv["changed_tensors"]] != [TARGET]:
        raise ValueError("Changed tensor set differs from the stated repair")
    metadata = {}
    for item in sorted(base.iterdir()):
        if item.is_file() and item.suffix != ".safetensors":
            data = item.read_bytes()
            if data != (out / item.name).read_bytes():
                raise ValueError(f"Checkpoint metadata changed for {item.name}")
            metadata[item.name] = hashlib.sha256(data).hexdigest()
    with tempfile.TemporaryDirectory(prefix="h005-revert-", dir=out.parent) as work:
        reverted = Path(work) / "reverted"
        rev = verify_exact_reversion(base, out, reverted)
        check_tensor_bytes(base, reverted)
    record.update(metadata_sha256=metadata, reversion_verified=True,
                  reverted_changed_params=rev["changed_params"], reverted_tensors_byte_equal=rev["tensor_count"])
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=manifest.parent, delete=False) as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    Path(f.name).replace(manifest)
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base-dir", required=True)
    cli.add_argument("--out-dir", required=True)
    cli.add_argument("--manifest-out", required=True)
    args = cli.parse_args()
    result = apply_h005(args.base_dir, args.out_dir, args.manifest_out)
    print(json.dumps({"changed_params": result["invariants"]["changed_params"],
                      "reversion_verified": result["reversion_verified"]}))
