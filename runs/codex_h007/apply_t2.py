"""Replay the H007 T2 decay-rate transplant using a frozen head assignment."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion
from toolbox.safetensors_reader import _list_checkpoint_tensors, _resolve_tensor_file, sha256_file
from toolbox.tools import AgentWeightToolbox

LAYERS = (8, 9, 10, 12, 13, 14)
HEAD_MAP = {8: [0, 9, 2, 3, 4, 5, 6, 7, 8, 1, 10, 11, 12, 13, 14, 15],
 9: [13, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 14, 15],
 10: [0, 12, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 13, 14, 15],
 12: [5, 1, 2, 3, 4, 8, 6, 7, 12, 9, 10, 11, 13, 0, 14, 15],
 13: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 11, 12, 10, 14, 15],
 14: [0, 8, 2, 3, 4, 5, 6, 1, 7, 9, 10, 11, 12, 13, 14, 15]}

ALPHA = 0.25
SUFFIX_DTYPES = {"A_log": torch.float32, "dt_bias": torch.bfloat16}


def tensor_name(layer, suffix):
    return f"model.language_model.layers.{layer}.linear_attn.{suffix}"


def source_keys():
    return [tensor_name(layer, suffix) for layer in LAYERS for suffix in SUFFIX_DTYPES]


def checked_override(override):
    """Validate each externally supplied donor tensor before numerical use."""
    result = {}
    for layer in LAYERS:
        for suffix, dtype in SUFFIX_DTYPES.items():
            key = tensor_name(layer, suffix)
            value = override[key]
            if tuple(value.shape) != (16,) or value.dtype != dtype:
                raise ValueError(f"{key} must have shape (16,) and dtype {dtype}")
            result[key] = value.detach().to(device="cpu")
    return result


def read_live_constants(tool):
    values = {}
    for layer in LAYERS:
        for suffix, dtype in SUFFIX_DTYPES.items():
            key = tensor_name(layer, suffix)
            item = tool.tensor_slice("donor", key, row_start=0, row_end=16)
            if item["full_shape"] != [16] or item["dtype"] != str(dtype):
                raise ValueError(f"Unexpected donor shape or dtype for {key}")
            values[key] = torch.tensor(item["values"], dtype=dtype)
    return values


def read_recipient_tensor(base, name):
    with safe_open(_resolve_tensor_file(base, name), framework="pt", device="cpu") as handle:
        return handle.get_tensor(name)


def same_tensor_bytes(base, other, names):
    """Also distinguish positive and negative zero in the reversion check."""
    base_map = _list_checkpoint_tensors(base)
    other_map = _list_checkpoint_tensors(other)
    with ExitStack() as stack:
        handles = {}
        for name in names:
            pair = []
            for mapping in (base_map, other_map):
                path = mapping[name]
                if path not in handles:
                    handles[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                pair.append(handles[path].get_tensor(name).reshape(-1).view(torch.uint8))
            if not torch.equal(*pair):
                raise AssertionError(f"Tensor bytes differ for {name}")


def tensor_digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def transplant(donor_dir, recipient_dir, out_dir, manifest_path, donor_override, head_map, alpha):
    if set(head_map) != set(LAYERS) or any(sorted(head_map[i]) != list(range(16)) for i in LAYERS):
        raise ValueError("Each target layer requires a one-to-one assignment of all 16 heads")
    if not (0 < alpha <= 1):
        raise ValueError("Expected a positive interpolation strength no greater than one")
    base, out, mp = (Path(path).resolve() for path in (recipient_dir, out_dir, manifest_path))
    pristine = [base]
    if donor_override is None:
        pristine.append(Path(donor_dir).resolve())
    if any(out == p or out in p.parents or p in out.parents or mp == p or p in mp.parents
           for p in pristine):
        raise ValueError("Output and manifest must be separate from the pristine checkpoint trees")
    if mp == out or mp in out.parents:
        raise ValueError("The output checkpoint needs a separate manifest filename")
    if out in mp.parents and (base / mp.relative_to(out)).exists():
        raise ValueError("Manifest would replace a checkpoint file")
    if out.exists():
        raise FileExistsError(out)

    if donor_override is None:
        tool = AgentWeightToolbox(donor_dir, base, track="T2")
        constants = read_live_constants(tool)
        donor_bytes = tool.save_budget_report()["donor_bytes_accessed"]
    else:
        constants = checked_override(donor_override)
        donor_bytes = 0
    if not all(torch.isfinite(x).all() for x in constants.values()):
        raise ValueError("Nonfinite donor decay constant")
    edits, layer_records = {}, []
    for layer in LAYERS:
        key_a, key_b = (tensor_name(layer, suffix) for suffix in SUFFIX_DTYPES)
        a = read_recipient_tensor(base, key_a)
        bias = read_recipient_tensor(base, key_b)
        if a.shape != (16,) or a.dtype != torch.float32 or bias.shape != (16,) or bias.dtype != torch.bfloat16:
            raise ValueError(f"Unexpected recipient decay layout in layer {layer}")
        perm = head_map[layer]
        donor_log_rate = constants[key_a].double()[perm] + F.softplus(constants[key_b].double()[perm]).log()
        rec_log_rate = a.double() + F.softplus(bias.double()).log()
        gap = donor_log_rate - rec_log_rate
        log_limit = math.log(4.0)
        edited = (a.double() + alpha * gap.clamp(-log_limit, log_limit)).to(a.dtype)
        if not torch.isfinite(edited).all():
            raise ValueError(f"Nonfinite decay constant in layer {layer}")
        edits[key_a] = edited
        layer_records.append({
            "recipient_tensor": key_a, "donor_tensors": [key_a, key_b],
            "recipient_to_donor_head": list(perm), "clipped_heads": int((gap.abs() > log_limit).sum()),
            "edited_tensor_sha256": tensor_digest(edited)})
    provenance = {
        "session_id": "h007_astra_t2_s2", "track": "T2", "alpha": alpha,
        "donor_source": "checkpoint" if donor_override is None else "donor_override",
        "donor_tensors": source_keys(), "donor_bytes_accessed": donor_bytes,
        "donor_inspection_events": tool.events if donor_override is None else [],
        "source_tensor_bytes": sum(t.numel() * t.element_size() for t in constants.values()),
        "recipient_tensors": list(edits), "layers": layer_records,
        "formula": "u = A_log + log(softplus(dt_bias)); A_log_R' = cast_R(A_log_R + alpha * clip(u_D[pi]-u_R, -log(4), log(4)))",
        "alignment": "Frozen assignment maximizing Pearson correlation of paired in_proj_a outputs at development problem digit tokens."}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".h007-apply-", dir=out.parent) as temp:
        work = Path(temp)
        edited_dir = work / "edited"
        rec = apply_tensor_patches(
            base, edited_dir, lambda name, original: edits.get(name), provenance)
        inv = rec["invariants"]
        if inv["total_params"] != 873438784 or inv["frozen_tensors_verified"] != 153:
            raise AssertionError("Unexpected stored parameter count or frozen vision count")
        changed = {t["name"] for t in inv["changed_tensors"]}
        if not changed.issubset(edits):
            raise AssertionError("An unintended tensor changed")
        all_keys = set(_list_checkpoint_tensors(base))
        same_tensor_bytes(base, edited_dir, sorted(all_keys - set(edits)))
        metadata = {}
        for path in sorted(base.iterdir()):
            if path.is_file() and path.suffix != ".safetensors":
                digest = sha256_file(path)
                if sha256_file(edited_dir / path.name) != digest:
                    raise AssertionError(f"Metadata changed: {path.name}")
                metadata[path.name] = digest
        reverted = work / "reverted"
        reverse = verify_exact_reversion(base, edited_dir, reverted)
        if reverse["changed_params"] != 0:
            raise AssertionError("Reversion changed at least one stored value")
        same_tensor_bytes(base, reverted, sorted(all_keys))
        rec.update(reversion_verified=True, reverted_changed_params=0,
                   reversion_bytewise_tensors=len(all_keys), metadata_sha256=metadata)
        inv["edited_dir"] = str(out)
        edited_dir.rename(out)
    mp.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=mp.parent, delete=False, encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2, allow_nan=False)
        fh.write("\n")
        temp_manifest = fh.name
    os.replace(temp_manifest, mp)
    return rec


def apply_t2(donor_dir, recipient_dir, out_dir, manifest_path,
             donor_override: dict[str, torch.Tensor] | None = None) -> dict:
    if ALPHA is None:
        raise RuntimeError("H007 finalist selection is pending")
    return transplant(donor_dir, recipient_dir, out_dir, manifest_path, donor_override, HEAD_MAP, ALPHA)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor-dir", required=True)
    parser.add_argument("--recipient-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest-out", required=True)
    args = parser.parse_args()
    apply_t2(args.donor_dir, args.recipient_dir, args.out_dir, args.manifest_out)
