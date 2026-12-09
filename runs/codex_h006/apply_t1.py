"""Replay the registered H006 T1 intervention on a new recipient checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from filecmp import cmp
from pathlib import Path

import torch
from torch.nn import functional as F

# The distributed handoff places this script in outputs/, beside ../toolbox/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion
from toolbox.safetensors_reader import read_tensor_slice
from toolbox.tools import AgentWeightToolbox


LAYERS = tuple(i for i in range(24) if i % 4 != 3)
ALPHA = 0.5
HEADS = 16
SLOTS = {"A_log": torch.float32, "dt_bias": torch.bfloat16}
METADATA = (
    "config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
    "vocab.json", "merges.txt", "preprocessor_config.json", "video_preprocessor_config.json",
)


def unpack_vector(data, dtype):
    if data["full_shape"] != [HEADS] or data["dtype"] != str(dtype):
        raise ValueError(f"Unexpected checkpoint vector {data['tensor_name']}")
    return torch.tensor(data["values"], dtype=dtype)


def checked_override(overrides, name, dtype):
    vector = overrides[name]
    if vector.shape != (HEADS,) or vector.dtype != dtype:
        raise ValueError(f"Expected {name} with shape ({HEADS},) and dtype {dtype}")
    return vector.detach().to(device="cpu")


def digest(vector):
    raw = vector.contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def log_rates(heads):
    rates = heads["A_log"].double() + F.softplus(heads["dt_bias"].double()).log()
    if not torch.isfinite(rates).all().item():
        raise ValueError("Nonfinite baseline log decay magnitude")
    return rates


@torch.inference_mode()
def apply_t1(donor_dir, recipient_dir, out_dir, manifest_path,
             donor_override: dict[str, torch.Tensor] | None = None) -> dict:
    """Use an absent out_dir. In override mode donor_dir is never examined."""
    base = Path(recipient_dir).resolve(strict=True)
    out = Path(out_dir).resolve()
    manifest = Path(manifest_path).resolve()
    protected = [base]
    tb = None
    if donor_override is None:
        donor = Path(donor_dir).resolve(strict=True)
        protected.append(donor)
        tb = AgentWeightToolbox(donor, base, track="T1")
    if any(out.is_relative_to(p) or manifest.is_relative_to(p) for p in protected):
        raise ValueError("Output checkpoint and manifest must be outside source checkpoints")
    if out.exists():
        raise FileExistsError(f"Checkpoint output already exists: {out}")
    if manifest == out or (manifest.is_relative_to(out) and
                           (base / manifest.relative_to(out)).exists()):
        raise ValueError("Manifest path collides with a checkpoint component")

    patches = {}
    donor_hashes = {}
    layers = []
    for layer in LAYERS:
        prefix = f"model.language_model.layers.{layer}.linear_attn."
        recipient_heads = {}
        donor_heads = {}
        for slot, dtype in SLOTS.items():
            name = prefix + slot
            recipient_heads[slot] = unpack_vector(read_tensor_slice(base, name, max_bytes=65536), dtype)
            if tb is None:
                donor_heads[slot] = checked_override(donor_override, name, dtype)
            else:
                donor_heads[slot] = unpack_vector(tb.tensor_slice("donor", name, max_bytes=65536), dtype)
            donor_hashes[name] = digest(donor_heads[slot])

        recipient_log = log_rates(recipient_heads)
        donor_log = log_rates(donor_heads)
        recipient_order = torch.argsort(recipient_log, stable=True)
        donor_order = torch.argsort(donor_log, stable=True)
        donor_for_recipient = torch.empty_like(recipient_order)
        donor_for_recipient[recipient_order] = donor_order
        adjustment = ALPHA * (donor_log[donor_for_recipient] - recipient_log)
        new_a = (recipient_heads["A_log"].double() + adjustment).to(torch.float32)
        target = prefix + "A_log"
        patches[target] = new_a
        layers.append({
            "layer": layer,
            "recipient_slot": target,
            "donor_sources": [prefix + slot for slot in SLOTS],
            "donor_head_for_recipient_head": donor_for_recipient.tolist(),
            "recipient_source_sha256": digest(recipient_heads["A_log"]),
            "recipient_dt_bias_sha256": digest(recipient_heads["dt_bias"]),
            "patched_sha256": digest(new_a),
            "recipient_slow_quartile_log_rate_mean": recipient_log[recipient_order[:4]].mean().item(),
            "donor_slow_quartile_log_rate_mean": donor_log[donor_order[:4]].mean().item(),
        })

    provenance = {
        "session_id": "h006_astra_t1_s2", "track": "T1", "alpha": ALPHA,
        "donor_source": "in_memory_override" if tb is None else str(tb.donor_dir),
        "donor_tensors": list(donor_hashes), "donor_tensor_bytes_sha256": donor_hashes,
        "donor_bytes_accessed": tb.donor_bytes_accessed if tb is not None else 0,
        "donor_forward_passes": 0, "recipient_dir": str(base),
        "formula": "L_X[h]=A_log_X[h]+log(softplus(dt_bias_X[h])); "
                   "pi[h] is the donor head of identical ascending L rank in the same layer "
                   "(ties by original head index); "
                   "A_log_new[h]=float32(A_log_R[h]+0.5*(L_D[pi[h]]-L_R[h])).",
        "calculation": "CPU float64 with stable sort. Only A_log is written, in its original FP32.",
        "layers": layers,
    }

    def patch(_name, _tensor):
        return patches.get(_name)

    record = apply_tensor_patches(base, out, patch, provenance, overwrite=False)
    inv = record["invariants"]
    if inv["total_params"] != 873_438_784 or inv["frozen_tensors_verified"] != 153:
        raise ValueError("Stored parameter count or frozen vision count differs from the registered recipient")
    if any(t["name"] not in patches for t in inv["changed_tensors"]):
        raise ValueError("Unexpected modified tensor")
    for filename in METADATA:
        if not cmp(base / filename, out / filename, shallow=False):
            raise ValueError(f"Metadata differs: {filename}")

    # A private sibling holds the disposable reversion and is removed even on failure.
    with tempfile.TemporaryDirectory(prefix="h006-reversion-", dir=out.parent) as tmp:
        reverted = verify_exact_reversion(base, out, Path(tmp) / "reverted")
    record["reversion_verified"] = reverted["changed_params"] == 0
    record["reversion_changed_params"] = reverted["changed_params"]
    record["byte_identical_metadata_files"] = list(METADATA)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=manifest.parent, encoding="utf-8",
                                     prefix=".h006-manifest-", delete=False) as temp:
        json.dump(record, temp, indent=2, allow_nan=False)
        temp.write("\n")
    Path(temp.name).replace(manifest)
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--donor-dir", required=True)
    cli.add_argument("--recipient-dir", required=True)
    cli.add_argument("--out-dir", required=True)
    cli.add_argument("--manifest-out", required=True)
    args = cli.parse_args()
    result = apply_t1(args.donor_dir, args.recipient_dir, args.out_dir, args.manifest_out)
    print(json.dumps({key: result["invariants"][key] for key in
                      ("changed_params", "overall_relative_frobenius_norm", "frozen_tensors_verified")}))

