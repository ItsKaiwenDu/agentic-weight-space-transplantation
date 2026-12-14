"""H009 T09. Transfer SwiGLU channels and operator angles to Qwen3.5-0.8B.

Use the supplied toolbox and local checkpoints. All linear algebra runs on CPU.
An override provides every donor value in memory, bypassing the donor path.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

# Accept both execution in outputs/ and import by a replay harness.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from toolbox.tools import AgentWeightToolbox
from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion


class Source:
    """Only the regular replay constructs the donor toolbox. C5 is memory-only."""

    def __init__(self, donor_dir, recipient_dir, override):
        self.override = override
        self.toolbox = None
        if override is None:
            self.toolbox = AgentWeightToolbox(donor_dir, recipient_dir, track="T1")
        self.keys = set()
        self.slices = []

    def read(self, name, shape, start, stop, left=None, right=None, dtype=torch.bfloat16):
        """Read a half-open rectangle, charging the original dtype on each call."""
        self.keys.add(name)
        self.slices.append(dict(tensor=name, rows=[start, stop], cols=[left, right]))
        if self.override is not None:
            src = self.override[name]
            if tuple(src.shape) != tuple(shape) or src.dtype != dtype:
                raise ValueError(f"Unexpected shape or dtype for override {name}")
            sub = src[start:stop]
            if left is not None or right is not None:
                sub = sub[:, left:right]
            return sub.detach().to(device="cpu", dtype=torch.float32)

        width = (right if right is not None else shape[1]) - (left or 0)
        row_bytes = width * torch.empty((), dtype=dtype).element_size()
        step = 65536 // row_bytes
        chunks = []
        for a in range(start, stop, step):
            result = self.toolbox.tensor_slice(
                "donor", name, a, min(a+step, stop), left, right, max_bytes=65536
            )
            if tuple(result["full_shape"]) != tuple(shape) or result["dtype"] != str(dtype):
                raise ValueError(f"Unexpected donor tensor {name}")
            chunks.append(torch.tensor(result["values"], dtype=torch.float32))
        return torch.cat(chunks)


PREFIX = "model.language_model."
EMBEDDING = PREFIX + "embed_tokens.weight"
# Pairs are (recipient channel, donor channel). Selection is frozen on development.
MATCHES = {
    14: [(978, 403)],
    17: [(87, 637), (160, 536)],
    18: [(54, 445), (75, 124)],
    22: [(87, 658), (197, 11), (1119, 947), (124, 756)],
}


def add_mlp(source, sf, edits, alpha):
    # Align residual spaces using the first 4096 shared token rows.
    rec = sf.get_slice(EMBEDDING)[:4096].float()
    donor = source.read(EMBEDDING, (248320, 2048), 0, 4096)
    cross = F.normalize(rec).T @ F.normalize(donor)
    left, _, right_t = torch.linalg.svd(cross.double(), full_matrices=False)
    rotation = (left @ right_t).float()

    for i, pairs in MATCHES.items():
        rids, dids = map(list, zip(*pairs))
        for projection in ("gate", "up", "down"):
            key = PREFIX + f"layers.{i}.mlp.{projection}_proj.weight"
            down = projection == "down"
            matrix = sf.get_tensor(key).float().clone()
            rows = matrix.T if down else matrix
            before = rows[rids]
            if down:
                vectors = torch.cat([
                    source.read(key, (2048, 6144), 0, 2048, j, j+1).T for j in dids
                ])
            else:
                vectors = torch.cat([
                    source.read(key, (6144, 2048), j, j+1) for j in dids
                ])
            target = F.normalize(vectors @ rotation.T) * before.norm(dim=1, keepdim=True)
            rows[rids] = torch.lerp(before, target, alpha)
            edits[key] = matrix


# Leading spaces distinguish whole-word rows in the tied table.
OPERATORS = {
    " +": 478, " -": 471, " =": 283, "=": 28,
    " borrow": 16686, " carry": 6564, " subtract": 31192,
    " subtraction": 72677, " addition": 5089, " add": 884,
}


def add_angle(source, sf, edits, alpha):
    shape = (248320, 2048)
    key = EMBEDDING
    ids = list(OPERATORS.values())
    x = sf.get_tensor(key)
    r = x[ids].float()
    d = torch.cat([source.read(key, shape, i, i+1) for i in ids])
    u = F.normalize(x[15:25].float().mean(0), dim=0)
    v = F.normalize(source.read(key, shape, 15, 25).mean(0), dim=0)
    old = F.normalize(r) @ u
    new = F.normalize(d) @ v
    z = (old + alpha*(new-old)).clamp(-.95, .95)[:, None]
    perp = F.normalize(F.normalize(r) - old[:, None]*u)
    target = (z*u + (1-z.square()).sqrt()*perp)*r.norm(dim=1, keepdim=True)
    after = x.clone()
    after[ids] = target.to(x.dtype)
    edits[key] = after


def make_edit(source, recipient):
    """Apply the fixed matches to pristine weights only, including for C5."""
    shards = list(recipient.glob("*.safetensors"))
    if len(shards) != 1:
        raise ValueError("Expected the supplied single-shard recipient")
    edits = {}
    info = {
        "candidate": "T09",
        "method": "SwiGLU transfer by embedding Procrustes alignment and operator-to-digit cosine transfer",
        "recipient_anchors": {EMBEDDING: [0, 4096]},
        "matches_recipient_donor": {str(k): [list(p) for p in v] for k, v in MATCHES.items()},
        "mlp_alpha": 0.22,
        "operator_ids": OPERATORS,
        "digit_range_half_open": [15, 25],
        "angle_alpha": 1.0,
    }
    with safe_open(shards[0], framework="pt", device="cpu") as sf:
        add_mlp(source, sf, edits, info["mlp_alpha"])
        add_angle(source, sf, edits, info["angle_alpha"])
    return edits, info


@torch.inference_mode()
def apply_t1(donor_dir, recipient_dir, out_dir, manifest_path,
             donor_override: dict[str, torch.Tensor] | None = None) -> dict:
    """Write and verify a fresh checkpoint. The caller retains the edited directory."""
    recipient = Path(recipient_dir).resolve()
    output = Path(out_dir).resolve()
    manifest = Path(manifest_path).resolve()
    if manifest == output or manifest.suffix == ".safetensors":
        raise ValueError("Provide a separate JSON manifest path")
    if output == recipient or recipient in output.parents or recipient in manifest.parents:
        raise ValueError("Keep outputs separate from the recipient")
    if donor_override is None:
        donor = Path(donor_dir).resolve()
        if output == donor or donor in output.parents or donor in manifest.parents:
            raise ValueError("Keep outputs separate from the donor")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Need a fresh or empty checkpoint directory: {output}")

    source = Source(donor_dir, recipient, donor_override)
    patches, info = make_edit(source, recipient)
    budget = source.toolbox.save_budget_report() if source.toolbox is not None else {}
    reads = [event for event in budget.get("events", []) if event["op"] == "tensor_slice"]
    provenance = {
        "session_id": "h009_astra63_t1_s2",
        "track": "T1",
        **info,
        "donor_tensors": sorted(source.keys),
        "donor_slices": source.slices,
        "recipient_tensors": sorted(patches),
        "donor_override": donor_override is not None,
        "donor_bytes_accessed": budget.get("donor_bytes_accessed", 0),
        "donor_forward_passes": budget.get("donor_forward_passes", 0),
        "donor_slice_calls": len(reads),
        "largest_charged_slice_bytes": max((e["nbytes"] for e in reads), default=0),
    }

    def patch_fn(name, tensor):
        if name not in patches:
            return None
        patched = patches.pop(name).to(tensor.dtype).contiguous()
        if not torch.isfinite(patched).all():
            raise ArithmeticError(f"Nonfinite patch for {name}")
        return patched

    result = apply_tensor_patches(
        recipient, output, patch_fn, provenance, manifest_path=manifest,
        overwrite=output.exists(),
    )
    inv = result["invariants"]
    if patches or inv["total_params"] != 873438784 or inv["frozen_tensors_verified"] != 153:
        raise AssertionError("Recipient key, parameter count or frozen-vision mismatch")
    with tempfile.TemporaryDirectory(prefix="revert-", dir=output.parent) as tmp:
        reverted = verify_exact_reversion(recipient, output, Path(tmp)/"restored")
        if reverted["changed_params"] != 0:
            raise AssertionError("Inexact reversion")
    result["reversion_verified"] = True
    result["reverted_changed_params"] = reverted["changed_params"]
    manifest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("donor-dir", "recipient-dir", "out-dir", "manifest-out"):
        parser.add_argument("--" + option, required=True)
    args = parser.parse_args()
    result = apply_t1(args.donor_dir, args.recipient_dir, args.out_dir, args.manifest_out)
    print(json.dumps({"changed_params": result["invariants"]["changed_params"],
                      "reversion_verified": result["reversion_verified"]}))


if __name__ == "__main__":
    main()
