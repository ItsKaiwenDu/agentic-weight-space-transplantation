"""Deterministic Qwen3.5 9B to 2B T2 patch. The only data inputs are the two checkpoints.

The signed indices identify zero-based D31 SwiGLU columns. Their signs orient
the columns toward a common token direction. Neither probe data nor a model
forward pass is required for replay.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open

# Support python outputs/apply_t2.py as well as import in the verification harness.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion
from toolbox.tools import AgentWeightToolbox

DONOR_KEY = "model.language_model.layers.31.mlp.down_proj.weight"
RECIPIENT_KEY = "model.language_model.embed_tokens.weight"
SHAPE = (4096, 12288)
RAW_BYTES = math.prod(SHAPE) * 2
ROWS = tuple(j for i in range(0, SHAPE[0], 8) for j in (i, i + 1))

LABEL = "T10"
CLIP = 0.23
# Token ID, strategy coefficient, six signed donor column indices
ANCHORS = (
    (1387, 1.5, (3998, -10225, -4151, 8674, -7468, -10794)),  # ' break'
    (5129, -1.5, (-46, -2340, 7675, -1085, 185, -7239)),  # ' standard'
    (5774, 1.75, (2038, 10431, -10251, -5366, -11693, -1019)),  # ' directly'
    (2923, -1.0, (4602, -591, -10715, 8153, -5063, -2439)),  # ' step'
)

COLUMNS = sorted({abs(j) for _, _, group in ANCHORS for j in group})


def _select(tensor):
    if tuple(tensor.shape) != SHAPE:
        raise ValueError(f"Expected {DONOR_KEY} with shape {SHAPE}, got {tuple(tensor.shape)}")
    # Subset first to avoid allocating a dense float64 copy of the donor.
    block = tensor.detach()[:, COLUMNS].to(device="cpu", dtype=torch.float64)
    return {j: block[list(ROWS), k].tolist() for k, j in enumerate(COLUMNS)}


def _source(donor_dir, recipient_dir, donor_override, donor_override_dir):
    if donor_override is not None and donor_override_dir is not None:
        raise ValueError("Supply one donor override at a time")
    if donor_override is not None:
        return _select(donor_override[DONOR_KEY]), "mapping", 0
    if donor_override_dir is not None:
        for file in sorted(Path(donor_override_dir).glob("*.safetensors")):
            with safe_open(file, framework="pt", device="cpu") as reader:
                if DONOR_KEY in reader.keys():
                    return _select(reader.get_tensor(DONOR_KEY)), "bundle", 0
        raise KeyError(f"Missing {DONOR_KEY} in compact donor bundle")

    # Full checkpoint mode only. Every read is 4096 BF16 entries (8192 bytes).
    tb = AgentWeightToolbox(donor_dir=donor_dir, recipient_dir=recipient_dir, track="T2")
    columns = {}
    for j in COLUMNS:
        part = tb.tensor_slice("donor", DONOR_KEY, 0, SHAPE[0], j, j + 1)
        if tuple(part["full_shape"]) != SHAPE or part["dtype"] != "torch.bfloat16":
            raise ValueError("Unexpected donor shape or storage type")
        columns[j] = [part["values"][i][0] for i in ROWS]
    return columns, "checkpoint", tb.donor_bytes_accessed


def _scales(columns):
    # Python binary64 reductions avoid dependence on a CUDA backend or BLAS.
    norm = {j: math.sqrt(math.fsum(x * x for x in v)) for j, v in columns.items()}
    result = []
    for token, coefficient, group in ANCHORS:
        terms = []
        for i, p in enumerate(group):
            for q in group[:i]:
                a, b = abs(p), abs(q)
                dot = math.fsum(x * y for x, y in zip(columns[a], columns[b]))
                terms.append((1 if p * q > 0 else -1) * dot / max(norm[a] * norm[b], 1e-24))
        agreement = math.fsum(terms) / len(terms)
        if not math.isfinite(agreement):
            raise ValueError("Nonfinite column agreement")
        factor = 1 + max(-CLIP, min(CLIP, coefficient * agreement))
        result.append(dict(token_id=token, coefficient=coefficient,
                           signed_columns=list(group), agreement=agreement, gain=factor))
    return result


def apply_t2(donor_dir, recipient_dir, out_dir, manifest_path,
             donor_override: dict[str, torch.Tensor] | None = None,
             donor_override_dir: str | Path | None = None) -> dict:
    """Create an independent BF16 checkpoint, verify its inverse, and return the manifest."""
    out = Path(out_dir).resolve()
    base = Path(recipient_dir).resolve()
    manifest = Path(manifest_path).resolve()
    sources = [base]
    if donor_override is None:
        root = donor_dir if donor_override_dir is None else donor_override_dir
        sources.append(Path(root).resolve())
    if any(folder == out or folder in out.parents or folder == manifest or folder in manifest.parents
           for folder in sources):
        raise ValueError("Input checkpoints must remain immutable")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}")

    columns, mode, inspected = _source(donor_dir, base, donor_override, donor_override_dir)
    scales = _scales(columns)
    names = [DONOR_KEY]
    provenance = {
        "session_id": "h016_astra63_9b_2b_t2", "track": "T2", "pair": "9b_to_2b",
        "trial": LABEL, "method": "signed final-MLP column agreement on strategy tokens",
        "donor_tensors_used": names, "donor_tensors": names,
        "donor_tensor_bytes": RAW_BYTES, "donor_bytes": RAW_BYTES,
        "donor_bytes_accessed": inspected, "donor_source": mode,
        "donor_columns": COLUMNS, "donor_row_selector": "8i and 8i+1, 0 <= i < 512",
        "recipient_tensors": [RECIPIENT_KEY], "row_scales": scales, "gradient_steps": 0,
    }

    def edit(name, value):
        if name != RECIPIENT_KEY:
            return None
        if tuple(value.shape) != (248320, 2048) or value.dtype != torch.bfloat16:
            raise ValueError("Unexpected recipient embedding shape or dtype")
        y = value.clone()
        for s in scales:
            i = s["token_id"]
            y[i] = (value[i].double() * s["gain"]).to(value.dtype)
        return y

    if out.exists():
        out.rmdir()  # Empty directories only.
    record = apply_tensor_patches(base_dir=base, out_dir=out, patch_fn=edit, provenance=provenance)
    inv = record["invariants"]
    if (inv["total_params"], inv["tensor_count"], inv["frozen_tensors_verified"]) != (2274069824, 632, 297):
        raise AssertionError("Recipient invariants failed")
    if any(x["name"] != RECIPIENT_KEY for x in inv["changed_tensors"]):
        raise AssertionError("Unexpected edited tensor")
    with tempfile.TemporaryDirectory(prefix="reversion-", dir=out.parent) as tmp:
        inverse = verify_exact_reversion(base, out, Path(tmp) / "restored")
    if inverse["changed_params"] != 0 or inverse["frozen_tensors_verified"] != 297:
        raise AssertionError("Exact delta reversion failed")
    record.update(reversion_verified=True, reversion_dtype="float64",
                  reverted_changed_params=inverse["changed_params"],
                  frozen_vision_tensors_verified=inv["frozen_tensors_verified"])
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--donor-dir", required=True)
    ap.add_argument("--recipient-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--manifest-out", required=True)
    ap.add_argument("--donor-override-dir")
    opts = ap.parse_args()
    rec = apply_t2(opts.donor_dir, opts.recipient_dir, opts.out_dir, opts.manifest_out,
                   donor_override_dir=opts.donor_override_dir)
    print(json.dumps(rec["invariants"], indent=2))


if __name__ == "__main__":
    main()
