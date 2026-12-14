"""Replay the selected T2 transplant on the original CPU safetensors.

This file only requires the supplied toolbox and its dependencies. No model
forward, activation file or development prompt is used during replay.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion


PREFIX = "model.language_model."
EMBEDDING = PREFIX + "embed_tokens.weight"


def _layer(j, suffix):
    return f"{PREFIX}layers.{j}.{suffix}"


def _reader(stack, directory):
    directory = Path(directory)
    idx = directory / "model.safetensors.index.json"
    mapping = json.loads(idx.read_text())["weight_map"] if idx.is_file() else None
    opened = {}

    def fetch(name, start=None, end=None):
        path = directory / (mapping[name] if mapping is not None else "model.safetensors")
        if path not in opened:
            opened[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
        file = opened[path]
        if start is None:
            return file.get_tensor(name)
        view = file.get_slice(name)
        return view[start:end]

    return fetch


CANDIDATE = "T05"
METHOD = "Digit-contrast transfer into attention V"
LAYERS = (7, 11, 23)


def _contrast(embedding, scale):
    # Columns are centered digit rows after applying the effective RMSNorm gains.
    x = (embedding - embedding.mean(0)) * (1.0 + scale.float())
    return x.T / (x.norm() / 10 ** 0.5).clamp_min(1e-12)


def _value_edits(get, read):
    edits, cosines = {}, {}
    er = get(EMBEDDING, 15, 25).float()
    ed = read(EMBEDDING, 15, 25).float()
    for j in LAYERS:
        scale = _layer(j, "input_layernorm.weight")
        name = _layer(j, "self_attn.v_proj.weight")
        x = _contrast(er, get(scale))
        y = _contrast(ed, read(scale))
        vr = get(name).float()
        a = vr @ x
        b = read(name).float() @ y
        target = b * (a.norm() / b.norm().clamp_min(1e-12))
        # The factors have only ten digit columns, with one centering constraint.
        eye = torch.eye(10, device=x.device, dtype=x.dtype)
        dual = torch.linalg.solve(x.T @ x + 0.10 * eye, x.T)
        edits[name] = vr + 0.40 * ((target - a) @ dual)
        cosines[str(j)] = float((target * a).sum() / a.square().sum().clamp_min(1e-12))

    return edits, {
        "layers": list(LAYERS), "digit_rows_half_open": [15, 25],
        "ridge": 0.10, "V_mix": 0.40, "QK_norm_mix": 0.0,
        "contrast_cosines": cosines, "pre_cast_dtype": "float32",
    }


@torch.no_grad()
def apply_t2(donor_dir, recipient_dir, out_dir, manifest_path,
             donor_override: dict[str, torch.Tensor] | None = None) -> dict:
    """Build a fresh patch and verify exact reversion. Paths may be str or Path."""
    out = Path(out_dir).resolve()
    base = Path(recipient_dir).resolve()
    manifest = Path(manifest_path).resolve()
    if out == base or base in out.parents or base in manifest.parents:
        raise ValueError("Select output and manifest paths outside the recipient.")
    if donor_override is None:
        donor = Path(donor_dir).resolve()
        if out == donor or donor in out.parents or donor in manifest.parents:
            raise ValueError("Select output and manifest paths outside the donor.")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Expected a fresh or empty output directory: {out}")
    accesses = []
    with ExitStack() as stack:
        get = _reader(stack, base)
        if donor_override is None:
            source = _reader(stack, donor)
        else:
            def source(name, start=None, end=None):
                t = donor_override[name]
                if start is None:
                    return t.detach().cpu()
                return t[start:end].detach().cpu()

        def read(name, start=None, end=None):
            t = source(name, start, end)
            accesses.append({"name": name, "axis": 0,
                             "slice": None if start is None else [start, end],
                             "read_shape": list(t.shape), "dtype": str(t.dtype),
                             "nbytes": t.numel() * t.element_size()})
            return t

        edits, detail = _value_edits(get, read)
        for name in edits:
            ref = get(name)
            if not name.startswith(PREFIX) or edits[name].shape != ref.shape:
                raise ValueError(f"Invalid edit: {name}")
            edits[name] = edits[name].to(dtype=ref.dtype).contiguous()
            if not torch.isfinite(edits[name]).all():
                raise ValueError(f"Nonfinite values in {name}")

    provenance = {
        "session_id": "h010_astra63_t2_s1", "track": "T2",
        "candidate": CANDIDATE, "method": METHOD,
        "donor_source": "override" if donor_override is not None else "checkpoint",
        "donor_tensors": sorted({x["name"] for x in accesses}),
        "donor_reads": accesses,
        "donor_bytes_accessed": sum(x["nbytes"] for x in accesses),
        "recipient_sources": sorted({x["name"] for x in accesses}),
        "recipient_tensors": sorted(edits), "detail": detail,
    }
    record = apply_tensor_patches(
        base_dir=base, out_dir=out, patch_fn=lambda name, _: edits.get(name),
        provenance=provenance, manifest_path=manifest, overwrite=out.exists(),
    )
    inv = record["invariants"]
    if inv["total_params"] != 873438784 or inv["frozen_tensors_verified"] != 153:
        raise AssertionError("Unexpected architecture or frozen vision count")
    with tempfile.TemporaryDirectory(prefix="exact-", dir=out.parent) as tmp:
        reverted = verify_exact_reversion(base, out, Path(tmp) / "reverted")
        if reverted["changed_params"] != 0 or reverted["frozen_tensors_verified"] != 153:
            raise AssertionError("Exact reversion failed")
    record["reversion_verified"] = True
    record["reverted_changed_params"] = reverted["changed_params"]
    manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("donor-dir", "recipient-dir", "out-dir", "manifest-out"):
        parser.add_argument("--" + option, required=True)
    args = parser.parse_args()
    result = apply_t2(args.donor_dir, args.recipient_dir, args.out_dir, args.manifest_out)
    print(json.dumps({k: result["invariants"][k] for k in (
        "changed_params", "overall_relative_frobenius_norm", "frozen_tensors_verified",
        "total_params")} | {"reversion_verified": result["reversion_verified"]}, indent=2))
