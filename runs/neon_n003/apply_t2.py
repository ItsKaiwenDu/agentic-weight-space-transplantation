"""Track T2 Activation-Assisted AWST transplantation script (T6 Contrastive Bridge L15-L23)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

try:
    from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion
    from toolbox.safetensors_reader import _resolve_tensor_file
except ImportError:
    _SANDBOX_ROOT = Path(__file__).resolve().parent.parent
    if str(_SANDBOX_ROOT) not in sys.path:
        sys.path.insert(0, str(_SANDBOX_ROOT))
    from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion
    from toolbox.safetensors_reader import _resolve_tensor_file


_META_PATH = Path(__file__).resolve().parent / "t2_subspace_meta.json"


def _expected_donor_tensors(meta: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for l in meta["full_layers"]:
        p = f"model.language_model.layers.{l}.self_attn."
        for proj in (
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "o_proj.weight",
            "q_norm.weight",
            "k_norm.weight",
        ):
            names.append(p + proj)

    lin_full = set(meta["lin_full_layers"])
    for l in meta["gate_layers"]:
        p = f"model.language_model.layers.{l}.linear_attn."
        for proj in ("in_proj_a.weight", "in_proj_b.weight", "A_log", "dt_bias"):
            names.append(p + proj)
        if l in lin_full:
            for proj in ("in_proj_qkv.weight", "in_proj_z.weight", "out_proj.weight"):
                names.append(p + proj)
    return sorted(names)


def _load_donor_tensors(donor_dir: str | Path, tensor_names: list[str]) -> dict[str, torch.Tensor]:
    donor_path = Path(donor_dir).resolve()
    shard_cache: dict[Path, Any] = {}
    out: dict[str, torch.Tensor] = {}
    try:
        for name in tensor_names:
            shard = _resolve_tensor_file(donor_path, name)
            if shard not in shard_cache:
                shard_cache[shard] = safe_open(shard, framework="pt", device="cpu")
            out[name] = shard_cache[shard].get_tensor(name)
    finally:
        for handle in shard_cache.values():
            del handle
    return out


def apply_t2(
    donor_dir: str | Path | Any,
    recipient_dir: str | Path,
    out_dir: str | Path,
    manifest_path: str | Path | None,
    donor_override: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Apply T2 contrastive subspace attention + GatedDeltaNet retention bridge."""
    meta = json.loads(_META_PATH.read_text(encoding="utf-8"))
    donor_names = _expected_donor_tensors(meta)

    if donor_override is not None:
        missing = [n for n in donor_names if n not in donor_override]
        if missing:
            raise KeyError(f"donor_override missing {len(missing)} required donor tensors, e.g. {missing[:3]}")
        donor_map = {n: donor_override[n] for n in donor_names}
        donor_source = "donor_override"
    else:
        donor_map = _load_donor_tensors(donor_dir, donor_names)
        donor_source = str(Path(donor_dir).resolve())

    donor_bytes = sum(int(t.numel() * t.element_size()) for t in donor_map.values())

    alpha_full = float(meta["alpha_full"])
    alpha_gate = float(meta["alpha_gate"])
    alpha_lin = float(meta["alpha_lin"])

    meta_in = {
        int(k): {
            "Ur": torch.tensor(v["Ur"], dtype=torch.float64),
            "Mr": torch.tensor(v["Mr"], dtype=torch.float64),
            "R_in": torch.tensor(v["R_in"], dtype=torch.float64),
        }
        for k, v in meta["layers_in"].items()
    }
    meta_out = {
        int(k): {
            "Ar": torch.tensor(v["Ar"], dtype=torch.float64),
            "Vr": torch.tensor(v["Vr"], dtype=torch.float64),
            "rms_pre": torch.tensor(v["rms_pre"], dtype=torch.float64),
        }
        for k, v in meta["layers_out"].items()
    }

    def patch_fn(name: str, rec_t: torch.Tensor) -> torch.Tensor | None:
        if name not in donor_map:
            return None
        l = int(name.split(".")[3])
        wr = rec_t.to(torch.float64)
        wd = donor_map[name].to(torch.float64)

        if name.endswith(("q_norm.weight", "k_norm.weight", "A_log", "dt_bias")):
            if wd.shape != wr.shape:
                raise AssertionError(f"Shape mismatch for isomorphic tensor {name}: {wr.shape} vs {wd.shape}")
            out = ((1.0 - alpha_gate) * wr + alpha_gate * wd).to(rec_t.dtype)
        elif name.endswith((".o_proj.weight", ".out_proj.weight")):
            ml = meta_out[l]
            Vr, Ar, rms_pre = ml["Vr"], ml["Ar"], ml["rms_pre"]
            sub_r = Vr.T @ wr
            sub_d = Ar.T @ wd
            nr = float((sub_r * rms_pre.unsqueeze(0)).norm().item())
            nd = float((sub_d * rms_pre.unsqueeze(0)).norm().item())
            gamma = nr / max(nd, 1e-12)
            delta = Vr @ (gamma * sub_d - sub_r)
            a = alpha_full if ".self_attn." in name else alpha_lin
            out = (wr + a * delta).to(rec_t.dtype)
        else:
            ml = meta_in[l]
            Ur, Mr, R_in = ml["Ur"], ml["Mr"], ml["R_in"]
            sub_r = wr @ Ur
            sub_d = wd @ Mr.T
            nr = float((sub_r @ R_in.T).norm().item())
            nd = float((sub_d @ R_in.T).norm().item())
            gamma = nr / max(nd, 1e-12)
            delta = (gamma * sub_d - sub_r) @ Ur.T
            if ".self_attn." in name:
                a = alpha_full
            elif name.endswith(("in_proj_a.weight", "in_proj_b.weight")):
                a = alpha_gate
            else:
                a = alpha_lin
            out = (wr + a * delta).to(rec_t.dtype)

        if not torch.isfinite(out).all():
            raise AssertionError(f"Non-finite values produced for patched tensor {name}")
        return out

    provenance = {
        "session_id": "n003_neon_t2_s3",
        "track": "T2",
        "trial_id": "T2_trial6_gentle_bridge_L15_23",
        "method": meta["method"],
        "k_ok": int(meta["k_ok"]),
        "rank": int(meta["rank"]),
        "alpha_full": alpha_full,
        "alpha_gate": alpha_gate,
        "alpha_lin": alpha_lin,
        "full_layers": meta["full_layers"],
        "gate_layers": meta["gate_layers"],
        "lin_full_layers": meta["lin_full_layers"],
        "donor_source": donor_source,
        "donor_tensors": donor_names,
        "donor_bytes": donor_bytes,
    }

    return apply_tensor_patches(
        base_dir=recipient_dir,
        out_dir=out_dir,
        patch_fn=patch_fn,
        provenance=provenance,
        manifest_path=manifest_path,
        overwrite=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply T2 contrastive bridge AWST patch.")
    parser.add_argument("--donor-dir", required=True)
    parser.add_argument("--recipient-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest-out", required=True)
    parser.add_argument("--verify-reversion-dir", default=None)
    args = parser.parse_args()

    rec = apply_t2(
        donor_dir=args.donor_dir,
        recipient_dir=args.recipient_dir,
        out_dir=args.out_dir,
        manifest_path=args.manifest_out,
    )
    if args.verify_reversion_dir is not None:
        rev_inv = verify_exact_reversion(args.recipient_dir, args.out_dir, args.verify_reversion_dir)
        assert rev_inv["changed_params"] == 0, "Reversion failed!"
    inv = rec["invariants"]
    print(
        json.dumps(
            {
                "changed_tensor_count": inv["changed_tensor_count"],
                "changed_params": inv["changed_params"],
                "total_params": inv["total_params"],
                "frozen_tensors_verified": inv["frozen_tensors_verified"],
                "overall_relative_frobenius_norm": inv["overall_relative_frobenius_norm"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
