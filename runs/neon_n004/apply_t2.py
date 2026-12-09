"""Standalone Track T2 AWST patcher: Gated DeltaNet Recurrent-State Gate Transplantation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

# Ensure sandbox root is importable when script is invoked from any cwd
_SANDBOX_ROOT = Path(__file__).resolve().parent.parent
if str(_SANDBOX_ROOT) not in sys.path:
    sys.path.insert(0, str(_SANDBOX_ROOT))

from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion
from toolbox.safetensors_reader import inspect_safetensors_header

LINEAR_ATTN_LAYERS: tuple[int, ...] = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22)
ALPHA_GATE: float = 0.45


def _donor_tensor_keys() -> list[str]:
    keys: list[str] = []
    for l in LINEAR_ATTN_LAYERS:
        prefix = f"model.language_model.layers.{l}.linear_attn."
        keys.extend([
            prefix + "A_log",
            prefix + "dt_bias",
            prefix + "in_proj_a.weight",
            prefix + "in_proj_b.weight",
        ])
    return keys


def _load_donor_tensors_from_dir(donor_dir: str | Path, keys: list[str]) -> dict[str, torch.Tensor]:
    donor_path = Path(donor_dir)
    index_path = donor_path / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        by_shard: dict[Path, list[str]] = {}
        for k in keys:
            by_shard.setdefault(donor_path / weight_map[k], []).append(k)
    else:
        by_shard = {}
        wanted = set(keys)
        for shard in sorted(donor_path.glob("*.safetensors")):
            hdr = inspect_safetensors_header(shard)
            found = [k for k in hdr["tensors"] if k in wanted]
            if found:
                by_shard[shard] = found

    out: dict[str, torch.Tensor] = {}
    for shard, skeys in by_shard.items():
        with safe_open(shard, framework="pt", device="cpu") as f:
            for k in skeys:
                out[k] = f.get_tensor(k)
    missing = set(keys) - set(out.keys())
    if missing:
        raise KeyError(f"Missing donor tensors in {donor_path}: {sorted(missing)[:5]}")
    return out


def apply_t2(
    donor_dir: str | Path,
    recipient_dir: str | Path,
    out_dir: str | Path,
    manifest_path: str | Path | None,
    donor_override: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Apply closed-form Track T2 Gated DeltaNet retention/update gate transplantation."""
    meta_path = Path(__file__).resolve().parent / "t2_subspace_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    donor_keys = _donor_tensor_keys()
    if donor_override is not None:
        # Strictly read only from donor_override; NEVER touch or inspect donor_dir
        missing = [k for k in donor_keys if k not in donor_override]
        if missing:
            raise KeyError(f"donor_override missing required tensor(s): {missing[:5]}")
        donor_weights = {k: donor_override[k] for k in donor_keys}
        donor_source_label = "<donor_override>"
    else:
        donor_weights = _load_donor_tensors_from_dir(donor_dir, donor_keys)
        donor_source_label = str(Path(donor_dir).resolve())

    layer_mats: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for l in LINEAR_ATTN_LAYERS:
        lm = meta["layers"][str(l)]
        Ur = torch.tensor(lm["Ur"], dtype=torch.float32)
        Mk = torch.tensor(lm["Mk"], dtype=torch.float32)
        layer_mats[l] = (Ur, Mk)

    donor_set = set(donor_keys)

    def patch_fn(name: str, tensor: torch.Tensor) -> torch.Tensor | None:
        if name not in donor_set:
            return None
        wd = donor_weights[name]
        parts = name.split(".")
        l = int(parts[3])
        sub = ".".join(parts[5:])

        if sub in ("A_log", "dt_bias"):
            if wd.shape != tensor.shape:
                raise AssertionError(f"Shape mismatch for {name}: rec={tensor.shape}, don={wd.shape}")
            out_t = (1.0 - ALPHA_GATE) * tensor.float() + ALPHA_GATE * wd.float()
            return out_t.to(tensor.dtype)

        if sub in ("in_proj_a.weight", "in_proj_b.weight"):
            Ur, Mk = layer_mats[l]
            Wr_f = tensor.float()
            Wd_f = wd.float()
            if Wr_f.shape[0] != Wd_f.shape[0] or Wr_f.shape[1] != Ur.shape[0] or Wd_f.shape[1] != Mk.shape[0]:
                raise AssertionError(
                    f"Shape mismatch for {name}: rec={Wr_f.shape}, don={Wd_f.shape}, Ur={Ur.shape}, Mk={Mk.shape}"
                )
            delta = ((Wd_f @ Mk) - (Wr_f @ Ur)) @ Ur.T
            out_t = Wr_f + ALPHA_GATE * delta
            return out_t.to(tensor.dtype)

        return None

    provenance = {
        "track": "T2",
        "method": "deltanet_gate_subspace_transplant",
        "formula": {
            "ident_tensors": "W_new = (1 - alpha) * W_rec + alpha * W_don for {A_log, dt_bias}",
            "proj_tensors": "W_new = W_rec + alpha * ((W_don @ M_k) - (W_rec @ U_r)) @ U_r^T for {in_proj_a, in_proj_b}",
            "alpha": ALPHA_GATE,
            "k_subspace": int(meta["k_lin"]),
            "ridge_lam": float(meta["ridge_lam"]),
        },
        "donor_source": donor_source_label,
        "donor_tensors": donor_keys,
        "donor_tensor_bytes": int(sum(donor_weights[k].numel() * donor_weights[k].element_size() for k in donor_keys)),
        "donor_forward_passes": int(meta["n_donor_forward_passes"]),
        "n_probe_tokens": int(meta["n_tokens"]),
        "metadata_file": meta_path.name,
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
    parser = argparse.ArgumentParser(description="Apply Track T2 Gated DeltaNet gate transplantation.")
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
    if args.verify_reversion_dir:
        rev = verify_exact_reversion(args.recipient_dir, args.out_dir, args.verify_reversion_dir)
        rec["reversion_verified"] = (rev["changed_params"] == 0)
    print(json.dumps({k: v for k, v in rec.items() if k != "invariants"} | {
        "invariants": {k: v for k, v in rec["invariants"].items() if k != "changed_tensors"}
    }, indent=2))


if __name__ == "__main__":
    main()
