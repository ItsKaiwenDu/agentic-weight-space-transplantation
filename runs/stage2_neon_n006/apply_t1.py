"""Standalone deterministic Weights-Only AWST (Track T1) patch script: Qwen3.5-9B -> Qwen3.5-0.8B.

Mechanism (T1_H8_kproj_band_plus_t1h3_clean):
  Multi-family cross-scale weights-only transplantation (0 donor forward passes, 0 gradient steps,
  50.53 MB compact donor bundle across 6 tensor families):
    1. Canonical 4-Octave RoPE Frequency-Band Alignment on 6 depth-matched full-attention layers
       [(3,3), (7,11), (11,15), (15,19), (19,27), (23,31)]:
       - Computes 9B vs 0.8B per-octave (0:16, 16:32, 32:48, 48:64) RoPE-to-NoPE (64:256) RMS ratios
         from 2D `self_attn.k_proj.weight` matrices and `q_norm`/`k_norm` vectors, respecting the
         canonical RoPE coordinate basis (r=+0.31..+0.74 across scales) and O(192) NoPE gauge isotropy.
       - Applies gentle Frobenius-preserving 4-octave RoPE alignment to recipient `self_attn.k_proj.weight`
         (exponent 0.18, clamped [0.92, 1.12]) and regularized 4-octave RoPE + donor FULL/LIN NoPE gain
         calibration to recipient `self_attn.q_norm.weight` and `self_attn.k_norm.weight`.
    2. Late-Layer Gated DeltaNet 1D Optimal Transport Retention & Output-Norm Gain Calibration
       (recipient linear layers 12..22 mapped by proportional depth to 9B linear layers):
       - Monotone 1D Optimal Transport (linear quantile interpolation from 32 donor heads -> 16 recipient
         heads, preserving recipient head rank order, blend 0.25) on `linear_attn.A_log`.
       - Strictly O(128)-isotropic layer-wise scalar gain pull (exponent 0.25, clamped [0.94, 1.08]) on
         `linear_attn.norm.weight`.

Portability & C5 Shuffled-Donor Verification Contract:
  - Accepts both `donor_override: dict[str, torch.Tensor] | None = None` (Python API) and
    `donor_override_dir: str | Path | None = None` / `--donor-override-dir` (Python & CLI).
  - Whenever `donor_override` or `donor_override_dir` is provided, reads donor tensors strictly
    from the override source and NEVER accesses `donor_dir`.
  - Records exact sorted `donor_tensors_used` (and `donor_tensors`) in `patch_manifest.json`
    with combined raw size 50,530,304 bytes (~50.53 MB << 200 MB).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

SANDBOX_ROOT = Path(__file__).resolve().parent.parent
if str(SANDBOX_ROOT) not in sys.path:
    sys.path.insert(0, str(SANDBOX_ROOT))

from toolbox.patch_applier import apply_tensor_patches
from toolbox.safetensors_reader import _resolve_tensor_file

# Depth-matched full-attention layer mapping: (recipient_08b_layer, donor_9b_layer)
FULL_ATTN_PAIRS: tuple[tuple[int, int], ...] = (
    (3, 3),
    (7, 11),
    (11, 15),
    (15, 19),
    (19, 27),
    (23, 31),
)
REC_LIN_LAYERS: tuple[int, ...] = tuple(i for i in range(24) if i % 4 != 3)
DON_LIN_LAYERS: tuple[int, ...] = tuple(i for i in range(32) if i % 4 != 3)


def _nearest_donor_lin_layer(rec_li: int) -> int:
    target_depth = rec_li / 23.0
    return min(DON_LIN_LAYERS, key=lambda d: abs(d / 31.0 - target_depth))


LIN_LAYER_MAP: dict[int, int] = {r_li: _nearest_donor_lin_layer(r_li) for r_li in REC_LIN_LAYERS}
UNIQUE_DON_LIN_LAYERS: tuple[int, ...] = tuple(sorted(set(LIN_LAYER_MAP.values())))


def required_donor_tensors() -> list[str]:
    """Return the exact sorted list of all 9B donor tensors read by apply_t1."""
    names: list[str] = []
    for _, d_li in FULL_ATTN_PAIRS:
        names.append(f"model.language_model.layers.{d_li}.self_attn.k_proj.weight")
        names.append(f"model.language_model.layers.{d_li}.self_attn.q_norm.weight")
        names.append(f"model.language_model.layers.{d_li}.self_attn.k_norm.weight")
        names.append(f"model.language_model.layers.{d_li}.input_layernorm.weight")
    for d_li in UNIQUE_DON_LIN_LAYERS:
        names.append(f"model.language_model.layers.{d_li}.input_layernorm.weight")
        names.append(f"model.language_model.layers.{d_li}.linear_attn.A_log")
        names.append(f"model.language_model.layers.{d_li}.linear_attn.norm.weight")
    return sorted(set(names))


def _load_donor_tensors(
    names: list[str],
    donor_dir: str | Path | None,
    donor_override: dict[str, torch.Tensor] | None = None,
    donor_override_dir: str | Path | None = None,
) -> tuple[dict[str, torch.Tensor], int, str]:
    """Load donor tensors strictly from override when provided, never touching donor_dir."""
    out: dict[str, torch.Tensor] = {}
    raw_bytes = 0

    if donor_override is not None:
        missing = [n for n in names if n not in donor_override]
        if missing:
            raise KeyError(f"donor_override missing {len(missing)} required tensor(s): {missing[:5]}")
        for n in names:
            t = donor_override[n].detach().cpu()
            out[n] = t
            raw_bytes += int(t.numel() * t.element_size())
        return out, raw_bytes, "donor_override_dict"

    if donor_override_dir is not None:
        override_path = Path(donor_override_dir)
        if not override_path.exists():
            raise FileNotFoundError(f"donor_override_dir does not exist: {override_path}")
        # Index all tensors across .safetensors files in override_path (or single file)
        shards = [override_path] if override_path.is_file() else sorted(override_path.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found in donor_override_dir: {override_path}")
        handles = [safe_open(s, framework="pt", device="cpu") for s in shards]
        key_to_handle: dict[str, Any] = {}
        for h in handles:
            for k in h.keys():
                key_to_handle[k] = h
        missing = [n for n in names if n not in key_to_handle]
        if missing:
            raise KeyError(f"donor_override_dir missing {len(missing)} required tensor(s): {missing[:5]}")
        for n in names:
            t = key_to_handle[n].get_tensor(n)
            out[n] = t
            raw_bytes += int(t.numel() * t.element_size())
        return out, raw_bytes, f"donor_override_dir:{override_path}"

    if donor_dir is None:
        raise ValueError("One of donor_dir, donor_override, or donor_override_dir must be provided")
    donor_path = Path(donor_dir)
    for n in names:
        shard = _resolve_tensor_file(donor_path, n)
        with safe_open(shard, framework="pt", device="cpu") as f:
            t = f.get_tensor(n)
            out[n] = t
            raw_bytes += int(t.numel() * t.element_size())
    return out, raw_bytes, f"donor_dir:{donor_path}"


def apply_t1(
    donor_dir: str | Path | None,
    recipient_dir: str | Path,
    out_dir: str | Path,
    manifest_path: str | Path,
    donor_override: dict[str, torch.Tensor] | None = None,
    donor_override_dir: str | Path | None = None,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Deterministically apply Weights-Only T1 cross-scale patch (Qwen3.5-9B -> Qwen3.5-0.8B)."""
    rec_path = Path(recipient_dir).resolve()
    donor_names = required_donor_tensors()
    dt, donor_raw_bytes, donor_source = _load_donor_tensors(
        names=donor_names,
        donor_dir=donor_dir,
        donor_override=donor_override,
        donor_override_dir=donor_override_dir,
    )
    if donor_raw_bytes > 200_000_000:
        raise RuntimeError(f"Donor bundle size {donor_raw_bytes} exceeds 200 MB limit")

    pair_map = dict(FULL_ATTN_PAIRS)

    # Precompute 9B 4-octave RoPE-to-NoPE RMS profiles from donor k_proj [4, 256, 4096]
    don_k_oct: dict[int, torch.Tensor] = {}
    for r_li, d_li in FULL_ATTN_PAIRS:
        kd = dt[f"model.language_model.layers.{d_li}.self_attn.k_proj.weight"].to(torch.float32)
        kd_h = kd.reshape(-1, 256, kd.shape[-1])
        d_oct = kd_h[:, :64, :].reshape(kd_h.shape[0], 4, 16, -1).pow(2).mean(dim=(0, 2, 3)).sqrt()
        d_nope = kd_h[:, 64:, :].pow(2).mean().sqrt().clamp_min(1e-8)
        don_k_oct[r_li] = d_oct / d_nope

    # Precompute recipient k_proj 4-octave profiles and FULL/LIN input_layernorm ratio
    rec_k_oct: dict[int, torch.Tensor] = {}
    rho_layer: dict[int, float] = {}
    rec_full_in_vals: list[float] = []
    rec_lin_in_vals: list[float] = []

    rec_k_shard = _resolve_tensor_file(rec_path, "model.language_model.layers.3.self_attn.k_proj.weight")
    with safe_open(rec_k_shard, framework="pt", device="cpu") as f:
        for r_li, _ in FULL_ATTN_PAIRS:
            kr = f.get_tensor(f"model.language_model.layers.{r_li}.self_attn.k_proj.weight").to(torch.float32)
            kr_h = kr.reshape(-1, 256, kr.shape[-1])
            r_oct = kr_h[:, :64, :].reshape(kr_h.shape[0], 4, 16, -1).pow(2).mean(dim=(0, 2, 3)).sqrt()
            r_nope = kr_h[:, 64:, :].pow(2).mean().sqrt().clamp_min(1e-8)
            rec_k_oct[r_li] = r_oct / r_nope
            rho_layer[r_li] = float((don_k_oct[r_li].mean() / rec_k_oct[r_li].mean().clamp_min(1e-8)).clamp(0.95, 1.30))
        for r_li, _ in FULL_ATTN_PAIRS:
            w = 1.0 + f.get_tensor(f"model.language_model.layers.{r_li}.input_layernorm.weight").to(torch.float32)
            rec_full_in_vals.append(float(w.mean().item()))
        for r_li in REC_LIN_LAYERS:
            w = 1.0 + f.get_tensor(f"model.language_model.layers.{r_li}.input_layernorm.weight").to(torch.float32)
            rec_lin_in_vals.append(float(w.mean().item()))

    d_full_in = sum(
        float((1.0 + dt[f"model.language_model.layers.{d_li}.input_layernorm.weight"].to(torch.float32)).mean().item())
        for _, d_li in FULL_ATTN_PAIRS
    ) / len(FULL_ATTN_PAIRS)
    d_lin_in = sum(
        float((1.0 + dt[f"model.language_model.layers.{d_li}.input_layernorm.weight"].to(torch.float32)).mean().item())
        for d_li in UNIQUE_DON_LIN_LAYERS
    ) / len(UNIQUE_DON_LIN_LAYERS)
    rec_full_in = sum(rec_full_in_vals) / len(rec_full_in_vals)
    rec_lin_in = sum(rec_lin_in_vals) / len(rec_lin_in_vals)

    raw_ratio = (max(d_full_in, 1e-4) / max(d_lin_in, 1e-4)) / (max(rec_full_in, 1e-4) / max(rec_lin_in, 1e-4))
    nope_gain = float(max(0.98, min(1.04, raw_ratio ** 0.08)))

    oct_mult_log: dict[str, list[float]] = {}

    def patch_fn(name: str, tensor: torch.Tensor) -> torch.Tensor | None:
        if not name.startswith("model.language_model.layers."):
            return None
        parts = name.split(".")
        if len(parts) < 6:
            return None
        li = int(parts[3])
        suf = ".".join(parts[4:])

        if li in pair_map:
            d_li = pair_map[li]
            if suf == "self_attn.k_proj.weight":
                kr = tensor.to(torch.float32).reshape(-1, 256, tensor.shape[-1])
                mult_oct = (don_k_oct[li] / rec_k_oct[li].clamp_min(1e-6)).pow(0.18).clamp(0.92, 1.12)
                mult_full = torch.ones(256, dtype=torch.float32)
                mult_full[:64] = mult_oct.repeat_interleave(16)
                kr_new = kr * mult_full.view(1, 256, 1)
                kr_new = kr_new * (kr.norm() / kr_new.norm().clamp_min(1e-12))
                out_t = kr_new.reshape(tensor.shape).to(tensor.dtype)
                if not torch.isfinite(out_t).all():
                    raise FloatingPointError(f"Non-finite values in patched {name}")
                return out_t

            if suf in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                rw = 1.0 + tensor.to(torch.float32)
                dw = 1.0 + dt[f"model.language_model.layers.{d_li}.{suf}"].to(torch.float32)
                r_abs = rw.abs().clamp_min(0.05)
                d_abs = dw.abs().clamp_min(0.05)
                r_n_oct = r_abs[:64].view(4, 16).pow(2).mean(dim=1).sqrt() / r_abs[64:].pow(2).mean().sqrt()
                d_n_oct = d_abs[:64].view(4, 16).pow(2).mean(dim=1).sqrt() / d_abs[64:].pow(2).mean().sqrt()
                raw_oct = (don_k_oct[li] / rec_k_oct[li].clamp_min(1e-6)).pow(0.32) * (
                    d_n_oct / r_n_oct.clamp_min(1e-6)
                ).pow(0.15)
                layer_prior = rho_layer[li] ** 0.55
                mult_oct = (0.55 * raw_oct + 0.45 * layer_prior).clamp(1.00, 1.12)
                oct_mult_log[f"L{li}_{suf.split('.')[1]}"] = [round(float(x), 4) for x in mult_oct.tolist()]
                mult_full = torch.full((256,), nope_gain, dtype=torch.float32)
                mult_full[:64] = mult_oct.repeat_interleave(16)
                out_t = ((rw * mult_full) - 1.0).to(tensor.dtype)
                if not torch.isfinite(out_t).all():
                    raise FloatingPointError(f"Non-finite values in patched {name}")
                return out_t

        if li in LIN_LAYER_MAP and li >= 12:
            d_li = LIN_LAYER_MAP[li]
            if suf == "linear_attn.A_log":
                ra = tensor.to(torch.float32)
                da = dt[f"model.language_model.layers.{d_li}.linear_attn.A_log"].to(torch.float32)
                da_sorted, _ = torch.sort(da)
                da_q = F.interpolate(
                    da_sorted.view(1, 1, -1),
                    size=ra.numel(),
                    mode="linear",
                    align_corners=True,
                ).view(-1)
                order = torch.argsort(ra)
                target = torch.empty_like(ra)
                target[order] = da_q
                out_t = (0.75 * ra + 0.25 * target).to(tensor.dtype)
                if not torch.isfinite(out_t).all():
                    raise FloatingPointError(f"Non-finite values in patched {name}")
                return out_t

            if suf == "linear_attn.norm.weight":
                rn = tensor.to(torch.float32)
                dn = dt[f"model.language_model.layers.{d_li}.linear_attn.norm.weight"].to(torch.float32)
                scale = float((dn.mean().clamp_min(0.1) / rn.mean().clamp_min(0.1)).pow(0.25).clamp(0.94, 1.08))
                out_t = (rn * scale).to(tensor.dtype)
                if not torch.isfinite(out_t).all():
                    raise FloatingPointError(f"Non-finite values in patched {name}")
                return out_t

        return None

    provenance: dict[str, Any] = {
        "session_id": "n006_neon_9b_08b_t1",
        "pair": "9b_to_08b",
        "track": "T1",
        "method": "T1_H8_kproj_band_plus_t1h3_clean",
        "donor_source": donor_source,
        "donor_forward_passes": 0,
        "gradient_steps": 0,
        "donor_tensors_used": donor_names,
        "donor_tensors": donor_names,
        "donor_tensors_raw_bytes": donor_raw_bytes,
        "full_attention_layer_mapping": [list(p) for p in FULL_ATTN_PAIRS],
        "linear_attention_layer_mapping": {str(k): v for k, v in sorted(LIN_LAYER_MAP.items()) if k >= 12},
        "formula": (
            "Full-attn L in {3,7,11,15,19,23} <- 9B {3,11,15,19,27,31}: "
            "(1) k_proj 4-octave RoPE ratio (don_k_oct/rec_k_oct)^0.18 clamped [0.92,1.12] on dims 0:64, isotropic 1.0 on 64:256, Frobenius-renormalized; "
            "(2) q_norm/k_norm (1+w) scaled on 4 RoPE octaves by clamp(0.55*(don_k_oct/rec_k_oct)^0.32*(d_n_oct/r_n_oct)^0.15 + 0.45*rho_l^0.55, 1.00, 1.12) and isotropic nope_gain=(don_full_over_lin/rec_full_over_lin)^0.08 on 64:256; "
            "Late linear-attn L in {12..22}: "
            "(3) linear_attn.A_log 1D OT quantile transport (32->16, blend 0.25); "
            "(4) linear_attn.norm.weight O(128)-isotropic gain pull (dn.mean/rn.mean)^0.25 clamped [0.94,1.08]."
        ),
        "derived_parameters": {
            "nope_gain": round(nope_gain, 6),
            "rho_by_layer": {str(k): round(v, 6) for k, v in sorted(rho_layer.items())},
            "oct_mults": oct_mult_log,
        },
    }

    record = apply_tensor_patches(
        base_dir=rec_path,
        out_dir=out_dir,
        patch_fn=patch_fn,
        provenance=provenance,
        manifest_path=manifest_path,
        overwrite=overwrite,
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply deterministic Weights-Only T1 patch (9B -> 0.8B).")
    parser.add_argument("--donor-dir", default=None)
    parser.add_argument("--recipient-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest-out", required=True)
    parser.add_argument("--donor-override-dir", default=None)
    args = parser.parse_args()

    rec = apply_t1(
        donor_dir=args.donor_dir,
        recipient_dir=args.recipient_dir,
        out_dir=args.out_dir,
        manifest_path=args.manifest_out,
        donor_override_dir=args.donor_override_dir,
        overwrite=True,
    )
    inv = rec["invariants"]
    prov = rec["provenance"]
    print(
        f"T1 applied: donor_tensors={len(prov['donor_tensors_used'])} "
        f"({prov['donor_tensors_raw_bytes']/1e6:.2f} MB) "
        f"changed_tensors={inv['changed_tensor_count']} "
        f"changed_params={inv['changed_params']} "
        f"rel_frob={inv['overall_relative_frobenius_norm']:.6f} "
        f"frozen_vision={inv['frozen_tensors_verified']}"
    )


if __name__ == "__main__":
    main()
