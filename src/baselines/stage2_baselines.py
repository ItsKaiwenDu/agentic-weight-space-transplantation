"""Stage 2 cross-scale conventional baselines (C3, C4_weights, C4_act) for Qwen3.5-9B -> 0.8B / 2B.

Implements three matched, training-free (0 gradient steps), architecture-preserving baselines
with proportional block-matched 32 -> 24 layer mapping (100% strict linear/full attention
layer-type alignment) and compact (<50 MB) standalone replay bundles so checkpoints can be
replayed bit-identically anywhere without requiring the 18 GB Qwen3.5-9B model on disk.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.optimize import linear_sum_assignment

from src.evaluation.runner import format_prompt, load_model_and_tokenizer
from src.interventions.patch_applier import apply_tensor_patches, verify_exact_reversion
from src.weight_io.safetensors_reader import (
    DEFAULT_FROZEN_PREFIXES,
    _resolve_tensor_file,
    sha256_file,
)


STAGE2_DONOR_LAYERS = 32
STAGE2_RECIPIENT_LAYERS = 24
FULL_ATTENTION_INTERVAL = 4

# Upper 16 of 24 recipient layers (cycles 2..5), matching Stage 1 target layer range
STAGE2_TARGET_LAYERS: tuple[int, ...] = tuple(range(8, 24))

MLP_ALL_PROJECTIONS: tuple[str, ...] = (
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)
MLP_DOWN_ONLY: tuple[str, ...] = ("down_proj.weight",)

VALID_PAIRS: tuple[str, ...] = ("9b_to_08b", "9b_to_2b")
VALID_ARMS: tuple[str, ...] = ("c3", "c4_weights", "c4_act")

DEFAULT_PAIR_CONFIGS: dict[str, dict[str, Any]] = {
    "9b_to_08b": {
        "donor_dir": "hf_cache/models/qwen3.5_9b",
        "recipient_dir": "hf_cache/models/qwen3.5_0.8b",
        "expected_total_params": 873_438_784,
        "expected_vision_tensors": 153,
    },
    "9b_to_2b": {
        "donor_dir": "hf_cache/models/qwen3.5_9b",
        "recipient_dir": "hf_cache/models/qwen3.5_2b",
        "expected_total_params": 2_274_069_824,
        "expected_vision_tensors": 297,
    },
}

DEFAULT_ALPHA = 0.05
DEFAULT_SEED = 42
DEFAULT_C3_SVD_RANK = 128
DEFAULT_C4_SVD_RANK = 48
DEFAULT_RIDGE_REL = 1e-2
MAX_BUNDLE_BYTES = 50 * 1024 * 1024  # 50 MiB strict cap per replay bundle


def get_qwen35_layer_types(
    num_layers: int,
    full_attention_interval: int = FULL_ATTENTION_INTERVAL,
) -> list[str]:
    """Return Qwen3.5 alternating layer_types sequence (3 linear_attention + 1 full_attention)."""
    return [
        "full_attention" if (i + 1) % full_attention_interval == 0 else "linear_attention"
        for i in range(num_layers)
    ]


def map_32_to_24_layers(target_layers: Iterable[int] | None = None) -> dict[int, int]:
    """Proportional block-matched 32 -> 24 layer mapping preserving 100% layer-type identity.

    Both Qwen3.5-9B (32 layers = 8 cycles of 4) and Qwen3.5-0.8B/2B (24 layers = 6 cycles of 4)
    have full_attention_interval = 4 (3 linear_attention + 1 full_attention per cycle).

    Recipient cycle c in 0..5 maps to donor cycle d_c = round(c * 7 / 5) -> [0, 1, 3, 4, 6, 7],
    preserving the intra-cycle offset k in 0..3:
        r_layer = 4 * c + k  -->  d_layer = 4 * d_c + k

    For target layers 8..23 (recipient cycles 2..5), this maps cleanly to donor cycles 3, 4, 6, 7
    (donor layers 12..15, 16..19, 24..27, 28..31).
    """
    full_map: dict[int, int] = {}
    donor_cycles = [round(c * 7 / 5) for c in range(6)]  # [0, 1, 3, 4, 6, 7]
    for c, d_c in enumerate(donor_cycles):
        for k in range(FULL_ATTENTION_INTERVAL):
            r_layer = c * FULL_ATTENTION_INTERVAL + k
            d_layer = d_c * FULL_ATTENTION_INTERVAL + k
            full_map[r_layer] = d_layer

    if target_layers is None:
        return full_map

    result: dict[int, int] = {}
    for r_l in sorted(set(int(x) for x in target_layers)):
        if r_l not in full_map:
            raise ValueError(f"Recipient layer index out of range [0, 23]: {r_l}")
        result[r_l] = full_map[r_l]
    return result


def verify_layer_type_alignment(
    layer_mapping: dict[int, int],
    donor_layer_types: list[str] | None = None,
    recipient_layer_types: list[str] | None = None,
) -> dict[str, Any]:
    """Assert 100% strict layer-type matching (linear->linear, full->full) across mapped layers."""
    d_types = donor_layer_types or get_qwen35_layer_types(STAGE2_DONOR_LAYERS)
    r_types = recipient_layer_types or get_qwen35_layer_types(STAGE2_RECIPIENT_LAYERS)

    mismatches: list[dict[str, Any]] = []
    counts = {"linear_attention": 0, "full_attention": 0}
    for r_l, d_l in sorted(layer_mapping.items()):
        rt = r_types[r_l]
        dt = d_types[d_l]
        if rt != dt:
            mismatches.append({"recipient_layer": r_l, "donor_layer": d_l, "r_type": rt, "d_type": dt})
        else:
            counts[rt] = counts.get(rt, 0) + 1

    if mismatches:
        raise AssertionError(f"Layer-type mismatches in mapping: {mismatches}")

    return {
        "total_mapped_layers": len(layer_mapping),
        "strict_type_match": True,
        "matched_counts": counts,
    }


def _load_layer_types_from_config(ckpt_dir: Path) -> list[str] | None:
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config", cfg)
    lt = text_cfg.get("layer_types")
    return list(lt) if isinstance(lt, list) else None


def _load_tensor_f32(ckpt_dir: Path, name: str) -> torch.Tensor:
    shard = _resolve_tensor_file(ckpt_dir, name)
    with safe_open(shard, framework="pt", device="cpu") as f:
        return f.get_tensor(name).to(torch.float32)


def _clear_device_memory(device: str = "mps") -> None:
    """Explicitly release Python/MPS/CUDA memory between sequential model loads."""
    gc.collect()
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def svd_truncate_canonical(
    mat: torch.Tensor,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Deterministic rank-r SVD with canonical column signs and symmetric sqrt(S) bfloat16 factors.

    Returns (u_fac_bf16, vt_fac_bf16, stats) such that u_fac @ vt_fac approximates mat.
    """
    w = mat.detach().cpu().to(torch.float32)
    u, s, vt = torch.linalg.svd(w, full_matrices=False)
    r = min(int(rank), int(s.numel()))
    u_r = u[:, :r]
    s_r = s[:r]
    vt_r = vt[:r, :]

    # Canonicalize signs deterministically (largest-magnitude entry per U column is positive)
    max_abs_idx = torch.argmax(u_r.abs(), dim=0)
    col_vals = u_r[max_abs_idx, torch.arange(r)]
    signs = torch.where(col_vals < 0, -torch.ones_like(col_vals), torch.ones_like(col_vals))
    u_r = u_r * signs.unsqueeze(0)
    vt_r = vt_r * signs.unsqueeze(1)

    sqrt_s = torch.sqrt(s_r.clamp_min(0.0))
    u_fac = (u_r * sqrt_s.unsqueeze(0)).to(torch.bfloat16).contiguous()
    vt_fac = (sqrt_s.unsqueeze(1) * vt_r).to(torch.bfloat16).contiguous()

    total_energy = float(torch.sum(s * s).item())
    kept_energy = float(torch.sum(s_r * s_r).item())
    return (
        u_fac,
        vt_fac,
        {
            "rank": r,
            "explained_variance_ratio": kept_energy / max(total_energy, 1e-12),
            "top_singular_value": float(s_r[0].item()) if r > 0 else 0.0,
            "min_kept_singular_value": float(s_r[-1].item()) if r > 0 else 0.0,
        },
    )


def load_stage2_dev_calibration_prompts(
    synth_hard_dev_path: str | Path = "data/development/synthetic_hard_dev.jsonl",
    gsm8k_dev_path: str | Path = "data/development/gsm8k_dev.jsonl",
    n_carry_hard: int = 32,
    n_gsm8k: int = 32,
) -> list[dict[str, str]]:
    """Load exactly 64 dev calibration prompts strictly from data/development/ (never val/test)."""
    forbidden_tokens = ("validation", "isolated", "heldout", "hidden_test", "/test/")
    for p in (synth_hard_dev_path, gsm8k_dev_path):
        resolved = str(Path(p).resolve())
        if "development" not in resolved:
            raise ValueError(f"Calibration must use data/development/ only, got: {resolved}")
        if any(tok in resolved.lower() for tok in forbidden_tokens):
            raise ValueError(f"Forbidden split path detected in calibration input: {resolved}")

    prompts: list[dict[str, str]] = []
    with Path(synth_hard_dev_path).open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("subskill") == "carry_hard":
                prompts.append({"id": str(r["id"]), "source": "carry_hard_dev", "prompt": str(r["prompt"])})
                if len(prompts) >= n_carry_hard:
                    break

    if len(prompts) < n_carry_hard:
        raise ValueError(f"Expected at least {n_carry_hard} carry_hard prompts, found {len(prompts)}")

    gsm_added = 0
    with Path(gsm8k_dev_path).open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            prompts.append({"id": str(r["id"]), "source": "gsm8k_dev", "prompt": str(r["prompt"])})
            gsm_added += 1
            if gsm_added >= n_gsm8k:
                break

    if gsm_added < n_gsm8k:
        raise ValueError(f"Expected at least {n_gsm8k} gsm8k_dev prompts, found {gsm_added}")

    return prompts


def compute_weights_only_procrustes(
    donor_dir: Path,
    recipient_dir: Path,
    sample_tokens: int = 16384,
    embed_name: str = "model.language_model.embed_tokens.weight",
) -> torch.Tensor:
    """Compute orthonormal Procrustes map P in R^{H_d x H_r} from shared token embeddings (0 forward passes)."""
    e_don = _load_tensor_f32(donor_dir, embed_name)
    e_rec = _load_tensor_f32(recipient_dir, embed_name)
    if e_don.shape[0] != e_rec.shape[0]:
        raise ValueError(f"Vocab mismatch: donor {e_don.shape[0]} vs recipient {e_rec.shape[0]}")

    vocab_n = e_don.shape[0]
    n = min(sample_tokens, vocab_n)
    idx = torch.linspace(0, vocab_n - 1, steps=n, dtype=torch.long)
    ed_sub = e_don.index_select(0, idx).to(torch.float64)
    er_sub = e_rec.index_select(0, idx).to(torch.float64)
    del e_don, e_rec

    cross = ed_sub.T @ er_sub
    u, _, vt = torch.linalg.svd(cross, full_matrices=False)
    proj = (u @ vt).to(torch.float32)
    return proj


def _align_swiglu_weights_only(
    gate_d: torch.Tensor,
    up_d: torch.Tensor,
    down_d: torch.Tensor,
    gate_r: torch.Tensor,
    up_r: torch.Tensor,
    down_r: torch.Tensor,
    proj: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project donor SwiGLU MLP via orthogonal Procrustes map, salience-prune, and Hungarian-align."""
    g_proj = gate_d @ proj       # [I_d, H_r]
    u_proj = up_d @ proj         # [I_d, H_r]
    d_proj = proj.T @ down_d     # [H_r, I_d]

    inter_r = gate_r.shape[0]
    inter_d = gate_d.shape[0]

    if inter_d > inter_r:
        imp = (
            torch.linalg.vector_norm(g_proj, dim=1)
            * torch.linalg.vector_norm(u_proj, dim=1)
            * torch.linalg.vector_norm(d_proj, dim=0)
        )
        top_idx = torch.topk(imp, k=inter_r, largest=True).indices
        g_sel = g_proj.index_select(0, top_idx)
        u_sel = u_proj.index_select(0, top_idx)
        d_sel = d_proj.index_select(1, top_idx)
    else:
        g_sel, u_sel, d_sel = g_proj, u_proj, d_proj

    sig_d = torch.cat([g_sel, u_sel, d_sel.T], dim=1)
    sig_r = torch.cat([gate_r, up_r, down_r.T], dim=1)
    sig_d_n = sig_d / torch.linalg.vector_norm(sig_d, dim=1, keepdim=True).clamp_min(1e-12)
    sig_r_n = sig_r / torch.linalg.vector_norm(sig_r, dim=1, keepdim=True).clamp_min(1e-12)
    sim = (sig_r_n @ sig_d_n.T).numpy()

    _, col_ind = linear_sum_assignment(-sim)
    perm = torch.from_numpy(col_ind.astype(np.int64))

    return (
        g_sel.index_select(0, perm),
        u_sel.index_select(0, perm),
        d_sel.index_select(1, perm),
    )


def collect_model_mlp_activations(
    ckpt_dir: str | Path,
    prompts: list[dict[str, str]],
    layer_indices: Iterable[int],
    device: str = "mps",
    dtype_name: str = "bfloat16",
) -> dict[str, Any]:
    """Collect MLP input (X), intermediate (H), and output (Y) activations in bfloat16 CPU buffers.

    Loads ONE model at a time and completely unloads it before returning.
    """
    layers = sorted(set(int(l) for l in layer_indices))
    t0 = time.perf_counter()
    model, tokenizer, dev, load_sec = load_model_and_tokenizer(
        ckpt_dir,
        device=device,
        dtype_name=dtype_name,
    )

    xs: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    hs: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    ys: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    handles = []

    lm_layers = model.model.language_model.layers
    for l in layers:
        mlp = lm_layers[l].mlp

        def _make_mlp_hook(layer_id: int):
            def _hook(_mod, inp, out):
                x_t = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(device="cpu", dtype=torch.bfloat16)
                y_t = out.detach().reshape(-1, out.shape[-1]).to(device="cpu", dtype=torch.bfloat16)
                xs[layer_id].append(x_t)
                ys[layer_id].append(y_t)
            return _hook

        def _make_down_prehook(layer_id: int):
            def _pre(_mod, inp):
                h_t = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(device="cpu", dtype=torch.bfloat16)
                hs[layer_id].append(h_t)
            return _pre

        handles.append(mlp.register_forward_hook(_make_mlp_hook(l)))
        handles.append(mlp.down_proj.register_forward_pre_hook(_make_down_prehook(l)))

    total_tokens = 0
    try:
        with torch.inference_mode():
            for item in prompts:
                txt = format_prompt(tokenizer, item["prompt"], enable_thinking=False)
                enc = tokenizer(txt, return_tensors="pt").to(dev)
                total_tokens += int(enc["input_ids"].shape[1])
                _ = model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        del model, tokenizer
        _clear_device_memory(dev)

    packed: dict[int, dict[str, torch.Tensor]] = {}
    for l in layers:
        packed[l] = {
            "x": torch.cat(xs[l], dim=0),
            "h": torch.cat(hs[l], dim=0),
            "y": torch.cat(ys[l], dim=0),
        }
        xs[l].clear()
        hs[l].clear()
        ys[l].clear()

    return {
        "layers": packed,
        "total_tokens": total_tokens,
        "num_prompts": len(prompts),
        "load_sec": load_sec,
        "elapsed_sec": time.perf_counter() - t0,
    }


def fit_ridge_mlp_alignment(
    x_d: torch.Tensor,
    h_d: torch.Tensor,
    y_d: torch.Tensor,
    x_r: torch.Tensor,
    h_r: torch.Tensor,
    y_r: torch.Tensor,
    gate_d: torch.Tensor,
    up_d: torch.Tensor,
    down_d: torch.Tensor,
    ridge_rel: float = DEFAULT_RIDGE_REL,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Fit closed-form scale-regularized Ridge cross-scale MLP alignment + APM neuron matching.

    Solves:
      W_r2d = argmin_W ||X_r W - X_d||_F^2 + lam_in ||W||_F^2   (shape [H_r, H_d])
      P_out = argmin_P ||Y_d P - Y_r||_F^2 + lam_out ||P||_F^2  (shape [H_d, H_r])
    Prunes donor intermediate neurons via APM salience (mean(|H_d|) * ||W_down_d||_col)
    and permutation-matches via centered activation correlation Hungarian assignment.
    """
    if x_d.shape[0] != x_r.shape[0]:
        raise ValueError(f"Token count mismatch: donor {x_d.shape[0]} vs recipient {x_r.shape[0]}")

    xd64 = x_d.to(torch.float64)
    xr64 = x_r.to(torch.float64)
    yd64 = y_d.to(torch.float64)
    yr64 = y_r.to(torch.float64)

    # 1. Closed-form Ridge input map: X_r @ W_r2d ≈ X_d
    h_r_dim = xr64.shape[1]
    xtx = xr64.T @ xr64
    lam_in = float(ridge_rel) * max(float(torch.trace(xtx).item()) / max(h_r_dim, 1), 1e-8)
    w_r2d = torch.linalg.solve(
        xtx + lam_in * torch.eye(h_r_dim, dtype=torch.float64),
        xr64.T @ xd64,
    )
    in_r2 = 1.0 - float(torch.sum((xd64 - xr64 @ w_r2d) ** 2).item()) / max(
        float(torch.sum((xd64 - xd64.mean(dim=0, keepdim=True)) ** 2).item()), 1e-12
    )

    # 2. Closed-form Ridge output map: Y_d @ P_out ≈ Y_r
    h_d_dim = yd64.shape[1]
    yty = yd64.T @ yd64
    lam_out = float(ridge_rel) * max(float(torch.trace(yty).item()) / max(h_d_dim, 1), 1e-8)
    p_out = torch.linalg.solve(
        yty + lam_out * torch.eye(h_d_dim, dtype=torch.float64),
        yd64.T @ yr64,
    )
    out_r2 = 1.0 - float(torch.sum((yr64 - yd64 @ p_out) ** 2).item()) / max(
        float(torch.sum((yr64 - yr64.mean(dim=0, keepdim=True)) ** 2).item()), 1e-12
    )

    w_r2d_f32 = w_r2d.to(torch.float32)  # [H_r, H_d]
    p_out_f32 = p_out.to(torch.float32)  # [H_d, H_r]

    # 3. APM salience pruning: mean(|h_j|) * ||W_down[:, j]||_2
    hd_f32 = h_d.to(torch.float32)
    hr_f32 = h_r.to(torch.float32)
    inter_r = hr_f32.shape[1]
    inter_d = hd_f32.shape[1]

    if inter_d > inter_r:
        hd_mean_abs = hd_f32.abs().mean(dim=0)
        sal = hd_mean_abs * torch.linalg.vector_norm(down_d, dim=0)
        top_idx = torch.topk(sal, k=inter_r, largest=True).indices
        g_sel = gate_d.index_select(0, top_idx)
        u_sel = up_d.index_select(0, top_idx)
        d_sel = down_d.index_select(1, top_idx)
        hd_sel = hd_f32.index_select(1, top_idx)
    else:
        g_sel, u_sel, d_sel, hd_sel = gate_d, up_d, down_d, hd_f32

    # 4. Activation-correlation Hungarian matching
    hd_c = hd_sel - hd_sel.mean(dim=0, keepdim=True)
    hr_c = hr_f32 - hr_f32.mean(dim=0, keepdim=True)
    hd_n = hd_c / torch.linalg.vector_norm(hd_c, dim=0, keepdim=True).clamp_min(1e-8)
    hr_n = hr_c / torch.linalg.vector_norm(hr_c, dim=0, keepdim=True).clamp_min(1e-8)
    act_corr = (hr_n.T @ hd_n).numpy()
    _, col_ind = linear_sum_assignment(-act_corr)
    perm = torch.from_numpy(col_ind.astype(np.int64))

    g_perm = g_sel.index_select(0, perm)
    u_perm = u_sel.index_select(0, perm)
    d_perm = d_sel.index_select(1, perm)

    # 5. Cross-scale residual projection:
    # gate_d(x_d) ≈ gate_d(x_r @ W_r2d) = x_r @ (gate_d @ W_r2d^T)^T
    # y_r ≈ y_d @ P_out = (h @ down_d^T) @ P_out = h @ (P_out^T @ down_d)^T
    g_al = g_perm @ w_r2d_f32.T
    u_al = u_perm @ w_r2d_f32.T
    d_al = p_out_f32.T @ d_perm

    diag = {
        "ridge_in_r2": in_r2,
        "ridge_out_r2": out_r2,
        "lam_in": lam_in,
        "lam_out": lam_out,
        "mean_matched_corr": float(act_corr[np.arange(inter_r), col_ind].mean()),
    }
    return g_al, u_al, d_al, diag


def _save_bundle_and_manifest(
    *,
    pair: str,
    arm: str,
    condition: str,
    track: str,
    description: str,
    donor_dir: Path,
    recipient_dir: Path,
    layer_mapping: dict[int, int],
    layer_alignment_check: dict[str, Any],
    target_projections: tuple[str, ...],
    alpha: float,
    seed: int,
    svd_rank: int,
    donor_forward_passes: int,
    bundle_tensors: dict[str, torch.Tensor],
    per_tensor_svd_stats: dict[str, dict[str, float]],
    bundle_path: Path,
    manifest_path: Path,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save compact (<50 MB) standalone safetensors replay bundle + lightweight JSON manifest."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    sf_meta = {
        "pair": pair,
        "arm": arm,
        "condition": condition,
        "track": track,
        "alpha": str(alpha),
        "seed": str(seed),
        "svd_rank": str(svd_rank),
        "gradient_steps": "0",
        "donor_forward_passes": str(donor_forward_passes),
        "target_layers": json.dumps(sorted(layer_mapping.keys())),
        "layer_mapping": json.dumps({str(k): int(v) for k, v in sorted(layer_mapping.items())}),
    }
    ordered_tensors = {k: bundle_tensors[k] for k in sorted(bundle_tensors.keys())}
    save_file(ordered_tensors, str(bundle_path), metadata=sf_meta)

    bundle_size = bundle_path.stat().st_size
    if bundle_size > MAX_BUNDLE_BYTES:
        raise AssertionError(
            f"Bundle {bundle_path} exceeds 50 MiB limit: {bundle_size:,} bytes > {MAX_BUNDLE_BYTES:,}"
        )
    bundle_sha = sha256_file(bundle_path)

    manifest: dict[str, Any] = {
        "schema_version": "stage2_baseline_bundle_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "pair": pair,
        "arm": arm,
        "condition": condition,
        "track": track,
        "description": description,
        "gradient_steps": 0,
        "donor_forward_passes": donor_forward_passes,
        "donor_dir": str(donor_dir),
        "recipient_dir": str(recipient_dir),
        "alpha": float(alpha),
        "seed": int(seed),
        "svd_rank": int(svd_rank),
        "target_layers": sorted(layer_mapping.keys()),
        "layer_mapping": {str(k): int(v) for k, v in sorted(layer_mapping.items())},
        "layer_type_alignment": layer_alignment_check,
        "target_projections": list(target_projections),
        "target_tensor_count": len(per_tensor_svd_stats),
        "bundle_path": str(bundle_path),
        "bundle_size_bytes": bundle_size,
        "bundle_size_mb": round(bundle_size / (1024 * 1024), 3),
        "bundle_sha256": bundle_sha,
        "svd_summary": {
            "mean_explained_variance_ratio": float(
                np.mean([v["explained_variance_ratio"] for v in per_tensor_svd_stats.values()])
            ),
            "min_explained_variance_ratio": float(
                np.min([v["explained_variance_ratio"] for v in per_tensor_svd_stats.values()])
            ),
            "max_explained_variance_ratio": float(
                np.max([v["explained_variance_ratio"] for v in per_tensor_svd_stats.values()])
            ),
        },
        "per_tensor_svd": per_tensor_svd_stats,
    }
    if extra_metadata:
        manifest.update(extra_metadata)

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_c3_bundle(
    pair: str,
    donor_dir: str | Path,
    recipient_dir: str | Path,
    bundle_path: str | Path,
    manifest_path: str | Path,
    layer_mapping: dict[int, int] | None = None,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
    svd_rank: int = DEFAULT_C3_SVD_RANK,
) -> dict[str, Any]:
    """Build C3 (seeded random unaligned 9B down_proj slice) standalone replay bundle (0 forward passes)."""
    d_path = Path(donor_dir).resolve()
    r_path = Path(recipient_dir).resolve()
    mapping = layer_mapping if layer_mapping is not None else map_32_to_24_layers(STAGE2_TARGET_LAYERS)
    align_check = verify_layer_type_alignment(
        mapping,
        _load_layer_types_from_config(d_path),
        _load_layer_types_from_config(r_path),
    )

    rng = torch.Generator(device="cpu").manual_seed(seed)
    bundle_tensors: dict[str, torch.Tensor] = {}
    svd_stats: dict[str, dict[str, float]] = {}

    for r_l, d_l in sorted(mapping.items()):
        r_name = f"model.language_model.layers.{r_l}.mlp.down_proj.weight"
        d_name = f"model.language_model.layers.{d_l}.mlp.down_proj.weight"

        d_w = _load_tensor_f32(d_path, d_name)
        r_w = _load_tensor_f32(r_path, r_name)
        if d_w.ndim != 2 or r_w.ndim != 2:
            raise ValueError(f"Expected 2D weight for {r_name}/{d_name}")

        row_idx = torch.randperm(d_w.shape[0], generator=rng)[: r_w.shape[0]]
        col_idx = torch.randperm(d_w.shape[1], generator=rng)[: r_w.shape[1]]
        d_slice = d_w.index_select(0, row_idx).index_select(1, col_idx)

        u_fac, vt_fac, st = svd_truncate_canonical(d_slice, rank=svd_rank)
        bundle_tensors[f"{r_name}__u"] = u_fac
        bundle_tensors[f"{r_name}__vt"] = vt_fac
        svd_stats[r_name] = st
        del d_w, r_w, d_slice

    return _save_bundle_and_manifest(
        pair=pair,
        arm="c3",
        condition="C3",
        track="control_random_donor_slice",
        description=(
            "Deterministic seeded (seed=42) random unaligned 9B donor MLP down_proj slice "
            "(block-matched 32->24 layers 8..23, rank-128 SVD factored for <50 MB standalone replay, "
            "norm-matched, alpha=0.05)"
        ),
        donor_dir=d_path,
        recipient_dir=r_path,
        layer_mapping=mapping,
        layer_alignment_check=align_check,
        target_projections=MLP_DOWN_ONLY,
        alpha=alpha,
        seed=seed,
        svd_rank=svd_rank,
        donor_forward_passes=0,
        bundle_tensors=bundle_tensors,
        per_tensor_svd_stats=svd_stats,
        bundle_path=Path(bundle_path),
        manifest_path=Path(manifest_path),
    )


def build_c4_weights_bundle(
    pair: str,
    donor_dir: str | Path,
    recipient_dir: str | Path,
    bundle_path: str | Path,
    manifest_path: str | Path,
    layer_mapping: dict[int, int] | None = None,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
    svd_rank: int = DEFAULT_C4_SVD_RANK,
    sample_tokens: int = 16384,
) -> dict[str, Any]:
    """Build C4_weights (weights-only Procrustes + SwiGLU alignment + SVD truncation) bundle (0 forward passes)."""
    d_path = Path(donor_dir).resolve()
    r_path = Path(recipient_dir).resolve()
    mapping = layer_mapping if layer_mapping is not None else map_32_to_24_layers(STAGE2_TARGET_LAYERS)
    align_check = verify_layer_type_alignment(
        mapping,
        _load_layer_types_from_config(d_path),
        _load_layer_types_from_config(r_path),
    )

    proj = compute_weights_only_procrustes(d_path, r_path, sample_tokens=sample_tokens)

    bundle_tensors: dict[str, torch.Tensor] = {}
    svd_stats: dict[str, dict[str, float]] = {}

    for r_l, d_l in sorted(mapping.items()):
        r_g = f"model.language_model.layers.{r_l}.mlp.gate_proj.weight"
        r_u = f"model.language_model.layers.{r_l}.mlp.up_proj.weight"
        r_d = f"model.language_model.layers.{r_l}.mlp.down_proj.weight"
        d_g = f"model.language_model.layers.{d_l}.mlp.gate_proj.weight"
        d_u = f"model.language_model.layers.{d_l}.mlp.up_proj.weight"
        d_d = f"model.language_model.layers.{d_l}.mlp.down_proj.weight"

        gate_d, up_d, down_d = (
            _load_tensor_f32(d_path, d_g),
            _load_tensor_f32(d_path, d_u),
            _load_tensor_f32(d_path, d_d),
        )
        gate_r, up_r, down_r = (
            _load_tensor_f32(r_path, r_g),
            _load_tensor_f32(r_path, r_u),
            _load_tensor_f32(r_path, r_d),
        )

        g_al, u_al, d_al = _align_swiglu_weights_only(gate_d, up_d, down_d, gate_r, up_r, down_r, proj)
        for r_name, aligned_mat in ((r_g, g_al), (r_u, u_al), (r_d, d_al)):
            u_fac, vt_fac, st = svd_truncate_canonical(aligned_mat, rank=svd_rank)
            bundle_tensors[f"{r_name}__u"] = u_fac
            bundle_tensors[f"{r_name}__vt"] = vt_fac
            svd_stats[r_name] = st
        del gate_d, up_d, down_d, gate_r, up_r, down_r, g_al, u_al, d_al

    return _save_bundle_and_manifest(
        pair=pair,
        arm="c4_weights",
        condition="C4_weights",
        track="T1_weights_only",
        description=(
            "Weights-only cross-scale orthogonal Procrustes (shared token embeddings, 0 forward passes) "
            "+ SwiGLU neuron salience pruning & Hungarian alignment + rank-48 SVD truncation "
            "(block-matched 32->24 layers 8..23, norm-matched, alpha=0.05)"
        ),
        donor_dir=d_path,
        recipient_dir=r_path,
        layer_mapping=mapping,
        layer_alignment_check=align_check,
        target_projections=MLP_ALL_PROJECTIONS,
        alpha=alpha,
        seed=seed,
        svd_rank=svd_rank,
        donor_forward_passes=0,
        bundle_tensors=bundle_tensors,
        per_tensor_svd_stats=svd_stats,
        bundle_path=Path(bundle_path),
        manifest_path=Path(manifest_path),
        extra_metadata={"procrustes_sample_tokens": int(sample_tokens)},
    )


def build_c4_act_bundle_from_activations(
    pair: str,
    donor_dir: str | Path,
    recipient_dir: str | Path,
    donor_acts: dict[str, Any],
    recipient_acts: dict[str, Any],
    prompts: list[dict[str, str]],
    bundle_path: str | Path,
    manifest_path: str | Path,
    layer_mapping: dict[int, int] | None = None,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
    svd_rank: int = DEFAULT_C4_SVD_RANK,
    ridge_rel: float = DEFAULT_RIDGE_REL,
) -> dict[str, Any]:
    """Fit C4_act Ridge + APM transfer from pre-collected sequential activations and save <50 MB bundle."""
    d_path = Path(donor_dir).resolve()
    r_path = Path(recipient_dir).resolve()
    mapping = layer_mapping if layer_mapping is not None else map_32_to_24_layers(STAGE2_TARGET_LAYERS)
    align_check = verify_layer_type_alignment(
        mapping,
        _load_layer_types_from_config(d_path),
        _load_layer_types_from_config(r_path),
    )

    bundle_tensors: dict[str, torch.Tensor] = {}
    svd_stats: dict[str, dict[str, float]] = {}
    ridge_diag: dict[str, dict[str, float]] = {}

    for r_l, d_l in sorted(mapping.items()):
        r_g = f"model.language_model.layers.{r_l}.mlp.gate_proj.weight"
        r_u = f"model.language_model.layers.{r_l}.mlp.up_proj.weight"
        r_d = f"model.language_model.layers.{r_l}.mlp.down_proj.weight"
        d_g = f"model.language_model.layers.{d_l}.mlp.gate_proj.weight"
        d_u = f"model.language_model.layers.{d_l}.mlp.up_proj.weight"
        d_d = f"model.language_model.layers.{d_l}.mlp.down_proj.weight"

        gate_d = _load_tensor_f32(d_path, d_g)
        up_d = _load_tensor_f32(d_path, d_u)
        down_d = _load_tensor_f32(d_path, d_d)

        d_act = donor_acts["layers"][d_l]
        r_act = recipient_acts["layers"][r_l]

        g_al, u_al, d_al, diag = fit_ridge_mlp_alignment(
            x_d=d_act["x"],
            h_d=d_act["h"],
            y_d=d_act["y"],
            x_r=r_act["x"],
            h_r=r_act["h"],
            y_r=r_act["y"],
            gate_d=gate_d,
            up_d=up_d,
            down_d=down_d,
            ridge_rel=ridge_rel,
        )
        ridge_diag[str(r_l)] = diag

        for r_name, aligned_mat in ((r_g, g_al), (r_u, u_al), (r_d, d_al)):
            u_fac, vt_fac, st = svd_truncate_canonical(aligned_mat, rank=svd_rank)
            bundle_tensors[f"{r_name}__u"] = u_fac
            bundle_tensors[f"{r_name}__vt"] = vt_fac
            svd_stats[r_name] = st
        del gate_d, up_d, down_d, g_al, u_al, d_al

    prompt_ids = [p["id"] for p in prompts]
    prompt_hash = hashlib.sha256(json.dumps(prompt_ids).encode("utf-8")).hexdigest()

    return _save_bundle_and_manifest(
        pair=pair,
        arm="c4_act",
        condition="C4_act",
        track="T2_activation_assisted",
        description=(
            "Activation-guided closed-form Ridge cross-scale residual projection + APM salience "
            "pruning & activation-correlation Hungarian matching + rank-48 SVD truncation on 64 "
            "data/development/ prompts (32 carry_hard_dev + 32 gsm8k_dev; block-matched 32->24 "
            "layers 8..23, norm-matched, alpha=0.05)"
        ),
        donor_dir=d_path,
        recipient_dir=r_path,
        layer_mapping=mapping,
        layer_alignment_check=align_check,
        target_projections=MLP_ALL_PROJECTIONS,
        alpha=alpha,
        seed=seed,
        svd_rank=svd_rank,
        donor_forward_passes=len(prompts),
        bundle_tensors=bundle_tensors,
        per_tensor_svd_stats=svd_stats,
        bundle_path=Path(bundle_path),
        manifest_path=Path(manifest_path),
        extra_metadata={
            "ridge_rel": float(ridge_rel),
            "calibration": {
                "split": "data/development",
                "num_prompts": len(prompts),
                "sources": {
                    "carry_hard_dev": sum(1 for p in prompts if p.get("source") == "carry_hard_dev"),
                    "gsm8k_dev": sum(1 for p in prompts if p.get("source") == "gsm8k_dev"),
                },
                "donor_total_tokens": int(donor_acts["total_tokens"]),
                "recipient_total_tokens": int(recipient_acts["total_tokens"]),
                "prompt_ids_sha256": prompt_hash,
                "prompt_ids": prompt_ids,
            },
            "ridge_summary": {
                "mean_in_r2": float(np.mean([v["ridge_in_r2"] for v in ridge_diag.values()])),
                "mean_out_r2": float(np.mean([v["ridge_out_r2"] for v in ridge_diag.values()])),
                "mean_matched_corr": float(np.mean([v["mean_matched_corr"] for v in ridge_diag.values()])),
            },
            "per_layer_ridge": ridge_diag,
        },
    )


def apply_stage2_baseline_bundle(
    *,
    pair: str,
    arm: str,
    recipient_dir: str | Path,
    out_dir: str | Path,
    bundle_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    alpha: float | None = None,
    patch_manifest_out: str | Path | None = None,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Deterministically replay a Stage 2 baseline checkpoint from its <50 MB bundle (no 9B needed!)."""
    if pair not in VALID_PAIRS:
        raise ValueError(f"Unsupported pair: {pair!r}. Expected one of {VALID_PAIRS}")
    if arm not in VALID_ARMS:
        raise ValueError(f"Unsupported arm: {arm!r}. Expected one of {VALID_ARMS}")

    b_path = Path(bundle_path) if bundle_path is not None else Path("hf_cache/stage2_bundles") / pair / f"{arm}_bundle.safetensors"
    m_path = Path(manifest_path) if manifest_path is not None else Path("runs/stage2_baselines") / pair / f"{arm}_manifest.json"
    if not b_path.exists():
        raise FileNotFoundError(f"Stage 2 replay bundle not found: {b_path}")

    manifest_data: dict[str, Any] | None = None
    if m_path.exists():
        manifest_data = json.loads(m_path.read_text(encoding="utf-8"))
        expected_sha = manifest_data.get("bundle_sha256")
        actual_sha = sha256_file(b_path)
        if expected_sha and actual_sha != expected_sha:
            raise AssertionError(
                f"Bundle SHA-256 mismatch for {b_path}: expected {expected_sha}, got {actual_sha}"
            )

    bundle_tensors: dict[str, torch.Tensor] = {}
    with safe_open(b_path, framework="pt", device="cpu") as f:
        sf_meta = f.metadata() or {}
        for k in f.keys():
            bundle_tensors[k] = f.get_tensor(k)

    resolved_alpha = float(
        alpha
        if alpha is not None
        else (
            manifest_data["alpha"]
            if manifest_data and "alpha" in manifest_data
            else float(sf_meta.get("alpha", DEFAULT_ALPHA))
        )
    )

    def patch_fn(name: str, tensor: torch.Tensor) -> torch.Tensor | None:
        u_key = f"{name}__u"
        vt_key = f"{name}__vt"
        if u_key not in bundle_tensors or vt_key not in bundle_tensors:
            return None

        r_w = tensor.to(torch.float32)
        d_hat = bundle_tensors[u_key].to(torch.float32) @ bundle_tensors[vt_key].to(torch.float32)
        if d_hat.shape != r_w.shape:
            raise AssertionError(f"Bundle factor shape mismatch for {name}: {d_hat.shape} vs {r_w.shape}")

        r_norm = float(torch.linalg.vector_norm(r_w).item())
        d_norm = max(float(torch.linalg.vector_norm(d_hat).item()), 1e-12)
        d_normed = d_hat * (r_norm / d_norm)
        merged = (1.0 - resolved_alpha) * r_w + resolved_alpha * d_normed
        return merged.to(tensor.dtype)

    provenance: dict[str, Any] = {
        "pair": pair,
        "arm": arm,
        "condition": sf_meta.get("condition", arm.upper()),
        "track": sf_meta.get("track", "unknown"),
        "alpha": resolved_alpha,
        "gradient_steps": 0,
        "donor_forward_passes": int(sf_meta.get("donor_forward_passes", 0)),
        "svd_rank": int(sf_meta.get("svd_rank", 0)),
        "bundle_path": str(b_path),
        "bundle_sha256": sha256_file(b_path),
        "replay_without_donor": True,
    }
    if manifest_data:
        provenance["layer_mapping"] = manifest_data.get("layer_mapping")
        provenance["target_layers"] = manifest_data.get("target_layers")

    rec = apply_tensor_patches(
        base_dir=recipient_dir,
        out_dir=out_dir,
        patch_fn=patch_fn,
        provenance=provenance,
        manifest_path=patch_manifest_out,
        frozen_prefixes=DEFAULT_FROZEN_PREFIXES,
        overwrite=overwrite,
    )

    out_path = Path(out_dir).resolve()
    shard_shas = {s.name: sha256_file(s) for s in sorted(out_path.glob("*.safetensors"))}
    rec["shard_sha256s"] = shard_shas
    # Single deterministic digest across all output safetensors shards
    combined = hashlib.sha256()
    for name in sorted(shard_shas.keys()):
        combined.update(f"{name}:{shard_shas[name]}\n".encode("utf-8"))
    rec["checkpoint_replay_sha256"] = combined.hexdigest()
    return rec


def run_one_prompt_forward_sanity(
    ckpt_dir: str | Path,
    device: str = "mps",
    dtype_name: str = "bfloat16",
    prompt: str = "Compute the exact integer value: 123456 + 654321",
) -> dict[str, Any]:
    """Run a 1-prompt forward pass sanity check asserting zero NaNs and zero Infs in logits."""
    model, tokenizer, dev, load_sec = load_model_and_tokenizer(
        ckpt_dir,
        device=device,
        dtype_name=dtype_name,
    )
    try:
        with torch.inference_mode():
            txt = format_prompt(tokenizer, prompt, enable_thinking=False)
            enc = tokenizer(txt, return_tensors="pt").to(dev)
            out = model(**enc, use_cache=False)
            logits = out.logits.detach().to(device="cpu", dtype=torch.float32)

        nan_count = int(torch.isnan(logits).sum().item())
        inf_count = int(torch.isinf(logits).sum().item())
        last_logits = logits[0, -1]
        top1_id = int(torch.argmax(last_logits).item())
        top1_tok = tokenizer.decode([top1_id])
        result = {
            "prompt": prompt,
            "seq_len": int(enc["input_ids"].shape[1]),
            "nan_count": nan_count,
            "inf_count": inf_count,
            "all_finite": (nan_count == 0 and inf_count == 0),
            "logits_min": float(logits.min().item()),
            "logits_max": float(logits.max().item()),
            "top1_token_id": top1_id,
            "top1_token": top1_tok,
            "load_sec": round(load_sec, 3),
        }
        if not result["all_finite"]:
            raise AssertionError(f"Non-finite logits in {ckpt_dir}: nan={nan_count}, inf={inf_count}")
        return result
    finally:
        del model, tokenizer
        _clear_device_memory(dev)


def verify_stage2_baseline(
    *,
    pair: str,
    arm: str,
    recipient_dir: str | Path,
    bundle_path: str | Path,
    manifest_path: str | Path,
    expected_total_params: int | None = None,
    expected_vision_tensors: int | None = None,
    device: str = "mps",
    dtype_name: str = "bfloat16",
    run_forward_check: bool = True,
) -> dict[str, Any]:
    """Independently verify 2x deterministic replay SHA-256, invariants, exact reversion, and 0 NaNs.

    Temporary checkpoints are always cleaned up in a finally block so hf_cache stays clean.
    """
    tmp_root = Path(tempfile.mkdtemp(prefix=f"awst_verify_{pair}_{arm}_"))
    try:
        ckpt_1 = tmp_root / "replay_1"
        ckpt_2 = tmp_root / "replay_2"
        reverted = tmp_root / "reverted"

        rec1 = apply_stage2_baseline_bundle(
            pair=pair,
            arm=arm,
            recipient_dir=recipient_dir,
            out_dir=ckpt_1,
            bundle_path=bundle_path,
            manifest_path=manifest_path,
            overwrite=True,
        )
        inv = rec1["invariants"]

        if expected_total_params is not None and inv["total_params"] != expected_total_params:
            raise AssertionError(
                f"Param count mismatch for {pair}/{arm}: {inv['total_params']} != {expected_total_params}"
            )
        if expected_vision_tensors is not None and inv["frozen_tensors_verified"] != expected_vision_tensors:
            raise AssertionError(
                f"Frozen vision tensor count mismatch for {pair}/{arm}: "
                f"{inv['frozen_tensors_verified']} != {expected_vision_tensors}"
            )
        if rec1["provenance"]["gradient_steps"] != 0:
            raise AssertionError(f"Expected gradient_steps == 0 for {pair}/{arm}")

        # 2x deterministic replay check
        rec2 = apply_stage2_baseline_bundle(
            pair=pair,
            arm=arm,
            recipient_dir=recipient_dir,
            out_dir=ckpt_2,
            bundle_path=bundle_path,
            manifest_path=manifest_path,
            overwrite=True,
        )
        replay_match = (
            rec1["checkpoint_replay_sha256"] == rec2["checkpoint_replay_sha256"]
            and rec1["shard_sha256s"] == rec2["shard_sha256s"]
        )
        if not replay_match:
            raise AssertionError(
                f"2x deterministic replay SHA-256 mismatch for {pair}/{arm}: "
                f"{rec1['checkpoint_replay_sha256']} vs {rec2['checkpoint_replay_sha256']}"
            )
        # Immediately remove second replay copy before reversion / model load
        shutil.rmtree(ckpt_2)

        # Exact float64 delta reversion check
        rev_inv = verify_exact_reversion(
            base_dir=recipient_dir,
            edited_dir=ckpt_1,
            reverted_dir=reverted,
        )
        shutil.rmtree(reverted)

        forward_check = None
        if run_forward_check:
            forward_check = run_one_prompt_forward_sanity(
                ckpt_1,
                device=device,
                dtype_name=dtype_name,
            )

        b_path = Path(bundle_path)
        m_path = Path(manifest_path)
        summary = {
            "pair": pair,
            "arm": arm,
            "condition": rec1["provenance"]["condition"],
            "track": rec1["provenance"]["track"],
            "gradient_steps": rec1["provenance"]["gradient_steps"],
            "donor_forward_passes": rec1["provenance"]["donor_forward_passes"],
            "alpha": rec1["provenance"]["alpha"],
            "svd_rank": rec1["provenance"]["svd_rank"],
            "bundle_path": str(b_path),
            "bundle_size_bytes": b_path.stat().st_size,
            "bundle_size_mb": round(b_path.stat().st_size / (1024 * 1024), 3),
            "bundle_sha256": rec1["provenance"]["bundle_sha256"],
            "checkpoint_replay_sha256": rec1["checkpoint_replay_sha256"],
            "shard_sha256s": rec1["shard_sha256s"],
            "deterministic_2x_replay_verified": True,
            "total_params": inv["total_params"],
            "frozen_tensors_verified": inv["frozen_tensors_verified"],
            "changed_tensor_count": inv["changed_tensor_count"],
            "changed_params": inv["changed_params"],
            "changed_fraction": inv["changed_fraction"],
            "overall_relative_frobenius_norm": inv["overall_relative_frobenius_norm"],
            "mean_tensor_relative_frobenius_norm": float(
                np.mean([t["relative_frobenius_norm"] for t in inv["changed_tensors"]])
            )
            if inv["changed_tensors"]
            else 0.0,
            "max_tensor_relative_frobenius_norm": float(
                np.max([t["relative_frobenius_norm"] for t in inv["changed_tensors"]])
            )
            if inv["changed_tensors"]
            else 0.0,
            "exact_reversion_changed_params": rev_inv["changed_params"],
            "exact_reversion_verified": rev_inv["changed_params"] == 0,
            "forward_sanity": forward_check,
        }

        # Annotate manifest with verified replay digest
        if m_path.exists():
            m_data = json.loads(m_path.read_text(encoding="utf-8"))
            m_data["verification"] = {
                "verified_utc": datetime.now(timezone.utc).isoformat(),
                "checkpoint_replay_sha256": summary["checkpoint_replay_sha256"],
                "shard_sha256s": summary["shard_sha256s"],
                "deterministic_2x_replay_verified": True,
                "total_params": summary["total_params"],
                "frozen_tensors_verified": summary["frozen_tensors_verified"],
                "changed_tensor_count": summary["changed_tensor_count"],
                "changed_params": summary["changed_params"],
                "overall_relative_frobenius_norm": summary["overall_relative_frobenius_norm"],
                "exact_reversion_verified": True,
                "forward_sanity_all_finite": forward_check["all_finite"] if forward_check else None,
            }
            m_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")

        return summary
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def build_all_stage2_baselines(
    *,
    pairs: Iterable[str] = VALID_PAIRS,
    arms: Iterable[str] = VALID_ARMS,
    donor_dir: str | Path = "hf_cache/models/qwen3.5_9b",
    recipient_dirs: dict[str, str | Path] | None = None,
    bundles_root: str | Path = "hf_cache/stage2_bundles",
    manifests_root: str | Path = "runs/stage2_baselines",
    target_layers: Iterable[int] = STAGE2_TARGET_LAYERS,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
    c3_svd_rank: int = DEFAULT_C3_SVD_RANK,
    c4_svd_rank: int = DEFAULT_C4_SVD_RANK,
    ridge_rel: float = DEFAULT_RIDGE_REL,
    device: str = "mps",
    dtype_name: str = "bfloat16",
    verify: bool = True,
    skip_existing_bundles: bool = False,
) -> dict[str, Any]:
    """Build (and optionally independently verify) all requested Stage 2 baseline bundles."""
    pair_list = list(pairs)
    arm_list = list(arms)
    for p in pair_list:
        if p not in VALID_PAIRS:
            raise ValueError(f"Unsupported pair: {p!r}")
    for a in arm_list:
        if a not in VALID_ARMS:
            raise ValueError(f"Unsupported arm: {a!r}")

    rec_map: dict[str, Path] = {}
    for p in pair_list:
        if recipient_dirs and p in recipient_dirs:
            rec_map[p] = Path(recipient_dirs[p]).resolve()
        else:
            rec_map[p] = Path(DEFAULT_PAIR_CONFIGS[p]["recipient_dir"]).resolve()

    d_path = Path(donor_dir).resolve()
    b_root = Path(bundles_root)
    m_root = Path(manifests_root)
    layer_mapping = map_32_to_24_layers(target_layers)

    built: dict[str, dict[str, Any]] = {p: {} for p in pair_list}

    def _bundle_exists_and_valid(pair_name: str, arm_name: str) -> bool:
        if not skip_existing_bundles:
            return False
        bp = b_root / pair_name / f"{arm_name}_bundle.safetensors"
        mp = m_root / pair_name / f"{arm_name}_manifest.json"
        if not bp.exists() or not mp.exists():
            return False
        m_data = json.loads(mp.read_text(encoding="utf-8"))
        return m_data.get("bundle_sha256") == sha256_file(bp)

    # 1. Weights-only / zero-forward-pass baselines first (C3 and C4_weights)
    for pair in pair_list:
        r_path = rec_map[pair]
        if "c3" in arm_list:
            if _bundle_exists_and_valid(pair, "c3"):
                print(f"[build] {pair} / c3 already exists and verified by SHA-256; skipping rebuild.", flush=True)
            else:
                print(f"[build] {pair} / c3 ...", flush=True)
                built[pair]["c3"] = build_c3_bundle(
                    pair=pair,
                    donor_dir=d_path,
                    recipient_dir=r_path,
                    bundle_path=b_root / pair / "c3_bundle.safetensors",
                    manifest_path=m_root / pair / "c3_manifest.json",
                    layer_mapping=layer_mapping,
                    alpha=alpha,
                    seed=seed,
                    svd_rank=c3_svd_rank,
                )
                gc.collect()

        if "c4_weights" in arm_list:
            if _bundle_exists_and_valid(pair, "c4_weights"):
                print(f"[build] {pair} / c4_weights already exists and verified by SHA-256; skipping rebuild.", flush=True)
            else:
                print(f"[build] {pair} / c4_weights ...", flush=True)
                built[pair]["c4_weights"] = build_c4_weights_bundle(
                    pair=pair,
                    donor_dir=d_path,
                    recipient_dir=r_path,
                    bundle_path=b_root / pair / "c4_weights_bundle.safetensors",
                    manifest_path=m_root / pair / "c4_weights_manifest.json",
                    layer_mapping=layer_mapping,
                    alpha=alpha,
                    seed=seed,
                    svd_rank=c4_svd_rank,
                )
                gc.collect()

    # 2. Activation-guided C4_act (load 9B ONCE sequentially, unload completely, then each recipient)
    c4_act_pairs_needed = [p for p in pair_list if "c4_act" in arm_list and not _bundle_exists_and_valid(p, "c4_act")]
    if c4_act_pairs_needed:
        cal_prompts = load_stage2_dev_calibration_prompts(n_carry_hard=32, n_gsm8k=32)
        donor_layers = sorted(set(layer_mapping.values()))
        recipient_layers = sorted(set(layer_mapping.keys()))

        print(
            f"[build] Collecting 9B donor activations on {len(cal_prompts)} dev prompts "
            f"across {len(donor_layers)} mapped donor layers ({device}/{dtype_name}) ...",
            flush=True,
        )
        donor_acts = collect_model_mlp_activations(
            ckpt_dir=d_path,
            prompts=cal_prompts,
            layer_indices=donor_layers,
            device=device,
            dtype_name=dtype_name,
        )
        print(
            f"[build] 9B donor activations done ({donor_acts['total_tokens']} tokens in "
            f"{donor_acts['elapsed_sec']:.1f}s); 9B unloaded.",
            flush=True,
        )

        for pair in c4_act_pairs_needed:
            r_path = rec_map[pair]
            print(
                f"[build] Collecting {pair} recipient activations on {len(cal_prompts)} dev prompts ...",
                flush=True,
            )
            rec_acts = collect_model_mlp_activations(
                ckpt_dir=r_path,
                prompts=cal_prompts,
                layer_indices=recipient_layers,
                device=device,
                dtype_name=dtype_name,
            )
            print(
                f"[build] Fitting {pair} / c4_act Ridge + APM transfer ({rec_acts['total_tokens']} tokens) ...",
                flush=True,
            )
            built[pair]["c4_act"] = build_c4_act_bundle_from_activations(
                pair=pair,
                donor_dir=d_path,
                recipient_dir=r_path,
                donor_acts=donor_acts,
                recipient_acts=rec_acts,
                prompts=cal_prompts,
                bundle_path=b_root / pair / "c4_act_bundle.safetensors",
                manifest_path=m_root / pair / "c4_act_manifest.json",
                layer_mapping=layer_mapping,
                alpha=alpha,
                seed=seed,
                svd_rank=c4_svd_rank,
                ridge_rel=ridge_rel,
            )
            del rec_acts
            _clear_device_memory(device)

        del donor_acts
        _clear_device_memory(device)

    # 3. Independent verification (2x deterministic replay + invariants + reversion + 1-prompt forward)
    verifications: dict[str, dict[str, Any]] = {p: {} for p in pair_list}
    if verify:
        for pair in pair_list:
            cfg = DEFAULT_PAIR_CONFIGS[pair]
            r_path = rec_map[pair]
            for arm in arm_list:
                print(f"[verify] {pair} / {arm} ...", flush=True)
                verifications[pair][arm] = verify_stage2_baseline(
                    pair=pair,
                    arm=arm,
                    recipient_dir=r_path,
                    bundle_path=b_root / pair / f"{arm}_bundle.safetensors",
                    manifest_path=m_root / pair / f"{arm}_manifest.json",
                    expected_total_params=cfg["expected_total_params"],
                    expected_vision_tensors=cfg["expected_vision_tensors"],
                    device=device,
                    dtype_name=dtype_name,
                    run_forward_check=True,
                )

    summary = {
        "schema_version": "stage2_baselines_verification_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "donor_dir": str(d_path),
        "layer_mapping_full_32_to_24": {str(k): v for k, v in sorted(map_32_to_24_layers().items())},
        "layer_mapping_target_8_to_23": {str(k): v for k, v in sorted(layer_mapping.items())},
        "layer_type_alignment": verify_layer_type_alignment(layer_mapping),
        "hyperparameters": {
            "alpha": alpha,
            "seed": seed,
            "c3_svd_rank": c3_svd_rank,
            "c4_svd_rank": c4_svd_rank,
            "ridge_rel": ridge_rel,
            "c4_act_calibration_prompts": 64,
            "max_bundle_bytes": MAX_BUNDLE_BYTES,
        },
        "verifications": verifications,
    }
    summary_path = m_root / "verification_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build and deterministically replay Stage 2 conventional baselines (C3, C4_weights, C4_act)."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true", help="Compute, archive, and verify Stage 2 baseline bundles.")
    mode.add_argument("--apply", action="store_true", help="Deterministically replay a Stage 2 baseline checkpoint.")

    # Common / apply args
    parser.add_argument("--pair", choices=VALID_PAIRS, help="Stage 2 model pair for --apply.")
    parser.add_argument("--arm", choices=VALID_ARMS, help="Baseline arm for --apply.")
    parser.add_argument("--recipient-dir", help="Recipient base checkpoint directory for --apply.")
    parser.add_argument("--out-dir", help="Output edited checkpoint directory for --apply.")
    parser.add_argument("--bundle-path", help="Optional explicit .safetensors bundle path for --apply.")
    parser.add_argument("--manifest-path", help="Optional explicit JSON manifest path for --apply.")
    parser.add_argument("--patch-manifest-out", help="Optional path to write apply patch manifest JSON.")
    parser.add_argument("--alpha", type=float, default=None, help="Override interpolation alpha (default 0.05).")

    # Build args
    parser.add_argument("--pairs", default="9b_to_08b,9b_to_2b", help="Comma-separated pairs for --build.")
    parser.add_argument("--arms", default="c3,c4_weights,c4_act", help="Comma-separated arms for --build.")
    parser.add_argument("--donor-dir", default="hf_cache/models/qwen3.5_9b")
    parser.add_argument("--recipient-08b-dir", default="hf_cache/models/qwen3.5_0.8b")
    parser.add_argument("--recipient-2b-dir", default="hf_cache/models/qwen3.5_2b")
    parser.add_argument("--bundles-root", default="hf_cache/stage2_bundles")
    parser.add_argument("--manifests-root", default="runs/stage2_baselines")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--skip-verify", action="store_true", help="Skip verification during --build.")
    parser.add_argument(
        "--skip-existing-bundles",
        action="store_true",
        help="Reuse existing SHA-verified bundles during --build instead of recomputing them.",
    )
    args = parser.parse_args()

    if args.build:
        pairs = [x.strip() for x in args.pairs.split(",") if x.strip()]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()]
        summary = build_all_stage2_baselines(
            pairs=pairs,
            arms=arms,
            donor_dir=args.donor_dir,
            recipient_dirs={
                "9b_to_08b": args.recipient_08b_dir,
                "9b_to_2b": args.recipient_2b_dir,
            },
            bundles_root=args.bundles_root,
            manifests_root=args.manifests_root,
            alpha=args.alpha if args.alpha is not None else DEFAULT_ALPHA,
            device=args.device,
            dtype_name=args.dtype,
            verify=not args.skip_verify,
            skip_existing_bundles=args.skip_existing_bundles,
        )
        print(json.dumps(summary["verifications"], indent=2))
    else:
        if not args.pair or not args.arm or not args.recipient_dir or not args.out_dir:
            parser.error("--apply requires --pair, --arm, --recipient-dir, and --out-dir")
        rec = apply_stage2_baseline_bundle(
            pair=args.pair,
            arm=args.arm,
            recipient_dir=args.recipient_dir,
            out_dir=args.out_dir,
            bundle_path=args.bundle_path,
            manifest_path=args.manifest_path,
            alpha=args.alpha,
            patch_manifest_out=args.patch_manifest_out,
            overwrite=True,
        )
        compact = {
            "pair": args.pair,
            "arm": args.arm,
            "out_dir": str(Path(args.out_dir).resolve()),
            "checkpoint_replay_sha256": rec["checkpoint_replay_sha256"],
            "shard_sha256s": rec["shard_sha256s"],
            "total_params": rec["invariants"]["total_params"],
            "frozen_tensors_verified": rec["invariants"]["frozen_tensors_verified"],
            "changed_tensor_count": rec["invariants"]["changed_tensor_count"],
            "changed_params": rec["invariants"]["changed_params"],
            "overall_relative_frobenius_norm": rec["invariants"]["overall_relative_frobenius_norm"],
        }
        print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
