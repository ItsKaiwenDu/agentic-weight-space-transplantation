"""Training-free Weights-Only AWST (Track T1) patcher for Qwen3.5-2B -> Qwen3.5-0.8B.

Mechanism: Subspace-Restricted Joint Procrustes Alignment on Full-Attention Layers (L07, L11).
At layers 7 and 11 (two middle full-attention layers in the 3:1 hybrid architecture),
the recipient (d_r=1024) and donor (d_d=2048) share aligned head slots (8Q/2KV, head_dim=256)
while their residual streams differ by a cross-dimensional embedding concentrated in the
top-k=32 singular modes of the RMSNorm-calibrated cross-covariance M_l. Restricting the
orthogonal Procrustes update exclusively to the top-32 shared residual subspace (preserving
the orthogonal complement bit-for-bit and matching subspace Frobenius norms) transfers
2B attention features into 0.8B without injecting unaligned tail noise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

_SANDBOX_ROOT = Path(__file__).resolve().parents[1]
if str(_SANDBOX_ROOT) not in sys.path:
    sys.path.insert(0, str(_SANDBOX_ROOT))

from toolbox.patch_applier import apply_tensor_patches
from toolbox.safetensors_reader import _resolve_tensor_file

TARGET_LAYERS: tuple[int, ...] = (7, 11)
SUBSPACE_RANK: int = 32
BLEND_ALPHA: float = 0.20

DONOR_TENSORS: tuple[str, ...] = tuple(
    name
    for layer in TARGET_LAYERS
    for name in (
        f"model.language_model.layers.{layer}.input_layernorm.weight",
        f"model.language_model.layers.{layer}.self_attn.o_proj.weight",
        f"model.language_model.layers.{layer}.self_attn.v_proj.weight",
        f"model.language_model.layers.{layer}.self_attn.q_proj.weight",
        f"model.language_model.layers.{layer}.self_attn.k_proj.weight",
    )
)


def _read_tensor_from_dir(ckpt_dir: str | Path, tensor_name: str) -> torch.Tensor:
    shard_path = _resolve_tensor_file(ckpt_dir, tensor_name)
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        return f.get_tensor(tensor_name)


def _load_donor_tensors(
    donor_dir: str | Path | None,
    donor_override: dict[str, torch.Tensor] | None,
) -> tuple[dict[str, torch.Tensor], int]:
    tensors: dict[str, torch.Tensor] = {}
    total_bytes = 0
    if donor_override is not None:
        # Strictly read from donor_override; NEVER access donor_dir.
        for name in DONOR_TENSORS:
            if name not in donor_override:
                raise KeyError(f"Missing required donor tensor '{name}' in donor_override")
            t = donor_override[name].detach().cpu()
            tensors[name] = t
            total_bytes += int(t.numel() * t.element_size())
        return tensors, total_bytes

    if donor_dir is None:
        raise ValueError("donor_dir must be provided when donor_override is None")
    for name in DONOR_TENSORS:
        t = _read_tensor_from_dir(donor_dir, name)
        tensors[name] = t
        total_bytes += int(t.numel() * t.element_size())
    return tensors, total_bytes


def _load_recipient_tensors(recipient_dir: str | Path) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for name in DONOR_TENSORS:
        tensors[name] = _read_tensor_from_dir(recipient_dir, name)
    return tensors


def _subspace_patch_input_proj(
    rec_w: torch.Tensor,
    don_w_eff: torch.Tensor,
    rec_ln_scale: torch.Tensor,
    u_k: torch.Tensor,
    v_k: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    rec_eff = rec_w * rec_ln_scale.unsqueeze(0)
    rec_sub = rec_eff @ v_k
    don_sub = don_w_eff @ u_k
    gamma = torch.linalg.norm(rec_sub) / torch.linalg.norm(don_sub).clamp(min=1e-12)
    patched_eff = rec_eff + alpha * ((gamma * don_sub - rec_sub) @ v_k.T)
    return patched_eff / rec_ln_scale.unsqueeze(0)


def _subspace_patch_output_proj(
    rec_o: torch.Tensor,
    don_o: torch.Tensor,
    u_k: torch.Tensor,
    v_k: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    rec_sub = v_k.T @ rec_o
    don_sub = u_k.T @ don_o
    gamma = torch.linalg.norm(rec_sub) / torch.linalg.norm(don_sub).clamp(min=1e-12)
    return rec_o + alpha * (v_k @ (gamma * don_sub - rec_sub))


def apply_t1(
    donor_dir: str | Path | None,
    recipient_dir: str | Path,
    out_dir: str | Path,
    manifest_path: str | Path,
    donor_override: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Apply Track T1 subspace-restricted Procrustes patch from donor to recipient."""
    don_map, donor_bytes = _load_donor_tensors(donor_dir, donor_override)
    rec_map = _load_recipient_tensors(recipient_dir)

    patched_weights: dict[str, torch.Tensor] = {}
    layer_diagnostics: dict[str, dict[str, Any]] = {}

    for layer in TARGET_LAYERS:
        ln_name = f"model.language_model.layers.{layer}.input_layernorm.weight"
        o_name = f"model.language_model.layers.{layer}.self_attn.o_proj.weight"
        v_name = f"model.language_model.layers.{layer}.self_attn.v_proj.weight"
        q_name = f"model.language_model.layers.{layer}.self_attn.q_proj.weight"
        k_name = f"model.language_model.layers.{layer}.self_attn.k_proj.weight"

        # Qwen3_5RMSNorm applies x_norm * (1.0 + weight)
        rec_ln = 1.0 + rec_map[ln_name].to(torch.float32)
        don_ln = 1.0 + don_map[ln_name].to(torch.float32)

        rec_o = rec_map[o_name].to(torch.float32)
        don_o = don_map[o_name].to(torch.float32)
        rec_v = rec_map[v_name].to(torch.float32)
        don_v = don_map[v_name].to(torch.float32)
        rec_q = rec_map[q_name].to(torch.float32)
        don_q = don_map[q_name].to(torch.float32)
        rec_k = rec_map[k_name].to(torch.float32)
        don_k = don_map[k_name].to(torch.float32)

        rec_v_eff, don_v_eff = rec_v * rec_ln.unsqueeze(0), don_v * don_ln.unsqueeze(0)
        rec_q_eff, don_q_eff = rec_q * rec_ln.unsqueeze(0), don_q * don_ln.unsqueeze(0)
        rec_k_eff, don_k_eff = rec_k * rec_ln.unsqueeze(0), don_k * don_ln.unsqueeze(0)

        cross_cov = (
            don_o @ rec_o.T
            + don_v_eff.T @ rec_v_eff
            + don_q_eff.T @ rec_q_eff
            + don_k_eff.T @ rec_k_eff
        )
        u_mat, s_vals, vh_mat = torch.linalg.svd(cross_cov, full_matrices=False)
        u_k = u_mat[:, :SUBSPACE_RANK]
        v_k = vh_mat[:SUBSPACE_RANK, :].T

        patched_weights[o_name] = _subspace_patch_output_proj(
            rec_o, don_o, u_k, v_k, BLEND_ALPHA
        ).to(rec_map[o_name].dtype)
        patched_weights[v_name] = _subspace_patch_input_proj(
            rec_v, don_v_eff, rec_ln, u_k, v_k, BLEND_ALPHA
        ).to(rec_map[v_name].dtype)
        patched_weights[q_name] = _subspace_patch_input_proj(
            rec_q, don_q_eff, rec_ln, u_k, v_k, BLEND_ALPHA
        ).to(rec_map[q_name].dtype)
        patched_weights[k_name] = _subspace_patch_input_proj(
            rec_k, don_k_eff, rec_ln, u_k, v_k, BLEND_ALPHA
        ).to(rec_map[k_name].dtype)

        layer_diagnostics[f"layer_{layer}"] = {
            "top_singular_value": round(float(s_vals[0].item()), 4),
            "rank_k_singular_value": round(float(s_vals[SUBSPACE_RANK - 1].item()), 4),
            "subspace_energy_fraction": round(
                float((s_vals[:SUBSPACE_RANK] ** 2).sum().item() / (s_vals ** 2).sum().item()),
                4,
            ),
        }

    def patch_fn(name: str, tensor: torch.Tensor) -> torch.Tensor | None:
        return patched_weights.get(name, None)

    provenance = {
        "track": "T1",
        "method": "subspace_restricted_joint_procrustes_self_attn",
        "formula": (
            "M_l = Do@Ro^T + Dv_eff^T@Rv_eff + Dq_eff^T@Rq_eff + Dk_eff^T@Rk_eff; "
            "U, S, V^T = svd(M_l); keep top k=32 (Uk, Vk); "
            "W_eff_new = W_eff + alpha*(gamma*(D_eff@Uk) - W_eff@Vk)@Vk^T with "
            "gamma = ||W_eff@Vk||_F / ||D_eff@Uk||_F, alpha=0.20"
        ),
        "target_layers": list(TARGET_LAYERS),
        "subspace_rank_k": SUBSPACE_RANK,
        "alpha": BLEND_ALPHA,
        "donor_override_used": donor_override is not None,
        "donor_tensors": list(DONOR_TENSORS),
        "donor_bytes_accessed": donor_bytes,
        "donor_forward_passes": 0,
        "layer_diagnostics": layer_diagnostics,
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
    parser = argparse.ArgumentParser(description="Apply T1 subspace-restricted Procrustes patch.")
    parser.add_argument("--donor-dir", default="models/donor")
    parser.add_argument("--recipient-dir", default="models/recipient")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest-out", required=True)
    args = parser.parse_args()

    record = apply_t1(
        donor_dir=args.donor_dir,
        recipient_dir=args.recipient_dir,
        out_dir=args.out_dir,
        manifest_path=args.manifest_out,
    )
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
