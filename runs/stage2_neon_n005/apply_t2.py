"""Standalone deterministic Track T2 AWST patch script for Stage 2A (Qwen3.5-9B -> Qwen3.5-0.8B).

Session: n005_neon_9b_08b_t2
Intervention (Finalist T08):
  T2 Activation-Aligned Joint Full-Attention Bottleneck Transfer at Layer R19 <- Donor Layer D27:
    1. Value projection (self_attn.v_proj.weight):
         W_v_proj = P_v @ (W_v_donor @ V_in) @ U_in^T
         W_v_new  = (1 - alpha_v) * W_v_rec + alpha_v * W_v_proj,   alpha_v = 0.30
    2. Output-gate half of query projection (self_attn.q_proj.weight, gate slice [:, 1, :, :]):
         For each recipient head h_r in {0..7} matched to donor head h_d = head_idx[h_r]:
           W_g_proj[h_r] = Q_proc[h_r] @ (W_g_donor[h_d] @ V_in) @ U_in^T
           W_g_new[h_r]  = (1 - alpha_g) * W_g_rec[h_r] + alpha_g * W_g_proj[h_r],  alpha_g = 0.20
       The query (RoPE-coupled) half [:, 0, :, :] is preserved bit-identically.

Donor tensors read (strictly < 200 MB; exact total = 75,497,472 bytes = 75.50 MB):
  - model.language_model.layers.27.self_attn.q_proj.weight (67,108,864 bytes)
  - model.language_model.layers.27.self_attn.v_proj.weight  (8,388,608 bytes)

Compact-Bundle & C5 Shuffled-Donor Portability Contract:
  - Supports both `donor_override: dict[str, torch.Tensor] | None` (Python API) and
    `donor_override_dir: str | Path | None` / `--donor-override-dir` (Python & CLI).
  - Whenever `donor_override` or `donor_override_dir` is provided, donor tensors are loaded
    STRICTLY from the override source and `donor_dir` is NEVER touched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

# Allow standalone invocation from any working directory by locating sibling sandbox root / toolbox
_SCRIPT_DIR = Path(__file__).resolve().parent
_SANDBOX_ROOT = _SCRIPT_DIR.parent
if str(_SANDBOX_ROOT) not in sys.path:
    sys.path.insert(0, str(_SANDBOX_ROOT))

from toolbox.patch_applier import apply_tensor_patches
from toolbox.safetensors_reader import _resolve_tensor_file

DONOR_TENSORS_USED: list[str] = sorted([
    "model.language_model.layers.27.self_attn.q_proj.weight",
    "model.language_model.layers.27.self_attn.v_proj.weight",
])

RECIPIENT_LAYER: int = 19
DONOR_LAYER: int = 27
ALPHA_V: float = 0.30
ALPHA_GATE: float = 0.20
ALIGNMENT_FILENAME: str = "t2_r19_alignment.npz"


def _load_tensors_from_dir(ckpt_dir: str | Path, tensor_names: list[str]) -> dict[str, torch.Tensor]:
    """Load strictly the requested tensor names from a safetensors file or checkpoint directory."""
    base = Path(ckpt_dir)
    if not base.exists():
        raise FileNotFoundError(f"Donor directory/file does not exist: {base}")
    out: dict[str, torch.Tensor] = {}
    for name in tensor_names:
        shard = _resolve_tensor_file(base, name)
        with safe_open(shard, framework="pt", device="cpu") as f:
            out[name] = f.get_tensor(name).detach().cpu()
    return out


def _load_donor_tensors(
    donor_dir: str | Path | None,
    tensor_names: list[str],
    donor_override: dict[str, torch.Tensor] | None = None,
    donor_override_dir: str | Path | None = None,
) -> tuple[dict[str, torch.Tensor], str]:
    """Resolve donor tensors strictly from override when supplied, never touching donor_dir."""
    if donor_override is not None:
        missing = [n for n in tensor_names if n not in donor_override]
        if missing:
            raise KeyError(f"donor_override missing required donor tensor(s): {missing}")
        loaded = {n: donor_override[n].detach().cpu() for n in tensor_names}
        return loaded, "donor_override_dict"
    if donor_override_dir is not None:
        loaded = _load_tensors_from_dir(donor_override_dir, tensor_names)
        return loaded, f"donor_override_dir:{Path(donor_override_dir)}"
    if donor_dir is None:
        raise ValueError("donor_dir is required when neither donor_override nor donor_override_dir is provided")
    loaded = _load_tensors_from_dir(donor_dir, tensor_names)
    return loaded, f"donor_dir:{Path(donor_dir)}"


def _load_alignment_metadata(alignment_path: Path | None = None) -> dict[str, torch.Tensor]:
    path = alignment_path if alignment_path is not None else (_SCRIPT_DIR / ALIGNMENT_FILENAME)
    if not path.exists():
        raise FileNotFoundError(f"Missing T2 alignment metadata file: {path}")
    data: dict[str, torch.Tensor] = {}
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            data[k] = torch.from_numpy(z[k].copy())
    return data


def apply_t2(
    donor_dir: str | Path | None,
    recipient_dir: str | Path,
    out_dir: str | Path,
    manifest_path: str | Path | None,
    donor_override: dict[str, torch.Tensor] | None = None,
    donor_override_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Apply deterministic Track T2 weight transplantation from Qwen3.5-9B to Qwen3.5-0.8B."""
    donor_tensors, donor_source = _load_donor_tensors(
        donor_dir=donor_dir,
        tensor_names=DONOR_TENSORS_USED,
        donor_override=donor_override,
        donor_override_dir=donor_override_dir,
    )
    donor_bytes_total = sum(int(t.numel() * t.element_size()) for t in donor_tensors.values())
    if donor_bytes_total > 200_000_000:
        raise AssertionError(
            f"donor_tensors_used raw byte size {donor_bytes_total} exceeds 200,000,000 byte cap"
        )

    align = _load_alignment_metadata()
    U_in = align["r19_U_in"].to(torch.float32)          # [1024, 128]
    V_in = align["r19_V_in"].to(torch.float32)          # [4096, 128]
    P_v = align["r19_P_v"].to(torch.float32)            # [512, 1024]
    Q_proc = align["r19_gate_Q"].to(torch.float32)      # [8, 256, 256]
    head_idx = align["r19_gate_head_idx"].tolist()      # len 8

    W_v_donor = donor_tensors["model.language_model.layers.27.self_attn.v_proj.weight"].to(torch.float32)
    W_q_donor = donor_tensors["model.language_model.layers.27.self_attn.q_proj.weight"].to(torch.float32)

    # Precompute projected donor matrices deterministically in float32 on CPU
    # 1. Projected value matrix: P_v @ (W_v_donor @ V_in) @ U_in^T  -> [512, 1024]
    W_v_proj = P_v @ ((W_v_donor @ V_in) @ U_in.T)

    # 2. Projected output-gate half of q_proj: [16, 2, 256, 4096] -> gate slice [:, 1, :, :]
    W_g_donor = W_q_donor.view(16, 2, 256, 4096)[:, 1, :, :]
    W_g_proj_heads = [
        Q_proc[hr] @ ((W_g_donor[int(hd)] @ V_in) @ U_in.T)
        for hr, hd in enumerate(head_idx)
    ]

    v_target_name = f"model.language_model.layers.{RECIPIENT_LAYER}.self_attn.v_proj.weight"
    q_target_name = f"model.language_model.layers.{RECIPIENT_LAYER}.self_attn.q_proj.weight"

    def patch_fn(name: str, tensor: torch.Tensor) -> torch.Tensor | None:
        if name == v_target_name:
            W_r = tensor.to(torch.float32)
            W_new = (1.0 - ALPHA_V) * W_r + ALPHA_V * W_v_proj
            return W_new.to(tensor.dtype)
        if name == q_target_name:
            W_q_r = tensor.to(torch.float32).view(8, 2, 256, 1024).clone()
            for hr in range(8):
                W_q_r[hr, 1] = (1.0 - ALPHA_GATE) * W_q_r[hr, 1] + ALPHA_GATE * W_g_proj_heads[hr]
            return W_q_r.reshape(4096, 1024).to(tensor.dtype)
        return None

    provenance: dict[str, Any] = {
        "session_id": "n005_neon_9b_08b_t2",
        "pair": "9b_to_08b",
        "track": "T2",
        "method": "t2_activation_aligned_r19_full_attn_vproj_and_gate_transfer",
        "recipient_layer": RECIPIENT_LAYER,
        "donor_layer": DONOR_LAYER,
        "alpha_v": ALPHA_V,
        "alpha_gate": ALPHA_GATE,
        "gate_head_mapping": [int(h) for h in head_idx],
        "alignment_file": ALIGNMENT_FILENAME,
        "donor_source": donor_source,
        "donor_tensors_used": list(DONOR_TENSORS_USED),
        "donor_tensors": list(DONOR_TENSORS_USED),
        "donor_tensor_bytes": donor_bytes_total,
        "donor_tensor_details": [
            {
                "name": n,
                "shape": list(donor_tensors[n].shape),
                "dtype": str(donor_tensors[n].dtype),
                "nbytes": int(donor_tensors[n].numel() * donor_tensors[n].element_size()),
            }
            for n in DONOR_TENSORS_USED
        ],
        "formulas": {
            v_target_name: "W_new = (1 - 0.30) * W_r + 0.30 * (P_v @ (W_d @ V_in) @ U_in^T)",
            q_target_name: "W_gate_new[h_r] = (1 - 0.20) * W_gate_r[h_r] + 0.20 * (Q_proc[h_r] @ (W_gate_d[h_d] @ V_in) @ U_in^T); W_query unchanged",
        },
        "gradient_steps": 0,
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
    parser = argparse.ArgumentParser(description="Apply Track T2 AWST patch (Qwen3.5-9B -> Qwen3.5-0.8B).")
    parser.add_argument("--donor-dir", required=True, help="Path to donor Qwen3.5-9B checkpoint (ignored if --donor-override-dir is set)")
    parser.add_argument("--recipient-dir", required=True, help="Path to recipient Qwen3.5-0.8B checkpoint")
    parser.add_argument("--out-dir", required=True, help="Output directory for patched checkpoint")
    parser.add_argument("--manifest-out", required=True, help="Output JSON path for patch manifest")
    parser.add_argument(
        "--donor-override-dir",
        default=None,
        help="Optional compact safetensors bundle directory containing only donor_tensors_used",
    )
    args = parser.parse_args()

    apply_t2(
        donor_dir=args.donor_dir,
        recipient_dir=args.recipient_dir,
        out_dir=args.out_dir,
        manifest_path=args.manifest_out,
        donor_override=None,
        donor_override_dir=args.donor_override_dir,
    )


if __name__ == "__main__":
    main()
