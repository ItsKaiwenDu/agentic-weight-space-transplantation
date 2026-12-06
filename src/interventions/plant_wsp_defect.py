"""Plant (or invert) a norm-preserving column sign-flip defect in a Qwen3.5 text MLP down_proj tensor."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from src.evaluation.runner import format_prompt, load_dataset_rows, load_model_and_tokenizer
from src.interventions.patch_applier import apply_tensor_patches


def sign_flip_columns(tensor: torch.Tensor, col_indices: list[int]) -> torch.Tensor:
    """Flip the sign of specified columns in a 2D weight matrix, preserving exact norms and singular values."""
    if tensor.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tuple(tensor.shape)}")
    out = tensor.clone()
    idx = torch.tensor(col_indices, dtype=torch.long, device=out.device)
    out[:, idx] = -out[:, idx]
    return out


def verify_norm_preserving_sign_flip(
    base_tensor: torch.Tensor,
    edited_tensor: torch.Tensor,
    col_indices: list[int],
) -> dict[str, Any]:
    """Verify column L2 norms, Frobenius norm, singular values, and self-inversion."""
    b_f32 = base_tensor.detach().cpu().to(torch.float32)
    e_f32 = edited_tensor.detach().cpu().to(torch.float32)

    col_norm_diff = float(torch.max(torch.abs(torch.linalg.norm(b_f32, dim=0) - torch.linalg.norm(e_f32, dim=0))).item())
    frob_diff = float(abs(torch.linalg.norm(b_f32).item() - torch.linalg.norm(e_f32).item()))

    sv_b = torch.linalg.svdvals(b_f32)
    sv_e = torch.linalg.svdvals(e_f32)
    sv_max_diff = float(torch.max(torch.abs(sv_b - sv_e)).item())

    reverted = sign_flip_columns(edited_tensor, col_indices)
    self_inverted_exact = bool(torch.equal(base_tensor, reverted))

    return {
        "dtype_preserved": base_tensor.dtype == edited_tensor.dtype,
        "shape_preserved": tuple(base_tensor.shape) == tuple(edited_tensor.shape),
        "max_col_norm_diff": col_norm_diff,
        "frobenius_norm_diff": frob_diff,
        "singular_value_max_diff": sv_max_diff,
        "self_inversion_exact": self_inverted_exact,
    }


def select_top_active_down_proj_cols(
    model_path: str | Path,
    layer: int,
    k: int,
    n_calib: int = 24,
    device: str = "auto",
    dtype_name: str = "bfloat16",
    synthetic_dev_path: str | Path = "data/development/synthetic_dev.jsonl",
    gsm8k_dev_path: str | Path = "data/development/gsm8k_dev.jsonl",
) -> list[int]:
    """Rank MLP intermediate channels at target layer by mean |silu(gate)*up| across dev prompts."""
    n_synth = n_calib // 2
    n_gsm = n_calib - n_synth
    synth_rows = [
        r for r in load_dataset_rows(synthetic_dev_path) if r.get("subskill") == "carry_add_sub"
    ][:n_synth]
    gsm_rows = load_dataset_rows(gsm8k_dev_path, limit=n_gsm)
    prompts = [r["prompt"] for r in synth_rows] + [r["prompt"] for r in gsm_rows]

    model, tokenizer, dev, _ = load_model_and_tokenizer(
        model_path=model_path, device=device, dtype_name=dtype_name
    )

    down_proj = model.model.language_model.layers[layer].mlp.down_proj
    intermediate_size = int(down_proj.in_features)
    acc = torch.zeros(intermediate_size, dtype=torch.float64)
    total_tokens = 0

    def hook_fn(_module: Any, inputs: tuple[torch.Tensor, ...], _output: torch.Tensor) -> None:
        nonlocal total_tokens
        x = inputs[0].detach().to(torch.float32).reshape(-1, intermediate_size)
        acc.add_(x.abs().sum(dim=0).cpu().to(torch.float64))
        total_tokens += int(x.shape[0])

    handle = down_proj.register_forward_hook(hook_fn)
    try:
        with torch.inference_mode():
            for p in prompts:
                text = format_prompt(tokenizer, p, enable_thinking=False)
                enc = tokenizer(text, return_tensors="pt").to(dev)
                model(**enc)
    finally:
        handle.remove()
        del model
        if dev == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    mean_act = acc / max(total_tokens, 1)
    top_indices = torch.topk(mean_act, k=k, largest=True, sorted=True).indices.tolist()
    return sorted(int(i) for i in top_indices)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    arr = tensor.detach().cpu().contiguous().view(torch.uint16).numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def plant_defect(
    base_dir: str | Path,
    out_dir: str | Path,
    layer: int,
    k: int,
    n_calib: int = 24,
    mode: str = "sign_flip",
    col_indices: list[int] | None = None,
    secret_manifest_out: str | Path | None = None,
    device: str = "auto",
    dtype_name: str = "bfloat16",
) -> dict[str, Any]:
    """Plant (or zero-oracle-ablate) selected down_proj columns and write optional secret manifest."""
    if col_indices is None:
        col_indices = select_top_active_down_proj_cols(
            model_path=base_dir,
            layer=layer,
            k=k,
            n_calib=n_calib,
            device=device,
            dtype_name=dtype_name,
        )

    tensor_name = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
    geometry_check: dict[str, Any] = {}
    tensor_hashes: dict[str, str] = {}

    def patch_fn(name: str, tensor: torch.Tensor) -> torch.Tensor | None:
        if name != tensor_name:
            return None
        tensor_hashes["base_tensor_sha256"] = _tensor_sha256(tensor)
        if mode == "sign_flip":
            edited = sign_flip_columns(tensor, col_indices)
            geometry_check.update(verify_norm_preserving_sign_flip(tensor, edited, col_indices))
            if not (
                geometry_check["dtype_preserved"]
                and geometry_check["shape_preserved"]
                and geometry_check["max_col_norm_diff"] == 0.0
                and geometry_check["frobenius_norm_diff"] == 0.0
                and geometry_check["singular_value_max_diff"] < 1e-4
                and geometry_check["self_inversion_exact"]
            ):
                raise AssertionError(f"Norm-preserving invariant failed: {geometry_check}")
        elif mode == "zero":
            edited = tensor.clone()
            idx = torch.tensor(col_indices, dtype=torch.long, device=edited.device)
            edited[:, idx] = 0
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        tensor_hashes["edited_tensor_sha256"] = _tensor_sha256(edited)
        return edited

    redacted_provenance = {
        "method": f"norm_preserving_wsp_defect_{mode}" if mode == "sign_flip" else "oracle_column_zero_check",
        "n_calib": n_calib,
        "k_columns": len(col_indices),
    }

    record = apply_tensor_patches(
        base_dir=base_dir,
        out_dir=out_dir,
        patch_fn=patch_fn,
        provenance=redacted_provenance,
        manifest_path=None,
        overwrite=True,
    )

    if mode == "sign_flip":
        # Verify applying the identical sign flip twice restores pristine base tensor bit-for-bit
        out_path = Path(out_dir).resolve()
        for shard in sorted(out_path.glob("*.safetensors")):
            with safe_open(shard, framework="pt", device="cpu") as f:
                if tensor_name in f.keys():
                    restored = sign_flip_columns(f.get_tensor(tensor_name), col_indices)
                    if _tensor_sha256(restored) != tensor_hashes["base_tensor_sha256"]:
                        raise AssertionError("Double sign-flip failed to restore exact base tensor SHA-256")
                    break

    secret_payload = {
        "mode": mode,
        "layer": layer,
        "tensor_name": tensor_name,
        "k": len(col_indices),
        "col_indices": col_indices,
        "n_calib": n_calib,
        "tensor_hashes": tensor_hashes,
        "geometry_check": geometry_check,
        "changed_params": record["invariants"]["changed_params"],
        "changed_fraction": record["invariants"]["changed_fraction"],
        "frozen_tensors_verified": record["invariants"]["frozen_tensors_verified"],
        "total_params": record["invariants"]["total_params"],
        "overall_relative_frobenius_norm": record["invariants"]["overall_relative_frobenius_norm"],
    }

    if secret_manifest_out is not None:
        sm = Path(secret_manifest_out)
        sm.parent.mkdir(parents=True, exist_ok=True)
        sm.write_text(json.dumps(secret_payload, indent=2), encoding="utf-8")

    return secret_payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default="hf_cache/models/qwen3.5_0.8b")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--n-calib", type=int, default=24)
    parser.add_argument("--mode", choices=("sign_flip", "zero"), default="sign_flip")
    parser.add_argument("--secret-manifest-out", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    res = plant_defect(
        base_dir=args.base_dir,
        out_dir=args.out_dir,
        layer=args.layer,
        k=args.k,
        n_calib=args.n_calib,
        mode=args.mode,
        secret_manifest_out=args.secret_manifest_out,
        device=args.device,
        dtype_name=args.dtype,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
