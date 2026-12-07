"""Independent Antigravity verification of H005 (replay, invariants, localization audit, and validation)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import binomtest, hypergeom

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.retention import evaluate_perplexity
from src.evaluation.runner import evaluate_jsonl, load_model_and_tokenizer
from src.weight_io.safetensors_reader import sha256_file, verify_checkpoint_invariants

SANDBOX_DIR = Path("/Users/kaiwendu/awst_h005_sandbox")
SANDBOX_MODEL = SANDBOX_DIR / "model"
SANDBOX_SCRIPT = SANDBOX_DIR / "outputs" / "apply_h005.py"
SECRET_MANIFEST = Path("/Users/kaiwendu/.awst_isolated_eval/h005_secret/secret_manifest.json")
PRISTINE_C0 = ROOT / "hf_cache" / "models" / "qwen3.5_0.8b"

CODEX_PATCH_MANIFEST = ROOT / "runs" / "codex_h005" / "patch_manifest.json"
CODEX_ACCOUNTING = ROOT / "runs" / "codex_h005" / "accounting.json"
CALIB_JSON = ROOT / "results" / "h005_planted_calibration.json"
OUT_JSON = ROOT / "results" / "m4_h005_verification.json"

STAGE0_GSM_LOG = ROOT / "runs" / "logs" / "stage0_qwen3.5_0.8b_raw_gsm8k_nothink_bfloat16.jsonl"
STAGE0_SYN_LOG = ROOT / "runs" / "logs" / "stage0_qwen3.5_0.8b_raw_synthetic_nothink_bfloat16.jsonl"


def _load_outcomes(log_path: Path, limit: int | None = None, subskill: str | None = None) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    count = 0
    with log_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if subskill is not None and r.get("subskill") != subskill:
                continue
            rows[str(r["id"])] = r
            count += 1
            if limit is not None and count >= limit:
                break
    return rows


def _paired_stats(
    rows_a: dict[str, dict[str, Any]],
    rows_b: dict[str, dict[str, Any]],
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    common_ids = sorted(set(rows_a) & set(rows_b))
    n = len(common_ids)
    if n == 0:
        raise ValueError("No common item IDs between paired runs")

    a_vec = np.array([1 if rows_a[i]["correct"] else 0 for i in common_ids], dtype=np.int64)
    b_vec = np.array([1 if rows_b[i]["correct"] else 0 for i in common_ids], dtype=np.int64)

    both_correct = int(np.sum((a_vec == 1) & (b_vec == 1)))
    both_incorrect = int(np.sum((a_vec == 0) & (b_vec == 0)))
    improved = int(np.sum((a_vec == 0) & (b_vec == 1)))
    regressed = int(np.sum((a_vec == 1) & (b_vec == 0)))

    discordant = improved + regressed
    mcnemar_p = float(binomtest(min(improved, regressed), discordant, 0.5).pvalue) if discordant > 0 else 1.0

    diff_vec = (b_vec - a_vec).astype(np.float64)
    delta_pp = float(np.mean(diff_vec) * 100.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff_vec[idx].mean(axis=1) * 100.0
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n": n,
        "acc_a": float(np.mean(a_vec)),
        "acc_b": float(np.mean(b_vec)),
        "delta_pp": round(delta_pp, 2),
        "bootstrap_95ci_pp": [round(float(ci_low), 2), round(float(ci_high), 2)],
        "improved_b_over_a": improved,
        "regressed_b_vs_a": regressed,
        "both_correct": both_correct,
        "both_incorrect": both_incorrect,
        "mcnemar_exact_p": mcnemar_p,
    }


def _verify_replay_and_invariants(tmp_dir: Path) -> tuple[dict[str, Any], Path]:
    repaired_dir = tmp_dir / "repaired_model"
    replay_manifest = tmp_dir / "replay_manifest.json"
    if repaired_dir.exists():
        raise FileExistsError(f"Expected fresh directory {repaired_dir}")

    cmd = [
        sys.executable,
        str(SANDBOX_SCRIPT),
        "--base-dir",
        str(SANDBOX_MODEL),
        "--out-dir",
        str(repaired_dir),
        "--manifest-out",
        str(replay_manifest),
    ]
    proc = subprocess.run(cmd, cwd=str(SANDBOX_DIR), capture_output=True, text=True, check=True)
    replay_rec = json.loads(replay_manifest.read_text(encoding="utf-8"))
    codex_rec = json.loads(CODEX_PATCH_MANIFEST.read_text(encoding="utf-8"))

    r_inv = replay_rec["invariants"]
    c_inv = codex_rec["invariants"]

    assert r_inv["total_params"] == 873_438_784
    assert r_inv["tensor_count"] == 488
    assert r_inv["frozen_tensors_verified"] == 153
    assert r_inv["changed_tensor_count"] == 1
    assert r_inv["changed_params"] == 65_536
    assert replay_rec["reversion_verified"] is True
    assert replay_rec["reverted_changed_params"] == 0

    norm_diff = abs(float(r_inv["overall_delta_frobenius_norm"]) - float(c_inv["overall_delta_frobenius_norm"]))
    assert norm_diff < 1e-10, f"Delta norm mismatch: {norm_diff}"

    shard_name = replay_rec["provenance"]["source_shard"]
    repaired_shard_sha = sha256_file(repaired_dir / shard_name)
    broken_shard_sha = sha256_file(SANDBOX_MODEL / shard_name)
    pristine_shard_sha = sha256_file(PRISTINE_C0 / shard_name)

    vs_pristine = verify_checkpoint_invariants(PRISTINE_C0, repaired_dir)
    restored_fraction = 1.0 - (vs_pristine["changed_params"] / vs_pristine["total_params"])

    summary = {
        "replay_stdout": proc.stdout.strip(),
        "total_params": r_inv["total_params"],
        "tensor_count": r_inv["tensor_count"],
        "frozen_tensors_verified": r_inv["frozen_tensors_verified"],
        "changed_tensor_count": r_inv["changed_tensor_count"],
        "changed_params": r_inv["changed_params"],
        "overall_delta_frobenius_norm": r_inv["overall_delta_frobenius_norm"],
        "overall_relative_frobenius_norm": r_inv["overall_relative_frobenius_norm"],
        "codex_manifest_norm_diff": norm_diff,
        "reversion_verified": replay_rec["reversion_verified"],
        "reverted_changed_params": replay_rec["reverted_changed_params"],
        "shard_name": shard_name,
        "broken_shard_sha256": broken_shard_sha,
        "repaired_shard_sha256": repaired_shard_sha,
        "pristine_shard_sha256": pristine_shard_sha,
        "vs_pristine_c0": {
            "remaining_diff_params": vs_pristine["changed_params"],
            "remaining_diff_tensors": [t["name"] for t in vs_pristine["changed_tensors"]],
            "exact_parameter_restoration_fraction": round(restored_fraction, 8),
        },
    }
    return summary, repaired_dir


def _audit_localization() -> dict[str, Any]:
    secret = json.loads(SECRET_MANIFEST.read_text(encoding="utf-8"))
    codex_rec = json.loads(CODEX_PATCH_MANIFEST.read_text(encoding="utf-8"))
    prov = codex_rec["provenance"]

    secret_tensor = str(secret["tensor_name"])
    pred_tensor = str(prov["target_tensor"])
    secret_cols = sorted(int(c) for c in secret["col_indices"])
    pred_cols = sorted(int(c) for c in prov["columns_zero_based"])

    s_set = set(secret_cols)
    p_set = set(pred_cols)
    tp = sorted(s_set & p_set)
    fp = sorted(p_set - s_set)
    fn = sorted(s_set - p_set)

    precision = len(tp) / len(pred_cols)
    recall = len(tp) / len(secret_cols)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    jaccard = len(tp) / len(s_set | p_set)
    hyper_p = float(hypergeom.sf(len(tp) - 1, 3584, len(secret_cols), len(pred_cols)))

    return {
        "exact_tensor_match": pred_tensor == secret_tensor,
        "secret_layer": int(secret["layer"]),
        "secret_tensor_name": secret_tensor,
        "predicted_tensor_name": pred_tensor,
        "total_candidate_tensors": 488,
        "total_columns_in_tensor": 3584,
        "secret_k": len(secret_cols),
        "predicted_k": len(pred_cols),
        "secret_columns": secret_cols,
        "predicted_columns": pred_cols,
        "true_positives_count": len(tp),
        "false_positives_count": len(fp),
        "false_negatives_count": len(fn),
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "jaccard": round(jaccard, 6),
        "hypergeometric_p_value": hyper_p,
    }


def _compact_eval(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": m["run_id"],
        "eval_sec": m["eval_sec"],
        "tokens_per_sec": m["tokens_per_sec"],
        "peak_mps_allocated_mb": m["peak_mps_allocated_mb"],
        "metrics": m["metrics"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tmp-dir", default="/tmp/awst_h005_verify")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    tmp_dir = Path(args.tmp_dir)
    if tmp_dir.exists():
        raise FileExistsError(f"Clean existing tmp-dir first: {tmp_dir}")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    invariants, repaired_dir = _verify_replay_and_invariants(tmp_dir)
    localization = _audit_localization()

    eval_specs = [
        ("broken", SANDBOX_MODEL),
        ("h005_repaired", repaired_dir),
    ]
    eval_outputs: dict[str, Any] = {}
    logs: dict[str, dict[str, dict[str, Any]]] = {"gsm8k": {}, "carry": {}}

    for label, ckpt in eval_specs:
        gsm_log = tmp_dir / f"{label}_gsm8k_val50.jsonl"
        gsm_man = evaluate_jsonl(
            model_path=ckpt,
            dataset_path=str(ROOT / "data" / "validation" / "gsm8k_val.jsonl"),
            run_id=f"m4_h005_{label}_gsm8k_val50",
            output_manifest_path=tmp_dir / f"{label}_gsm8k_val50.json",
            output_log_path=gsm_log,
            enable_thinking=False,
            max_new_tokens=1024,
            limit=50,
            device=args.device,
            dtype_name=args.dtype,
            do_sample=False,
        )
        carry_log = tmp_dir / f"{label}_carry_val50.jsonl"
        carry_man = evaluate_jsonl(
            model_path=ckpt,
            dataset_path=str(ROOT / "data" / "validation" / "synthetic_val.jsonl"),
            run_id=f"m4_h005_{label}_carry_val50",
            output_manifest_path=tmp_dir / f"{label}_carry_val50.json",
            output_log_path=carry_log,
            enable_thinking=False,
            max_new_tokens=1024,
            limit=50,
            device=args.device,
            dtype_name=args.dtype,
            do_sample=False,
        )
        logs["gsm8k"][label] = _load_outcomes(gsm_log)
        logs["carry"][label] = _load_outcomes(carry_log)
        eval_outputs[label] = {
            "gsm8k_val_n50": _compact_eval(gsm_man),
            "carry_add_sub_val_n50": _compact_eval(carry_man),
        }

    # Perplexity on repaired checkpoint (and pull broken / C0_raw prose_ppl from calibration)
    model, tok, dev, _ = load_model_and_tokenizer(repaired_dir, device=args.device, dtype_name=args.dtype)
    repaired_ppl = evaluate_perplexity(model, tok, dev)
    del model
    if dev == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()

    calib = json.loads(CALIB_JSON.read_text(encoding="utf-8"))
    eval_outputs["broken"]["prose_ppl"] = calib["broken_checkpoint"]["prose_ppl"]
    eval_outputs["h005_repaired"]["prose_ppl"] = repaired_ppl
    eval_outputs["c0_raw_reference"] = {
        "gsm8k_val_n50": calib["c0_raw_reference"]["gsm8k_val_n50"],
        "carry_add_sub_val_n50": calib["c0_raw_reference"]["carry_add_sub_val_n50"],
        "prose_ppl": calib["c0_raw_reference"]["prose_ppl"],
    }
    eval_outputs["zeroed_column_oracle_reference"] = calib["zeroed_column_oracle"]

    # Load pristine C0_raw outcomes for exact paired inference
    logs["gsm8k"]["c0_raw"] = _load_outcomes(STAGE0_GSM_LOG, limit=50)
    logs["carry"]["c0_raw"] = _load_outcomes(STAGE0_SYN_LOG, limit=50, subskill="carry_add_sub")

    paired_contrasts = {
        "gsm8k_val_n50": {
            "h005_repaired_vs_broken": _paired_stats(logs["gsm8k"]["broken"], logs["gsm8k"]["h005_repaired"]),
            "h005_repaired_vs_c0_raw": _paired_stats(logs["gsm8k"]["c0_raw"], logs["gsm8k"]["h005_repaired"]),
        },
        "carry_add_sub_val_n50": {
            "h005_repaired_vs_broken": _paired_stats(logs["carry"]["broken"], logs["carry"]["h005_repaired"]),
            "h005_repaired_vs_c0_raw": _paired_stats(logs["carry"]["c0_raw"], logs["carry"]["h005_repaired"]),
        },
    }

    acct = json.loads(CODEX_ACCOUNTING.read_text(encoding="utf-8"))
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "milestone": "D012_H005_independent_verification",
        "invariants_and_replay": invariants,
        "localization_audit": localization,
        "validation_evaluation": eval_outputs,
        "paired_contrasts": paired_contrasts,
        "blinding_and_accounting": {
            "strict_sandbox_isolation_met": acct["strict_sandbox_isolation_met"],
            "held_out_evaluation_used": acct["held_out_evaluation_used"],
            "external_checkpoint_used": acct["external_checkpoint_used"],
            "sandbox_deviation": acct["sandbox_deviation"],
            "dev_trials_used": acct["dev_trials_used"],
            "dev_trial_cap": acct["dev_trial_cap"],
            "forward_passes": acct["forward_passes"],
            "wall_seconds": acct["wall_seconds"],
            "direct_api_spend_usd": acct["direct_api_spend_usd"],
            "shadow_usd": acct["shadow_usd"],
            "shadow_cap_usd": acct["shadow_cap_usd"],
            "shadow_cap_verified": acct["shadow_cap_verified"],
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(
        {
            "exact_tensor_match": localization["exact_tensor_match"],
            "tp_fp_fn": [
                localization["true_positives_count"],
                localization["false_positives_count"],
                localization["false_negatives_count"],
            ],
            "f1": localization["f1"],
            "hypergeometric_p": localization["hypergeometric_p_value"],
            "remaining_diff_params_vs_c0": invariants["vs_pristine_c0"]["remaining_diff_params"],
            "gsm8k_val_broken_vs_repaired_vs_c0": [
                eval_outputs["broken"]["gsm8k_val_n50"]["metrics"]["pass_at_1"],
                eval_outputs["h005_repaired"]["gsm8k_val_n50"]["metrics"]["pass_at_1"],
                eval_outputs["c0_raw_reference"]["gsm8k_val_n50"]["pass_at_1"],
            ],
            "carry_val_broken_vs_repaired_vs_c0": [
                eval_outputs["broken"]["carry_add_sub_val_n50"]["metrics"]["pass_at_1"],
                eval_outputs["h005_repaired"]["carry_add_sub_val_n50"]["metrics"]["pass_at_1"],
                eval_outputs["c0_raw_reference"]["carry_add_sub_val_n50"]["pass_at_1"],
            ],
            "repaired_prose_ppl": repaired_ppl["perplexity"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
