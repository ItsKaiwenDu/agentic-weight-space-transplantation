"""Stage 2 validation baseline gap check across Qwen3.5 0.8B / 2B / 9B.

Device-agnostic runner supporting Apple Silicon MPS, CUDA, and CPU.
Evaluates models sequentially on five balanced in-repo validation subsets
(``data/validation/`` only; never touches isolated held-out test data),
saves per-item JSONL logs to ``runs/logs/``, and writes a compact aggregate
JSON report with exact paired donor-recipient gaps and McNemar p-values.
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy.stats import binomtest

from src.evaluation.metrics import compute_eval_metrics, detect_repetition_loop
from src.evaluation.runner import (
    format_prompt,
    grade_answer,
    load_completed_jsonl_records,
    load_dataset_rows,
    load_model_and_tokenizer,
    select_device,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VALIDATION_DIR = REPO_ROOT / "data" / "validation"
DEFAULT_MODEL_ROOT = REPO_ROOT / "hf_cache" / "models"
DEFAULT_CONFIG_DIR = REPO_ROOT / "configs" / "models"
DEFAULT_LOG_DIR = REPO_ROOT / "runs" / "logs"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "results" / "stage2_baseline_gap_check.json"

MODEL_ORDER = ("0.8b", "2b", "9b")
MODEL_DIR_NAMES: dict[str, str] = {
    "0.8b": "qwen3.5_0.8b",
    "2b": "qwen3.5_2b",
    "9b": "qwen3.5_9b",
}
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "0.8b": "Qwen3.5-0.8B",
    "2b": "Qwen3.5-2B",
    "9b": "Qwen3.5-9B",
}


@dataclass(frozen=True)
class TaskSpec:
    name: str
    dataset_filename: str
    grader: str
    subskill_filter: str | None = None


TASK_SPECS: dict[str, TaskSpec] = {
    "gsm8k_val": TaskSpec(
        name="gsm8k_val",
        dataset_filename="gsm8k_val.jsonl",
        grader="numeric",
    ),
    "carry_hard_val": TaskSpec(
        name="carry_hard_val",
        dataset_filename="synthetic_hard_val.jsonl",
        grader="numeric",
        subskill_filter="carry_hard",
    ),
    "mult_hard_val": TaskSpec(
        name="mult_hard_val",
        dataset_filename="synthetic_hard_val.jsonl",
        grader="numeric",
        subskill_filter="mult_hard",
    ),
    "word_hard_val": TaskSpec(
        name="word_hard_val",
        dataset_filename="synthetic_hard_val.jsonl",
        grader="numeric",
        subskill_filter="word_hard",
    ),
    "math_val": TaskSpec(
        name="math_val",
        dataset_filename="math_val.jsonl",
        grader="symbolic",
    ),
}
TASK_ORDER = tuple(TASK_SPECS.keys())


def normalize_model_key(raw: str) -> str:
    key = raw.strip().lower()
    if key.startswith("qwen3.5-"):
        key = key.removeprefix("qwen3.5-")
    if key.startswith("qwen3.5_"):
        key = key.removeprefix("qwen3.5_")
    if key not in MODEL_DIR_NAMES:
        raise ValueError(
            f"Unsupported model key {raw!r}. Expected one of: {', '.join(MODEL_ORDER)}."
        )
    return key


def resolve_model_path(model_key: str, model_dir_root: Path = DEFAULT_MODEL_ROOT) -> Path:
    key = normalize_model_key(model_key)
    return model_dir_root / MODEL_DIR_NAMES[key]


def load_model_metadata(
    model_key: str,
    model_dir_root: Path = DEFAULT_MODEL_ROOT,
    config_dir: Path = DEFAULT_CONFIG_DIR,
) -> dict[str, Any]:
    key = normalize_model_key(model_key)
    model_path = resolve_model_path(key, model_dir_root)
    cfg_path = config_dir / f"{MODEL_DIR_NAMES[key]}.yaml"
    meta: dict[str, Any] = {
        "model_key": key,
        "display_name": MODEL_DISPLAY_NAMES[key],
        "model_path": str(model_path),
    }
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        for field in ("repo_id", "revision", "license", "total_params"):
            if field in cfg:
                meta[field] = cfg[field]
    return meta


def load_task_rows(
    task_name: str,
    n_items: int = 30,
    validation_dir: Path = VALIDATION_DIR,
) -> list[dict[str, Any]]:
    """Load the first ``n_items`` validation rows for ``task_name`` from ``data/validation/``."""
    if task_name not in TASK_SPECS:
        raise ValueError(f"Unknown task {task_name!r}. Valid tasks: {', '.join(TASK_ORDER)}")
    spec = TASK_SPECS[task_name]
    dataset_path = validation_dir / spec.dataset_filename
    rows = load_dataset_rows(dataset_path)
    if spec.subskill_filter is not None:
        rows = [r for r in rows if r.get("subskill") == spec.subskill_filter]
    selected = rows[:n_items]
    if len(selected) < n_items:
        raise ValueError(
            f"Task {task_name!r} requested {n_items} items, but only {len(selected)} found in {dataset_path}."
        )
    return selected


def reset_gpu_peak_memory(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def sample_gpu_allocated_mb(device: str) -> float | None:
    if device == "mps" and hasattr(torch.mps, "driver_allocated_memory"):
        return round(float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0), 2)
    if device == "cuda" and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    return None


def release_gpu_memory(device: str) -> None:
    """Explicitly release model tensors and device caches between sequential model runs."""
    gc.collect()
    if device == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def log_path_for(
    log_dir: Path,
    model_key: str,
    task_name: str,
    suffix: str = "",
) -> Path:
    key = normalize_model_key(model_key)
    tag = f"_{suffix}" if suffix else ""
    return log_dir / f"stage2_gap_{key}_{task_name}{tag}.jsonl"


def is_task_log_complete(log_path: Path, expected_ids: list[str]) -> bool:
    if not log_path.exists():
        return False
    _, completed_ids, _ = load_completed_jsonl_records(log_path)
    return set(expected_ids).issubset(completed_ids)


def summarize_task_records(
    records: list[dict[str, Any]],
    *,
    expected_ids: list[str],
    task_name: str,
    grader: str,
    device: str,
    dtype_name: str,
    max_new_tokens: int,
    log_path: Path,
    eval_sec_override: float | None = None,
    peak_gpu_mb_override: float | None = None,
) -> dict[str, Any]:
    """Build compact per-model, per-task summary dict from per-item records."""
    by_id = {str(r["id"]): r for r in records}
    ordered = [by_id[eid] for eid in expected_ids if eid in by_id]
    if len(ordered) != len(expected_ids):
        missing = [eid for eid in expected_ids if eid not in by_id]
        raise ValueError(
            f"Incomplete records for {task_name}: expected {len(expected_ids)}, got {len(ordered)} "
            f"(missing e.g. {missing[:3]})"
        )

    budgets = (256, 512, 1024, 2048) if max_new_tokens >= 2048 else (256, 512, 1024)
    metrics = compute_eval_metrics(ordered, token_budgets=budgets)

    total_gen_tokens = sum(int(r.get("generated_tokens", 0)) for r in ordered)
    sum_latency_sec = sum(float(r.get("latency_sec", 0.0)) for r in ordered)
    eval_sec = eval_sec_override if eval_sec_override is not None else sum_latency_sec
    tok_per_sec = round(total_gen_tokens / max(eval_sec, 1e-6), 2)

    rec_gpu_vals = [
        float(r["gpu_allocated_mb"])
        for r in ordered
        if r.get("gpu_allocated_mb") is not None
    ]
    peak_gpu_mb = peak_gpu_mb_override
    if rec_gpu_vals:
        rec_peak = max(rec_gpu_vals)
        peak_gpu_mb = round(max(peak_gpu_mb, rec_peak), 2) if peak_gpu_mb is not None else round(rec_peak, 2)

    rec_device = str(ordered[-1].get("device") or device)
    peak_mps_mb = peak_gpu_mb if rec_device == "mps" else None
    peak_cuda_mb = peak_gpu_mb if rec_device == "cuda" else None

    return {
        "task": task_name,
        "grader": grader,
        "device": rec_device,
        "dtype": dtype_name,
        "max_new_tokens": max_new_tokens,
        "n": metrics["n"],
        "correct_count": metrics["correct_count"],
        "pass_at_1": metrics["pass_at_1"],
        "completion_rate": metrics["completion_rate"],
        "truncation_rate": metrics["truncation_rate"],
        "repetition_loop_rate": metrics["repetition_loop_rate"],
        "invalid_parse_rate": metrics["invalid_parse_rate"],
        "completed_only_accuracy": metrics["completed_only_accuracy"],
        "avg_output_tokens": round(float(metrics["avg_output_tokens"]), 2),
        "median_output_tokens": metrics["median_output_tokens"],
        "matched_token_budget": metrics["matched_token_budget"],
        "by_parse_method": metrics["by_parse_method"],
        "by_subskill": metrics["by_subskill"],
        "total_generated_tokens": total_gen_tokens,
        "eval_sec": round(float(eval_sec), 3),
        "tokens_per_sec": tok_per_sec,
        "peak_gpu_allocated_mb": peak_gpu_mb,
        "peak_mps_allocated_mb": peak_mps_mb,
        "peak_cuda_allocated_mb": peak_cuda_mb,
        "log_path": str(log_path),
    }


def compute_paired_gap(
    recipient_records: list[dict[str, Any]],
    donor_records: list[dict[str, Any]],
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact donor - recipient gap with two-sided exact McNemar p-value and bootstrap CI."""
    rec_map = {str(r["id"]): r for r in recipient_records}
    don_map = {str(r["id"]): r for r in donor_records}
    common_ids = sorted(set(rec_map) & set(don_map))
    n = len(common_ids)
    if n == 0:
        raise ValueError("No common item IDs between recipient and donor records")

    a_vec = np.array([1 if rec_map[i]["correct"] else 0 for i in common_ids], dtype=np.int64)
    b_vec = np.array([1 if don_map[i]["correct"] else 0 for i in common_ids], dtype=np.int64)

    both_correct = int(np.sum((a_vec == 1) & (b_vec == 1)))
    both_incorrect = int(np.sum((a_vec == 0) & (b_vec == 0)))
    donor_only = int(np.sum((a_vec == 0) & (b_vec == 1)))
    recipient_only = int(np.sum((a_vec == 1) & (b_vec == 0)))

    discordant = donor_only + recipient_only
    mcnemar_p = (
        float(binomtest(min(donor_only, recipient_only), discordant, 0.5).pvalue)
        if discordant > 0
        else 1.0
    )

    diff_vec = (b_vec - a_vec).astype(np.float64)
    delta_pp = float(np.mean(diff_vec) * 100.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff_vec[idx].mean(axis=1) * 100.0
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n": n,
        "recipient_pass_at_1": float(np.mean(a_vec)),
        "donor_pass_at_1": float(np.mean(b_vec)),
        "gap_pp": round(delta_pp, 2),
        "bootstrap_95ci_pp": [round(float(ci_low), 2), round(float(ci_high), 2)],
        "donor_only_correct": donor_only,
        "recipient_only_correct": recipient_only,
        "both_correct": both_correct,
        "both_incorrect": both_incorrect,
        "discordant": discordant,
        "mcnemar_exact_p": mcnemar_p,
    }


def evaluate_task_with_loaded_model(
    *,
    model: Any,
    tokenizer: Any,
    device: str,
    dtype_name: str,
    model_key: str,
    task_name: str,
    rows: list[dict[str, Any]],
    grader: str,
    max_new_tokens: int,
    log_path: Path,
    resume: bool,
    enable_thinking: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run deterministic greedy evaluation for one task using an already-loaded model."""
    expected_ids = [str(r["id"]) for r in rows]
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if resume and log_path.exists():
        records, completed_ids, _ = load_completed_jsonl_records(log_path)
        file_mode = "a"
    else:
        records = []
        completed_ids = set()
        file_mode = "w"

    pending_rows = [r for r in rows if str(r["id"]) not in completed_ids]
    if not pending_rows:
        summary = summarize_task_records(
            records,
            expected_ids=expected_ids,
            task_name=task_name,
            grader=grader,
            device=device,
            dtype_name=dtype_name,
            max_new_tokens=max_new_tokens,
            log_path=log_path,
        )
        return records, summary

    reset_gpu_peak_memory(device)
    peak_gpu_mb = sample_gpu_allocated_mb(device)

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
    }

    t_start = time.perf_counter()
    new_gen_tokens = 0

    with log_path.open(file_mode, encoding="utf-8") as lf, torch.inference_mode():
        for idx, item in enumerate(pending_rows, start=1):
            prompt_text = format_prompt(
                tokenizer,
                item["prompt"],
                enable_thinking=enable_thinking,
                grader=grader,
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
            input_len = int(inputs["input_ids"].shape[1])

            t0 = time.perf_counter()
            out_ids = model.generate(**inputs, **gen_kwargs)
            elapsed = time.perf_counter() - t0

            cur_gpu_mb = sample_gpu_allocated_mb(device)
            if cur_gpu_mb is not None:
                peak_gpu_mb = max(peak_gpu_mb or 0.0, cur_gpu_mb)

            gen_ids = out_ids[0][input_len:]
            gen_len = int(gen_ids.shape[0])
            new_gen_tokens += gen_len

            eos_id = tokenizer.eos_token_id
            last_tok = int(gen_ids[-1].item()) if gen_len > 0 else None
            truncated = (gen_len >= max_new_tokens) and (eos_id is None or last_tok != eos_id)

            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            correct, pred_norm, parse_method = grade_answer(
                gen_text, str(item["answer"]), grader=grader
            )
            loop_flag = detect_repetition_loop(gen_text)

            rec = {
                "id": item["id"],
                "task": task_name,
                "subskill": item.get("subskill"),
                "gold_answer": str(item["answer"]),
                "pred_answer": pred_norm,
                "parse_method": parse_method,
                "parse_valid": pred_norm is not None,
                "correct": bool(correct),
                "truncated": bool(truncated),
                "repetition_loop": bool(loop_flag),
                "input_tokens": input_len,
                "generated_tokens": gen_len,
                "latency_sec": round(elapsed, 4),
                "gpu_allocated_mb": cur_gpu_mb,
                "device": device,
                "max_new_tokens": max_new_tokens,
                "response_text": gen_text,
            }
            records.append(rec)
            completed_ids.add(str(item["id"]))
            lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            lf.flush()

            if idx % 10 == 0 or idx == len(pending_rows):
                done_so_far = len(completed_ids)
                print(
                    f"[{model_key} | {task_name} | max_tok={max_new_tokens}] "
                    f"{done_so_far}/{len(rows)} items "
                    f"(last={gen_len} tok in {elapsed:.1f}s, ok={correct}, trunc={truncated})",
                    flush=True,
                )

    eval_sec = time.perf_counter() - t_start
    # If this was a fresh run (no resumed records), use wall-clock eval_sec;
    # if resumed partway, sum_latency_sec across all items is more consistent.
    eval_sec_override = eval_sec if len(pending_rows) == len(rows) else None

    summary = summarize_task_records(
        records,
        expected_ids=expected_ids,
        task_name=task_name,
        grader=grader,
        device=device,
        dtype_name=dtype_name,
        max_new_tokens=max_new_tokens,
        log_path=log_path,
        eval_sec_override=eval_sec_override,
        peak_gpu_mb_override=peak_gpu_mb,
    )
    return records, summary


def build_paired_gaps(
    all_records: dict[str, dict[str, list[dict[str, Any]]]],
    tasks: list[str],
) -> dict[str, dict[str, Any]]:
    """Compute exact paired donor-recipient gaps for (9B-0.8B), (9B-2B), and (2B-0.8B)."""
    pairs = [
        ("9b_minus_0.8b", "0.8b", "9b"),
        ("9b_minus_2b", "2b", "9b"),
        ("2b_minus_0.8b", "0.8b", "2b"),
    ]
    out: dict[str, dict[str, Any]] = {}
    for label, rec_key, don_key in pairs:
        if rec_key not in all_records or don_key not in all_records:
            continue
        pair_block: dict[str, Any] = {}
        pooled_rec: list[dict[str, Any]] = []
        pooled_don: list[dict[str, Any]] = []
        for t in tasks:
            if t in all_records[rec_key] and t in all_records[don_key]:
                pair_block[t] = compute_paired_gap(
                    all_records[rec_key][t],
                    all_records[don_key][t],
                )
                for r in all_records[rec_key][t]:
                    pooled_rec.append({**r, "id": f"{t}::{r['id']}"})
                for r in all_records[don_key][t]:
                    pooled_don.append({**r, "id": f"{t}::{r['id']}"})
        if pooled_rec and pooled_don:
            pair_block["all_tasks_pooled"] = compute_paired_gap(pooled_rec, pooled_don)
        if pair_block:
            out[label] = pair_block
    return out


def build_model_summary(
    model_results: dict[str, dict[str, Any]],
    tasks: list[str],
    load_sec: float | None,
) -> dict[str, Any]:
    task_entries = [model_results[t] for t in tasks if t in model_results]
    total_tokens = sum(int(e["total_generated_tokens"]) for e in task_entries)
    total_eval_sec = sum(float(e["eval_sec"]) for e in task_entries)
    gpu_peaks = [
        float(e["peak_gpu_allocated_mb"])
        for e in task_entries
        if e.get("peak_gpu_allocated_mb") is not None
    ]
    mps_peaks = [
        float(e["peak_mps_allocated_mb"])
        for e in task_entries
        if e.get("peak_mps_allocated_mb") is not None
    ]
    cuda_peaks = [
        float(e["peak_cuda_allocated_mb"])
        for e in task_entries
        if e.get("peak_cuda_allocated_mb") is not None
    ]
    return {
        "tasks_completed": len(task_entries),
        "load_sec": round(load_sec, 3) if load_sec is not None else None,
        "total_eval_sec": round(total_eval_sec, 3),
        "total_generated_tokens": total_tokens,
        "overall_tokens_per_sec": round(total_tokens / max(total_eval_sec, 1e-6), 2),
        "peak_gpu_allocated_mb": round(max(gpu_peaks), 2) if gpu_peaks else None,
        "peak_mps_allocated_mb": round(max(mps_peaks), 2) if mps_peaks else None,
        "peak_cuda_allocated_mb": round(max(cuda_peaks), 2) if cuda_peaks else None,
        "macro_avg_pass_at_1": round(
            sum(float(e["pass_at_1"]) for e in task_entries) / max(len(task_entries), 1), 4
        ),
        "macro_avg_truncation_rate": round(
            sum(float(e["truncation_rate"]) for e in task_entries) / max(len(task_entries), 1), 4
        ),
    }


def run_math_2048_diagnostic(
    *,
    models: list[str],
    rows_15: list[dict[str, Any]],
    records_1024: dict[str, list[dict[str, Any]]],
    device: str,
    dtype_name: str,
    model_dir_root: Path,
    log_dir: Path,
    resume: bool,
    threshold: float,
    trunc_2b: float | None,
    trunc_9b: float | None,
) -> dict[str, Any]:
    """Run math_val[:15] at max_new_tokens=2048 sequentially for 2B and 9B."""
    expected_ids = [str(r["id"]) for r in rows_15]
    diag_records: dict[str, list[dict[str, Any]]] = {}
    diag_results: dict[str, dict[str, Any]] = {}
    vs_1024: dict[str, dict[str, Any]] = {}

    for mk in models:
        lp = log_path_for(log_dir, mk, "math_val", suffix="2048")
        if resume and is_task_log_complete(lp, expected_ids):
            print(f"[{mk} | math_val_2048] Resuming from completed log {lp}", flush=True)
            recs, _, _ = load_completed_jsonl_records(lp)
            summary = summarize_task_records(
                recs,
                expected_ids=expected_ids,
                task_name="math_val",
                grader="symbolic",
                device=device,
                dtype_name=dtype_name,
                max_new_tokens=2048,
                log_path=lp,
            )
            diag_records[mk] = [r for r in recs if str(r["id"]) in set(expected_ids)]
            diag_results[mk] = summary
            continue

        model_path = resolve_model_path(mk, model_dir_root)
        print(f"\n=== [Diagnostic 2048] Loading {MODEL_DISPLAY_NAMES[mk]} from {model_path} ===", flush=True)
        model, tokenizer, dev, load_sec = load_model_and_tokenizer(
            model_path=model_path, device=device, dtype_name=dtype_name
        )
        print(f"Loaded {mk} onto {dev} in {load_sec:.2f}s", flush=True)
        try:
            recs, summary = evaluate_task_with_loaded_model(
                model=model,
                tokenizer=tokenizer,
                device=dev,
                dtype_name=dtype_name,
                model_key=mk,
                task_name="math_val",
                rows=rows_15,
                grader="symbolic",
                max_new_tokens=2048,
                log_path=lp,
                resume=resume,
                enable_thinking=False,
            )
            diag_records[mk] = [r for r in recs if str(r["id"]) in set(expected_ids)]
            diag_results[mk] = summary
        finally:
            del model
            del tokenizer
            release_gpu_memory(dev)

    for mk in models:
        if mk in records_1024 and mk in diag_records:
            sub_1024 = [r for r in records_1024[mk] if str(r["id"]) in set(expected_ids)]
            if len(sub_1024) == len(expected_ids):
                paired_2048_vs_1024 = compute_paired_gap(sub_1024, diag_records[mk])
                trunc_1024_15 = sum(1 for r in sub_1024 if r["truncated"]) / len(sub_1024)
                trunc_2048_15 = diag_results[mk]["truncation_rate"]
                vs_1024[mk] = {
                    "n": len(expected_ids),
                    "pass_at_1_1024": paired_2048_vs_1024["recipient_pass_at_1"],
                    "pass_at_1_2048": paired_2048_vs_1024["donor_pass_at_1"],
                    "delta_pass_at_1_pp": paired_2048_vs_1024["gap_pp"],
                    "mcnemar_exact_p": paired_2048_vs_1024["mcnemar_exact_p"],
                    "truncation_rate_1024": trunc_1024_15,
                    "truncation_rate_2048": trunc_2048_15,
                    "delta_truncation_pp": round((trunc_2048_15 - trunc_1024_15) * 100.0, 2),
                }

    paired_9b_minus_2b = (
        compute_paired_gap(diag_records["2b"], diag_records["9b"])
        if "2b" in diag_records and "9b" in diag_records
        else None
    )

    # Recommendation heuristic: recommend 2048 if either model gained accuracy or dropped truncation >= 15pp
    should_use_2048 = any(
        (v["delta_pass_at_1_pp"] > 0.0) or (v["delta_truncation_pp"] <= -15.0)
        for v in vs_1024.values()
    )

    return {
        "triggered": True,
        "trigger_threshold": threshold,
        "trigger_2b_truncation_rate_1024": trunc_2b,
        "trigger_9b_truncation_rate_1024": trunc_9b,
        "n": len(expected_ids),
        "max_new_tokens": 2048,
        "item_ids": expected_ids,
        "results": diag_results,
        "vs_1024_same_15": vs_1024,
        "paired_gap_9b_minus_2b": paired_9b_minus_2b,
        "recommend_2048_for_math500": should_use_2048,
    }


def write_report(output_path: Path, report: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def run_gap_check(
    *,
    models: list[str],
    tasks: list[str],
    n_per_task: int = 30,
    max_new_tokens: int = 1024,
    device: str = "auto",
    dtype_name: str = "bfloat16",
    resume: bool = False,
    model_dir_root: Path = DEFAULT_MODEL_ROOT,
    validation_dir: Path = VALIDATION_DIR,
    log_dir: Path = DEFAULT_LOG_DIR,
    output_json: Path = DEFAULT_OUTPUT_JSON,
    auto_math_2048: bool = True,
    math_2048_threshold: float = 0.25,
    math_2048_n: int = 15,
) -> dict[str, Any]:
    """Orchestrate sequential evaluation across models and tasks, returning the aggregate report."""
    dev = select_device(device)
    norm_models = [normalize_model_key(m) for m in models]

    # Load all validation task rows upfront (strictly from data/validation/)
    task_rows: dict[str, list[dict[str, Any]]] = {
        t: load_task_rows(t, n_items=n_per_task, validation_dir=validation_dir)
        for t in tasks
    }

    all_records: dict[str, dict[str, list[dict[str, Any]]]] = {}
    all_results: dict[str, dict[str, dict[str, Any]]] = {}
    model_summaries: dict[str, dict[str, Any]] = {}
    model_metadata: dict[str, dict[str, Any]] = {
        mk: load_model_metadata(mk, model_dir_root=model_dir_root) for mk in norm_models
    }

    def assemble_report(diag_block: dict[str, Any] | None = None) -> dict[str, Any]:
        raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        peak_rss_mb = round(raw_rss / rss_divisor, 2)
        rep: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "device": dev,
            "dtype": dtype_name,
            "enable_thinking": False,
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
            "n_per_task": n_per_task,
            "models_evaluated": norm_models,
            "tasks_evaluated": tasks,
            "task_item_counts": {t: len(task_rows[t]) for t in tasks},
            "model_metadata": model_metadata,
            "peak_rss_mb": peak_rss_mb,
            "model_summary": model_summaries,
            "results": all_results,
            "paired_gaps": build_paired_gaps(all_records, tasks),
        }
        if diag_block is not None:
            rep["math_val_2048_diagnostic"] = diag_block
        return rep

    for mk in norm_models:
        all_records[mk] = {}
        all_results[mk] = {}

        # Check which tasks can be skipped cleanly under --resume before loading the model
        pending_tasks: list[str] = []
        for t in tasks:
            lp = log_path_for(log_dir, mk, t)
            expected_ids = [str(r["id"]) for r in task_rows[t]]
            if resume and is_task_log_complete(lp, expected_ids):
                print(f"[{mk} | {t}] Skipping (already complete in {lp})", flush=True)
                recs, _, _ = load_completed_jsonl_records(lp)
                all_records[mk][t] = [r for r in recs if str(r["id"]) in set(expected_ids)]
                all_results[mk][t] = summarize_task_records(
                    recs,
                    expected_ids=expected_ids,
                    task_name=t,
                    grader=TASK_SPECS[t].grader,
                    device=dev,
                    dtype_name=dtype_name,
                    max_new_tokens=max_new_tokens,
                    log_path=lp,
                )
            else:
                pending_tasks.append(t)

        load_sec: float | None = None
        if pending_tasks:
            model_path = resolve_model_path(mk, model_dir_root)
            print(
                f"\n=== Loading {MODEL_DISPLAY_NAMES[mk]} ({mk}) from {model_path} on {dev} ({dtype_name}) ===",
                flush=True,
            )
            model, tokenizer, active_dev, load_sec = load_model_and_tokenizer(
                model_path=model_path, device=dev, dtype_name=dtype_name
            )
            print(f"Loaded {mk} on {active_dev} in {load_sec:.2f}s", flush=True)
            try:
                for t in pending_tasks:
                    lp = log_path_for(log_dir, mk, t)
                    recs, summary = evaluate_task_with_loaded_model(
                        model=model,
                        tokenizer=tokenizer,
                        device=active_dev,
                        dtype_name=dtype_name,
                        model_key=mk,
                        task_name=t,
                        rows=task_rows[t],
                        grader=TASK_SPECS[t].grader,
                        max_new_tokens=max_new_tokens,
                        log_path=lp,
                        resume=resume,
                        enable_thinking=False,
                    )
                    expected_id_set = {str(r["id"]) for r in task_rows[t]}
                    all_records[mk][t] = [r for r in recs if str(r["id"]) in expected_id_set]
                    all_results[mk][t] = summary
                    print(
                        f"==> [{mk} | {t}] acc={summary['pass_at_1']*100:.1f}% "
                        f"({summary['correct_count']}/{summary['n']}), "
                        f"trunc={summary['truncation_rate']*100:.1f}%, "
                        f"loop={summary['repetition_loop_rate']*100:.1f}%, "
                        f"tok/s={summary['tokens_per_sec']:.2f}, "
                        f"peak_gpu={summary['peak_gpu_allocated_mb']} MB",
                        flush=True,
                    )
            finally:
                del model
                del tokenizer
                release_gpu_memory(active_dev)
                print(f"Released {mk} memory cleanly.", flush=True)

        model_summaries[mk] = build_model_summary(all_results[mk], tasks, load_sec)
        # Write incremental progress report after each model completes
        write_report(output_json, assemble_report())

    # Optional automatic 2048-token diagnostic on math_val[:15] if 2B or 9B truncation > 25%
    diag_block: dict[str, Any] | None = None
    if auto_math_2048 and max_new_tokens == 1024 and "math_val" in tasks:
        trunc_2b = (
            all_results["2b"]["math_val"]["truncation_rate"]
            if "2b" in all_results and "math_val" in all_results["2b"]
            else None
        )
        trunc_9b = (
            all_results["9b"]["math_val"]["truncation_rate"]
            if "9b" in all_results and "math_val" in all_results["9b"]
            else None
        )
        triggered = (trunc_2b is not None and trunc_2b > math_2048_threshold) or (
            trunc_9b is not None and trunc_9b > math_2048_threshold
        )
        diag_models = [m for m in ("2b", "9b") if m in norm_models]
        if triggered and diag_models:
            print(
                f"\n*** Triggering math_val[:{math_2048_n}] 2048-token diagnostic "
                f"(2b trunc={trunc_2b}, 9b trunc={trunc_9b}, threshold={math_2048_threshold}) ***",
                flush=True,
            )
            diag_block = run_math_2048_diagnostic(
                models=diag_models,
                rows_15=task_rows["math_val"][:math_2048_n],
                records_1024={
                    m: all_records[m]["math_val"]
                    for m in diag_models
                    if m in all_records and "math_val" in all_records[m]
                },
                device=dev,
                dtype_name=dtype_name,
                model_dir_root=model_dir_root,
                log_dir=log_dir,
                resume=resume,
                threshold=math_2048_threshold,
                trunc_2b=trunc_2b,
                trunc_9b=trunc_9b,
            )
        elif trunc_2b is not None or trunc_9b is not None:
            diag_block = {
                "triggered": False,
                "trigger_threshold": math_2048_threshold,
                "trigger_2b_truncation_rate_1024": trunc_2b,
                "trigger_9b_truncation_rate_1024": trunc_9b,
            }

    final_report = assemble_report(diag_block)
    write_report(output_json, final_report)
    return final_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 2 validation baseline gap check sequentially across Qwen3.5 models."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_ORDER),
        help="Models to evaluate sequentially (e.g. 0.8b 2b 9b).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=list(TASK_ORDER),
        default=list(TASK_ORDER),
        help="Validation tasks to run.",
    )
    parser.add_argument("--n-per-task", type=int, default=30)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
    )
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float16", "float32"],
        default="bfloat16",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model-dir-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument(
        "--no-auto-math-2048",
        action="store_true",
        help="Disable automatic math_val[:15] 2048-token diagnostic when 2B/9B truncation > 25%.",
    )
    parser.add_argument("--math-2048-threshold", type=float, default=0.25)
    parser.add_argument("--math-2048-n", type=int, default=15)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = run_gap_check(
        models=args.models,
        tasks=args.tasks,
        n_per_task=args.n_per_task,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        dtype_name=args.dtype,
        resume=args.resume,
        model_dir_root=args.model_dir_root,
        log_dir=args.log_dir,
        output_json=args.output_json,
        auto_math_2048=not args.no_auto_math_2048,
        math_2048_threshold=args.math_2048_threshold,
        math_2048_n=args.math_2048_n,
    )
    print("\n=== Stage 2 Baseline Gap Check Complete ===", flush=True)
    print(f"Report saved to: {args.output_json}", flush=True)
    for mk in report["models_evaluated"]:
        ms = report["model_summary"][mk]
        print(
            f"  {mk:>4s}: macro_acc={ms['macro_avg_pass_at_1']*100:.1f}%, "
            f"macro_trunc={ms['macro_avg_truncation_rate']*100:.1f}%, "
            f"tok/s={ms['overall_tokens_per_sec']:.2f}, "
            f"peak_gpu={ms['peak_gpu_allocated_mb']} MB",
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
