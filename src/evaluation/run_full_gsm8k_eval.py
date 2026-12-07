"""Full-benchmark isolated confirmatory evaluator (D013: n=1,319 GSM8K & n=100 carry_add_sub)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import resource
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runs.codex_h002.apply_t1 import apply_t1
from runs.codex_h003.apply_t2 import apply_t2
from src.baselines.random_controls import build_c3_random_donor_slice
from src.evaluation.metrics import compute_eval_metrics, detect_repetition_loop
from src.evaluation.parser import answers_match
from src.evaluation.retention import holm_bonferroni
from src.evaluation.run_m3_isolated_eval import (
    DATASET_SHA256,
    DEFAULT_ISOLATED_DIR,
    DONOR_DIR,
    EDITED_ROOT,
    EXPECTED_08B_SHA256,
    EXPECTED_2B_SHA256,
    FROZEN_ARMS,
    GSM8K_SAMPLE_N,
    GSM8K_SAMPLE_SEED,
    PERSISTENT_DIRS,
    RECIPIENT_DIR,
    SYNTHETIC_PER_SUBSKILL,
    TARGET_LAYERS_C3,
    _assert_recipient_invariants,
    _paired_comparison,
    _primary_shard_sha256,
)
from src.evaluation.runner import (
    format_prompt,
    load_completed_jsonl_records,
    load_dataset_rows,
    load_model_and_tokenizer,
)
from src.interventions.patch_applier import verify_checkpoint_invariants
from src.weight_io.safetensors_reader import _resolve_tensor_file, sha256_file

EVAL_ORDER: tuple[str, ...] = (
    "C0_raw",
    "T1",
    "C1",
    "C4_weights",
    "C5_T1_rowperm",
    "T2",
    "C4_act",
    "C5_T2_norm_matched",
    "C3",
    "Qwen3.5-2B",
)


def partition_gsm8k_rows(
    all_rows: list[dict[str, Any]],
    seed: int = GSM8K_SAMPLE_SEED,
    sample_n: int = GSM8K_SAMPLE_N,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split GSM8K test into M3 seeded sample and unseen remainder."""
    if sample_n <= 0 or sample_n > len(all_rows):
        raise ValueError(f"Invalid sample_n={sample_n} for {len(all_rows)} rows")
    sampled_idx = sorted(random.Random(seed).sample(range(len(all_rows)), sample_n))
    sampled_set = set(sampled_idx)
    m3_rows = [all_rows[i] for i in sampled_idx]
    rest_rows = [row for i, row in enumerate(all_rows) if i not in sampled_set]
    return m3_rows, rest_rows


def partition_carry_rows(
    all_synth_rows: list[dict[str, Any]],
    m3_per_subskill: int = SYNTHETIC_PER_SUBSKILL,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split carry_add_sub rows into the M3 first-50 and unseen remaining-50."""
    carry_rows = [r for r in all_synth_rows if r.get("subskill") == "carry_add_sub"]
    if len(carry_rows) < m3_per_subskill:
        raise ValueError(f"Expected >= {m3_per_subskill} carry_add_sub rows, got {len(carry_rows)}")
    return carry_rows[:m3_per_subskill], carry_rows[m3_per_subskill:]


def connor_mcnemar_power(
    p_disc: float,
    n: int,
    delta: float = 0.05,
    alpha: float = 0.05,
) -> float:
    """Compute Connor (1987) two-sided paired McNemar power for difference `delta`."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if p_disc <= 0.0:
        return 0.0
    z_a = float(norm.ppf(1.0 - alpha / 2.0))
    se0 = math.sqrt(p_disc / n)
    se1 = math.sqrt(max(1e-12, p_disc - delta * delta) / n)
    upper = (z_a * se0 - delta) / se1
    lower = (-z_a * se0 - delta) / se1
    return float((1.0 - norm.cdf(upper)) + norm.cdf(lower))


def _load_isolated_partitions(isolated_dir: Path) -> dict[str, Any]:
    gsm_fname, gsm_sha = DATASET_SHA256["gsm8k_test"]
    gsm_path = isolated_dir / gsm_fname
    actual_gsm_sha = sha256_file(gsm_path)
    if actual_gsm_sha != gsm_sha:
        raise AssertionError(f"gsm8k_test SHA-256 mismatch: {actual_gsm_sha} != {gsm_sha}")
    all_gsm = load_dataset_rows(gsm_path)
    if len(all_gsm) != 1319:
        raise AssertionError(f"Expected 1319 gsm8k_test rows, got {len(all_gsm)}")
    gsm_m3, gsm_rest = partition_gsm8k_rows(all_gsm)

    syn_fname, syn_sha = DATASET_SHA256["synthetic_test"]
    syn_path = isolated_dir / syn_fname
    actual_syn_sha = sha256_file(syn_path)
    if actual_syn_sha != syn_sha:
        raise AssertionError(f"synthetic_test SHA-256 mismatch: {actual_syn_sha} != {syn_sha}")
    all_syn = load_dataset_rows(syn_path)
    carry_m3, carry_rest = partition_carry_rows(all_syn)
    if len(carry_m3) != 50 or len(carry_rest) != 50:
        raise AssertionError(f"Expected 50+50 carry rows, got {len(carry_m3)}+{len(carry_rest)}")

    return {
        "gsm8k_sha256": actual_gsm_sha,
        "synthetic_sha256": actual_syn_sha,
        "gsm8k_m3": gsm_m3,
        "gsm8k_rest": gsm_rest,
        "carry_m3": carry_m3,
        "carry_rest": carry_rest,
    }


def _load_m3_continuity(
    arm: str,
    m3_logs_dir: Path,
    gsm_m3_rows: list[dict[str, Any]],
    carry_m3_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    summary_p = Path(f"runs/manifests/m3_{arm}_summary.json")
    if not summary_p.exists():
        raise FileNotFoundError(f"Missing M3 summary: {summary_p}")
    m3_summary = json.loads(summary_p.read_text(encoding="utf-8"))

    gsm_log = m3_logs_dir / f"m3_{arm}_gsm8k_test.jsonl"
    gsm_recs, _, _ = load_completed_jsonl_records(gsm_log)
    if len(gsm_recs) != len(gsm_m3_rows):
        raise AssertionError(f"[{arm}] expected {len(gsm_m3_rows)} M3 GSM8K records, got {len(gsm_recs)}")
    if [str(r["id"]) for r in gsm_recs] != [str(r["id"]) for r in gsm_m3_rows]:
        raise AssertionError(f"[{arm}] M3 GSM8K ID sequence mismatch")

    syn_log = m3_logs_dir / f"m3_{arm}_synthetic_test.jsonl"
    syn_recs, _, _ = load_completed_jsonl_records(syn_log)
    carry_recs = [r for r in syn_recs if r.get("subskill") == "carry_add_sub"]
    if len(carry_recs) != len(carry_m3_rows):
        raise AssertionError(f"[{arm}] expected {len(carry_m3_rows)} M3 carry records, got {len(carry_recs)}")
    if [str(r["id"]) for r in carry_recs] != [str(r["id"]) for r in carry_m3_rows]:
        raise AssertionError(f"[{arm}] M3 carry ID sequence mismatch")

    return m3_summary, gsm_recs, carry_recs


def _build_temp_arm_isolated(arm: str, tmp_manifest_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Rebuild deterministic temporary control checkpoint without touching frozen M3 manifests."""
    if arm == "C3":
        out_dir = EDITED_ROOT / "m3_full_tmp_c3"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        rec = build_c3_random_donor_slice(
            donor_dir=DONOR_DIR,
            recipient_dir=RECIPIENT_DIR,
            out_dir=out_dir,
            target_layers=TARGET_LAYERS_C3,
            alpha=0.05,
            seed=42,
            manifest_path=tmp_manifest_dir / "C3_patch.json",
            overwrite=True,
        )
        _assert_recipient_invariants("C3", rec["invariants"])
        return out_dir, rec

    if arm == "C5_T1_rowperm":
        out_dir = EDITED_ROOT / "m3_full_tmp_c5_t1"
        manifest = tmp_manifest_dir / "C5_T1_rowperm_patch.json"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        if manifest.exists():
            manifest.unlink()
        embed_key = "model.language_model.embed_tokens.weight"
        shard = _resolve_tensor_file(DONOR_DIR, embed_key)
        with safe_open(shard, framework="pt", device="cpu") as f:
            emb = f.get_tensor(embed_key)
        perm = torch.randperm(emb.shape[0], generator=torch.Generator(device="cpu").manual_seed(42))
        rowperm = emb.index_select(0, perm)
        rec = apply_t1(
            DONOR_DIR,
            RECIPIENT_DIR,
            out_dir,
            manifest,
            donor_override={embed_key: rowperm},
        )
        _assert_recipient_invariants("C5_T1_rowperm", rec["invariants"])
        return out_dir, rec

    if arm == "C5_T2_norm_matched":
        out_dir = EDITED_ROOT / "m3_full_tmp_c5_t2"
        manifest = tmp_manifest_dir / "C5_T2_norm_matched_patch.json"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        if manifest.exists():
            manifest.unlink()
        key_a = "model.language_model.layers.13.linear_attn.A_log"
        key_d = "model.language_model.layers.13.linear_attn.dt_bias"
        head_idx = 12
        d_shard = _resolve_tensor_file(DONOR_DIR, key_a)
        r_shard = _resolve_tensor_file(RECIPIENT_DIR, key_a)
        with safe_open(d_shard, framework="pt", device="cpu") as fd, safe_open(
            r_shard, framework="pt", device="cpu"
        ) as fr:
            d_a, d_d = fd.get_tensor(key_a).clone(), fd.get_tensor(key_d).clone()
            r_a, r_d = fr.get_tensor(key_a).clone(), fr.get_tensor(key_d).clone()
        loc = json.loads(Path("runs/codex_h003/localization.json").read_text(encoding="utf-8"))
        offset = float(loc["selected"]["donor_digit_a_median"] - loc["selected"]["recipient_digit_a_median"])
        perm = torch.randperm(16, generator=torch.Generator(device="cpu").manual_seed(42))
        h_shuf = int(perm[head_idx].item())
        v_t2 = torch.tensor(
            [float(d_a[head_idx]) - float(r_a[head_idx]), float(d_d[head_idx]) + offset - float(r_d[head_idx])],
            dtype=torch.float64,
        )
        v_perm = torch.tensor(
            [float(d_a[h_shuf]) - float(r_a[head_idx]), float(d_d[h_shuf]) + offset - float(r_d[head_idx])],
            dtype=torch.float64,
        )
        v_matched = v_perm * (torch.linalg.vector_norm(v_t2) / torch.linalg.vector_norm(v_perm))
        m_a = d_a[perm].clone()
        m_d = d_d[perm].clone()
        m_a[head_idx] = torch.tensor(float(r_a[head_idx]) + float(v_matched[0]), dtype=torch.float32)
        m_d[head_idx] = torch.tensor(float(r_d[head_idx]) + float(v_matched[1]) - offset, dtype=torch.bfloat16)
        rec = apply_t2(
            DONOR_DIR,
            RECIPIENT_DIR,
            out_dir,
            manifest,
            donor_override={key_a: m_a, key_d: m_d},
        )
        _assert_recipient_invariants("C5_T2_norm_matched", rec["invariants"])
        return out_dir, rec

    raise ValueError(f"Unknown temporary arm: {arm}")


def _eval_rows_resumable(
    model: Any,
    tokenizer: Any,
    device: str,
    rows: list[dict[str, Any]],
    log_path: Path,
    arm: str,
    split_label: str,
    max_new_tokens: int = 1024,
    progress_every: int = 50,
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    """Evaluate unseen rows with crash-safe JSONL resumption and mid-generation peak MPS tracking."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    records, completed_ids, total_tokens = load_completed_jsonl_records(log_path)
    file_mode = "a" if records else "w"
    has_mps_mem = device == "mps" and hasattr(torch.mps, "driver_allocated_memory")
    peak_mps_bytes = int(torch.mps.driver_allocated_memory()) if has_mps_mem else 0

    total_n = len(rows)
    t_session_start = time.perf_counter()
    new_items = 0
    new_tokens = 0

    with log_path.open(file_mode, encoding="utf-8") as lf, torch.inference_mode():
        for item in rows:
            rid = str(item["id"])
            if rid in completed_ids:
                continue

            prompt_text = format_prompt(tokenizer, item["prompt"], enable_thinking=False)
            inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
            input_len = int(inputs["input_ids"].shape[1])

            t0 = time.perf_counter()
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            elapsed = time.perf_counter() - t0
            if has_mps_mem:
                peak_mps_bytes = max(peak_mps_bytes, int(torch.mps.driver_allocated_memory()))

            gen_ids = out_ids[0][input_len:]
            gen_len = int(gen_ids.shape[0])
            total_tokens += gen_len
            new_tokens += gen_len
            new_items += 1

            eos_id = tokenizer.eos_token_id
            last_tok = int(gen_ids[-1].item()) if gen_len > 0 else None
            truncated = (gen_len >= max_new_tokens) and (eos_id is None or last_tok != eos_id)

            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            correct, pred_norm, parse_method = answers_match(gen_text, str(item["answer"]))
            loop_flag = detect_repetition_loop(gen_text)

            rec = {
                "id": item["id"],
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
                "response_text": gen_text,
            }
            records.append(rec)
            completed_ids.add(rid)
            lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            lf.flush()

            done_n = len(records)
            if done_n % progress_every == 0 or done_n == total_n:
                sess_sec = max(time.perf_counter() - t_session_start, 1e-6)
                sess_tok_s = new_tokens / sess_sec
                acc_so_far = sum(1 for r in records if r["correct"]) / done_n
                eta_min = ((total_n - done_n) * (sess_sec / max(new_items, 1))) / 60.0
                print(
                    f"[{arm}] {split_label} {done_n}/{total_n} "
                    f"pass@1={acc_so_far:.4f} tok/s={sess_tok_s:.2f} eta={eta_min:.1f}m",
                    flush=True,
                )

    sum_item_latency = sum(float(r.get("latency_sec", 0.0)) for r in records)
    summary = {
        "metrics": compute_eval_metrics(records),
        "total_generated_tokens": total_tokens,
        "tokens_per_sec": round(total_tokens / max(sum_item_latency, 1e-6), 2),
        "eval_sec": round(sum_item_latency, 3),
        "session_wall_sec": round(time.perf_counter() - t_session_start, 3),
        "newly_evaluated_items": new_items,
    }
    return summary, records, peak_mps_bytes


def _arm_full_complete(
    arm: str,
    full_logs_dir: Path,
    expected_gsm_rest: int,
    expected_carry_rest: int,
) -> dict[str, Any] | None:
    summary_p = Path(f"runs/manifests/m3_full_{arm}_summary.json")
    if not summary_p.exists():
        return None
    gsm_p = full_logs_dir / f"m3_full_{arm}_gsm8k_rest.jsonl"
    car_p = full_logs_dir / f"m3_full_{arm}_carry_rest.jsonl"
    if not gsm_p.exists() or not car_p.exists():
        return None
    try:
        gsm_recs, _, _ = load_completed_jsonl_records(gsm_p)
        car_recs, _, _ = load_completed_jsonl_records(car_p)
        if len(gsm_recs) != expected_gsm_rest or len(car_recs) != expected_carry_rest:
            return None
        return json.loads(summary_p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _combine_metrics(
    m3_recs: list[dict[str, Any]],
    rest_recs: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    combined = list(m3_recs) + list(rest_recs)
    total_tokens = sum(int(r.get("generated_tokens", 0)) for r in combined)
    total_lat = sum(float(r.get("latency_sec", 0.0)) for r in combined)
    return {
        "metrics": compute_eval_metrics(combined),
        "total_generated_tokens": total_tokens,
        "tokens_per_sec": round(total_tokens / max(total_lat, 1e-6), 2),
        "eval_sec": round(total_lat, 3),
    }, combined


def run_eval(
    isolated_dir: Path,
    device: str,
    dtype_name: str,
    selected_arms: list[str] | None,
) -> None:
    """Evaluate unseen GSM8K (1,119) and carry (50) splits across all frozen M3 arms."""
    if _primary_shard_sha256(RECIPIENT_DIR) != EXPECTED_08B_SHA256:
        raise AssertionError("0.8B base shard SHA-256 mismatch")
    if _primary_shard_sha256(DONOR_DIR) != EXPECTED_2B_SHA256:
        raise AssertionError("2B donor shard SHA-256 mismatch")

    parts = _load_isolated_partitions(isolated_dir)
    m3_logs_dir = isolated_dir / "m3_logs"
    full_logs_dir = isolated_dir / "m3_full_logs"
    full_logs_dir.mkdir(parents=True, exist_ok=True)
    Path("runs/manifests").mkdir(parents=True, exist_ok=True)

    arm_modes = dict(FROZEN_ARMS)
    arms_to_run = [a for a in EVAL_ORDER if selected_arms is None or a in selected_arms]

    for arm in arms_to_run:
        if arm not in arm_modes:
            raise ValueError(f"Unknown arm: {arm}")
        m3_summary, gsm_m3_recs, carry_m3_recs = _load_m3_continuity(
            arm, m3_logs_dir, parts["gsm8k_m3"], parts["carry_m3"]
        )
        if _arm_full_complete(arm, full_logs_dir, len(parts["gsm8k_rest"]), len(parts["carry_rest"])) is not None:
            print(f"[{arm}] reusing completed full GSM8K/carry summary", flush=True)
            continue

        arm_mode = arm_modes[arm]
        temp_dir: Path | None = None
        tmp_manifest_ctx: tempfile.TemporaryDirectory[str] | None = None
        patch_meta: dict[str, Any] | None = None
        if arm_mode == "temp":
            tmp_manifest_ctx = tempfile.TemporaryDirectory(prefix="awst_full_manifest_")
            ckpt_dir, patch_rec = _build_temp_arm_isolated(arm, Path(tmp_manifest_ctx.name))
            temp_dir = ckpt_dir
            patch_meta = patch_rec["invariants"]
        else:
            ckpt_dir = PERSISTENT_DIRS[arm]
            if arm not in ("C0_raw", "Qwen3.5-2B"):
                patch_meta = verify_checkpoint_invariants(RECIPIENT_DIR, ckpt_dir)
                _assert_recipient_invariants(arm, patch_meta)

        shard_sha = _primary_shard_sha256(ckpt_dir)
        expected_sha = m3_summary["shard_sha256"]
        if shard_sha != expected_sha:
            if temp_dir is not None and temp_dir.exists():
                shutil.rmtree(temp_dir)
            if tmp_manifest_ctx is not None:
                tmp_manifest_ctx.cleanup()
            raise AssertionError(f"[{arm}] shard SHA-256 mismatch vs M3: {shard_sha} != {expected_sha}")

        model, tokenizer, dev, load_sec = load_model_and_tokenizer(
            ckpt_dir, device=device, dtype_name=dtype_name
        )
        if dev == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

        t_arm = time.perf_counter()
        try:
            carry_rest_sum, carry_rest_recs, peak_carry = _eval_rows_resumable(
                model=model,
                tokenizer=tokenizer,
                device=dev,
                rows=parts["carry_rest"],
                log_path=full_logs_dir / f"m3_full_{arm}_carry_rest.jsonl",
                arm=arm,
                split_label="carry_rest",
                max_new_tokens=1024,
                progress_every=25,
            )
            gsm_rest_sum, gsm_rest_recs, peak_gsm = _eval_rows_resumable(
                model=model,
                tokenizer=tokenizer,
                device=dev,
                rows=parts["gsm8k_rest"],
                log_path=full_logs_dir / f"m3_full_{arm}_gsm8k_rest.jsonl",
                arm=arm,
                split_label="gsm8k_rest",
                max_new_tokens=1024,
                progress_every=50,
            )

            gsm_full_sum, _ = _combine_metrics(gsm_m3_recs, gsm_rest_recs)
            carry_full_sum, _ = _combine_metrics(carry_m3_recs, carry_rest_recs)
            peak_mps_bytes = max(peak_carry, peak_gsm)
            peak_mps_mb = round(peak_mps_bytes / (1024 * 1024), 2) if dev == "mps" else None
            peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)

            summary = {
                "arm": arm,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "checkpoint_path": str(ckpt_dir),
                "shard_sha256": shard_sha,
                "patch_invariants": patch_meta,
                "device": dev,
                "dtype": dtype_name,
                "load_sec": round(load_sec, 3),
                "arm_wall_sec": round(time.perf_counter() - t_arm, 3),
                "peak_mps_allocated_mb_midgen": peak_mps_mb,
                "peak_rss_mb": peak_rss_mb,
                "dataset_sha256": {
                    "gsm8k_test": parts["gsm8k_sha256"],
                    "synthetic_test": parts["synthetic_sha256"],
                },
                "datasets": {
                    "gsm8k_test_m3": {
                        "metrics": compute_eval_metrics(gsm_m3_recs),
                        "total_generated_tokens": m3_summary["datasets"]["gsm8k_test"]["total_generated_tokens"],
                        "tokens_per_sec": m3_summary["datasets"]["gsm8k_test"]["tokens_per_sec"],
                    },
                    "gsm8k_test_rest": gsm_rest_sum,
                    "gsm8k_test_full": gsm_full_sum,
                    "carry_add_sub_m3": {
                        "metrics": compute_eval_metrics(carry_m3_recs),
                    },
                    "carry_add_sub_rest": carry_rest_sum,
                    "carry_add_sub_full": carry_full_sum,
                },
            }
            Path(f"runs/manifests/m3_full_{arm}_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"[{arm}] COMPLETE gsm8k_full={gsm_full_sum['metrics']['pass_at_1']:.4f} "
                f"(rest={gsm_rest_sum['metrics']['pass_at_1']:.4f}) "
                f"carry_full={carry_full_sum['metrics']['pass_at_1']:.4f} "
                f"tok/s={gsm_full_sum['tokens_per_sec']} mps_peak_mb={peak_mps_mb}",
                flush=True,
            )
        finally:
            del model
            gc.collect()
            if dev == "mps" and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            if temp_dir is not None and temp_dir.exists():
                shutil.rmtree(temp_dir)
            if tmp_manifest_ctx is not None:
                tmp_manifest_ctx.cleanup()


def _records_to_outcomes(records: list[dict[str, Any]]) -> dict[str, tuple[bool, str | None]]:
    return {str(r["id"]): (bool(r["correct"]), r.get("subskill")) for r in records}


def run_analyze(isolated_dir: Path, output_path: Path) -> dict[str, Any]:
    """Aggregate n=1,319 GSM8K & n=100 carry results with paired inference, Holm, and power."""
    parts = _load_isolated_partitions(isolated_dir)
    m3_logs_dir = isolated_dir / "m3_logs"
    full_logs_dir = isolated_dir / "m3_full_logs"
    m3_report_path = Path("results/m3_isolated_evaluation.json")
    m3_report = json.loads(m3_report_path.read_text(encoding="utf-8"))

    summaries: dict[str, Any] = {}
    outcomes: dict[str, dict[str, dict[str, tuple[bool, str | None]]]] = {}

    for arm, _ in FROZEN_ARMS:
        summary_p = Path(f"runs/manifests/m3_full_{arm}_summary.json")
        if not summary_p.exists():
            raise FileNotFoundError(f"Missing full summary for {arm}: {summary_p}")
        summaries[arm] = json.loads(summary_p.read_text(encoding="utf-8"))

        _, gsm_m3_recs, carry_m3_recs = _load_m3_continuity(
            arm, m3_logs_dir, parts["gsm8k_m3"], parts["carry_m3"]
        )
        gsm_rest_recs, _, _ = load_completed_jsonl_records(full_logs_dir / f"m3_full_{arm}_gsm8k_rest.jsonl")
        carry_rest_recs, _, _ = load_completed_jsonl_records(full_logs_dir / f"m3_full_{arm}_carry_rest.jsonl")
        if len(gsm_rest_recs) != len(parts["gsm8k_rest"]) or len(carry_rest_recs) != len(parts["carry_rest"]):
            raise AssertionError(f"[{arm}] incomplete rest logs for analysis")

        # Refresh compute_eval_metrics with current by_parse_method across all splits
        summaries[arm]["datasets"]["gsm8k_test_m3"]["metrics"] = compute_eval_metrics(gsm_m3_recs)
        summaries[arm]["datasets"]["gsm8k_test_rest"]["metrics"] = compute_eval_metrics(gsm_rest_recs)
        summaries[arm]["datasets"]["gsm8k_test_full"]["metrics"] = compute_eval_metrics(gsm_m3_recs + gsm_rest_recs)
        summaries[arm]["datasets"]["carry_add_sub_m3"]["metrics"] = compute_eval_metrics(carry_m3_recs)
        summaries[arm]["datasets"]["carry_add_sub_rest"]["metrics"] = compute_eval_metrics(carry_rest_recs)
        summaries[arm]["datasets"]["carry_add_sub_full"]["metrics"] = compute_eval_metrics(carry_m3_recs + carry_rest_recs)

        outcomes[arm] = {
            "gsm8k_test_m3": _records_to_outcomes(gsm_m3_recs),
            "gsm8k_test_rest": _records_to_outcomes(gsm_rest_recs),
            "gsm8k_test_full": _records_to_outcomes(gsm_m3_recs + gsm_rest_recs),
            "carry_add_sub_rest": _records_to_outcomes(carry_rest_recs),
            "carry_add_sub_full": _records_to_outcomes(carry_m3_recs + carry_rest_recs),
        }

    pair_list = (
        [("C0_raw", arm) for arm, _ in FROZEN_ARMS if arm != "C0_raw"]
        + [
            ("C1", "T1"),
            ("C4_weights", "T1"),
            ("C5_T1_rowperm", "T1"),
            ("C1", "T2"),
            ("C4_act", "T2"),
            ("C5_T2_norm_matched", "T2"),
            ("C3", "C4_weights"),
            ("C3", "C4_act"),
            ("C3", "T1"),
            ("C3", "T2"),
        ]
    )

    paired: dict[str, dict[str, Any]] = {}
    endpoints = ("gsm8k_test_full", "gsm8k_test_rest", "carry_add_sub_full", "carry_add_sub_rest")
    for arm_a, arm_b in pair_list:
        key = f"{arm_a}_to_{arm_b}"
        paired[key] = {
            ep: _paired_comparison(outcomes[arm_a][ep], outcomes[arm_b][ep])
            for ep in endpoints
        }

    holm_t1 = {
        ep: holm_bonferroni(
            {
                "T1_vs_C1": paired["C1_to_T1"][ep]["mcnemar_exact_p"],
                "T1_vs_C4_weights": paired["C4_weights_to_T1"][ep]["mcnemar_exact_p"],
            }
        )
        for ep in endpoints
    }
    holm_t2 = {
        ep: holm_bonferroni(
            {
                "T2_vs_C1": paired["C1_to_T2"][ep]["mcnemar_exact_p"],
                "T2_vs_C4_act": paired["C4_act_to_T2"][ep]["mcnemar_exact_p"],
            }
        )
        for ep in endpoints
    }

    # Achieved paired McNemar power for +5.0 pp target
    power_pairs = [
        ("C0_raw_to_T1", "T1 vs C0_raw"),
        ("C1_to_T1", "T1 vs C1"),
        ("C4_weights_to_T1", "T1 vs C4_weights"),
        ("C5_T1_rowperm_to_T1", "T1 vs C5_T1_rowperm"),
        ("C0_raw_to_T2", "T2 vs C0_raw"),
        ("C1_to_T2", "T2 vs C1"),
        ("C4_act_to_T2", "T2 vs C4_act"),
        ("C5_T2_norm_matched_to_T2", "T2 vs C5_T2_norm_matched"),
    ]
    power_analysis: dict[str, Any] = {}
    for key, label in power_pairs:
        c_full = paired[key]["gsm8k_test_full"]
        p_disc = (c_full["improved"] + c_full["regressed"]) / c_full["n"]
        power_analysis[key] = {
            "label": label,
            "observed_discordant_rate_n1319": round(p_disc, 4),
            "power_n200_alpha05": round(connor_mcnemar_power(p_disc, 200, 0.05, 0.05), 4),
            "power_n200_alpha025": round(connor_mcnemar_power(p_disc, 200, 0.05, 0.025), 4),
            "power_n1119_alpha05": round(connor_mcnemar_power(p_disc, 1119, 0.05, 0.05), 4),
            "power_n1119_alpha025": round(connor_mcnemar_power(p_disc, 1119, 0.05, 0.025), 4),
            "power_n1319_alpha05": round(connor_mcnemar_power(p_disc, 1319, 0.05, 0.05), 4),
            "power_n1319_alpha025": round(connor_mcnemar_power(p_disc, 1319, 0.05, 0.025), 4),
        }

    base_tok_s = float(summaries["C0_raw"]["datasets"]["gsm8k_test_full"]["tokens_per_sec"])
    base_mps_mb = float(summaries["C0_raw"]["peak_mps_allocated_mb_midgen"] or 0.0)

    def _criteria_for(track_arm: str, c4_arm: str, c5_arm: str, holm_dict: dict[str, Any]) -> dict[str, Any]:
        gsm_gain_pp = paired[f"C0_raw_to_{track_arm}"]["gsm8k_test_full"]["delta_pp"]
        carry_gain_pp = paired[f"C0_raw_to_{track_arm}"]["carry_add_sub_full"]["delta_pp"]
        adv_c1_pp = paired[f"C1_to_{track_arm}"]["gsm8k_test_full"]["delta_pp"]
        adv_c4_pp = paired[f"{c4_arm}_to_{track_arm}"]["gsm8k_test_full"]["delta_pp"]
        adv_c5_pp = paired[f"{c5_arm}_to_{track_arm}"]["gsm8k_test_full"]["delta_pp"]
        ood_gain_pp = m3_report["paired_comparisons"][f"C0_raw_to_{track_arm}"]["synthetic_ood_test"]["delta_pp"]
        ret_delta_pp = m3_report["paired_comparisons"][f"C0_raw_to_{track_arm}"]["retention_ifeval"]["delta_pp"]
        arm_tok_s = float(summaries[track_arm]["datasets"]["gsm8k_test_full"]["tokens_per_sec"])
        arm_mps_mb = float(summaries[track_arm]["peak_mps_allocated_mb_midgen"] or 0.0)
        speed_ratio = arm_tok_s / max(base_tok_s, 1e-6)
        mem_ratio = arm_mps_mb / max(base_mps_mb, 1e-6)
        inv = summaries[track_arm]["patch_invariants"]
        return {
            "math_gain_ge_5pp_gsm8k_and_pos_carry": gsm_gain_pp >= 5.0 and carry_gain_pp > 0.0,
            "agent_advantage_over_C1_and_C4_holm_sig": (
                adv_c1_pp > 0.0
                and adv_c4_pp > 0.0
                and max(holm_dict["gsm8k_test_full"].values()) < 0.05
            ),
            "donor_dependence_pos_over_C5": (
                adv_c5_pp > 0.0
                and paired[f"{c5_arm}_to_{track_arm}"]["gsm8k_test_full"]["mcnemar_exact_p"] < 0.05
            ),
            "ood_generalization_pos_m3": ood_gain_pp > 0.0,
            "retention_drop_le_3pp_m3": ret_delta_pp >= -3.0,
            "structural_invariants_exact": (inv["total_params"] == 873_438_784 and inv["frozen_tensors_verified"] == 153),
            "device_efficiency_within_10pct": (0.90 <= speed_ratio <= 1.10 and mem_ratio <= 1.10),
            "observed_values": {
                "gsm8k_full_vs_c0_pp": gsm_gain_pp,
                "gsm8k_rest_vs_c0_pp": paired[f"C0_raw_to_{track_arm}"]["gsm8k_test_rest"]["delta_pp"],
                "carry_full_vs_c0_pp": carry_gain_pp,
                "gsm8k_full_vs_c1_pp": adv_c1_pp,
                "gsm8k_full_vs_c4_pp": adv_c4_pp,
                "gsm8k_full_vs_c5_pp": adv_c5_pp,
                "ood_vs_c0_pp_m3": ood_gain_pp,
                "retention_vs_c0_pp_m3": ret_delta_pp,
                "speed_ratio_vs_c0": round(speed_ratio, 4),
                "mps_mem_ratio_vs_c0": round(mem_ratio, 4),
            },
        }

    criteria_check = {
        "T1": _criteria_for("T1", "C4_weights", "C5_T1_rowperm", holm_t1),
        "T2": _criteria_for("T2", "C4_act", "C5_T2_norm_matched", holm_t2),
    }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "milestone": "D013_full_benchmark_confirmatory_evaluation",
        "single_session_limitation_note": "N=1 agent session per AWST track (T1 H002, T2 H003) per D011/D013.",
        "isolated_sampling": {
            "gsm8k_test_full_n": 1319,
            "gsm8k_test_m3_seed": GSM8K_SAMPLE_SEED,
            "gsm8k_test_m3_n": 200,
            "gsm8k_test_rest_unseen_n": 1119,
            "carry_add_sub_full_n": 100,
            "carry_add_sub_m3_n": 50,
            "carry_add_sub_rest_unseen_n": 50,
            "ood_and_retention_reference": "results/m3_isolated_evaluation.json",
        },
        "arms": summaries,
        "paired_comparisons": paired,
        "holm_bonferroni": {"T1": holm_t1, "T2": holm_t2},
        "achieved_mcnemar_power_5pp": power_analysis,
        "preregistered_criteria_check": criteria_check,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    table = {
        arm: {
            "gsm8k_full_1319": summaries[arm]["datasets"]["gsm8k_test_full"]["metrics"]["pass_at_1"],
            "gsm8k_rest_1119": summaries[arm]["datasets"]["gsm8k_test_rest"]["metrics"]["pass_at_1"],
            "gsm8k_m3_200": summaries[arm]["datasets"]["gsm8k_test_m3"]["metrics"]["pass_at_1"],
            "carry_full_100": summaries[arm]["datasets"]["carry_add_sub_full"]["metrics"]["pass_at_1"],
            "carry_rest_50": summaries[arm]["datasets"]["carry_add_sub_rest"]["metrics"]["pass_at_1"],
            "gsm8k_tok_s": summaries[arm]["datasets"]["gsm8k_test_full"]["tokens_per_sec"],
            "peak_mps_mb_midgen": summaries[arm]["peak_mps_allocated_mb_midgen"],
        }
        for arm, _ in FROZEN_ARMS
    }
    print(
        json.dumps(
            {
                "table": table,
                "holm_gsm8k_full": {
                    "T1": holm_t1["gsm8k_test_full"],
                    "T2": holm_t2["gsm8k_test_full"],
                },
                "power": power_analysis,
                "criteria": criteria_check,
            },
            indent=2,
        ),
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("eval", "analyze", "all"), default="all")
    parser.add_argument("--arms", default=None, help="Comma-separated subset of EVAL_ORDER")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--isolated-dir", default=str(DEFAULT_ISOLATED_DIR))
    parser.add_argument("--output", default="results/m3_full_gsm8k_evaluation.json")
    args = parser.parse_args()

    selected = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else None
    iso_dir = Path(args.isolated_dir)

    if args.stage in ("eval", "all"):
        run_eval(iso_dir, device=args.device, dtype_name=args.dtype, selected_arms=selected)
    if args.stage in ("analyze", "all"):
        run_analyze(iso_dir, output_path=Path(args.output))


if __name__ == "__main__":
    main()
