"""Unit tests for Stage 2 validation baseline gap-check runner."""

from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.run_stage2_gap_check import (
    TASK_ORDER,
    build_paired_gaps,
    compute_paired_gap,
    is_task_log_complete,
    load_task_rows,
    log_path_for,
    normalize_model_key,
    run_gap_check,
    summarize_task_records,
)


def test_normalize_model_key() -> None:
    assert normalize_model_key("0.8B") == "0.8b"
    assert normalize_model_key("2b") == "2b"
    assert normalize_model_key("Qwen3.5-9B") == "9b"
    assert normalize_model_key("qwen3.5_0.8b") == "0.8b"


def test_load_all_five_validation_subsets() -> None:
    for task in TASK_ORDER:
        rows = load_task_rows(task, n_items=30)
        assert len(rows) == 30
        ids = [r["id"] for r in rows]
        assert len(set(ids)) == 30
        if task == "carry_hard_val":
            assert all(r["subskill"] == "carry_hard" for r in rows)
        elif task == "mult_hard_val":
            assert all(r["subskill"] == "mult_hard" for r in rows)
        elif task == "word_hard_val":
            assert all(r["subskill"] == "word_hard" for r in rows)


def test_compute_paired_gap_exact_mcnemar() -> None:
    # 4 items: donor improves 3, recipient improves 0 -> p = 2 * 0.5^3 = 0.25
    rec = [
        {"id": "a", "correct": True},
        {"id": "b", "correct": False},
        {"id": "c", "correct": False},
        {"id": "d", "correct": False},
    ]
    don = [
        {"id": "a", "correct": True},
        {"id": "b", "correct": True},
        {"id": "c", "correct": True},
        {"id": "d", "correct": True},
    ]
    res = compute_paired_gap(rec, don, n_boot=500, seed=42)
    assert res["n"] == 4
    assert res["gap_pp"] == 75.0
    assert res["donor_only_correct"] == 3
    assert res["recipient_only_correct"] == 0
    assert res["both_correct"] == 1
    assert abs(res["mcnemar_exact_p"] - 0.25) < 1e-9


def test_resume_skips_completed_logs_without_loading_models(tmp_path: Path) -> None:
    """Pre-populate completed logs for 0.8b, 2b, 9b and verify --resume aggregates without loading models."""
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True)
    out_json = tmp_path / "gap_report.json"

    n = 4
    tasks = ["gsm8k_val", "math_val"]
    task_rows = {t: load_task_rows(t, n_items=n) for t in tasks}

    # Correct patterns: 0.8b gets 1/4, 2b gets 2/4, 9b gets 4/4; truncation 0% so 2048 diag does not trigger
    correct_counts = {"0.8b": 1, "2b": 2, "9b": 4}
    gpu_mb = {"0.8b": 1900.0, "2b": 4700.0, "9b": 18200.0}

    for mk in ("0.8b", "2b", "9b"):
        for t in tasks:
            lp = log_path_for(log_dir, mk, t)
            with lp.open("w", encoding="utf-8") as f:
                for i, row in enumerate(task_rows[t]):
                    ok = i < correct_counts[mk]
                    rec = {
                        "id": row["id"],
                        "task": t,
                        "subskill": row.get("subskill"),
                        "gold_answer": str(row["answer"]),
                        "pred_answer": str(row["answer"]) if ok else "0",
                        "parse_method": "boxed",
                        "parse_valid": True,
                        "correct": ok,
                        "truncated": False,
                        "repetition_loop": False,
                        "input_tokens": 50,
                        "generated_tokens": 200,
                        "latency_sec": 4.0,
                        "gpu_allocated_mb": gpu_mb[mk],
                        "device": "mps",
                        "max_new_tokens": 1024,
                        "response_text": "dummy",
                    }
                    f.write(json.dumps(rec) + "\n")
            assert is_task_log_complete(lp, [str(r["id"]) for r in task_rows[t]])

    report = run_gap_check(
        models=["0.8b", "2b", "9b"],
        tasks=tasks,
        n_per_task=n,
        max_new_tokens=1024,
        device="mps",
        resume=True,
        log_dir=log_dir,
        output_json=out_json,
        auto_math_2048=True,
    )

    assert out_json.exists()
    assert report["results"]["0.8b"]["gsm8k_val"]["pass_at_1"] == 0.25
    assert report["results"]["2b"]["gsm8k_val"]["pass_at_1"] == 0.50
    assert report["results"]["9b"]["gsm8k_val"]["pass_at_1"] == 1.00
    assert report["results"]["9b"]["gsm8k_val"]["tokens_per_sec"] == 50.0
    assert report["results"]["9b"]["gsm8k_val"]["peak_mps_allocated_mb"] == 18200.0
    assert report["paired_gaps"]["9b_minus_0.8b"]["gsm8k_val"]["gap_pp"] == 75.0
    assert report["paired_gaps"]["9b_minus_2b"]["gsm8k_val"]["gap_pp"] == 50.0
    assert report["paired_gaps"]["2b_minus_0.8b"]["gsm8k_val"]["gap_pp"] == 25.0
    assert report["math_val_2048_diagnostic"]["triggered"] is False
