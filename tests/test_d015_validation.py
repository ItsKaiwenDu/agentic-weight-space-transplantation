"""Unit tests for the Stage A D015 blinded validation runner."""

from __future__ import annotations

from pathlib import Path

from src.evaluation.run_d015_validation import (
    ARM_BY_ID,
    ARM_SPECS,
    ROOT,
    build_group_summaries,
    paired_stats,
)


def _make_outcomes(flags_gsm: list[bool], flags_carry: list[bool], flags_mult: list[bool], flags_word: list[bool]) -> dict:
    gsm = {f"g{i}": {"id": f"g{i}", "correct": ok} for i, ok in enumerate(flags_gsm)}
    syn = {}
    for idx, ok in enumerate(flags_carry):
        syn[f"c{idx}"] = {"id": f"c{idx}", "subskill": "carry_add_sub", "correct": ok}
    for idx, ok in enumerate(flags_mult):
        syn[f"m{idx}"] = {"id": f"m{idx}", "subskill": "mult_2x2_3x1", "correct": ok}
    for idx, ok in enumerate(flags_word):
        syn[f"w{idx}"] = {"id": f"w{idx}", "subskill": "word_2step", "correct": ok}
    return {"gsm8k": gsm, "synth": syn}


def test_arm_specs_matrix_and_files_exist() -> None:
    assert len(ARM_SPECS) == 10
    assert len(ARM_BY_ID) == 10
    assert sum(1 for s in ARM_SPECS if s.track == "T1") == 4
    assert sum(1 for s in ARM_SPECS if s.track == "T2") == 4
    assert sum(1 for s in ARM_SPECS if s.track == "C1") == 2
    assert sum(1 for s in ARM_SPECS if s.editor == "GPT-6.3 Astra") == 5
    assert sum(1 for s in ARM_SPECS if s.editor == "Gemini 4 Neon") == 5
    for spec in ARM_SPECS:
        assert (ROOT / spec.script).is_file(), f"Missing script: {spec.script}"
        assert (ROOT / spec.archived_manifest).is_file(), f"Missing manifest: {spec.archived_manifest}"


def test_paired_stats_mcnemar_and_bootstrap() -> None:
    a = {f"id_{i}": {"id": f"id_{i}", "subskill": "carry_add_sub", "correct": i < 4} for i in range(10)}
    b = {f"id_{i}": {"id": f"id_{i}", "subskill": "carry_add_sub", "correct": i < 8} for i in range(10)}
    res1 = paired_stats(a, b, subskill="carry_add_sub", n_boot=2000, seed=42)
    res2 = paired_stats(a, b, subskill="carry_add_sub", n_boot=2000, seed=42)
    assert res1 == res2
    assert res1["n"] == 10
    assert res1["improved_b_over_a"] == 4
    assert res1["regressed_b_vs_a"] == 0
    assert res1["delta_pp"] == 40.0
    assert abs(res1["mcnemar_exact_p"] - 0.125) < 1e-9
    assert res1["bootstrap_95ci_pp"][0] > 0.0


def test_build_group_summaries_keeps_tracks_unpooled() -> None:
    c0 = _make_outcomes([True, False, False, False], [False, False], [True, False], [True, True])
    c4w = _make_outcomes([False, False, False, False], [False, False], [True, False], [True, True])
    c4a = _make_outcomes([True, False, False, False], [False, False], [False, False], [True, True])

    t1_better = _make_outcomes([True, True, False, False], [True, False], [True, False], [True, True])
    t1_base = _make_outcomes([True, False, False, False], [False, False], [True, False], [True, True])
    t2_same = _make_outcomes([True, False, False, False], [False, False], [True, False], [True, True])

    arm_logs = {
        "H008_T1": t1_better,
        "H009_T1": t1_base,
        "N001_T1": t1_better,
        "N002_T1": t1_base,
        "H008_C1": t1_base,
        "N001_C1": t1_base,
        "H010_T2": t2_same,
        "H011_T2": t2_same,
        "N003_T2": t2_same,
        "N004_T2": t2_same,
    }
    baselines = {"C0_raw": c0, "C4_weights": c4w, "C4_act": c4a}
    summary = build_group_summaries(arm_logs, baselines, n_boot=500, seed=42)
    assert set(summary.keys()) == {
        "T1_all",
        "T1_astra63",
        "T1_neon",
        "T2_all",
        "T2_astra63",
        "T2_neon",
        "C1_all",
        "between_editor_astra63_vs_neon",
    }
    assert summary["T1_all"]["endpoints"]["gsm8k_val"]["mean_delta_vs_C0_raw_pp"] == 12.5
    assert summary["T2_all"]["endpoints"]["gsm8k_val"]["mean_delta_vs_C0_raw_pp"] == 0.0
    assert summary["between_editor_astra63_vs_neon"]["T1"]["gsm8k_val"]["astra63_minus_neon_pp"] == 0.0


def test_validation_runner_has_no_isolated_test_path() -> None:
    src = Path(ROOT / "src" / "evaluation" / "run_d015_validation.py").read_text(encoding="utf-8")
    assert "awst_isolated_eval" not in src
