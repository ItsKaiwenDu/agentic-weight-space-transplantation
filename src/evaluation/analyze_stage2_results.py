"""Stage 2 statistical analyzer for blinded validation & isolated confirmatory evaluations (D017).

Produces:
  - ``results/stage2_blinded_validation.json`` (``--phase validation``)
  - ``results/stage2_isolated_confirmatory.json`` (``--phase confirmatory``)

Invariants enforced:
  - Strictly separates Stage 2A (``9b_to_08b``) and Stage 2B (``9b_to_2b``).
  - Strictly separates Track ``T1`` (weights-only) and Track ``T2`` (activation-assisted):
    NEVER pools ``T1`` and ``T2`` sessions.
  - Strictly separates matched recipient hardware (RTX 3070 CUDA ``bfloat16``) from the
    unmodified ``Qwen3.5-9B`` upper-bound reference (Apple M4 Max MPS ``bfloat16``), with
    an explicit ``hardware_parity`` block cross-referenced to ``results/stage2_cuda_parity_check.json``.
  - Enforces ``assert_no_isolated_text`` before writing any JSON output.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.retention import holm_bonferroni
from src.evaluation.run_d015_confirmatory import hierarchical_bootstrap_contrast
from src.evaluation.run_full_gsm8k_eval import connor_mcnemar_power
from src.evaluation.run_stage2_cuda_eval import (
    C5_SEEDS,
    PAIR_BASE_SPECS,
    assert_no_isolated_text,
    atomic_write_json,
)

# Canonical arm layout per Stage 2 transfer pair
PAIR_ARM_STRUCTURE: dict[str, dict[str, Any]] = {
    "9b_to_08b": {
        "prefix": "9b_08b",
        "c0_raw": "9b_08b_C0_raw",
        "c3": "9b_08b_C3",
        "c4_weights": "9b_08b_C4_weights",
        "c4_act": "9b_08b_C4_act",
        "c1_arms": ("9b_08b_N006_C1", "9b_08b_H015_C1"),
        "t1_arms": ("9b_08b_N006_T1", "9b_08b_H015_T1"),
        "t2_arms": ("9b_08b_N005_T2", "9b_08b_H014_T2"),
        "editor_arms": {
            "T1": {"astra63": "9b_08b_H015_T1", "neon": "9b_08b_N006_T1"},
            "T2": {"astra63": "9b_08b_H014_T2", "neon": "9b_08b_N005_T2"},
            "C1": {"astra63": "9b_08b_H015_C1", "neon": "9b_08b_N006_C1"},
        },
        "arm_c1_match": {
            "9b_08b_N006_T1": "9b_08b_N006_C1",
            "9b_08b_H015_T1": "9b_08b_H015_C1",
            "9b_08b_N005_T2": "9b_08b_N006_C1",
            "9b_08b_H014_T2": "9b_08b_H015_C1",
        },
        "arm_c4_match": {
            "9b_08b_N006_T1": "9b_08b_C4_weights",
            "9b_08b_H015_T1": "9b_08b_C4_weights",
            "9b_08b_N005_T2": "9b_08b_C4_act",
            "9b_08b_H014_T2": "9b_08b_C4_act",
            "9b_08b_N006_C1": "9b_08b_C4_weights",
            "9b_08b_H015_C1": "9b_08b_C4_weights",
        },
    },
    "9b_to_2b": {
        "prefix": "9b_2b",
        "c0_raw": "9b_2b_C0_raw",
        "c3": "9b_2b_C3",
        "c4_weights": "9b_2b_C4_weights",
        "c4_act": "9b_2b_C4_act",
        "c1_arms": ("9b_2b_N008_C1", "9b_2b_H017_C1"),
        "t1_arms": ("9b_2b_N008_T1", "9b_2b_H017_T1"),
        "t2_arms": ("9b_2b_N007_T2", "9b_2b_H016_T2"),
        "editor_arms": {
            "T1": {"astra63": "9b_2b_H017_T1", "neon": "9b_2b_N008_T1"},
            "T2": {"astra63": "9b_2b_H016_T2", "neon": "9b_2b_N007_T2"},
            "C1": {"astra63": "9b_2b_H017_C1", "neon": "9b_2b_N008_C1"},
        },
        "arm_c1_match": {
            "9b_2b_N008_T1": "9b_2b_N008_C1",
            "9b_2b_H017_T1": "9b_2b_H017_C1",
            "9b_2b_N007_T2": "9b_2b_N008_C1",
            "9b_2b_H016_T2": "9b_2b_H017_C1",
        },
        "arm_c4_match": {
            "9b_2b_N008_T1": "9b_2b_C4_weights",
            "9b_2b_H017_T1": "9b_2b_C4_weights",
            "9b_2b_N007_T2": "9b_2b_C4_act",
            "9b_2b_H016_T2": "9b_2b_C4_act",
            "9b_2b_N008_C1": "9b_2b_C4_weights",
            "9b_2b_H017_C1": "9b_2b_C4_weights",
        },
    },
}

VALIDATION_ENDPOINTS: tuple[tuple[str, str, str | None], ...] = (
    ("gsm8k_val", "gsm8k_val", None),
    ("carry_add_sub_val", "carry_add_sub_val", None),
    ("synthetic_hard_val", "synthetic_hard_val", None),
    ("carry_hard_val", "synthetic_hard_val", "carry_hard"),
    ("mult_hard_val", "synthetic_hard_val", "mult_hard"),
    ("word_hard_val", "synthetic_hard_val", "word_hard"),
    ("math_val", "math_val", None),
)

CONFIRMATORY_ENDPOINTS: tuple[tuple[str, str, str | None], ...] = (
    ("gsm8k_test", "gsm8k_test", None),
    ("carry_add_sub_test", "carry_add_sub_test", None),
    ("synthetic_hard_test", "synthetic_hard_test", None),
    ("carry_hard_test", "synthetic_hard_test", "carry_hard"),
    ("mult_hard_test", "synthetic_hard_test", "mult_hard"),
    ("word_hard_test", "synthetic_hard_test", "word_hard"),
    ("ood_hard_test", "ood_hard_test", None),
    ("math500_test", "math500_test", None),
    ("ret_ifeval", "ret_ifeval", None),
)

# Maps C5 task name -> corresponding full confirmatory endpoint name on the main arm
C5_TO_MAIN_ENDPOINT: dict[str, str] = {
    "gsm8k_test_m3": "gsm8k_test",
    "carry_hard_test": "carry_hard_test",
    "math500_test_100": "math500_test",
}


def load_arm_payloads(input_dir: Path, extra_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load all arm result JSONs from ``<dir>/arms/*.json`` (and optional extra directory)."""
    loaded: dict[str, dict[str, Any]] = {}
    search_dirs = [input_dir]
    if extra_dir is not None and extra_dir.resolve() != input_dir.resolve():
        search_dirs.append(extra_dir)

    for root in search_dirs:
        arms_dir = root / "arms"
        if not arms_dir.exists():
            continue
        for fp in sorted(arms_dir.glob("*.json")):
            data = json.loads(fp.read_text(encoding="utf-8"))
            arm_id = str(data["arm_id"])
            loaded[arm_id] = data
    return loaded


def extract_endpoint_outcomes(
    arm_data: dict[str, Any],
    task_name: str,
    subtask_filter: str | None = None,
) -> dict[str, bool]:
    """Return ``{item_id: correct}`` for a task (optionally filtered to a single subtask)."""
    tasks = arm_data.get("tasks", {})
    if task_name not in tasks:
        return {}
    items = tasks[task_name].get("items", [])
    out: dict[str, bool] = {}
    for item in items:
        if subtask_filter is not None and item.get("subtask") != subtask_filter:
            continue
        out[str(item["item_id"])] = bool(item["correct"])
    return out


def paired_mcnemar_bootstrap(
    outcomes_a: dict[str, bool],
    outcomes_b: dict[str, bool],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact two-sided paired McNemar test + 10,000-resample paired bootstrap 95% CI (B - A)."""
    common_ids = sorted(set(outcomes_a.keys()) & set(outcomes_b.keys()))
    n = len(common_ids)
    if n == 0:
        raise ValueError("No overlapping item IDs between comparator A and arm B")

    a = np.array([1 if outcomes_a[i] else 0 for i in common_ids], dtype=np.int64)
    b = np.array([1 if outcomes_b[i] else 0 for i in common_ids], dtype=np.int64)

    improved = int(np.sum((a == 0) & (b == 1)))
    regressed = int(np.sum((a == 1) & (b == 0)))
    both_correct = int(np.sum((a == 1) & (b == 1)))
    both_incorrect = int(np.sum((a == 0) & (b == 0)))
    discordant = improved + regressed
    p_val = float(binomtest(min(improved, regressed), discordant, 0.5).pvalue) if discordant > 0 else 1.0

    diff = (b - a).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diff[idx].mean(axis=1) * 100.0
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])

    return {
        "n": n,
        "acc_a": round(float(a.mean()), 6),
        "acc_b": round(float(b.mean()), 6),
        "delta_pp": round(float(diff.mean() * 100.0), 2),
        "bootstrap_95ci_pp": [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        "improved": improved,
        "regressed": regressed,
        "both_correct": both_correct,
        "both_incorrect": both_incorrect,
        "discordant": discordant,
        "mcnemar_exact_p": p_val,
    }


def _outcomes_matrix(outcomes_list: list[dict[str, bool]], ordered_ids: list[str]) -> np.ndarray:
    return np.asarray(
        [[1.0 if oc[iid] else 0.0 for iid in ordered_ids] for oc in outcomes_list],
        dtype=np.float64,
    )


def summarize_arm_metrics(arm_data: dict[str, Any], phase: str) -> dict[str, Any]:
    """Build compact per-arm summary metrics across all evaluated tasks (zero text strings)."""
    tasks = arm_data.get("tasks", {})
    endpoints_summary: dict[str, Any] = {}
    ep_defs = VALIDATION_ENDPOINTS if phase == "validation" else CONFIRMATORY_ENDPOINTS

    for ep_name, task_name, subtask_filter in ep_defs:
        if task_name not in tasks:
            continue
        t_data = tasks[task_name]
        if subtask_filter is None:
            m = t_data.get("metrics", {})
            endpoints_summary[ep_name] = {
                "n": int(t_data.get("n_items", m.get("n", 0))),
                "pass_at_1": round(float(m.get("pass_at_1", m.get("pass_rate", 0.0))), 6),
                "correct_count": int(m.get("correct_count", m.get("passed_count", 0))),
                "truncation_rate": round(float(m.get("truncation_rate", 0.0)), 6),
                "repetition_loop_rate": round(float(m.get("repetition_loop_rate", 0.0)), 6),
                "avg_output_tokens": round(float(m.get("avg_output_tokens", 0.0)), 2),
                "tokens_per_sec": t_data.get("tokens_per_sec"),
                "peak_gpu_allocated_mb": t_data.get("peak_gpu_allocated_mb"),
                "eval_sec": t_data.get("eval_sec"),
            }
        else:
            items = [it for it in t_data.get("items", []) if it.get("subtask") == subtask_filter]
            if not items:
                continue
            n = len(items)
            c = sum(1 for it in items if it["correct"])
            tr = sum(1 for it in items if it.get("truncated"))
            lp = sum(1 for it in items if it.get("looped"))
            tok = sum(int(it.get("gen_tokens", 0)) for it in items)
            endpoints_summary[ep_name] = {
                "n": n,
                "pass_at_1": round(c / n, 6),
                "correct_count": c,
                "truncation_rate": round(tr / n, 6),
                "repetition_loop_rate": round(lp / n, 6),
                "avg_output_tokens": round(tok / n, 2),
            }

    prose_ppl = None
    if "prose_ppl" in tasks:
        prose_ppl = tasks["prose_ppl"].get("metrics")

    ret_ifeval = None
    if "ret_ifeval" in tasks:
        ret_ifeval = tasks["ret_ifeval"].get("metrics")

    rv = arm_data.get("replay_verification", {})
    return {
        "arm_id": arm_data["arm_id"],
        "pair": arm_data["pair"],
        "kind": arm_data["kind"],
        "track": arm_data["track"],
        "editor": arm_data["editor"],
        "session": arm_data["session"],
        "device": arm_data.get("device"),
        "dtype": arm_data.get("dtype"),
        "checkpoint_sha256": arm_data.get("checkpoint_sha256"),
        "total_params": rv.get("total_params"),
        "frozen_vision_tensors_verified": rv.get("frozen_vision_tensors_verified"),
        "changed_params": rv.get("changed_params"),
        "overall_relative_frobenius_norm": rv.get("overall_relative_frobenius_norm"),
        "overall_tokens_per_sec": arm_data.get("overall_tokens_per_sec"),
        "peak_gpu_allocated_mb": arm_data.get("peak_gpu_allocated_mb"),
        "arm_wall_sec": arm_data.get("arm_wall_sec"),
        "endpoints": endpoints_summary,
        "retention_ifeval": ret_ifeval,
        "prose_perplexity": prose_ppl,
    }


def analyze_pair(
    *,
    pair: str,
    phase: str,
    all_arms: dict[str, dict[str, Any]],
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run complete within-pair statistical analysis without pooling tracks or mixing pairs."""
    cfg = PAIR_ARM_STRUCTURE[pair]
    pair_spec = PAIR_BASE_SPECS[pair]
    ep_defs = VALIDATION_ENDPOINTS if phase == "validation" else CONFIRMATORY_ENDPOINTS

    main_ids: list[str] = [
        cfg["c0_raw"],
        cfg["c3"],
        cfg["c4_weights"],
        cfg["c4_act"],
        *cfg["c1_arms"],
        *cfg["t1_arms"],
        *cfg["t2_arms"],
    ]
    present_main = [a for a in main_ids if a in all_arms]
    if cfg["c0_raw"] not in all_arms:
        raise FileNotFoundError(f"Missing baseline arm {cfg['c0_raw']} for pair {pair}")

    # Collect per-arm summaries and per-endpoint item outcomes
    arms_summary: dict[str, Any] = {}
    arm_outcomes: dict[str, dict[str, dict[str, bool]]] = {}
    available_endpoints: list[str] = []

    for arm_id in present_main:
        arm_data = all_arms[arm_id]
        arms_summary[arm_id] = summarize_arm_metrics(arm_data, phase=phase)
        arm_outcomes[arm_id] = {}
        for ep_name, task_name, subtask_filter in ep_defs:
            oc = extract_endpoint_outcomes(arm_data, task_name, subtask_filter)
            if oc:
                arm_outcomes[arm_id][ep_name] = oc

    # Determine endpoints present on C0_raw
    c0_id = cfg["c0_raw"]
    for ep_name, _, _ in ep_defs:
        if ep_name in arm_outcomes[c0_id]:
            available_endpoints.append(ep_name)

    # Efficiency ratios vs C0_raw
    c0_tok_s = float(arms_summary[c0_id].get("overall_tokens_per_sec") or 0.0)
    c0_vram_mb = float(arms_summary[c0_id].get("peak_gpu_allocated_mb") or 0.0)
    for arm_id in present_main:
        tok_s = float(arms_summary[arm_id].get("overall_tokens_per_sec") or 0.0)
        vram_mb = float(arms_summary[arm_id].get("peak_gpu_allocated_mb") or 0.0)
        arms_summary[arm_id]["efficiency_vs_C0_raw"] = {
            "speed_ratio": round(tok_s / c0_tok_s, 4) if c0_tok_s > 0 and tok_s > 0 else None,
            "vram_ratio": round(vram_mb / c0_vram_mb, 4) if c0_vram_mb > 0 and vram_mb > 0 else None,
        }

    # 1. Paired exact McNemar comparisons (per arm vs C0_raw, C3, track-matched C4, and C1)
    paired_comparisons: dict[str, dict[str, Any]] = {}
    awst_arms = list(cfg["t1_arms"]) + list(cfg["t2_arms"])
    c1_arms = list(cfg["c1_arms"])

    def _add_pair_contrast(ref_id: str, tgt_id: str) -> None:
        if ref_id not in arm_outcomes or tgt_id not in arm_outcomes:
            return
        key = f"{ref_id}_to_{tgt_id}"
        if key in paired_comparisons:
            return
        ep_map: dict[str, Any] = {}
        for ep in available_endpoints:
            if ep in arm_outcomes[ref_id] and ep in arm_outcomes[tgt_id]:
                ep_map[ep] = paired_mcnemar_bootstrap(
                    arm_outcomes[ref_id][ep],
                    arm_outcomes[tgt_id][ep],
                    n_boot=n_boot,
                    seed=seed,
                )
        if ep_map:
            paired_comparisons[key] = ep_map

    for arm_id in present_main:
        if arm_id != c0_id:
            _add_pair_contrast(c0_id, arm_id)
    for arm_id in awst_arms + c1_arms:
        if arm_id not in arm_outcomes:
            continue
        _add_pair_contrast(cfg["c3"], arm_id)
        c4_ref = cfg["arm_c4_match"][arm_id]
        _add_pair_contrast(c4_ref, arm_id)
    for arm_id in awst_arms:
        if arm_id not in arm_outcomes:
            continue
        for c1_id in c1_arms:
            _add_pair_contrast(c1_id, arm_id)

    # Per-arm Holm-Bonferroni family across {vs_editor_matched_C1, vs_track_matched_C4}
    holm_per_arm: dict[str, dict[str, dict[str, float]]] = {}
    for arm_id in awst_arms:
        if arm_id not in arm_outcomes:
            continue
        c1_ref = cfg["arm_c1_match"][arm_id]
        c4_ref = cfg["arm_c4_match"][arm_id]
        k_c1 = f"{c1_ref}_to_{arm_id}"
        k_c4 = f"{c4_ref}_to_{arm_id}"
        if k_c1 in paired_comparisons and k_c4 in paired_comparisons:
            holm_per_arm[arm_id] = {}
            for ep in available_endpoints:
                if ep in paired_comparisons[k_c1] and ep in paired_comparisons[k_c4]:
                    holm_per_arm[arm_id][ep] = holm_bonferroni(
                        {
                            f"vs_{c1_ref}": paired_comparisons[k_c1][ep]["mcnemar_exact_p"],
                            f"vs_{c4_ref}": paired_comparisons[k_c4][ep]["mcnemar_exact_p"],
                        }
                    )

    # 2. 3-seed C5 scrambled-donor control analysis (confirmatory)
    c5_controls: dict[str, Any] = {}
    c5_mean_mats: dict[str, dict[str, tuple[list[str], np.ndarray]]] = {}
    if phase == "confirmatory":
        for parent_id in awst_arms:
            if parent_id not in arm_outcomes:
                continue
            seed_ids = [(s, f"{parent_id}_C5_s{s}") for s in C5_SEEDS if f"{parent_id}_C5_s{s}" in all_arms]
            if not seed_ids:
                continue
            seed_summaries: dict[str, Any] = {}
            per_ep_seed_vecs: dict[str, list[np.ndarray]] = {}
            per_ep_ordered_ids: dict[str, list[str]] = {}

            for s_val, c5_id in seed_ids:
                c5_data = all_arms[c5_id]
                seed_entry: dict[str, Any] = {
                    "c5_arm_id": c5_id,
                    "checkpoint_sha256": c5_data.get("checkpoint_sha256"),
                    "tasks": {},
                    "vs_main_arm": {},
                }
                for c5_task, main_ep in C5_TO_MAIN_ENDPOINT.items():
                    c5_oc = extract_endpoint_outcomes(c5_data, c5_task, None)
                    main_oc = arm_outcomes[parent_id].get(main_ep, {})
                    if not c5_oc or not main_oc:
                        continue
                    common_ids = sorted(set(c5_oc.keys()) & set(main_oc.keys()))
                    if not common_ids:
                        continue
                    t_meta = c5_data["tasks"][c5_task]
                    t_m = t_meta.get("metrics", {})
                    seed_entry["tasks"][c5_task] = {
                        "n": len(common_ids),
                        "pass_at_1": round(sum(1 for i in common_ids if c5_oc[i]) / len(common_ids), 6),
                        "truncation_rate": round(float(t_m.get("truncation_rate", 0.0)), 6),
                        "repetition_loop_rate": round(float(t_m.get("repetition_loop_rate", 0.0)), 6),
                    }
                    seed_entry["vs_main_arm"][c5_task] = paired_mcnemar_bootstrap(
                        c5_oc, main_oc, n_boot=n_boot, seed=seed
                    )
                    if c5_task not in per_ep_ordered_ids:
                        per_ep_ordered_ids[c5_task] = common_ids
                    per_ep_seed_vecs.setdefault(c5_task, []).append(
                        np.array([1.0 if c5_oc[i] else 0.0 for i in per_ep_ordered_ids[c5_task]], dtype=np.float64)
                    )
                seed_summaries[str(s_val)] = seed_entry

            c5_mean_summary: dict[str, Any] = {}
            arm_minus_c5: dict[str, Any] = {}
            c5_mean_mats[parent_id] = {}
            for c5_task, vecs in per_ep_seed_vecs.items():
                ordered_ids = per_ep_ordered_ids[c5_task]
                main_ep = C5_TO_MAIN_ENDPOINT[c5_task]
                c5_mean_row = np.mean(np.stack(vecs, axis=0), axis=0, keepdims=True)
                main_row = _outcomes_matrix([arm_outcomes[parent_id][main_ep]], ordered_ids)
                c5_mean_mats[parent_id][c5_task] = (ordered_ids, c5_mean_row[0])
                c5_mean_summary[c5_task] = {
                    "n_seeds": len(vecs),
                    "n_items": len(ordered_ids),
                    "seed_mean_pass_at_1": round(float(c5_mean_row.mean()), 6),
                    "seed_std_pass_at_1": round(
                        float(np.std([v.mean() for v in vecs], ddof=1)) if len(vecs) > 1 else 0.0,
                        6,
                    ),
                }
                arm_minus_c5[c5_task] = hierarchical_bootstrap_contrast(
                    c5_mean_row, main_row, n_boot=n_boot, seed=seed
                )

            c5_controls[parent_id] = {
                "seeds": seed_summaries,
                "seed_mean": c5_mean_summary,
                "arm_minus_c5_mean": arm_minus_c5,
            }

    # 3. Strictly unpooled track summaries (T1_all N=2, T2_all N=2, C1_all N=2)
    track_groups: tuple[tuple[str, tuple[str, ...], str], ...] = (
        ("T1_all", cfg["t1_arms"], cfg["c4_weights"]),
        ("T2_all", cfg["t2_arms"], cfg["c4_act"]),
        ("C1_all", cfg["c1_arms"], cfg["c4_weights"]),
    )
    present_c1 = [m for m in cfg["c1_arms"] if m in arm_outcomes]
    track_summaries: dict[str, Any] = {}

    for gname, members, c4_id in track_groups:
        present = [m for m in members if m in arm_outcomes]
        if len(present) != len(members):
            continue
        ep_out: dict[str, Any] = {}
        for ep in available_endpoints:
            if not all(ep in arm_outcomes[m] for m in present):
                continue
            ids = sorted(set(arm_outcomes[c0_id][ep].keys()))
            for m in present:
                ids = sorted(set(ids) & set(arm_outcomes[m][ep].keys()))
            if not ids:
                continue

            mat_b = _outcomes_matrix([arm_outcomes[m][ep] for m in present], ids)
            mat_c0 = _outcomes_matrix([arm_outcomes[c0_id][ep]], ids)
            ep_entry: dict[str, Any] = {
                "n_items": len(ids),
                "session_accs": {m: round(float(mat_b[i].mean()), 6) for i, m in enumerate(present)},
                "mean_pass_at_1": round(float(mat_b.mean()), 6),
                "std_pass_at_1": round(float(mat_b.mean(axis=1).std(ddof=1)) if len(present) > 1 else 0.0, 6),
                "vs_C0_raw": hierarchical_bootstrap_contrast(mat_c0, mat_b, n_boot=n_boot, seed=seed),
            }
            if cfg["c3"] in arm_outcomes and ep in arm_outcomes[cfg["c3"]]:
                mat_c3 = _outcomes_matrix([arm_outcomes[cfg["c3"]][ep]], ids)
                ep_entry["vs_C3"] = hierarchical_bootstrap_contrast(mat_c3, mat_b, n_boot=n_boot, seed=seed)
            if c4_id in arm_outcomes and ep in arm_outcomes[c4_id]:
                mat_c4 = _outcomes_matrix([arm_outcomes[c4_id][ep]], ids)
                c4_short = "C4_act" if c4_id.endswith("C4_act") else "C4_weights"
                ep_entry[f"vs_{c4_short}"] = hierarchical_bootstrap_contrast(
                    mat_c4, mat_b, n_boot=n_boot, seed=seed
                )
            if gname != "C1_all" and len(present_c1) == len(cfg["c1_arms"]):
                if all(ep in arm_outcomes[m] for m in present_c1):
                    mat_c1 = _outcomes_matrix([arm_outcomes[m][ep] for m in present_c1], ids)
                    ep_entry["vs_C1_all"] = hierarchical_bootstrap_contrast(
                        mat_c1, mat_b, n_boot=n_boot, seed=seed
                    )
            ep_out[ep] = ep_entry

        # Add track-level paired C5 comparisons on C5 endpoints (gsm8k_test_m3, carry_hard_test, math500_test_100)
        c5_track_contrasts: dict[str, Any] = {}
        if gname in ("T1_all", "T2_all") and all(m in c5_mean_mats for m in present):
            for c5_task, main_ep in C5_TO_MAIN_ENDPOINT.items():
                if not all(c5_task in c5_mean_mats[m] for m in present):
                    continue
                common_ids = sorted(
                    set.intersection(*(set(c5_mean_mats[m][c5_task][0]) for m in present))
                )
                if not common_ids:
                    continue
                c5_rows: list[np.ndarray] = []
                for m in present:
                    id_list, vals = c5_mean_mats[m][c5_task]
                    pos = {iid: idx for idx, iid in enumerate(id_list)}
                    c5_rows.append(np.array([vals[pos[iid]] for iid in common_ids], dtype=np.float64))
                mat_c5 = np.stack(c5_rows, axis=0)
                mat_main = _outcomes_matrix([arm_outcomes[m][main_ep] for m in present], common_ids)
                c5_track_contrasts[c5_task] = hierarchical_bootstrap_contrast(
                    mat_c5, mat_main, n_boot=n_boot, seed=seed, paired_sessions=True
                )

        ppls = [
            float(arms_summary[m]["prose_perplexity"]["perplexity"])
            for m in present
            if arms_summary[m].get("prose_perplexity") is not None
        ]
        track_summaries[gname] = {
            "track_pool_policy": "strictly_unpooled",
            "session_arms": list(present),
            "n_sessions": len(present),
            "c4_comparator": c4_id,
            "prose_perplexity_mean": round(float(np.mean(ppls)), 4) if ppls else None,
            "prose_perplexity_range": [round(float(min(ppls)), 4), round(float(max(ppls)), 4)] if ppls else None,
            "endpoints": ep_out,
            "vs_paired_C5_mean": c5_track_contrasts,
        }

    # Per-track Holm-Bonferroni family across {vs_C1_all_hier, vs_C4_track_matched_hier}
    holm_by_track: dict[str, dict[str, dict[str, float]]] = {}
    for tr_key, c4_short in (("T1_all", "C4_weights"), ("T2_all", "C4_act")):
        if tr_key not in track_summaries:
            continue
        holm_by_track[tr_key] = {}
        for ep, ep_data in track_summaries[tr_key]["endpoints"].items():
            if "vs_C1_all" in ep_data and f"vs_{c4_short}" in ep_data:
                holm_by_track[tr_key][ep] = holm_bonferroni(
                    {
                        "vs_C1_all_hier": ep_data["vs_C1_all"]["hierarchical_boot_two_sided_p"],
                        f"vs_{c4_short}_hier": ep_data[f"vs_{c4_short}"]["hierarchical_boot_two_sided_p"],
                    }
                )

    # 4. Between-editor contrasts (GPT-6.3 Astra - Gemini 4 Neon) per track (T1, T2, C1)
    editor_contrasts: dict[str, Any] = {}
    for tr_label in ("T1", "T2", "C1"):
        astra_id = cfg["editor_arms"][tr_label]["astra63"]
        neon_id = cfg["editor_arms"][tr_label]["neon"]
        if astra_id not in arm_outcomes or neon_id not in arm_outcomes:
            continue
        tr_eps: dict[str, Any] = {}
        for ep in available_endpoints:
            if ep in arm_outcomes[astra_id] and ep in arm_outcomes[neon_id]:
                tr_eps[ep] = paired_mcnemar_bootstrap(
                    arm_outcomes[neon_id][ep],
                    arm_outcomes[astra_id][ep],
                    n_boot=n_boot,
                    seed=seed,
                )
        entry: dict[str, Any] = {
            "astra63_arm": astra_id,
            "neon_arm": neon_id,
            "endpoints": tr_eps,
        }
        a_ppl = arms_summary[astra_id].get("prose_perplexity")
        n_ppl = arms_summary[neon_id].get("prose_perplexity")
        if a_ppl is not None and n_ppl is not None:
            entry["prose_perplexity"] = {
                "astra63": float(a_ppl["perplexity"]),
                "neon": float(n_ppl["perplexity"]),
                "astra63_minus_neon": round(float(a_ppl["perplexity"]) - float(n_ppl["perplexity"]), 4),
            }
        editor_contrasts[tr_label] = entry

    # 5. Achieved Connor (1987) statistical power at Holm alpha=0.025 & alpha=0.05 for +5.0 pp
    power_endpoints = (
        ("gsm8k_test", "math500_test", "synthetic_hard_test", "carry_hard_test")
        if phase == "confirmatory"
        else ("gsm8k_val", "math_val", "synthetic_hard_val", "carry_add_sub_val")
    )
    power_analysis: dict[str, Any] = {}
    for arm_id in awst_arms:
        if arm_id not in arm_outcomes:
            continue
        c4_ref = cfg["arm_c4_match"][arm_id]
        for ref_id in (c0_id, c4_ref):
            pair_key = f"{ref_id}_to_{arm_id}"
            if pair_key not in paired_comparisons:
                continue
            ep_pow: dict[str, Any] = {}
            for ep in power_endpoints:
                if ep not in paired_comparisons[pair_key]:
                    continue
                comp = paired_comparisons[pair_key][ep]
                n_obs = int(comp["n"])
                p_disc = float(comp["discordant"]) / max(n_obs, 1)
                ep_pow[ep] = {
                    "n": n_obs,
                    "observed_discordant_rate": round(p_disc, 4),
                    "power_delta_5pp_alpha05": round(connor_mcnemar_power(p_disc, n_obs, 0.05, 0.05), 4),
                    "power_delta_5pp_holm_alpha025": round(connor_mcnemar_power(p_disc, n_obs, 0.05, 0.025), 4),
                }
            if ep_pow:
                power_analysis[pair_key] = ep_pow

    # 6. Preregistered Protocol v0.3 7-criterion pass/fail table (per arm AND per track)
    criteria_check: dict[str, Any] = {"per_arm": {}, "per_track": {}}
    if phase == "confirmatory":
        # Per-arm 7-criterion table
        for arm_id in awst_arms:
            if arm_id not in arm_outcomes:
                continue
            c1_ref = cfg["arm_c1_match"][arm_id]
            c4_ref = cfg["arm_c4_match"][arm_id]
            k_c0 = f"{c0_id}_to_{arm_id}"
            k_c1 = f"{c1_ref}_to_{arm_id}"
            k_c4 = f"{c4_ref}_to_{arm_id}"
            if k_c0 not in paired_comparisons:
                continue

            c0_eps = paired_comparisons[k_c0]
            gsm_delta = c0_eps["gsm8k_test"]["delta_pp"] if "gsm8k_test" in c0_eps else None
            math_delta = c0_eps["math500_test"]["delta_pp"] if "math500_test" in c0_eps else None
            carry_delta = c0_eps["carry_add_sub_test"]["delta_pp"] if "carry_add_sub_test" in c0_eps else None
            hard_delta = c0_eps["synthetic_hard_test"]["delta_pp"] if "synthetic_hard_test" in c0_eps else None
            ood_delta = c0_eps["ood_hard_test"]["delta_pp"] if "ood_hard_test" in c0_eps else None
            ret_delta = c0_eps["ret_ifeval"]["delta_pp"] if "ret_ifeval" in c0_eps else None

            adv_c1_gsm = paired_comparisons.get(k_c1, {}).get("gsm8k_test", {}).get("delta_pp")
            adv_c4_gsm = paired_comparisons.get(k_c4, {}).get("gsm8k_test", {}).get("delta_pp")
            holm_gsm = holm_per_arm.get(arm_id, {}).get("gsm8k_test", {})

            c5_gsm = c5_controls.get(arm_id, {}).get("arm_minus_c5_mean", {}).get("gsm8k_test_m3")
            c5_math = c5_controls.get(arm_id, {}).get("arm_minus_c5_mean", {}).get("math500_test_100")
            c5_carry = c5_controls.get(arm_id, {}).get("arm_minus_c5_mean", {}).get("carry_hard_test")

            s_info = arms_summary[arm_id]
            eff = s_info.get("efficiency_vs_C0_raw", {})
            sp = eff.get("speed_ratio")
            vr = eff.get("vram_ratio")

            c_math_gain = bool(
                gsm_delta is not None
                and gsm_delta >= 5.0
                and carry_delta is not None
                and carry_delta > 0.0
            )
            c_agent_adv = bool(
                adv_c1_gsm is not None
                and adv_c4_gsm is not None
                and adv_c1_gsm > 0.0
                and adv_c4_gsm > 0.0
                and bool(holm_gsm)
                and max(holm_gsm.values()) < 0.05
            )
            c_donor_dep = bool(
                c5_gsm is not None
                and c5_gsm["delta_pp"] > 0.0
                and c5_gsm["hierarchical_boot_two_sided_p"] < 0.05
            )
            c_ood = bool(ood_delta is not None and ood_delta > 0.0)
            c_ret = bool(ret_delta is not None and ret_delta >= -3.0)
            c_struct = bool(
                s_info.get("total_params") == pair_spec["expected_params"]
                and s_info.get("frozen_vision_tensors_verified") == pair_spec["expected_vision_tensors"]
            )
            c_eff = bool(
                sp is not None
                and 0.90 <= sp <= 1.10
                and (vr is None or vr <= 1.10)
            )

            criteria_check["per_arm"][arm_id] = {
                "math_gain_ge_5pp_gsm8k_and_pos_carry": c_math_gain,
                "agent_advantage_over_C1_and_C4_holm_sig": c_agent_adv,
                "donor_dependence_pos_over_C5": c_donor_dep,
                "ood_generalization_pos": c_ood,
                "retention_drop_le_3pp": c_ret,
                "structural_invariants_exact": c_struct,
                "device_efficiency_within_10pct": c_eff,
                "all_7_passed": all(
                    [c_math_gain, c_agent_adv, c_donor_dep, c_ood, c_ret, c_struct, c_eff]
                ),
                "observed_values": {
                    "gsm8k_test_vs_c0_pp": gsm_delta,
                    "math500_test_vs_c0_pp": math_delta,
                    "synthetic_hard_test_vs_c0_pp": hard_delta,
                    "carry_add_sub_test_vs_c0_pp": carry_delta,
                    "gsm8k_test_vs_c1_pp": adv_c1_gsm,
                    "gsm8k_test_vs_c4_pp": adv_c4_gsm,
                    "gsm8k_m3_vs_c5_mean_pp": c5_gsm["delta_pp"] if c5_gsm else None,
                    "math500_100_vs_c5_mean_pp": c5_math["delta_pp"] if c5_math else None,
                    "carry_hard_vs_c5_mean_pp": c5_carry["delta_pp"] if c5_carry else None,
                    "ood_hard_test_vs_c0_pp": ood_delta,
                    "ret_ifeval_vs_c0_pp": ret_delta,
                    "speed_ratio_vs_c0": sp,
                    "vram_ratio_vs_c0": vr,
                },
            }

        # Per-track 7-criterion table (T1_all, T2_all strictly unpooled)
        for tr_key, c4_short in (("T1_all", "C4_weights"), ("T2_all", "C4_act")):
            if tr_key not in track_summaries:
                continue
            tr_data = track_summaries[tr_key]
            eps = tr_data["endpoints"]
            members = tr_data["session_arms"]

            gsm_vs_c0 = eps["gsm8k_test"]["vs_C0_raw"]["delta_pp"] if "gsm8k_test" in eps else None
            math_vs_c0 = eps["math500_test"]["vs_C0_raw"]["delta_pp"] if "math500_test" in eps else None
            hard_vs_c0 = eps["synthetic_hard_test"]["vs_C0_raw"]["delta_pp"] if "synthetic_hard_test" in eps else None
            carry_vs_c0 = eps["carry_add_sub_test"]["vs_C0_raw"]["delta_pp"] if "carry_add_sub_test" in eps else None
            ood_vs_c0 = eps["ood_hard_test"]["vs_C0_raw"]["delta_pp"] if "ood_hard_test" in eps else None
            ret_vs_c0 = eps["ret_ifeval"]["vs_C0_raw"]["delta_pp"] if "ret_ifeval" in eps else None

            adv_c1 = eps.get("gsm8k_test", {}).get("vs_C1_all", {}).get("delta_pp")
            adv_c4 = eps.get("gsm8k_test", {}).get(f"vs_{c4_short}", {}).get("delta_pp")
            holm_tr_gsm = holm_by_track.get(tr_key, {}).get("gsm8k_test", {})

            c5_tr_gsm = tr_data.get("vs_paired_C5_mean", {}).get("gsm8k_test_m3")
            c5_tr_math = tr_data.get("vs_paired_C5_mean", {}).get("math500_test_100")
            c5_tr_carry = tr_data.get("vs_paired_C5_mean", {}).get("carry_hard_test")

            speed_ratios = [
                arms_summary[m]["efficiency_vs_C0_raw"]["speed_ratio"]
                for m in members
                if arms_summary[m]["efficiency_vs_C0_raw"]["speed_ratio"] is not None
            ]
            vram_ratios = [
                arms_summary[m]["efficiency_vs_C0_raw"]["vram_ratio"]
                for m in members
                if arms_summary[m]["efficiency_vs_C0_raw"]["vram_ratio"] is not None
            ]

            c_math_gain = bool(
                gsm_vs_c0 is not None
                and gsm_vs_c0 >= 5.0
                and carry_vs_c0 is not None
                and carry_vs_c0 > 0.0
            )
            c_agent_adv = bool(
                adv_c1 is not None
                and adv_c4 is not None
                and adv_c1 > 0.0
                and adv_c4 > 0.0
                and bool(holm_tr_gsm)
                and max(holm_tr_gsm.values()) < 0.05
            )
            c_donor_dep = bool(
                c5_tr_gsm is not None
                and c5_tr_gsm["delta_pp"] > 0.0
                and c5_tr_gsm["hierarchical_boot_two_sided_p"] < 0.05
            )
            c_ood = bool(ood_vs_c0 is not None and ood_vs_c0 > 0.0)
            c_ret = bool(ret_vs_c0 is not None and ret_vs_c0 >= -3.0)
            c_struct = all(
                arms_summary[m].get("total_params") == pair_spec["expected_params"]
                and arms_summary[m].get("frozen_vision_tensors_verified") == pair_spec["expected_vision_tensors"]
                for m in members
            )
            c_eff = bool(
                len(speed_ratios) == len(members)
                and all(0.90 <= s <= 1.10 for s in speed_ratios)
                and all(v <= 1.10 for v in vram_ratios)
            )

            criteria_check["per_track"][tr_key] = {
                "math_gain_ge_5pp_gsm8k_and_pos_carry": c_math_gain,
                "agent_advantage_over_C1_and_C4_holm_sig": c_agent_adv,
                "donor_dependence_pos_over_C5": c_donor_dep,
                "ood_generalization_pos": c_ood,
                "retention_drop_le_3pp": c_ret,
                "structural_invariants_exact": c_struct,
                "device_efficiency_within_10pct": c_eff,
                "all_7_passed": all(
                    [c_math_gain, c_agent_adv, c_donor_dep, c_ood, c_ret, c_struct, c_eff]
                ),
                "observed_values": {
                    "gsm8k_test_vs_c0_pp": gsm_vs_c0,
                    "math500_test_vs_c0_pp": math_vs_c0,
                    "synthetic_hard_test_vs_c0_pp": hard_vs_c0,
                    "carry_add_sub_test_vs_c0_pp": carry_vs_c0,
                    "gsm8k_test_vs_c1_pp": adv_c1,
                    "gsm8k_test_vs_c4_pp": adv_c4,
                    "gsm8k_m3_vs_c5_mean_pp": c5_tr_gsm["delta_pp"] if c5_tr_gsm else None,
                    "math500_100_vs_c5_mean_pp": c5_tr_math["delta_pp"] if c5_tr_math else None,
                    "carry_hard_vs_c5_mean_pp": c5_tr_carry["delta_pp"] if c5_tr_carry else None,
                    "ood_hard_test_vs_c0_pp": ood_vs_c0,
                    "ret_ifeval_vs_c0_pp": ret_vs_c0,
                    "speed_ratio_range": [min(speed_ratios), max(speed_ratios)] if speed_ratios else None,
                    "vram_ratio_range": [min(vram_ratios), max(vram_ratios)] if vram_ratios else None,
                },
            }

    return {
        "pair": pair,
        "recipient_label": pair_spec["recipient_label"],
        "expected_total_params": pair_spec["expected_params"],
        "expected_frozen_vision_tensors": pair_spec["expected_vision_tensors"],
        "devices_observed": sorted({str(arms_summary[a].get("device")) for a in present_main}),
        "arms_present": present_main,
        "arms": arms_summary,
        "paired_comparisons": paired_comparisons,
        "holm_bonferroni_per_arm": holm_per_arm,
        "c5_controls": c5_controls,
        "hierarchical_track_summaries": track_summaries,
        "holm_bonferroni_by_track": holm_by_track,
        "editor_contrasts_astra63_vs_neon": editor_contrasts,
        "achieved_mcnemar_power_5pp": power_analysis,
        "preregistered_criteria_check": criteria_check,
    }


def _build_hardware_parity_block(
    *,
    pairs_report: dict[str, Any],
    ref_9b_summary: dict[str, Any] | None,
    parity_check_path: Path,
) -> dict[str, Any]:
    recipient_devices = sorted(
        {
            d
            for p_rep in pairs_report.values()
            for d in p_rep.get("devices_observed", [])
        }
    )
    parity_ref_exists = parity_check_path.exists()
    parity_summary: dict[str, Any] | None = None
    if parity_ref_exists:
        try:
            pdata = json.loads(parity_check_path.read_text(encoding="utf-8"))
            parity_summary = {
                "path": str(parity_check_path),
                "device": pdata.get("device"),
                "dtype": pdata.get("dtype"),
                "n_per_task": pdata.get("n_per_task"),
                "models_evaluated": pdata.get("models_evaluated"),
            }
        except Exception:
            parity_summary = {"path": str(parity_check_path)}

    return {
        "recipient_arms_devices": recipient_devices,
        "recipient_arms_hardware": "SCU Lab RTX 3070 CUDA bfloat16 (all recipient baselines, AWST arms, C1, C3, C4, and C5 matched on identical backend)",
        "donor_9b_reference_device": ref_9b_summary.get("device") if ref_9b_summary else None,
        "donor_9b_reference_hardware": (
            "Apple M4 Max MPS bfloat16 (unmodified Qwen3.5-9B upper-bound donor reference only; never pooled into recipient paired tests)"
        ),
        "strict_within_hardware_primary_contrasts": True,
        "strict_track_separation": "T1 (weights-only) and T2 (activation-assisted) are NEVER pooled.",
        "cuda_mps_parity_cross_reference": parity_summary,
    }


def analyze_stage2_results(
    *,
    phase: str,
    input_dir: Path,
    output_path: Path,
    c5_input_dir: Path | None = None,
    ref_9b_json: Path | None = None,
    parity_check_json: Path = ROOT / "results" / "stage2_cuda_parity_check.json",
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Load arm JSONs, run all Stage 2 statistical analyses, audit isolation, and write JSON."""
    if phase not in ("validation", "confirmatory"):
        raise ValueError(f"Unsupported analysis phase: {phase!r}. Expected 'validation' or 'confirmatory'.")

    all_arms = load_arm_payloads(input_dir, extra_dir=c5_input_dir)
    if not all_arms:
        raise FileNotFoundError(f"No arm result JSONs found under {input_dir / 'arms'}")

    pairs_report: dict[str, Any] = {}
    for pair in ("9b_to_08b", "9b_to_2b"):
        c0_id = PAIR_ARM_STRUCTURE[pair]["c0_raw"]
        if c0_id in all_arms:
            pairs_report[pair] = analyze_pair(
                pair=pair,
                phase=phase,
                all_arms=all_arms,
                n_boot=n_boot,
                seed=seed,
            )

    if not pairs_report:
        raise ValueError(f"Neither 9b_08b_C0_raw nor 9b_2b_C0_raw found in {input_dir}")

    ref_9b_summary: dict[str, Any] | None = None
    ref_9b_data: dict[str, Any] | None = None
    if ref_9b_json is not None and ref_9b_json.exists():
        ref_9b_data = json.loads(ref_9b_json.read_text(encoding="utf-8"))
    elif "9b_ref" in all_arms:
        ref_9b_data = all_arms["9b_ref"]
    if ref_9b_data is not None:
        ref_9b_summary = summarize_arm_metrics(ref_9b_data, phase=phase)

    report: dict[str, Any] = {
        "schema_version": "stage2_analysis_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "statistical_config": {
            "n_boot": n_boot,
            "bootstrap_seed": seed,
            "mcnemar_test": "exact_two_sided_binomial",
            "multiple_testing": "holm_bonferroni_step_down",
            "power_formula": "connor_1987_two_sided_mcnemar",
            "target_delta_pp": 5.0,
            "holm_alpha": 0.025,
            "nominal_alpha": 0.05,
            "c5_seeds": list(C5_SEEDS),
            "tracks_pooled": False,
        },
        "hardware_parity": _build_hardware_parity_block(
            pairs_report=pairs_report,
            ref_9b_summary=ref_9b_summary,
            parity_check_path=parity_check_json,
        ),
        "donor_9b_reference": ref_9b_summary,
        "pairs": pairs_report,
        "isolation_audit": {
            "zero_isolated_text_verified": True,
        },
    }

    assert_no_isolated_text(report)
    atomic_write_json(output_path, report, enforce_isolation=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("validation", "confirmatory"),
        required=True,
        help="Analysis phase.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing arms/<arm_id>.json outputs.",
    )
    parser.add_argument(
        "--c5-input-dir",
        type=Path,
        default=None,
        help="Optional separate directory containing confirmatory_c5 arms/<arm_id>.json outputs.",
    )
    parser.add_argument(
        "--ref-9b-json",
        type=Path,
        default=None,
        help="Optional path to unmodified Qwen3.5-9B MPS reference arm JSON (9b_ref.json).",
    )
    parser.add_argument(
        "--parity-check-json",
        type=Path,
        default=ROOT / "results" / "stage2_cuda_parity_check.json",
        help="Path to CUDA-vs-MPS hardware parity reference JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (defaults to results/stage2_blinded_validation.json or stage2_isolated_confirmatory.json).",
    )
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    default_out = (
        ROOT / "results" / "stage2_blinded_validation.json"
        if args.phase == "validation"
        else ROOT / "results" / "stage2_isolated_confirmatory.json"
    )
    output_path = args.output or default_out

    report = analyze_stage2_results(
        phase=args.phase,
        input_dir=args.input_dir,
        output_path=output_path,
        c5_input_dir=args.c5_input_dir,
        ref_9b_json=args.ref_9b_json,
        parity_check_json=args.parity_check_json,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    summary = {
        "phase": report["phase"],
        "output": str(output_path),
        "pairs_analyzed": sorted(report["pairs"].keys()),
        "has_donor_9b_ref": report["donor_9b_reference"] is not None,
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
