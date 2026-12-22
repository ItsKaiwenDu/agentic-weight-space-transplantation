"""Parallel SCU Lab RTX 3070 CUDA / Apple MPS evaluation runner for Stage 2 AWST (D017).

Supports all 20 main recipient arms + 24 3-seed C5 scrambled-donor controls + 1 unmodified 9B
donor reference across Stage 2A (Qwen3.5-9B -> 0.8B) and Stage 2B (Qwen3.5-9B -> 2B).

Key guarantees:
  - Portable replay from compact bundles in ``hf_cache/stage2_bundles/`` ONLY (never requires
    the 18 GB Qwen3.5-9B model on disk for any recipient arm or C5 control; passes an
    inaccessible sentinel ``donor_dir``).
  - Bit-exact SHA-256 parity check against archived verification records before evaluation.
  - Strict Track T1 (weights-only) vs Track T2 (activation-assisted) separation.
  - Strict zero-leakage isolation guards: refuses confirmatory runs if ``--isolated-dir`` or
    ``--log-dir`` is inside the repository, and strips/forbids all prompt, gold answer, and
    model generation text from any JSON written under ``--output-dir``.
  - Deterministic balanced multi-worker sharding across ``0.8B`` and ``2B`` arms, plus atomic
    task-level and crash-safe item-level ``--resume`` support.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.util
import json
import os
import resource
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.stage2_baselines import apply_stage2_baseline_bundle
from src.evaluation.metrics import compute_eval_metrics, detect_repetition_loop
from src.evaluation.retention import (
    PERPLEXITY_PASSAGES,
    RETENTION_PROMPTS,
    evaluate_perplexity,
)
from src.evaluation.runner import (
    format_prompt,
    grade_answer,
    load_dataset_rows,
    load_model_and_tokenizer,
)
from src.evaluation.stage_stage2_sandboxes import copy_toolbox
from src.weight_io.safetensors_reader import (
    DEFAULT_FROZEN_PREFIXES,
    inspect_checkpoint_inventory,
    sha256_file,
)

# Pristine base checkpoint SHA-256 digests (single-shard safetensors)
EXPECTED_08B_SHA256 = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
EXPECTED_2B_SHA256 = "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"

PAIR_BASE_SPECS: dict[str, dict[str, Any]] = {
    "9b_to_08b": {
        "base_dir": "hf_cache/models/qwen3.5_0.8b",
        "expected_params": 873_438_784,
        "expected_vision_tensors": 153,
        "pristine_sha256": EXPECTED_08B_SHA256,
        "recipient_label": "Qwen3.5-0.8B",
    },
    "9b_to_2b": {
        "base_dir": "hf_cache/models/qwen3.5_2b",
        "expected_params": 2_274_069_824,
        "expected_vision_tensors": 297,
        "pristine_sha256": EXPECTED_2B_SHA256,
        "recipient_label": "Qwen3.5-2B",
    },
    "donor_9b": {
        "base_dir": "hf_cache/models/qwen3.5_9b",
        "expected_params": None,
        "expected_vision_tensors": None,
        "pristine_sha256": None,
        "recipient_label": "Qwen3.5-9B",
    },
}

C5_SEEDS: tuple[int, ...] = (42, 43, 44)
CONFIRMATORY_PHASES: frozenset[str] = frozenset(
    {"confirmatory_main", "confirmatory_c5", "confirmatory_9b"}
)
VALID_PHASES: tuple[str, ...] = (
    "validation",
    "validation_9b",
    "confirmatory_main",
    "confirmatory_c5",
    "confirmatory_9b",
)

# Forbidden keys that could leak isolated test prompts, gold answers, or model text into repo JSONs
FORBIDDEN_OUTPUT_KEYS: frozenset[str] = frozenset(
    {
        "prompt",
        "question",
        "problem",
        "answer",
        "gold",
        "gold_answer",
        "pred_answer",
        "target",
        "response",
        "response_text",
        "output_text",
        "raw_output",
        "completion",
        "solution",
    }
)

ALLOWED_COMPACT_ITEM_KEYS: frozenset[str] = frozenset(
    {
        "item_id",
        "subtask",
        "correct",
        "truncated",
        "looped",
        "gen_tokens",
        "elapsed_s",
    }
)

# Expected SHA-256 digests for isolated confirmatory datasets (from run_m3_isolated_eval.py & stage2_dataset_manifest.json)
ISOLATED_DATASET_SHA256: dict[str, str] = {
    "gsm8k_test.jsonl": "5315f256fccc1e33b51a13a820133a08959cb4ba77248917a157bdcabfe7c414",
    "synthetic_test.jsonl": "c81c74146cf3029586fd5d7602ad7e9f882c9a2b40f07bfa002391d1c3c023d3",
    "synthetic_hard_test.jsonl": "da71785e441cc0c9897fc47b4090068111c39d22d8e4813e092f05838a549e74",
    "synthetic_hard_ood_test.jsonl": "d3854b41aa6ea426453cb58697cccbd0a77854bc4500807281269b095df4cf9a",
    "math500_test.jsonl": "0c8c92ec40538a59287e2ad7704a16998976a98d5f31850edcfdf278f895df52",
}


@dataclass(frozen=True)
class Stage2ArmSpec:
    arm_id: str
    pair: str  # "9b_to_08b", "9b_to_2b", or "donor_9b"
    kind: str  # "raw", "baseline_bundle", "session_c1", "session_donor", "c5"
    track: str  # "baseline", "control", "T1", "T2", "C1", "C5_T1", "C5_T2", "donor_ref"
    editor: str  # "none", "baseline", "Gemini 4 Neon", "GPT-6.3 Astra"
    session: str
    base_dir: str
    run_dir: str | None = None
    script_name: str | None = None
    func_name: str | None = None
    bundle_dir: str | None = None
    baseline_arm: str | None = None
    verification_arm_key: str | None = None
    parent_arm_id: str | None = None
    c5_seed: int | None = None

    @property
    def is_c5(self) -> bool:
        return self.kind == "c5"

    @property
    def is_donor_ref(self) -> bool:
        return self.pair == "donor_9b"


@dataclass(frozen=True)
class EvalTaskSpec:
    task_name: str
    kind: str  # "jsonl", "retention", "perplexity"
    dataset_filename: str | None = None
    max_new_tokens: int = 1024
    grader: str = "numeric"
    subskill_filter: str | None = None
    limit: int | None = None
    per_subskill_limit: int | None = None
    stride: int | None = None
    expected_n: int = 0


def _build_arm_registry() -> tuple[Stage2ArmSpec, ...]:
    """Construct the canonical Stage 2 arm registry: 20 main + 24 C5 + 1 9b_ref = 45 arms."""
    main_08b: list[Stage2ArmSpec] = [
        Stage2ArmSpec(
            arm_id="9b_08b_C0_raw",
            pair="9b_to_08b",
            kind="raw",
            track="baseline",
            editor="none",
            session="C0_raw",
            base_dir="hf_cache/models/qwen3.5_0.8b",
        ),
        Stage2ArmSpec(
            arm_id="9b_08b_C3",
            pair="9b_to_08b",
            kind="baseline_bundle",
            track="control",
            editor="baseline",
            session="C3",
            base_dir="hf_cache/models/qwen3.5_0.8b",
            baseline_arm="c3",
            bundle_dir="hf_cache/stage2_bundles/9b_to_08b",
        ),
        Stage2ArmSpec(
            arm_id="9b_08b_C4_weights",
            pair="9b_to_08b",
            kind="baseline_bundle",
            track="T1",
            editor="baseline",
            session="C4_weights",
            base_dir="hf_cache/models/qwen3.5_0.8b",
            baseline_arm="c4_weights",
            bundle_dir="hf_cache/stage2_bundles/9b_to_08b",
        ),
        Stage2ArmSpec(
            arm_id="9b_08b_C4_act",
            pair="9b_to_08b",
            kind="baseline_bundle",
            track="T2",
            editor="baseline",
            session="C4_act",
            base_dir="hf_cache/models/qwen3.5_0.8b",
            baseline_arm="c4_act",
            bundle_dir="hf_cache/stage2_bundles/9b_to_08b",
        ),
        Stage2ArmSpec(
            arm_id="9b_08b_N006_C1",
            pair="9b_to_08b",
            kind="session_c1",
            track="C1",
            editor="Gemini 4 Neon",
            session="N006",
            base_dir="hf_cache/models/qwen3.5_0.8b",
            run_dir="runs/stage2_neon_n006",
            script_name="apply_c1.py",
            func_name="apply_c1",
            verification_arm_key="C1",
        ),
        Stage2ArmSpec(
            arm_id="9b_08b_H015_C1",
            pair="9b_to_08b",
            kind="session_c1",
            track="C1",
            editor="GPT-6.3 Astra",
            session="H015",
            base_dir="hf_cache/models/qwen3.5_0.8b",
            run_dir="runs/stage2_codex_h015",
            script_name="apply_c1.py",
            func_name="apply_c1",
            verification_arm_key="C1",
        ),
        Stage2ArmSpec(
            arm_id="9b_08b_N006_T1",
            pair="9b_to_08b",
            kind="session_donor",
            track="T1",
            editor="Gemini 4 Neon",
            session="N006",
            base_dir="hf_cache/models/qwen3.5_0.8b",
            run_dir="runs/stage2_neon_n006",
            script_name="apply_t1.py",
            func_name="apply_t1",
            bundle_dir="hf_cache/stage2_bundles/n006_neon_9b_08b_t1_T1",
            verification_arm_key="T1",
        ),
        Stage2ArmSpec(
            arm_id="9b_08b_H015_T1",
            pair="9b_to_08b",
            kind="session_donor",
            track="T1",
            editor="GPT-6.3 Astra",
            session="H015",
            base_dir="hf_cache/models/qwen3.5_0.8b",
            run_dir="runs/stage2_codex_h015",
            script_name="apply_t1.py",
            func_name="apply_t1",
            bundle_dir="hf_cache/stage2_bundles/h015_astra63_9b_08b_t1_T1",
            verification_arm_key="T1",
        ),
        Stage2ArmSpec(
            arm_id="9b_08b_N005_T2",
            pair="9b_to_08b",
            kind="session_donor",
            track="T2",
            editor="Gemini 4 Neon",
            session="N005",
            base_dir="hf_cache/models/qwen3.5_0.8b",
            run_dir="runs/stage2_neon_n005",
            script_name="apply_t2.py",
            func_name="apply_t2",
            bundle_dir="hf_cache/stage2_bundles/n005_neon_9b_08b_t2_T2",
            verification_arm_key="T2",
        ),
        Stage2ArmSpec(
            arm_id="9b_08b_H014_T2",
            pair="9b_to_08b",
            kind="session_donor",
            track="T2",
            editor="GPT-6.3 Astra",
            session="H014",
            base_dir="hf_cache/models/qwen3.5_0.8b",
            run_dir="runs/stage2_codex_h014",
            script_name="apply_t2.py",
            func_name="apply_t2",
            bundle_dir="hf_cache/stage2_bundles/h014_astra63_9b_08b_t2_T2",
            verification_arm_key="T2",
        ),
    ]

    main_2b: list[Stage2ArmSpec] = [
        Stage2ArmSpec(
            arm_id="9b_2b_C0_raw",
            pair="9b_to_2b",
            kind="raw",
            track="baseline",
            editor="none",
            session="C0_raw",
            base_dir="hf_cache/models/qwen3.5_2b",
        ),
        Stage2ArmSpec(
            arm_id="9b_2b_C3",
            pair="9b_to_2b",
            kind="baseline_bundle",
            track="control",
            editor="baseline",
            session="C3",
            base_dir="hf_cache/models/qwen3.5_2b",
            baseline_arm="c3",
            bundle_dir="hf_cache/stage2_bundles/9b_to_2b",
        ),
        Stage2ArmSpec(
            arm_id="9b_2b_C4_weights",
            pair="9b_to_2b",
            kind="baseline_bundle",
            track="T1",
            editor="baseline",
            session="C4_weights",
            base_dir="hf_cache/models/qwen3.5_2b",
            baseline_arm="c4_weights",
            bundle_dir="hf_cache/stage2_bundles/9b_to_2b",
        ),
        Stage2ArmSpec(
            arm_id="9b_2b_C4_act",
            pair="9b_to_2b",
            kind="baseline_bundle",
            track="T2",
            editor="baseline",
            session="C4_act",
            base_dir="hf_cache/models/qwen3.5_2b",
            baseline_arm="c4_act",
            bundle_dir="hf_cache/stage2_bundles/9b_to_2b",
        ),
        Stage2ArmSpec(
            arm_id="9b_2b_N008_C1",
            pair="9b_to_2b",
            kind="session_c1",
            track="C1",
            editor="Gemini 4 Neon",
            session="N008",
            base_dir="hf_cache/models/qwen3.5_2b",
            run_dir="runs/stage2_neon_n008",
            script_name="apply_c1.py",
            func_name="apply_c1",
            verification_arm_key="C1",
        ),
        Stage2ArmSpec(
            arm_id="9b_2b_H017_C1",
            pair="9b_to_2b",
            kind="session_c1",
            track="C1",
            editor="GPT-6.3 Astra",
            session="H017",
            base_dir="hf_cache/models/qwen3.5_2b",
            run_dir="runs/stage2_codex_h017",
            script_name="apply_c1.py",
            func_name="apply_c1",
            verification_arm_key="C1",
        ),
        Stage2ArmSpec(
            arm_id="9b_2b_N008_T1",
            pair="9b_to_2b",
            kind="session_donor",
            track="T1",
            editor="Gemini 4 Neon",
            session="N008",
            base_dir="hf_cache/models/qwen3.5_2b",
            run_dir="runs/stage2_neon_n008",
            script_name="apply_t1.py",
            func_name="apply_t1",
            bundle_dir="hf_cache/stage2_bundles/n008_neon_9b_2b_t1_T1",
            verification_arm_key="T1",
        ),
        Stage2ArmSpec(
            arm_id="9b_2b_H017_T1",
            pair="9b_to_2b",
            kind="session_donor",
            track="T1",
            editor="GPT-6.3 Astra",
            session="H017",
            base_dir="hf_cache/models/qwen3.5_2b",
            run_dir="runs/stage2_codex_h017",
            script_name="apply_t1.py",
            func_name="apply_t1",
            bundle_dir="hf_cache/stage2_bundles/h017_astra63_9b_2b_t1_T1",
            verification_arm_key="T1",
        ),
        Stage2ArmSpec(
            arm_id="9b_2b_N007_T2",
            pair="9b_to_2b",
            kind="session_donor",
            track="T2",
            editor="Gemini 4 Neon",
            session="N007",
            base_dir="hf_cache/models/qwen3.5_2b",
            run_dir="runs/stage2_neon_n007",
            script_name="apply_t2.py",
            func_name="apply_t2",
            bundle_dir="hf_cache/stage2_bundles/n007_neon_9b_2b_t2_T2",
            verification_arm_key="T2",
        ),
        Stage2ArmSpec(
            arm_id="9b_2b_H016_T2",
            pair="9b_to_2b",
            kind="session_donor",
            track="T2",
            editor="GPT-6.3 Astra",
            session="H016",
            base_dir="hf_cache/models/qwen3.5_2b",
            run_dir="runs/stage2_codex_h016",
            script_name="apply_t2.py",
            func_name="apply_t2",
            bundle_dir="hf_cache/stage2_bundles/h016_astra63_9b_2b_t2_T2",
            verification_arm_key="T2",
        ),
    ]

    c5_specs: list[Stage2ArmSpec] = []
    for parent in main_08b + main_2b:
        if parent.kind != "session_donor":
            continue
        for seed in C5_SEEDS:
            c5_specs.append(
                Stage2ArmSpec(
                    arm_id=f"{parent.arm_id}_C5_s{seed}",
                    pair=parent.pair,
                    kind="c5",
                    track=f"C5_{parent.track}",
                    editor=parent.editor,
                    session=parent.session,
                    base_dir=parent.base_dir,
                    run_dir=parent.run_dir,
                    script_name=parent.script_name,
                    func_name=parent.func_name,
                    bundle_dir=parent.bundle_dir,
                    verification_arm_key=parent.verification_arm_key,
                    parent_arm_id=parent.arm_id,
                    c5_seed=seed,
                )
            )

    ref_9b = Stage2ArmSpec(
        arm_id="9b_ref",
        pair="donor_9b",
        kind="raw",
        track="donor_ref",
        editor="none",
        session="9b_ref",
        base_dir="hf_cache/models/qwen3.5_9b",
    )

    return tuple(main_08b + main_2b + c5_specs + [ref_9b])


ALL_ARM_SPECS: tuple[Stage2ArmSpec, ...] = _build_arm_registry()
ARM_BY_ID: dict[str, Stage2ArmSpec] = {s.arm_id: s for s in ALL_ARM_SPECS}
MAIN_ARM_SPECS: tuple[Stage2ArmSpec, ...] = tuple(
    s for s in ALL_ARM_SPECS if not s.is_c5 and not s.is_donor_ref
)
C5_ARM_SPECS: tuple[Stage2ArmSpec, ...] = tuple(s for s in ALL_ARM_SPECS if s.is_c5)
DONOR_REF_SPEC: Stage2ArmSpec = ARM_BY_ID["9b_ref"]


def get_phase_tasks(phase: str) -> tuple[EvalTaskSpec, ...]:
    """Return the exact ordered evaluation task suite for a given phase."""
    if phase in ("validation", "validation_9b"):
        return (
            EvalTaskSpec(
                task_name="gsm8k_val",
                kind="jsonl",
                dataset_filename="gsm8k_val.jsonl",
                max_new_tokens=1024,
                grader="numeric",
                limit=100,
                expected_n=100,
            ),
            EvalTaskSpec(
                task_name="carry_add_sub_val",
                kind="jsonl",
                dataset_filename="synthetic_val.jsonl",
                max_new_tokens=1024,
                grader="numeric",
                subskill_filter="carry_add_sub",
                limit=50,
                expected_n=50,
            ),
            EvalTaskSpec(
                task_name="synthetic_hard_val",
                kind="jsonl",
                dataset_filename="synthetic_hard_val.jsonl",
                max_new_tokens=1024,
                grader="numeric",
                per_subskill_limit=50,
                expected_n=150,
            ),
            EvalTaskSpec(
                task_name="math_val",
                kind="jsonl",
                dataset_filename="math_val.jsonl",
                max_new_tokens=2048,
                grader="symbolic",
                limit=50,
                expected_n=50,
            ),
        )

    if phase in ("confirmatory_main", "confirmatory_9b"):
        return (
            EvalTaskSpec(
                task_name="gsm8k_test",
                kind="jsonl",
                dataset_filename="gsm8k_test.jsonl",
                max_new_tokens=1024,
                grader="numeric",
                expected_n=1319,
            ),
            EvalTaskSpec(
                task_name="carry_add_sub_test",
                kind="jsonl",
                dataset_filename="synthetic_test.jsonl",
                max_new_tokens=1024,
                grader="numeric",
                subskill_filter="carry_add_sub",
                expected_n=100,
            ),
            EvalTaskSpec(
                task_name="synthetic_hard_test",
                kind="jsonl",
                dataset_filename="synthetic_hard_test.jsonl",
                max_new_tokens=1024,
                grader="numeric",
                expected_n=300,
            ),
            EvalTaskSpec(
                task_name="ood_hard_test",
                kind="jsonl",
                dataset_filename="synthetic_hard_ood_test.jsonl",
                max_new_tokens=1024,
                grader="numeric",
                expected_n=100,
            ),
            EvalTaskSpec(
                task_name="math500_test",
                kind="jsonl",
                dataset_filename="math500_test.jsonl",
                max_new_tokens=2048,
                grader="symbolic",
                expected_n=500,
            ),
            EvalTaskSpec(
                task_name="ret_ifeval",
                kind="retention",
                max_new_tokens=512,
                grader="retention",
                expected_n=len(RETENTION_PROMPTS),
            ),
            EvalTaskSpec(
                task_name="prose_ppl",
                kind="perplexity",
                max_new_tokens=0,
                grader="perplexity",
                expected_n=len(PERPLEXITY_PASSAGES),
            ),
        )

    if phase == "confirmatory_c5":
        return (
            EvalTaskSpec(
                task_name="gsm8k_test_m3",
                kind="jsonl",
                dataset_filename="gsm8k_test.jsonl",
                max_new_tokens=1024,
                grader="numeric",
                limit=200,
                expected_n=200,
            ),
            EvalTaskSpec(
                task_name="carry_hard_test",
                kind="jsonl",
                dataset_filename="synthetic_hard_test.jsonl",
                max_new_tokens=1024,
                grader="numeric",
                subskill_filter="carry_hard",
                expected_n=100,
            ),
            EvalTaskSpec(
                task_name="math500_test_100",
                kind="jsonl",
                dataset_filename="math500_test.jsonl",
                max_new_tokens=2048,
                grader="symbolic",
                stride=5,
                expected_n=100,
            ),
        )

    raise ValueError(f"Unsupported phase: {phase!r}. Expected one of {VALID_PHASES}")


def select_arms_for_phase(
    phase: str,
    pair: str = "all",
    arms_override: list[str] | None = None,
) -> list[Stage2ArmSpec]:
    """Select the ordered list of arms for a phase and optional pair / explicit override."""
    if arms_override:
        unknown = [a for a in arms_override if a not in ARM_BY_ID]
        if unknown:
            raise ValueError(f"Unknown arm IDs: {unknown}")
        selected = [ARM_BY_ID[a] for a in arms_override]
        if pair != "all":
            selected = [s for s in selected if s.pair == pair]
        return selected

    if phase in ("validation", "confirmatory_main"):
        pool = list(MAIN_ARM_SPECS)
    elif phase == "confirmatory_c5":
        pool = list(C5_ARM_SPECS)
    elif phase in ("validation_9b", "confirmatory_9b"):
        return [DONOR_REF_SPEC]
    else:
        raise ValueError(f"Unsupported phase: {phase!r}")

    if pair != "all":
        pool = [s for s in pool if s.pair == pair]
    return pool


def shard_arms_balanced(
    arms: list[Stage2ArmSpec],
    worker_id: int,
    num_workers: int,
) -> list[Stage2ArmSpec]:
    """Deterministically shard arms across workers with balanced 0.8B / 2B mix.

    Arms are ordered by pair block (``9b_to_08b`` then ``9b_to_2b``, preserving canonical
    arm order within each pair) and assigned round-robin ``idx % num_workers == worker_id``.
    Because the pair blocks run consecutively under a single round-robin cursor, every
    worker receives a disjoint slice with ``|total_i - total_j| <= 1``,
    ``|n_08b_i - n_08b_j| <= 1``, and ``|n_2b_i - n_2b_j| <= 1`` for any ``num_workers >= 1``.
    """
    if num_workers < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}")
    if worker_id < 0 or worker_id >= num_workers:
        raise ValueError(f"worker_id must be in [0, {num_workers - 1}], got {worker_id}")

    pair_order = {"9b_to_08b": 0, "9b_to_2b": 1, "donor_9b": 2}
    grouped = sorted(enumerate(arms), key=lambda kv: (pair_order.get(kv[1].pair, 99), kv[0]))
    ordered = [arm for _, arm in grouped]
    return [arm for idx, arm in enumerate(ordered) if idx % num_workers == worker_id]


def _is_subpath(candidate: Path, parent: Path) -> bool:
    cand_res = candidate.resolve()
    parent_res = parent.resolve()
    return cand_res == parent_res or parent_res in cand_res.parents


def validate_phase_paths(
    phase: str,
    isolated_dir: Path | None,
    log_dir: Path,
    output_dir: Path,
    repo_root: Path = ROOT,
) -> None:
    """Enforce strict hidden-test isolation boundaries for confirmatory phases."""
    if phase in CONFIRMATORY_PHASES:
        if isolated_dir is None:
            raise ValueError(f"--isolated-dir is REQUIRED for confirmatory phase {phase!r}")
        if _is_subpath(isolated_dir, repo_root):
            raise ValueError(
                f"ISOLATION VIOLATION: --isolated-dir ({isolated_dir.resolve()}) "
                f"must lie strictly OUTSIDE the repository ({repo_root.resolve()})"
            )
        if _is_subpath(log_dir, repo_root):
            raise ValueError(
                f"ISOLATION VIOLATION: --log-dir ({log_dir.resolve()}) for confirmatory phase "
                f"{phase!r} must lie strictly OUTSIDE the repository ({repo_root.resolve()})"
            )


def find_forbidden_output_keys(obj: Any, path_prefix: str = "") -> list[str]:
    """Recursively scan a JSON-like object for forbidden isolated text keys."""
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            full_k = f"{path_prefix}.{key_str}" if path_prefix else key_str
            if key_str in FORBIDDEN_OUTPUT_KEYS:
                hits.append(full_k)
            if key_str == "items" and isinstance(v, list):
                for idx, item in enumerate(v):
                    if isinstance(item, dict):
                        extra = sorted(set(item.keys()) - ALLOWED_COMPACT_ITEM_KEYS)
                        for ek in extra:
                            hits.append(f"{full_k}[{idx}].{ek}")
                        for ik, iv in item.items():
                            if ik not in ("item_id", "subtask") and isinstance(iv, str):
                                hits.append(f"{full_k}[{idx}].{ik}(str)")
            hits.extend(find_forbidden_output_keys(v, full_k))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(find_forbidden_output_keys(item, f"{path_prefix}[{idx}]"))
    return hits


def assert_no_isolated_text(payload: Any) -> None:
    """Raise ValueError if any forbidden text field or disallowed item field appears in payload."""
    hits = find_forbidden_output_keys(payload)
    if hits:
        raise ValueError(
            f"ISOLATION GUARD TRIGGERED: forbidden text keys found in repo-bound payload: {hits[:10]}"
        )


def atomic_write_json(
    path: Path,
    payload: dict[str, Any],
    *,
    enforce_isolation: bool = True,
) -> None:
    """Atomically write a JSON file via temp-file + fsync + os.replace."""
    if enforce_isolation:
        assert_no_isolated_text(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2) + "\n"
    with tmp_path.open("w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(raw / (1024.0 * 1024.0), 2)
    return round(raw / 1024.0, 2)


def _reset_gpu_peak_memory(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _sample_gpu_allocated_mb(device: str) -> float | None:
    if device == "cuda" and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    if device == "mps" and hasattr(torch.mps, "driver_allocated_memory"):
        return round(float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0), 2)
    return None


def _release_device_memory(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    gc.collect()


def checkpoint_sha256(ckpt_dir: Path) -> str:
    """Return single-shard SHA-256 for 1-shard checkpoints, or combined digest for multi-shard."""
    shards = sorted(ckpt_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {ckpt_dir}")
    if len(shards) == 1:
        return sha256_file(shards[0])
    h = hashlib.sha256()
    for s in shards:
        h.update(f"{s.name}:{sha256_file(s)}\n".encode("utf-8"))
    return h.hexdigest()


def get_expected_arm_sha256(spec: Stage2ArmSpec, repo_root: Path = ROOT) -> str | None:
    """Load the archived expected single-shard SHA-256 for a main arm (None for C5 or 9b_ref)."""
    if spec.is_c5 or spec.is_donor_ref:
        return None
    if spec.kind == "raw":
        return PAIR_BASE_SPECS[spec.pair]["pristine_sha256"]
    if spec.kind == "baseline_bundle":
        summary_p = repo_root / "runs" / "stage2_baselines" / "verification_summary.json"
        data = json.loads(summary_p.read_text(encoding="utf-8"))
        entry = data["verifications"][spec.pair][spec.baseline_arm]
        shard_shas = entry["shard_sha256s"]
        if len(shard_shas) != 1:
            raise ValueError(f"Expected 1 shard in baseline verification for {spec.arm_id}")
        return str(next(iter(shard_shas.values())))
    if spec.kind in ("session_c1", "session_donor"):
        assert spec.run_dir is not None and spec.verification_arm_key is not None
        ver_p = repo_root / spec.run_dir / "verification.json"
        data = json.loads(ver_p.read_text(encoding="utf-8"))
        return str(data["arms"][spec.verification_arm_key]["replay_sha256"])
    raise ValueError(f"Unknown arm kind: {spec.kind!r}")


def get_expected_arm_invariants(spec: Stage2ArmSpec, repo_root: Path = ROOT) -> dict[str, Any] | None:
    """Load archived invariants from patch_manifest.json for cross-arch BLAS verification."""
    if spec.kind not in ("session_c1", "session_donor") or spec.run_dir is None:
        return None
    manifest_name = "c1_patch_manifest.json" if spec.kind == "session_c1" else "patch_manifest.json"
    mp = repo_root / spec.run_dir / manifest_name
    if not mp.exists():
        return None
    data = json.loads(mp.read_text(encoding="utf-8"))
    inv = data.get("invariants", {})
    names = sorted(str(t["name"]) for t in inv.get("changed_tensors", []))
    return {
        "changed_tensor_names": names,
        "changed_params": int(inv["changed_params"]),
        "overall_relative_frobenius_norm": float(inv["overall_relative_frobenius_norm"]),
    }


def permute_donor_bundle_tensors(
    tensors: dict[str, torch.Tensor],
    arm_id: str,
    seed: int,
) -> dict[str, torch.Tensor]:
    """Deterministically permute every entry of each donor tensor (flat entry-wise permutation).

    Why flat entry-wise permutation (instead of row-only permutation):
      - Preserves EXACT shape, EXACT dtype, EXACT Frobenius norm ||W||_F, and EXACT 1D marginal
        entry distribution for every donor tensor.
      - Genuinely destroys ALL donor structural signals across all 8 Stage 2 mechanisms:
        * Singular-value spectrum (N008 uses ``svdvals(W)``, which is mathematically invariant to
          orthogonal row/column permutations!)
        * Signed column agreement (H016 indexes specific SwiGLU columns, which row-only
          permutation preserves!)
        * 4-tap conv1d temporal profiles (H015 computes tap RMS along dim=-1!)
        * Head-block covariance tail energy (H014)
        * RoPE vs NoPE frequency bands (N006, H017)
        * Cross-scale subspace projections (N005, N007)
    """
    out: dict[str, torch.Tensor] = {}
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().cpu().contiguous()
        digest = hashlib.sha256(f"stage2_c5:{arm_id}:{seed}:{name}".encode("utf-8")).digest()
        tensor_seed = int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)
        gen = torch.Generator(device="cpu").manual_seed(tensor_seed)
        if t.numel() <= 1:
            out[name] = (-t).contiguous()
        else:
            perm = torch.randperm(t.numel(), generator=gen)
            permuted = t.reshape(-1).index_select(0, perm).reshape(t.shape).contiguous()
            if permuted.shape != t.shape or permuted.dtype != t.dtype:
                raise AssertionError(f"Permutation altered shape/dtype for {name}")
            out[name] = permuted
    return out


def verify_replayed_checkpoint(
    *,
    base_dir: Path,
    ckpt_dir: Path,
    pair: str,
    check_all_finite: bool = True,
) -> dict[str, Any]:
    """Verify exact param count, bit-exact frozen vision tensors, and finiteness of all tensors."""
    pair_spec = PAIR_BASE_SPECS[pair]
    inv = inspect_checkpoint_inventory(ckpt_dir)
    if pair_spec["expected_params"] is not None:
        if inv["total_params"] != pair_spec["expected_params"]:
            raise AssertionError(
                f"Param count mismatch in {ckpt_dir}: {inv['total_params']} != {pair_spec['expected_params']}"
            )
    if pair_spec["expected_vision_tensors"] is not None:
        if inv["frozen_tensor_count"] != pair_spec["expected_vision_tensors"]:
            raise AssertionError(
                f"Frozen vision tensor count mismatch in {ckpt_dir}: "
                f"{inv['frozen_tensor_count']} != {pair_spec['expected_vision_tensors']}"
            )

    vision_checked = 0
    changed_tensors = 0
    changed_tensor_names: list[str] = []
    changed_params = 0
    delta_sq_sum = 0.0
    base_sq_sum = 0.0
    nonfinite_tensors: list[str] = []

    base_shards = sorted(base_dir.glob("*.safetensors"))
    ckpt_shards = sorted(ckpt_dir.glob("*.safetensors"))
    if len(base_shards) == 1 and len(ckpt_shards) == 1:
        with safe_open(str(base_shards[0]), framework="pt", device="cpu") as fb, safe_open(
            str(ckpt_shards[0]), framework="pt", device="cpu"
        ) as fc:
            base_keys = sorted(fb.keys())
            ckpt_keys = sorted(fc.keys())
            if base_keys != ckpt_keys:
                raise AssertionError(f"Tensor key set changed in {ckpt_dir}")
            for k in base_keys:
                tb = fb.get_tensor(k)
                tc = fc.get_tensor(k)
                if tb.shape != tc.shape or tb.dtype != tc.dtype:
                    raise AssertionError(f"Shape/dtype mismatch for {k}: {tc.shape}/{tc.dtype} vs {tb.shape}/{tb.dtype}")
                if check_all_finite and tc.is_floating_point() and not torch.isfinite(tc).all():
                    nonfinite_tensors.append(k)
                if k.startswith(DEFAULT_FROZEN_PREFIXES):
                    if not torch.equal(tb, tc):
                        raise AssertionError(f"Frozen vision tensor mutated: {k}")
                    vision_checked += 1
                else:
                    if not torch.equal(tb, tc):
                        changed_tensors += 1
                        changed_tensor_names.append(k)
                        diff = tc.to(torch.float32) - tb.to(torch.float32)
                        changed_params += int((tb != tc).sum().item())
                        delta_sq_sum += float(torch.sum(diff * diff).item())
                    if tb.is_floating_point():
                        bf = tb.to(torch.float32)
                        base_sq_sum += float(torch.sum(bf * bf).item())

        if pair_spec["expected_vision_tensors"] is not None:
            if vision_checked != pair_spec["expected_vision_tensors"]:
                raise AssertionError(
                    f"Bit-exact vision check count {vision_checked} != {pair_spec['expected_vision_tensors']}"
                )

    if nonfinite_tensors:
        raise AssertionError(f"Non-finite values detected in tensors: {nonfinite_tensors[:5]}")

    rel_frob = (delta_sq_sum**0.5) / max(base_sq_sum**0.5, 1e-12) if base_sq_sum > 0 else 0.0
    return {
        "total_params": int(inv["total_params"]),
        "frozen_vision_tensors_verified": int(vision_checked),
        "changed_tensor_count": int(changed_tensors),
        "changed_tensor_names": sorted(changed_tensor_names),
        "changed_params": int(changed_params),
        "overall_relative_frobenius_norm": float(rel_frob),
        "all_finite": True,
    }


@contextlib.contextmanager
def _staged_session_runner(run_dir: Path, scratch_dir: Path, tag: str) -> Iterator[Path]:
    """Stage an isolated copy of toolbox/ + session scripts and clean sys.path/sys.modules on exit."""
    with tempfile.TemporaryDirectory(prefix=f"awst_stage_{tag}_", dir=str(scratch_dir)) as td:
        tmp = Path(td)
        work_dir = tmp / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        copy_toolbox(work_dir / "toolbox")
        out_scripts = work_dir / "outputs"
        shutil.copytree(run_dir, out_scripts)

        old_sys_path = list(sys.path)
        sys.path.insert(0, str(work_dir))
        try:
            yield tmp
        finally:
            sys.path[:] = old_sys_path
            for mod_name in [
                m
                for m in list(sys.modules)
                if m == "toolbox" or m.startswith("toolbox.") or m.startswith("_awst_stage2_arm_")
            ]:
                sys.modules.pop(mod_name, None)


def _load_module(module_name: str, script_path: Path) -> Any:
    sys.modules.pop(module_name, None)
    mod_spec = importlib.util.spec_from_file_location(module_name, str(script_path))
    if mod_spec is None or mod_spec.loader is None:
        raise ImportError(f"Unable to load module spec from {script_path}")
    module = importlib.util.module_from_spec(mod_spec)
    sys.modules[module_name] = module
    mod_spec.loader.exec_module(module)
    return module


def ensure_private_scratch_dir(scratch_dir: Path) -> Path:
    """Create scratch directory with strict 0o700 permissions."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(scratch_dir, 0o700)
    return scratch_dir


def replay_arm_to_dir(
    spec: Stage2ArmSpec,
    ckpt_out_dir: Path,
    scratch_dir: Path,
    *,
    repo_root: Path = ROOT,
    verify_invariants: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Replay or resolve a Stage 2 arm checkpoint using compact bundles only (never touches 9B).

    Returns ``(checkpoint_dir_to_load, replay_metadata)``.
    For ``kind == "raw"``, ``checkpoint_dir_to_load`` is the pristine base directory directly
    (nothing is written to ``ckpt_out_dir``).
    For all modified arms, writes strictly into ``ckpt_out_dir`` (caller must clean up in ``finally``).
    """
    base_dir = repo_root / spec.base_dir
    if not base_dir.exists():
        raise FileNotFoundError(f"Base checkpoint directory missing for {spec.arm_id}: {base_dir}")

    expected_sha = get_expected_arm_sha256(spec, repo_root=repo_root)

    if spec.kind == "raw":
        actual_sha = checkpoint_sha256(base_dir)
        if expected_sha is not None and actual_sha != expected_sha:
            raise AssertionError(
                f"Pristine SHA-256 mismatch for {spec.arm_id}: {actual_sha} != {expected_sha}"
            )
        pair_spec = PAIR_BASE_SPECS[spec.pair]
        meta = {
            "arm_id": spec.arm_id,
            "pair": spec.pair,
            "kind": spec.kind,
            "checkpoint_sha256": actual_sha,
            "expected_sha256": expected_sha,
            "sha256_verified": (expected_sha is None or actual_sha == expected_sha),
            "used_sentinel_donor": False,
            "total_params": pair_spec["expected_params"],
            "frozen_vision_tensors_verified": pair_spec["expected_vision_tensors"],
            "changed_tensor_count": 0,
            "changed_params": 0,
            "overall_relative_frobenius_norm": 0.0,
            "all_finite": True,
        }
        return base_dir, meta

    if ckpt_out_dir.exists():
        shutil.rmtree(ckpt_out_dir)

    ensure_private_scratch_dir(scratch_dir)

    if spec.kind == "baseline_bundle":
        assert spec.baseline_arm is not None and spec.bundle_dir is not None
        bundle_path = repo_root / spec.bundle_dir / f"{spec.baseline_arm}_bundle.safetensors"
        manifest_path = repo_root / "runs" / "stage2_baselines" / spec.pair / f"{spec.baseline_arm}_manifest.json"
        rec = apply_stage2_baseline_bundle(
            pair=spec.pair,
            arm=spec.baseline_arm,
            recipient_dir=base_dir,
            out_dir=ckpt_out_dir,
            bundle_path=bundle_path,
            manifest_path=manifest_path,
            overwrite=True,
        )
        actual_sha = checkpoint_sha256(ckpt_out_dir)
        if expected_sha is not None and actual_sha != expected_sha:
            raise AssertionError(
                f"Baseline replay SHA-256 mismatch for {spec.arm_id}: {actual_sha} != {expected_sha}"
            )
        inv_meta = (
            verify_replayed_checkpoint(base_dir=base_dir, ckpt_dir=ckpt_out_dir, pair=spec.pair)
            if verify_invariants
            else {
                "total_params": int(rec["invariants"]["total_params"]),
                "frozen_vision_tensors_verified": int(rec["invariants"]["frozen_tensors_verified"]),
                "changed_tensor_count": int(rec["invariants"]["changed_tensor_count"]),
                "changed_params": int(rec["invariants"]["changed_params"]),
                "overall_relative_frobenius_norm": float(rec["invariants"]["overall_relative_frobenius_norm"]),
                "all_finite": True,
            }
        )
        return ckpt_out_dir, {
            "arm_id": spec.arm_id,
            "pair": spec.pair,
            "kind": spec.kind,
            "checkpoint_sha256": actual_sha,
            "expected_sha256": expected_sha,
            "sha256_verified": True,
            "bundle_path": str(bundle_path.relative_to(repo_root)),
            "used_sentinel_donor": True,
            **inv_meta,
        }

    assert spec.run_dir is not None and spec.script_name is not None and spec.func_name is not None
    run_dir_abs = repo_root / spec.run_dir

    with _staged_session_runner(run_dir_abs, scratch_dir, spec.arm_id) as stage_tmp:
        script_copy = stage_tmp / "work" / "outputs" / spec.script_name
        mod = _load_module(f"_awst_stage2_arm_{spec.arm_id.lower()}", script_copy)
        fn = getattr(mod, spec.func_name)
        tmp_manifest = stage_tmp / "patch_manifest.json"
        sentinel_donor = stage_tmp / "DO_NOT_TOUCH_INACCESSIBLE_DONOR_9B"

        if spec.kind == "session_c1":
            fn(str(base_dir), str(ckpt_out_dir), str(tmp_manifest))
            used_bundle_rel: str | None = None
        elif spec.kind == "session_donor":
            assert spec.bundle_dir is not None
            bundle_dir_abs = repo_root / spec.bundle_dir
            if not bundle_dir_abs.exists():
                raise FileNotFoundError(f"Portable donor bundle dir missing for {spec.arm_id}: {bundle_dir_abs}")
            fn(
                str(sentinel_donor),
                str(base_dir),
                str(ckpt_out_dir),
                str(tmp_manifest),
                donor_override_dir=str(bundle_dir_abs),
            )
            used_bundle_rel = spec.bundle_dir
        elif spec.kind == "c5":
            assert spec.bundle_dir is not None and spec.c5_seed is not None and spec.parent_arm_id is not None
            bundle_file = repo_root / spec.bundle_dir / "donor_bundle.safetensors"
            if not bundle_file.exists():
                raise FileNotFoundError(f"Compact donor bundle missing for {spec.arm_id}: {bundle_file}")
            raw_tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(bundle_file), framework="pt", device="cpu") as f:
                for k in f.keys():
                    raw_tensors[k] = f.get_tensor(k)
            perm_tensors = permute_donor_bundle_tensors(
                raw_tensors,
                arm_id=spec.parent_arm_id,
                seed=spec.c5_seed,
            )
            perm_bundle_dir = stage_tmp / "c5_perm_bundle"
            perm_bundle_dir.mkdir(parents=True, exist_ok=True)
            save_file(perm_tensors, str(perm_bundle_dir / "donor_bundle.safetensors"))
            del raw_tensors, perm_tensors

            fn(
                str(sentinel_donor),
                str(base_dir),
                str(ckpt_out_dir),
                str(tmp_manifest),
                donor_override_dir=str(perm_bundle_dir),
            )
            used_bundle_rel = spec.bundle_dir
        else:
            raise ValueError(f"Unsupported arm kind: {spec.kind!r}")

    actual_sha = checkpoint_sha256(ckpt_out_dir)
    need_inv = verify_invariants or (expected_sha is not None and actual_sha != expected_sha)
    inv_meta = (
        verify_replayed_checkpoint(base_dir=base_dir, ckpt_dir=ckpt_out_dir, pair=spec.pair)
        if need_inv
        else {"all_finite": True}
    )

    sha_match_mode = "bit_exact" if (expected_sha is None or actual_sha == expected_sha) else "mismatch"
    rel_frob_rel_diff: float | None = 0.0 if sha_match_mode == "bit_exact" else None
    changed_params_rel_diff: float | None = 0.0 if sha_match_mode == "bit_exact" else None

    if expected_sha is not None and actual_sha != expected_sha:
        if sys.platform == "darwin":
            raise AssertionError(
                f"Replay SHA-256 mismatch for {spec.arm_id}: {actual_sha} != {expected_sha}"
            )
        exp_inv = get_expected_arm_invariants(spec, repo_root=repo_root)
        if exp_inv is None:
            raise AssertionError(
                f"Replay SHA-256 mismatch for {spec.arm_id} (no archived manifest for cross-arch check): "
                f"{actual_sha} != {expected_sha}"
            )
        actual_names = inv_meta.get("changed_tensor_names", [])
        if actual_names != exp_inv["changed_tensor_names"]:
            raise AssertionError(
                f"Cross-arch replay changed tensor set mismatch for {spec.arm_id}: "
                f"{actual_names} != {exp_inv['changed_tensor_names']}"
            )
        actual_rf = float(inv_meta["overall_relative_frobenius_norm"])
        exp_rf = float(exp_inv["overall_relative_frobenius_norm"])
        rel_frob_rel_diff = abs(actual_rf - exp_rf) / max(exp_rf, 1e-12)
        actual_cp = int(inv_meta["changed_params"])
        exp_cp = int(exp_inv["changed_params"])
        changed_params_rel_diff = abs(actual_cp - exp_cp) / max(exp_cp, 1)
        if rel_frob_rel_diff > 5e-4 or changed_params_rel_diff > 5e-3:
            raise AssertionError(
                f"Cross-arch replay tolerance exceeded for {spec.arm_id}: "
                f"rel_frob={actual_rf:.8f} vs {exp_rf:.8f} (rel_diff={rel_frob_rel_diff:.2e}), "
                f"changed_params={actual_cp} vs {exp_cp} (rel_diff={changed_params_rel_diff:.2e})"
            )
        sha_match_mode = "cross_arch_blas_ulp_verified"
        print(
            f"[CROSS-ARCH BLAS VERIFIED] {spec.arm_id}: {sys.platform} sha={actual_sha[:12]} "
            f"(macOS ref={expected_sha[:12]}), exact {len(actual_names)} tensors, "
            f"rel_frob={actual_rf:.6f} vs {exp_rf:.6f} (diff={rel_frob_rel_diff:.2e}), "
            f"changed_params={actual_cp} vs {exp_cp}",
            flush=True,
        )

    meta = {
        "arm_id": spec.arm_id,
        "pair": spec.pair,
        "kind": spec.kind,
        "checkpoint_sha256": actual_sha,
        "expected_sha256": expected_sha,
        "sha256_verified": True,
        "sha256_match_mode": sha_match_mode,
        "rel_frob_rel_diff": rel_frob_rel_diff,
        "changed_params_rel_diff": changed_params_rel_diff,
        "bundle_dir": used_bundle_rel,
        "c5_seed": spec.c5_seed,
        "c5_permutation_mode": "flat_entrywise_norm_preserving" if spec.is_c5 else None,
        "used_sentinel_donor": spec.kind in ("session_donor", "c5"),
        **{k: v for k, v in inv_meta.items() if k != "changed_tensor_names"},
    }
    return ckpt_out_dir, meta


def load_task_dataset(
    task: EvalTaskSpec,
    phase: str,
    *,
    validation_dir: Path,
    isolated_dir: Path | None,
    verify_sha256: bool = True,
) -> tuple[list[dict[str, Any]], str | None]:
    """Load exact deterministic item rows for a JSONL evaluation task."""
    assert task.kind == "jsonl" and task.dataset_filename is not None
    if phase in CONFIRMATORY_PHASES:
        if isolated_dir is None:
            raise ValueError(f"isolated_dir is required for phase {phase!r}")
        ds_path = isolated_dir / task.dataset_filename
    else:
        ds_path = validation_dir / task.dataset_filename

    if not ds_path.exists():
        raise FileNotFoundError(f"Dataset file not found for task {task.task_name}: {ds_path}")

    ds_sha = sha256_file(ds_path)
    if verify_sha256 and phase in CONFIRMATORY_PHASES and task.dataset_filename in ISOLATED_DATASET_SHA256:
        expected_ds_sha = ISOLATED_DATASET_SHA256[task.dataset_filename]
        if ds_sha != expected_ds_sha:
            raise AssertionError(
                f"Isolated dataset SHA-256 mismatch for {task.dataset_filename}: "
                f"{ds_sha} != {expected_ds_sha}"
            )

    if task.per_subskill_limit is not None:
        rows = load_dataset_rows(ds_path, per_subskill_limit=task.per_subskill_limit)
    else:
        rows = load_dataset_rows(ds_path)

    if task.subskill_filter is not None:
        rows = [r for r in rows if r.get("subskill") == task.subskill_filter]
    if task.stride is not None:
        rows = rows[:: task.stride]
    if task.limit is not None:
        rows = rows[: task.limit]

    if task.expected_n > 0 and len(rows) != task.expected_n:
        raise AssertionError(
            f"Task {task.task_name} expected {task.expected_n} rows from {ds_path}, got {len(rows)}"
        )
    return rows, ds_sha


def load_resumable_jsonl_safe(log_path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    """Load valid completed JSONL records, tolerating a partial trailing line after a hard crash."""
    if not log_path.exists():
        return [], set()
    records: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    lines = log_path.read_text(encoding="utf-8").splitlines()
    valid_lines: list[str] = []
    truncated_tail = False
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except json.JSONDecodeError:
            if idx == len(lines) - 1:
                truncated_tail = True
                break
            raise
        rid = str(rec["id"])
        if rid in completed_ids:
            continue
        completed_ids.add(rid)
        records.append(rec)
        valid_lines.append(stripped)

    if truncated_tail:
        tmp = log_path.with_name(f".{log_path.name}.repair.{os.getpid()}")
        tmp.write_text("\n".join(valid_lines) + ("\n" if valid_lines else ""), encoding="utf-8")
        os.replace(tmp, log_path)
    return records, completed_ids


def _compact_item_record(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "item_id": str(rec["id"]),
        "subtask": rec.get("subskill") if rec.get("subskill") is not None else rec.get("category"),
        "correct": bool(rec["correct"]),
        "truncated": bool(rec.get("truncated", False)),
        "looped": bool(rec.get("repetition_loop", False)),
        "gen_tokens": int(rec.get("generated_tokens", 0)),
        "elapsed_s": round(float(rec.get("latency_sec", 0.0)), 4),
    }


def _evaluate_jsonl_task(
    *,
    model: Any,
    tokenizer: Any,
    device: str,
    dtype_name: str,
    arm_id: str,
    checkpoint_sha256_val: str,
    task: EvalTaskSpec,
    rows: list[dict[str, Any]],
    dataset_sha256: str | None,
    log_path: Path,
    resume: bool,
    progress_every: int = 25,
) -> dict[str, Any]:
    """Run greedy nothink generation on a JSONL task with crash-safe item-level resume."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if resume and log_path.exists():
        records, completed_ids = load_resumable_jsonl_safe(log_path)
        file_mode = "a"
    else:
        records = []
        completed_ids = set()
        file_mode = "w"

    _reset_gpu_peak_memory(device)
    peak_gpu_mb = _sample_gpu_allocated_mb(device) or 0.0
    t_wall_start = time.perf_counter()
    new_items = 0
    new_tokens = 0
    total_n = len(rows)

    with log_path.open(file_mode, encoding="utf-8") as lf, torch.inference_mode():
        for item in rows:
            rid = str(item["id"])
            if rid in completed_ids:
                continue

            prompt_text = format_prompt(
                tokenizer,
                str(item["prompt"]),
                enable_thinking=False,
                grader=task.grader,
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
            input_len = int(inputs["input_ids"].shape[1])

            t0 = time.perf_counter()
            out_ids = model.generate(
                **inputs,
                max_new_tokens=task.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            elapsed = time.perf_counter() - t0
            cur_mb = _sample_gpu_allocated_mb(device)
            if cur_mb is not None:
                peak_gpu_mb = max(peak_gpu_mb, cur_mb)

            gen_ids = out_ids[0][input_len:]
            gen_len = int(gen_ids.shape[0])
            new_tokens += gen_len
            new_items += 1

            eos_id = tokenizer.eos_token_id
            last_tok = int(gen_ids[-1].item()) if gen_len > 0 else None
            truncated = (gen_len >= task.max_new_tokens) and (eos_id is None or last_tok != eos_id)

            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            correct, pred_norm, parse_method = grade_answer(
                gen_text, str(item["answer"]), grader=task.grader
            )
            loop_flag = detect_repetition_loop(gen_text)

            rec = {
                "id": rid,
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
                sess_sec = max(time.perf_counter() - t_wall_start, 1e-6)
                sess_tok_s = new_tokens / sess_sec
                acc_so_far = sum(1 for r in records if r["correct"]) / done_n
                eta_min = ((total_n - done_n) * (sess_sec / max(new_items, 1))) / 60.0
                print(
                    f"[{arm_id}] {task.task_name} {done_n}/{total_n} "
                    f"pass@1={acc_so_far:.4f} tok/s={sess_tok_s:.2f} eta={eta_min:.1f}m",
                    flush=True,
                )

    # Align records strictly to canonical row order
    rec_by_id = {str(r["id"]): r for r in records}
    ordered_records = [rec_by_id[str(r["id"])] for r in rows]

    total_tokens = sum(int(r.get("generated_tokens", 0)) for r in ordered_records)
    total_lat = sum(float(r.get("latency_sec", 0.0)) for r in ordered_records)
    metrics = compute_eval_metrics(ordered_records)

    return {
        "schema_version": "stage2_cuda_task_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "arm_id": arm_id,
        "task_name": task.task_name,
        "task_kind": task.kind,
        "checkpoint_sha256": checkpoint_sha256_val,
        "dataset_sha256": dataset_sha256,
        "device": device,
        "dtype": dtype_name,
        "enable_thinking": False,
        "do_sample": False,
        "max_new_tokens": task.max_new_tokens,
        "grader": task.grader,
        "n_items": len(ordered_records),
        "metrics": metrics,
        "total_generated_tokens": total_tokens,
        "eval_sec": round(total_lat, 3),
        "tokens_per_sec": round(total_tokens / max(total_lat, 1e-6), 2),
        "peak_gpu_allocated_mb": round(peak_gpu_mb, 2) if device in ("cuda", "mps") else None,
        "peak_rss_mb": _peak_rss_mb(),
        "items": [_compact_item_record(r) for r in ordered_records],
    }


def _evaluate_retention_task(
    *,
    model: Any,
    tokenizer: Any,
    device: str,
    dtype_name: str,
    arm_id: str,
    checkpoint_sha256_val: str,
    task: EvalTaskSpec,
    log_path: Path,
    resume: bool,
) -> dict[str, Any]:
    """Run the 30-item deterministic IFEval-style retention suite with item-level resume."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if resume and log_path.exists():
        records, completed_ids = load_resumable_jsonl_safe(log_path)
        file_mode = "a"
    else:
        records = []
        completed_ids = set()
        file_mode = "w"

    _reset_gpu_peak_memory(device)
    peak_gpu_mb = _sample_gpu_allocated_mb(device) or 0.0

    with log_path.open(file_mode, encoding="utf-8") as lf, torch.inference_mode():
        for rtask in RETENTION_PROMPTS:
            if rtask.task_id in completed_ids:
                continue
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": rtask.prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
            prompt_len = int(inputs["input_ids"].shape[1])
            t0 = time.perf_counter()
            out_ids = model.generate(
                **inputs,
                max_new_tokens=task.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            elapsed = time.perf_counter() - t0
            cur_mb = _sample_gpu_allocated_mb(device)
            if cur_mb is not None:
                peak_gpu_mb = max(peak_gpu_mb, cur_mb)

            gen_ids = out_ids[0][prompt_len:]
            gen_len = int(gen_ids.shape[0])
            eos_id = tokenizer.eos_token_id
            last_tok = int(gen_ids[-1].item()) if gen_len > 0 else None
            truncated = (gen_len >= task.max_new_tokens) and (eos_id is None or last_tok != eos_id)
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            ok, detail = rtask.check(text)
            loop_flag = detect_repetition_loop(text)

            rec = {
                "id": rtask.task_id,
                "category": rtask.category,
                "correct": bool(ok),
                "truncated": bool(truncated),
                "repetition_loop": bool(loop_flag),
                "detail": detail,
                "generated_tokens": gen_len,
                "latency_sec": round(elapsed, 4),
                "response_text": text,
            }
            records.append(rec)
            completed_ids.add(rtask.task_id)
            lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            lf.flush()

    rec_by_id = {str(r["id"]): r for r in records}
    ordered_records = [rec_by_id[t.task_id] for t in RETENTION_PROMPTS]
    by_cat: dict[str, list[bool]] = {}
    for r in ordered_records:
        by_cat.setdefault(str(r["category"]), []).append(bool(r["correct"]))
    passed = sum(1 for r in ordered_records if r["correct"])
    n = len(ordered_records)
    total_tokens = sum(int(r.get("generated_tokens", 0)) for r in ordered_records)
    total_lat = sum(float(r.get("latency_sec", 0.0)) for r in ordered_records)

    return {
        "schema_version": "stage2_cuda_task_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "arm_id": arm_id,
        "task_name": task.task_name,
        "task_kind": task.kind,
        "checkpoint_sha256": checkpoint_sha256_val,
        "device": device,
        "dtype": dtype_name,
        "enable_thinking": False,
        "do_sample": False,
        "max_new_tokens": task.max_new_tokens,
        "n_items": n,
        "metrics": {
            "n": n,
            "passed_count": passed,
            "pass_rate": passed / max(n, 1),
            "pass_at_1": passed / max(n, 1),
            "by_category": {
                cat: {
                    "n": len(vals),
                    "passed_count": sum(vals),
                    "pass_rate": sum(vals) / len(vals),
                }
                for cat, vals in sorted(by_cat.items())
            },
            "avg_output_tokens": total_tokens / max(n, 1),
        },
        "total_generated_tokens": total_tokens,
        "eval_sec": round(total_lat, 3),
        "tokens_per_sec": round(total_tokens / max(total_lat, 1e-6), 2),
        "peak_gpu_allocated_mb": round(peak_gpu_mb, 2) if device in ("cuda", "mps") else None,
        "peak_rss_mb": _peak_rss_mb(),
        "items": [_compact_item_record(r) for r in ordered_records],
    }


def _evaluate_perplexity_task(
    *,
    model: Any,
    tokenizer: Any,
    device: str,
    dtype_name: str,
    arm_id: str,
    checkpoint_sha256_val: str,
    task: EvalTaskSpec,
) -> dict[str, Any]:
    """Run teacher-forced perplexity across the 10 general English prose passages."""
    _reset_gpu_peak_memory(device)
    ppl = evaluate_perplexity(model=model, tokenizer=tokenizer, device=device)
    peak_gpu_mb = _sample_gpu_allocated_mb(device)
    return {
        "schema_version": "stage2_cuda_task_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "arm_id": arm_id,
        "task_name": task.task_name,
        "task_kind": task.kind,
        "checkpoint_sha256": checkpoint_sha256_val,
        "device": device,
        "dtype": dtype_name,
        "n_items": int(ppl["n_passages"]),
        "metrics": ppl,
        "eval_sec": float(ppl["eval_sec"]),
        "peak_gpu_allocated_mb": round(peak_gpu_mb, 2) if peak_gpu_mb is not None else None,
        "peak_rss_mb": _peak_rss_mb(),
        "items": [],
    }


def _task_output_path(output_dir: Path, arm_id: str, task_name: str) -> Path:
    return output_dir / "tasks" / f"{arm_id}__{task_name}.json"


def _arm_output_path(output_dir: Path, arm_id: str) -> Path:
    return output_dir / "arms" / f"{arm_id}.json"


def _load_valid_task_result(
    path: Path,
    *,
    expected_arm_id: str,
    expected_task_name: str,
    expected_n: int,
    expected_sha256: str | None,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if data.get("arm_id") != expected_arm_id or data.get("task_name") != expected_task_name:
        return None
    if expected_n > 0 and data.get("n_items") != expected_n:
        return None
    if expected_sha256 is not None and data.get("checkpoint_sha256") != expected_sha256:
        return None
    if data.get("task_kind") != "perplexity" and len(data.get("items", [])) != expected_n:
        return None
    return data


def _build_arm_payload(
    *,
    spec: Stage2ArmSpec,
    phase: str,
    device: str,
    dtype_name: str,
    replay_meta: dict[str, Any],
    task_results: dict[str, dict[str, Any]],
    load_sec: float | None,
    arm_wall_sec: float,
) -> dict[str, Any]:
    peak_gpu_vals = [
        float(t["peak_gpu_allocated_mb"])
        for t in task_results.values()
        if t.get("peak_gpu_allocated_mb") is not None
    ]
    total_gen_tokens = sum(int(t.get("total_generated_tokens", 0)) for t in task_results.values())
    total_eval_sec = sum(float(t.get("eval_sec", 0.0)) for t in task_results.values())
    return {
        "schema_version": "stage2_cuda_arm_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "arm_id": spec.arm_id,
        "pair": spec.pair,
        "kind": spec.kind,
        "track": spec.track,
        "editor": spec.editor,
        "session": spec.session,
        "parent_arm_id": spec.parent_arm_id,
        "c5_seed": spec.c5_seed,
        "device": device,
        "dtype": dtype_name,
        "enable_thinking": False,
        "do_sample": False,
        "checkpoint_sha256": replay_meta["checkpoint_sha256"],
        "replay_verification": replay_meta,
        "load_sec": round(load_sec, 3) if load_sec is not None else None,
        "arm_wall_sec": round(arm_wall_sec, 3),
        "total_generated_tokens": total_gen_tokens,
        "overall_tokens_per_sec": round(total_gen_tokens / max(total_eval_sec, 1e-6), 2)
        if total_gen_tokens > 0
        else None,
        "peak_gpu_allocated_mb": round(max(peak_gpu_vals), 2) if peak_gpu_vals else None,
        "peak_rss_mb": _peak_rss_mb(),
        "tasks": task_results,
    }


def evaluate_single_arm(
    *,
    spec: Stage2ArmSpec,
    phase: str,
    tasks: tuple[EvalTaskSpec, ...],
    device: str,
    dtype_name: str,
    scratch_dir: Path,
    output_dir: Path,
    log_dir: Path,
    validation_dir: Path,
    isolated_dir: Path | None,
    resume: bool,
    repo_root: Path = ROOT,
    verify_dataset_sha256: bool = True,
    model_loader: Any = load_model_and_tokenizer,
) -> dict[str, Any]:
    """Replay, verify, evaluate all phase tasks for one arm, write atomic JSON, and clean scratch."""
    expected_sha = get_expected_arm_sha256(spec, repo_root=repo_root)

    # Fast-path full resume for main arms with known expected SHA-256 (supports cross-arch verified arms too)
    if resume and expected_sha is not None:
        arm_p = _arm_output_path(output_dir, spec.arm_id)
        if arm_p.exists():
            existing_arm = json.loads(arm_p.read_text(encoding="utf-8"))
            cached_sha = existing_arm.get("checkpoint_sha256")
            rv = existing_arm.get("replay_verification", {})
            if (
                isinstance(cached_sha, str)
                and (
                    cached_sha == expected_sha
                    or (
                        rv.get("sha256_verified") is True
                        and rv.get("expected_sha256") == expected_sha
                    )
                )
            ):
                all_cached = True
                for task in tasks:
                    tp = _task_output_path(output_dir, spec.arm_id, task.task_name)
                    loaded = _load_valid_task_result(
                        tp,
                        expected_arm_id=spec.arm_id,
                        expected_task_name=task.task_name,
                        expected_n=task.expected_n,
                        expected_sha256=cached_sha,
                    )
                    if loaded is None:
                        all_cached = False
                        break
                if all_cached:
                    print(
                        f"[RESUME SKIP] {spec.arm_id}: all {len(tasks)} tasks complete (sha={cached_sha[:12]})",
                        flush=True,
                    )
                    return existing_arm

    ensure_private_scratch_dir(scratch_dir)
    ckpt_tmp_dir = scratch_dir / f"ckpt_{spec.arm_id}_pid{os.getpid()}"
    model = None
    tokenizer = None
    t_arm_start = time.perf_counter()

    try:
        ckpt_dir, replay_meta = replay_arm_to_dir(
            spec,
            ckpt_out_dir=ckpt_tmp_dir,
            scratch_dir=scratch_dir,
            repo_root=repo_root,
            verify_invariants=True,
        )
        actual_sha = str(replay_meta["checkpoint_sha256"])

        task_results: dict[str, dict[str, Any]] = {}
        pending_tasks: list[EvalTaskSpec] = []
        for task in tasks:
            tp = _task_output_path(output_dir, spec.arm_id, task.task_name)
            loaded = (
                _load_valid_task_result(
                    tp,
                    expected_arm_id=spec.arm_id,
                    expected_task_name=task.task_name,
                    expected_n=task.expected_n,
                    expected_sha256=actual_sha,
                )
                if resume
                else None
            )
            if loaded is not None:
                task_results[task.task_name] = loaded
            else:
                pending_tasks.append(task)

        load_sec: float | None = None
        if pending_tasks:
            model, tokenizer, actual_dev, load_sec = model_loader(
                ckpt_dir, device=device, dtype_name=dtype_name
            )
            if actual_dev == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif actual_dev == "mps" and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()

            arm_log_dir = log_dir / spec.arm_id
            arm_log_dir.mkdir(parents=True, exist_ok=True)

            for task in pending_tasks:
                tp = _task_output_path(output_dir, spec.arm_id, task.task_name)
                if task.kind == "jsonl":
                    rows, ds_sha = load_task_dataset(
                        task,
                        phase=phase,
                        validation_dir=validation_dir,
                        isolated_dir=isolated_dir,
                        verify_sha256=verify_dataset_sha256,
                    )
                    t_res = _evaluate_jsonl_task(
                        model=model,
                        tokenizer=tokenizer,
                        device=actual_dev,
                        dtype_name=dtype_name,
                        arm_id=spec.arm_id,
                        checkpoint_sha256_val=actual_sha,
                        task=task,
                        rows=rows,
                        dataset_sha256=ds_sha,
                        log_path=arm_log_dir / f"{task.task_name}.jsonl",
                        resume=resume,
                    )
                elif task.kind == "retention":
                    t_res = _evaluate_retention_task(
                        model=model,
                        tokenizer=tokenizer,
                        device=actual_dev,
                        dtype_name=dtype_name,
                        arm_id=spec.arm_id,
                        checkpoint_sha256_val=actual_sha,
                        task=task,
                        log_path=arm_log_dir / f"{task.task_name}.jsonl",
                        resume=resume,
                    )
                elif task.kind == "perplexity":
                    t_res = _evaluate_perplexity_task(
                        model=model,
                        tokenizer=tokenizer,
                        device=actual_dev,
                        dtype_name=dtype_name,
                        arm_id=spec.arm_id,
                        checkpoint_sha256_val=actual_sha,
                        task=task,
                    )
                else:
                    raise ValueError(f"Unknown task kind: {task.kind!r}")

                atomic_write_json(tp, t_res, enforce_isolation=True)
                task_results[task.task_name] = t_res
        else:
            actual_dev = device

        ordered_task_results = {t.task_name: task_results[t.task_name] for t in tasks}
        arm_payload = _build_arm_payload(
            spec=spec,
            phase=phase,
            device=actual_dev,
            dtype_name=dtype_name,
            replay_meta=replay_meta,
            task_results=ordered_task_results,
            load_sec=load_sec,
            arm_wall_sec=time.perf_counter() - t_arm_start,
        )
        atomic_write_json(_arm_output_path(output_dir, spec.arm_id), arm_payload, enforce_isolation=True)
        print(
            f"[ARM DONE] {spec.arm_id}: sha={actual_sha[:12]} "
            f"tasks={len(ordered_task_results)} wall={arm_payload['arm_wall_sec']}s "
            f"vram_mb={arm_payload['peak_gpu_allocated_mb']} tok/s={arm_payload['overall_tokens_per_sec']}",
            flush=True,
        )
        return arm_payload
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        _release_device_memory(device)
        if spec.kind != "raw" and ckpt_tmp_dir.exists():
            shutil.rmtree(ckpt_tmp_dir)


def run_verify_replay_only(
    scratch_dir: Path,
    *,
    pair: str = "all",
    arms_override: list[str] | None = None,
    repo_root: Path = ROOT,
) -> dict[str, Any]:
    """Replay & verify all 20 main arms + 24 3-seed C5 controls from portable bundles alone."""
    ensure_private_scratch_dir(scratch_dir)

    if arms_override:
        main_specs = [ARM_BY_ID[a] for a in arms_override if not ARM_BY_ID[a].is_c5 and not ARM_BY_ID[a].is_donor_ref]
        c5_specs = [ARM_BY_ID[a] for a in arms_override if ARM_BY_ID[a].is_c5]
    else:
        main_specs = [s for s in MAIN_ARM_SPECS if pair == "all" or s.pair == pair]
        c5_specs = [s for s in C5_ARM_SPECS if pair == "all" or s.pair == pair]

    main_results: dict[str, dict[str, Any]] = {}
    c5_results: dict[str, dict[str, Any]] = {}

    for spec in main_specs:
        tmp_dir = scratch_dir / f"verify_{spec.arm_id}_pid{os.getpid()}"
        try:
            _, meta = replay_arm_to_dir(
                spec,
                ckpt_out_dir=tmp_dir,
                scratch_dir=scratch_dir,
                repo_root=repo_root,
                verify_invariants=True,
            )
            main_results[spec.arm_id] = meta
            print(
                f"[REPLAY OK] {spec.arm_id}: sha={meta['checkpoint_sha256'][:12]} "
                f"params={meta['total_params']} vision={meta['frozen_vision_tensors_verified']} "
                f"changed={meta['changed_params']} rel_frob={meta['overall_relative_frobenius_norm']:.6f}",
                flush=True,
            )
        finally:
            if spec.kind != "raw" and tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            gc.collect()

    # Verify all C5 controls + distinctness vs C0_raw, vs unscrambled main arm, and across seeds
    c5_by_parent: dict[str, list[Stage2ArmSpec]] = {}
    for spec in c5_specs:
        assert spec.parent_arm_id is not None
        c5_by_parent.setdefault(spec.parent_arm_id, []).append(spec)

    for parent_id, seed_specs in c5_by_parent.items():
        parent_spec = ARM_BY_ID[parent_id]
        parent_sha = (
            main_results[parent_id]["checkpoint_sha256"]
            if parent_id in main_results
            else get_expected_arm_sha256(parent_spec, repo_root=repo_root)
        )
        c0_sha = PAIR_BASE_SPECS[parent_spec.pair]["pristine_sha256"]
        seed_shas: dict[int, str] = {}

        for spec in seed_specs:
            assert spec.c5_seed is not None
            tmp_dir = scratch_dir / f"verify_{spec.arm_id}_pid{os.getpid()}"
            try:
                _, meta = replay_arm_to_dir(
                    spec,
                    ckpt_out_dir=tmp_dir,
                    scratch_dir=scratch_dir,
                    repo_root=repo_root,
                    verify_invariants=True,
                )
                c5_sha = str(meta["checkpoint_sha256"])
                if c5_sha == c0_sha:
                    raise AssertionError(f"C5 {spec.arm_id} collapsed to pristine C0_raw SHA-256 ({c0_sha})")
                if parent_sha is not None and c5_sha == parent_sha:
                    raise AssertionError(f"C5 {spec.arm_id} collapsed to unscrambled {parent_id} SHA-256 ({parent_sha})")
                if meta["changed_params"] <= 0:
                    raise AssertionError(f"C5 {spec.arm_id} modified 0 parameters")
                seed_shas[spec.c5_seed] = c5_sha
                meta["distinct_from_c0_raw"] = True
                meta["distinct_from_parent_arm"] = True
                c5_results[spec.arm_id] = meta
                print(
                    f"[C5 OK]     {spec.arm_id}: sha={c5_sha[:12]} "
                    f"params={meta['total_params']} vision={meta['frozen_vision_tensors_verified']} "
                    f"changed={meta['changed_params']} rel_frob={meta['overall_relative_frobenius_norm']:.6f}",
                    flush=True,
                )
            finally:
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir)
                gc.collect()

        if len(set(seed_shas.values())) != len(seed_specs):
            raise AssertionError(f"C5 seed collision for {parent_id}: {seed_shas}")

    leftovers = list(scratch_dir.iterdir())
    if leftovers:
        raise AssertionError(f"Leftover files in scratch_dir {scratch_dir}: {[p.name for p in leftovers]}")

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "main_arms_verified": len(main_results),
        "c5_arms_verified": len(c5_results),
        "scratch_dir_clean": True,
        "main_arms": main_results,
        "c5_arms": c5_results,
    }


def _parse_arms_csv(arms_arg: str | None) -> list[str] | None:
    if not arms_arg:
        return None
    return [a.strip() for a in arms_arg.split(",") if a.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=VALID_PHASES,
        default="validation",
        help="Evaluation phase to run.",
    )
    parser.add_argument(
        "--pair",
        choices=("all", "9b_to_08b", "9b_to_2b"),
        default="all",
        help="Filter arms by Stage 2 transfer pair.",
    )
    parser.add_argument(
        "--arms",
        default=None,
        help="Optional comma-separated explicit arm IDs to run.",
    )
    parser.add_argument("--worker-id", type=int, default=0, help="0-indexed parallel worker ID.")
    parser.add_argument("--num-workers", type=int, default=1, help="Total parallel workers.")
    parser.add_argument("--resume", action="store_true", help="Resume completed tasks and partial item logs.")
    parser.add_argument(
        "--device",
        choices=("cuda", "mps", "cpu"),
        default="cuda",
        help="Execution device (default: cuda; use mps for 9b_ref on MacBook).",
    )
    parser.add_argument("--dtype", default="bfloat16", help="Model precision dtype (default: bfloat16).")
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=Path("/tmp/awst_kdu"),
        help="Private 0o700 scratch directory for ephemeral checkpoint replay.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for clean zero-text task/arm JSON results.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Directory for raw per-item JSONL logs (MUST be outside repo for confirmatory phases).",
    )
    parser.add_argument(
        "--isolated-dir",
        type=Path,
        default=None,
        help="External isolated evaluation dataset directory (REQUIRED for confirmatory phases).",
    )
    parser.add_argument(
        "--validation-dir",
        type=Path,
        default=ROOT / "data" / "validation",
        help="In-repo validation dataset directory.",
    )
    parser.add_argument(
        "--verify-replay-only",
        action="store_true",
        help="Dry-run: verify portable bundle replay of all main + C5 arms without LLM inference.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    arms_override = _parse_arms_csv(args.arms)

    if args.verify_replay_only:
        report = run_verify_replay_only(
            scratch_dir=args.scratch_dir,
            pair=args.pair,
            arms_override=arms_override,
        )
        print(
            json.dumps(
                {
                    "main_arms_verified": report["main_arms_verified"],
                    "c5_arms_verified": report["c5_arms_verified"],
                    "scratch_dir_clean": report["scratch_dir_clean"],
                },
                indent=2,
            ),
            flush=True,
        )
        return

    phase: str = args.phase
    output_dir = args.output_dir or (ROOT / "runs" / f"stage2_eval_{phase}")
    if args.log_dir is not None:
        log_dir = args.log_dir
    elif phase in CONFIRMATORY_PHASES:
        log_dir = args.scratch_dir / f"logs_{phase}"
    else:
        log_dir = ROOT / "runs" / "logs" / f"stage2_{phase}"

    validate_phase_paths(
        phase=phase,
        isolated_dir=args.isolated_dir,
        log_dir=log_dir,
        output_dir=output_dir,
        repo_root=ROOT,
    )

    device = args.device
    if phase in ("validation_9b", "confirmatory_9b") and "--device" not in (argv or sys.argv[1:]):
        device = "mps"

    all_phase_arms = select_arms_for_phase(phase=phase, pair=args.pair, arms_override=arms_override)
    assigned_arms = shard_arms_balanced(all_phase_arms, args.worker_id, args.num_workers)
    tasks = get_phase_tasks(phase)
    items_per_arm = sum(t.expected_n for t in tasks)

    print(
        f"[STAGE2 EVAL] phase={phase} device={device} dtype={args.dtype} "
        f"worker={args.worker_id}/{args.num_workers} assigned={len(assigned_arms)}/{len(all_phase_arms)} "
        f"est_items={len(assigned_arms) * items_per_arm} arms={[a.arm_id for a in assigned_arms]}",
        flush=True,
    )

    for spec in assigned_arms:
        evaluate_single_arm(
            spec=spec,
            phase=phase,
            tasks=tasks,
            device=device,
            dtype_name=args.dtype,
            scratch_dir=args.scratch_dir,
            output_dir=output_dir,
            log_dir=log_dir,
            validation_dir=args.validation_dir,
            isolated_dir=args.isolated_dir,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
