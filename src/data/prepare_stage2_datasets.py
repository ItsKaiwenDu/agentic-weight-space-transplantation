"""Generate Stage 2 dev/val splits inside repo and isolated test splits strictly outside repo."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset

from src.data.synthetic_hard import generate_hard_split, normalize_prompt
from src.evaluation.math_grader import extract_last_boxed


DEFAULT_ISOLATED_DIR = Path("/Users/kaiwendu/.awst_isolated_eval")

HENDRYCKS_MATH_CONFIGS: tuple[str, ...] = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)

MATH_TRAIN_SAMPLE_SEED = 20260501


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "count": len(rows), "sha256": digest}


def _normalize_level(raw_level: Any) -> int | str:
    if isinstance(raw_level, int):
        return raw_level
    s = str(raw_level).strip()
    m = re.search(r"(\d+)", s)
    if m:
        return int(m.group(1))
    return s


def _load_hendrycks_math_train() -> tuple[str, list[dict[str, Any]]]:
    """Load the official 7,500-item Hendrycks MATH training split from Hugging Face."""
    errors: list[str] = []

    # Candidate 1: EleutherAI/hendrycks_math (7 subject configs, train split = 7,500 items)
    try:
        rows: list[dict[str, Any]] = []
        for cfg in HENDRYCKS_MATH_CONFIGS:
            ds = load_dataset("EleutherAI/hendrycks_math", cfg, split="train")
            for idx, r in enumerate(ds):
                item = dict(r)
                item["_config"] = cfg
                item["_config_index"] = idx
                rows.append(item)
        if len(rows) == 7500:
            return "EleutherAI/hendrycks_math", rows
        errors.append(f"EleutherAI/hendrycks_math train had unexpected count {len(rows)}")
    except Exception as exc:
        errors.append(f"EleutherAI/hendrycks_math failed: {exc}")

    # Candidate 2: DigitalLearningGmbH/MATH-lighteval (single config, train split = 7,500 items)
    try:
        ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
        rows = [dict(r) for r in ds]
        if len(rows) == 7500:
            return "DigitalLearningGmbH/MATH-lighteval", rows
        errors.append(f"DigitalLearningGmbH/MATH-lighteval train had unexpected count {len(rows)}")
    except Exception as exc:
        errors.append(f"DigitalLearningGmbH/MATH-lighteval failed: {exc}")

    raise RuntimeError("Failed to load 7,500-item Hendrycks MATH train split: " + "; ".join(errors))


def _load_math500_test() -> tuple[str, list[dict[str, Any]]]:
    """Load the official 500-item HuggingFaceH4/MATH-500 test split."""
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = [dict(r) for r in ds]
    if len(rows) != 500:
        raise RuntimeError(f"Expected 500 items in HuggingFaceH4/MATH-500 test, got {len(rows)}")
    return "HuggingFaceH4/MATH-500", rows


def _pairwise_overlap_counts(named_splits: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    """Compute normalized whitespace/case prompt overlap count for every unordered pair of splits."""
    norm_sets = {
        name: {normalize_prompt(str(r["prompt"])) for r in rows}
        for name, rows in named_splits.items()
    }
    names = list(named_splits.keys())
    overlaps: dict[str, int] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlaps[f"{a}__vs__{b}"] = len(norm_sets[a] & norm_sets[b])
    return overlaps


def _summarize_math_distribution(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    subjects = Counter(str(r.get("subject", "unknown")) for r in rows)
    levels = Counter(str(r.get("level", "unknown")) for r in rows)
    return {
        "by_subject": dict(sorted(subjects.items())),
        "by_level": dict(sorted(levels.items())),
    }


def prepare_stage2_datasets(
    repo_root: str | Path = ".",
    isolated_dir: str | Path = DEFAULT_ISOLATED_DIR,
    synth_dev_per_skill: int = 300,
    synth_val_per_skill: int = 100,
    synth_test_per_skill: int = 100,
    synth_ood_n: int = 100,
    math_dev_n: int = 200,
    math_val_n: int = 100,
) -> dict[str, Any]:
    """Create Stage 2 hard synthetic and MATH/MATH-500 splits with strict isolation and zero overlap."""
    root = Path(repo_root).resolve()
    iso = Path(isolated_dir).resolve()
    if root in iso.parents or iso == root:
        raise ValueError(f"Isolated eval dir {iso} must NOT be inside repository {root}")

    # 1. Stage 2 synthetic_hard splits (distinct seeds + normalized prompt deduplication)
    seen_synth: set[str] = set()
    synth_hard_dev = generate_hard_split(
        "dev", seed=5001, per_subskill=synth_dev_per_skill, seen_prompts=seen_synth
    )
    seen_synth.update(r["prompt"] for r in synth_hard_dev)

    synth_hard_val = generate_hard_split(
        "val", seed=6002, per_subskill=synth_val_per_skill, seen_prompts=seen_synth
    )
    seen_synth.update(r["prompt"] for r in synth_hard_val)

    synth_hard_test = generate_hard_split(
        "test", seed=7003, per_subskill=synth_test_per_skill, seen_prompts=seen_synth
    )
    seen_synth.update(r["prompt"] for r in synth_hard_test)

    synth_hard_ood = generate_hard_split(
        "ood_test", seed=8004, per_subskill=synth_ood_n, ood_word_only=True, seen_prompts=seen_synth
    )

    synth_overlaps = _pairwise_overlap_counts(
        {
            "synthetic_hard_dev": synth_hard_dev,
            "synthetic_hard_val": synth_hard_val,
            "synthetic_hard_test": synth_hard_test,
            "synthetic_hard_ood_test": synth_hard_ood,
        }
    )
    if any(v != 0 for v in synth_overlaps.values()):
        raise AssertionError(f"Non-zero synthetic_hard prompt overlap detected: {synth_overlaps}")

    # 2. Official MATH-500 test split (isolated) & Hendrycks MATH training split (dev/val)
    math500_source, raw_math500 = _load_math500_test()
    math_train_source, raw_math_train = _load_hendrycks_math_train()

    math500_test: list[dict[str, Any]] = []
    math500_norm_prompts: set[str] = set()
    for i, row in enumerate(raw_math500):
        prompt = str(row["problem"])
        answer = str(row["answer"]).strip()
        if not answer:
            raise ValueError(f"Empty answer in MATH-500 row {i}")
        subject = str(row.get("subject") or row.get("type") or "unknown")
        level = _normalize_level(row.get("level", "unknown"))
        math500_norm_prompts.add(normalize_prompt(prompt))
        math500_test.append(
            {
                "id": f"math500_test_{i:04d}",
                "split": "test",
                "test_index": i,
                "unique_id": str(row.get("unique_id", f"math500_{i:04d}")),
                "subskill": subject,
                "subject": subject,
                "type": subject,
                "level": level,
                "prompt": prompt,
                "answer": answer,
                "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12],
            }
        )

    # Filter Hendrycks MATH train rows: valid boxed answer, deduplicated, zero overlap with MATH-500
    train_candidates: list[dict[str, Any]] = []
    seen_train_norm: set[str] = set()
    skipped_unboxed = 0
    skipped_math500_overlap = 0
    skipped_dup_train = 0

    for train_idx, row in enumerate(raw_math_train):
        prompt = str(row["problem"])
        norm = normalize_prompt(prompt)
        if norm in math500_norm_prompts:
            skipped_math500_overlap += 1
            continue
        if norm in seen_train_norm:
            skipped_dup_train += 1
            continue
        solution = str(row.get("solution", ""))
        boxed = extract_last_boxed(solution)
        if not boxed or not boxed.strip():
            skipped_unboxed += 1
            continue
        seen_train_norm.add(norm)
        subject = str(row.get("type") or row.get("subject") or row.get("_config") or "unknown")
        level = _normalize_level(row.get("level", "unknown"))
        train_candidates.append(
            {
                "train_index": train_idx,
                "subject": subject,
                "level": level,
                "prompt": prompt,
                "answer": boxed.strip(),
                "solution": solution,
            }
        )

    if len(train_candidates) < math_dev_n + math_val_n:
        raise RuntimeError(
            f"Not enough valid Hendrycks MATH train candidates ({len(train_candidates)}) "
            f"for dev={math_dev_n} + val={math_val_n}"
        )

    rng = random.Random(MATH_TRAIN_SAMPLE_SEED)
    indices = list(range(len(train_candidates)))
    rng.shuffle(indices)

    dev_indices = indices[:math_dev_n]
    val_indices = indices[math_dev_n : math_dev_n + math_val_n]
    assert set(dev_indices).isdisjoint(set(val_indices))

    math_dev: list[dict[str, Any]] = []
    for i, cidx in enumerate(dev_indices):
        c = train_candidates[cidx]
        math_dev.append(
            {
                "id": f"math_dev_{i:04d}",
                "split": "dev",
                "train_index": c["train_index"],
                "subskill": c["subject"],
                "subject": c["subject"],
                "type": c["subject"],
                "level": c["level"],
                "prompt": c["prompt"],
                "answer": c["answer"],
                "solution": c["solution"],
                "prompt_hash": hashlib.sha256(c["prompt"].encode("utf-8")).hexdigest()[:12],
            }
        )

    math_val: list[dict[str, Any]] = []
    for i, cidx in enumerate(val_indices):
        c = train_candidates[cidx]
        math_val.append(
            {
                "id": f"math_val_{i:04d}",
                "split": "val",
                "train_index": c["train_index"],
                "subskill": c["subject"],
                "subject": c["subject"],
                "type": c["subject"],
                "level": c["level"],
                "prompt": c["prompt"],
                "answer": c["answer"],
                "solution": c["solution"],
                "prompt_hash": hashlib.sha256(c["prompt"].encode("utf-8")).hexdigest()[:12],
            }
        )

    math_overlaps = _pairwise_overlap_counts(
        {
            "math_dev": math_dev,
            "math_val": math_val,
            "math500_test": math500_test,
        }
    )
    if any(v != 0 for v in math_overlaps.values()):
        raise AssertionError(f"Non-zero MATH prompt overlap detected: {math_overlaps}")

    # 3. Write files (in-repo dev/val + external isolated test)
    manifest: dict[str, Any] = {
        "sources": {
            "synthetic_hard": {
                "generator": "src/data/synthetic_hard.py",
                "seeds": {
                    "synthetic_hard_dev": 5001,
                    "synthetic_hard_val": 6002,
                    "synthetic_hard_test": 7003,
                    "synthetic_hard_ood_test": 8004,
                },
            },
            "math_train": {
                "dataset_id": math_train_source,
                "split": "train",
                "raw_train_count": len(raw_math_train),
                "valid_candidate_count": len(train_candidates),
                "skipped_unboxed": skipped_unboxed,
                "skipped_math500_overlap": skipped_math500_overlap,
                "skipped_duplicate_train": skipped_dup_train,
                "sample_seed": MATH_TRAIN_SAMPLE_SEED,
            },
            "math500_test": {
                "dataset_id": math500_source,
                "split": "test",
                "raw_test_count": len(raw_math500),
            },
        },
        "overlap_verification": {
            "synthetic_hard_pairwise_overlaps": synth_overlaps,
            "math_pairwise_overlaps": math_overlaps,
            "all_zero_overlap": all(v == 0 for v in synth_overlaps.values())
            and all(v == 0 for v in math_overlaps.values()),
        },
        "in_repo": {
            "synthetic_hard_dev": _write_jsonl(
                root / "data/development/synthetic_hard_dev.jsonl", synth_hard_dev
            ),
            "synthetic_hard_val": _write_jsonl(
                root / "data/validation/synthetic_hard_val.jsonl", synth_hard_val
            ),
            "math_dev": {
                **_write_jsonl(root / "data/development/math_dev.jsonl", math_dev),
                "distribution": _summarize_math_distribution(math_dev),
            },
            "math_val": {
                **_write_jsonl(root / "data/validation/math_val.jsonl", math_val),
                "distribution": _summarize_math_distribution(math_val),
            },
        },
        "isolated_external": {
            "isolated_dir": str(iso),
            "synthetic_hard_test": _write_jsonl(iso / "synthetic_hard_test.jsonl", synth_hard_test),
            "synthetic_hard_ood_test": _write_jsonl(
                iso / "synthetic_hard_ood_test.jsonl", synth_hard_ood
            ),
            "math500_test": {
                **_write_jsonl(iso / "math500_test.jsonl", math500_test),
                "distribution": _summarize_math_distribution(math500_test),
            },
        },
    }

    manifest_path = root / "data/stage2_dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--isolated-dir", default=str(DEFAULT_ISOLATED_DIR))
    args = parser.parse_args()
    manifest = prepare_stage2_datasets(repo_root=args.repo_root, isolated_dir=args.isolated_dir)
    # Print ONLY aggregate counts, checksums, and overlap verification (never isolated test items).
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
