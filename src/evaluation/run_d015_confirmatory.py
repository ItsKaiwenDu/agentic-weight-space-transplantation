"""Stage B unified isolated confirmatory evaluator across all 10 D015 arms & 24 3-seed C5 controls."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import resource
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import compute_eval_metrics
from src.evaluation.retention import RETENTION_PROMPTS, evaluate_perplexity, evaluate_retention, holm_bonferroni
from src.evaluation.run_d015_validation import (
    ARM_BY_ID,
    ARM_SPECS,
    DONOR_DIR,
    EDITED_ROOT,
    EXPECTED_08B_SHA256,
    EXPECTED_2B_SHA256,
    MANIFEST_DIR,
    RECIPIENT_DIR,
    _assert_base_checkpoints,
    _load_apply_fn,
    _primary_shard_sha256,
    replay_and_verify_arm,
    staged_toolbox,
)
from src.evaluation.run_full_gsm8k_eval import (
    _eval_rows_resumable,
    _load_isolated_partitions,
    connor_mcnemar_power,
)
from src.evaluation.run_m3_isolated_eval import (
    DATASET_SHA256,
    DEFAULT_ISOLATED_DIR,
    _paired_comparison,
)
from src.evaluation.runner import load_completed_jsonl_records, load_dataset_rows, load_model_and_tokenizer
from src.interventions.patch_applier import verify_exact_reversion
from src.weight_io.safetensors_reader import _resolve_tensor_file, sha256_file, verify_checkpoint_invariants

REUSED_BASELINES: tuple[str, ...] = ("C0_raw", "Qwen3.5-2B", "C3", "C4_weights", "C4_act")
C5_ARMS: tuple[str, ...] = tuple(spec.arm_id for spec in ARM_SPECS if spec.track in ("T1", "T2"))
C5_SEEDS: tuple[int, ...] = (42, 43, 44)
FORBIDDEN_MANIFEST_KEYS = frozenset({"response_text", "prompt", "gold_answer", "pred_answer"})


class _InaccessibleDonor:
    """Sentinel passed as donor_dir during C5 builds to guarantee zero disk donor access."""

    def _fail(self) -> None:
        raise RuntimeError("C5 donor_override must never access donor_dir")

    def __fspath__(self) -> str:
        self._fail()
        return ""

    def __str__(self) -> str:
        self._fail()
        return ""

    def __repr__(self) -> str:
        return "<_InaccessibleDonor>"

    def __truediv__(self, _other: Any) -> Any:
        self._fail()
        return None


def permute_donor_tensor(name: str, tensor: torch.Tensor, arm_id: str, seed: int) -> torch.Tensor:
    """Deterministically permute a donor tensor along its mechanism-appropriate axis."""
    digest = hashlib.sha256(f"{arm_id}:{seed}:{name}".encode("utf-8")).digest()
    tensor_seed = int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)
    gen = torch.Generator(device="cpu").manual_seed(tensor_seed)

    if name == "model.language_model.embed_tokens.weight":
        dim = 0
    elif name.endswith(".mlp.down_proj.weight") and tensor.ndim == 2:
        dim = 1
    else:
        dim = 0

    size = int(tensor.shape[dim])
    if size <= 1:
        return tensor.clone().contiguous()
    perm = torch.randperm(size, generator=gen)
    out = tensor.index_select(dim, perm).contiguous()
    if out.shape != tensor.shape or out.dtype != tensor.dtype:
        raise AssertionError(f"Permutation altered shape/dtype for {name}")
    return out


def build_c5_donor_override(
    arm_id: str,
    seed: int,
    donor_dir: Path = DONOR_DIR,
) -> dict[str, torch.Tensor]:
    """Load required donor tensors for an arm and permute each independently."""
    spec = ARM_BY_ID[arm_id]
    archived = json.loads((ROOT / spec.archived_manifest).read_text(encoding="utf-8"))
    donor_tensors: list[str] = list(archived["provenance"]["donor_tensors"])
    if not donor_tensors:
        raise ValueError(f"No donor_tensors found in {spec.archived_manifest}")

    override: dict[str, torch.Tensor] = {}
    for name in donor_tensors:
        shard = _resolve_tensor_file(donor_dir, name)
        with safe_open(shard, framework="pt", device="cpu") as f:
            tensor = f.get_tensor(name)
        override[name] = permute_donor_tensor(name, tensor, arm_id=arm_id, seed=seed)
    return override


def build_and_verify_c5_arm(
    arm_id: str,
    seed: int,
    out_dir: Path,
    patch_manifest_out: Path,
    main_arm_sha: str,
) -> dict[str, Any]:
    """Build a C5 scrambled-donor checkpoint via _InaccessibleDonor and verify invariants + reversion."""
    spec = ARM_BY_ID[arm_id]
    _assert_base_checkpoints()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    if patch_manifest_out.exists():
        patch_manifest_out.unlink()
    patch_manifest_out.parent.mkdir(parents=True, exist_ok=True)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    override = build_c5_donor_override(arm_id, seed)
    with staged_toolbox():
        fn = _load_apply_fn(spec)
        fn(_InaccessibleDonor(), RECIPIENT_DIR, out_dir, patch_manifest_out, donor_override=override)
    del override

    c5_sha = _primary_shard_sha256(out_dir)
    if c5_sha == main_arm_sha:
        raise AssertionError(f"C5 {arm_id} seed={seed} collapsed to main arm SHA-256 {main_arm_sha}")

    inv = verify_checkpoint_invariants(RECIPIENT_DIR, out_dir)
    if inv["total_params"] != 873_438_784 or inv["frozen_tensors_verified"] != 153:
        raise AssertionError(
            f"C5 {arm_id} seed={seed} invariant failure: params={inv['total_params']} "
            f"vision={inv['frozen_tensors_verified']}"
        )

    revert_dir = out_dir.parent / f"{out_dir.name}_revert_tmp"
    try:
        if revert_dir.exists():
            shutil.rmtree(revert_dir)
        rev = verify_exact_reversion(RECIPIENT_DIR, out_dir, revert_dir)
        if rev["changed_params"] != 0 or rev["frozen_tensors_verified"] != 153:
            raise AssertionError(f"C5 {arm_id} seed={seed} failed float64 reversion: {rev}")
        rev_sha = _primary_shard_sha256(revert_dir)
        if rev_sha != EXPECTED_08B_SHA256:
            raise AssertionError(f"C5 {arm_id} seed={seed} reverted SHA mismatch: {rev_sha}")
    finally:
        if revert_dir.exists():
            shutil.rmtree(revert_dir)

    return {
        "arm_id": arm_id,
        "seed": seed,
        "editor": spec.editor,
        "track": spec.track,
        "session": spec.session,
        "shard_sha256": c5_sha,
        "main_arm_sha256": main_arm_sha,
        "distinct_from_main": True,
        "inaccessible_donor_sentinel": True,
        "total_params": inv["total_params"],
        "frozen_tensors_verified": inv["frozen_tensors_verified"],
        "changed_tensor_count": inv["changed_tensor_count"],
        "changed_params": inv["changed_params"],
        "overall_relative_frobenius_norm": inv["overall_relative_frobenius_norm"],
        "reversion_verified": True,
        "reverted_changed_params": rev["changed_params"],
    }


def _main_arm_replay_sha(arm_id: str) -> str:
    replay_p = MANIFEST_DIR / f"d015_val_{arm_id.lower()}_replay.json"
    if replay_p.exists():
        return str(json.loads(replay_p.read_text(encoding="utf-8"))["shard_sha256"])
    tmp_dir = EDITED_ROOT / f"_tmp_d015_sha_{arm_id.lower()}"
    tmp_man = MANIFEST_DIR / f"_tmp_d015_sha_{arm_id.lower()}_patch.json"
    try:
        rec = replay_and_verify_arm(arm_id, tmp_dir, tmp_man, replay_p)
        return str(rec["shard_sha256"])
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        if tmp_man.exists():
            tmp_man.unlink()


def run_verify_c5(arm_ids: list[str], seeds: tuple[int, ...] = C5_SEEDS) -> dict[str, Any]:
    """Build and verify all C5 scrambled-donor checkpoints on CPU, deleting temp checkpoints."""
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    selected = [a for a in arm_ids if a in C5_ARMS]
    entries: dict[str, dict[str, Any]] = {}

    for arm_id in selected:
        main_sha = _main_arm_replay_sha(arm_id)
        seed_shas: set[str] = set()
        per_seed: dict[str, Any] = {}
        for seed in seeds:
            tag = f"{arm_id.lower()}_s{seed}"
            tmp_dir = EDITED_ROOT / f"_tmp_d015_c5_verify_{tag}"
            tmp_man = MANIFEST_DIR / f"d015_c5_{tag}_patch.json"
            try:
                rec = build_and_verify_c5_arm(
                    arm_id=arm_id,
                    seed=seed,
                    out_dir=tmp_dir,
                    patch_manifest_out=tmp_man,
                    main_arm_sha=main_sha,
                )
                seed_shas.add(rec["shard_sha256"])
                per_seed[str(seed)] = rec
                print(
                    f"[C5 VERIFY OK] {arm_id} s{seed}: sha={rec['shard_sha256'][:12]}... "
                    f"params={rec['changed_params']} rel_frob={rec['overall_relative_frobenius_norm']:.6f} "
                    f"vision={rec['frozen_tensors_verified']}/153 rev={rec['reverted_changed_params']}",
                    flush=True,
                )
            finally:
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir)
        if len(seed_shas) != len(seeds):
            raise AssertionError(f"C5 seeds for {arm_id} did not produce distinct SHA-256s")
        entries[arm_id] = {"main_arm_sha256": main_sha, "seeds": per_seed}

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(seeds),
        "arms": entries,
    }
    out_p = MANIFEST_DIR / "d015_c5_verification.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _load_stageb_datasets(isolated_dir: Path) -> dict[str, Any]:
    parts = _load_isolated_partitions(isolated_dir)
    ood_fname, ood_sha = DATASET_SHA256["synthetic_ood_test"]
    ood_path = isolated_dir / ood_fname
    actual_ood_sha = sha256_file(ood_path)
    if actual_ood_sha != ood_sha:
        raise AssertionError(f"synthetic_ood_test SHA-256 mismatch: {actual_ood_sha} != {ood_sha}")
    ood_rows = load_dataset_rows(ood_path)
    if len(ood_rows) != 100:
        raise AssertionError(f"Expected 100 synthetic_ood_test rows, got {len(ood_rows)}")
    parts["ood_full"] = ood_rows
    parts["ood_sha256"] = actual_ood_sha
    parts["carry_full"] = list(parts["carry_m3"]) + list(parts["carry_rest"])
    return parts


def _count_jsonl_ids(path: Path) -> tuple[bool, int]:
    if not path.exists():
        return False, 0
    recs, _, _ = load_completed_jsonl_records(path)
    return True, len(recs)


def _main_arm_complete(arm_id: str, d015_logs: Path) -> dict[str, Any] | None:
    lower = arm_id.lower()
    summary_p = MANIFEST_DIR / f"d015_iso_{lower}_summary.json"
    if not summary_p.exists():
        return None
    checks = (
        (d015_logs / f"d015_{lower}_carry_full.jsonl", 100),
        (d015_logs / f"d015_{lower}_ood_full.jsonl", 100),
        (d015_logs / f"d015_{lower}_gsm8k_m3.jsonl", 200),
        (d015_logs / f"d015_{lower}_gsm8k_rest.jsonl", 1119),
        (ROOT / "runs" / "logs" / f"d015_{lower}_retention.jsonl", 30),
    )
    for lp, exp_n in checks:
        ok, n = _count_jsonl_ids(lp)
        if not ok or n != exp_n:
            return None
    try:
        return json.loads(summary_p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _combine_split_summaries(recs_a: list[dict[str, Any]], recs_b: list[dict[str, Any]]) -> dict[str, Any]:
    combined = list(recs_a) + list(recs_b)
    total_tokens = sum(int(r.get("generated_tokens", 0)) for r in combined)
    total_lat = sum(float(r.get("latency_sec", 0.0)) for r in combined)
    return {
        "metrics": compute_eval_metrics(combined),
        "total_generated_tokens": total_tokens,
        "tokens_per_sec": round(total_tokens / max(total_lat, 1e-6), 2),
        "eval_sec": round(total_lat, 3),
    }


def _compute_log_summary(recs: list[dict[str, Any]]) -> dict[str, Any]:
    total_tokens = sum(int(r.get("generated_tokens", 0)) for r in recs)
    total_lat = sum(float(r.get("latency_sec", 0.0)) for r in recs)
    return {
        "metrics": compute_eval_metrics(recs),
        "total_generated_tokens": total_tokens,
        "tokens_per_sec": round(total_tokens / max(total_lat, 1e-6), 2),
        "eval_sec": round(total_lat, 3),
    }


def run_eval_main(
    isolated_dir: Path,
    arm_ids: list[str],
    device: str,
    dtype_name: str,
) -> None:
    """Evaluate all 10 D015 arms on the full isolated confirmatory suite."""
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
    _assert_base_checkpoints()
    parts = _load_stageb_datasets(isolated_dir)
    d015_logs = isolated_dir / "d015_logs"
    d015_logs.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / "logs").mkdir(parents=True, exist_ok=True)

    for arm_id in arm_ids:
        if _main_arm_complete(arm_id, d015_logs) is not None:
            print(f"[{arm_id}] reusing completed isolated confirmatory summary", flush=True)
            continue

        lower = arm_id.lower()
        spec = ARM_BY_ID[arm_id]
        tmp_ckpt = EDITED_ROOT / f"_tmp_d015_stageb_{lower}"
        patch_manifest = MANIFEST_DIR / f"d015_iso_{lower}_patch.json"
        replay_manifest = MANIFEST_DIR / f"d015_iso_{lower}_replay.json"

        model = None
        try:
            replay_rec = replay_and_verify_arm(
                arm_id=arm_id,
                out_dir=tmp_ckpt,
                patch_manifest_out=patch_manifest,
                replay_manifest_out=replay_manifest,
            )
            model, tokenizer, dev, load_sec = load_model_and_tokenizer(
                tmp_ckpt, device=device, dtype_name=dtype_name
            )
            if dev == "mps" and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()

            t_arm = time.perf_counter()
            carry_sum, carry_recs, peak_carry = _eval_rows_resumable(
                model=model,
                tokenizer=tokenizer,
                device=dev,
                rows=parts["carry_full"],
                log_path=d015_logs / f"d015_{lower}_carry_full.jsonl",
                arm=arm_id,
                split_label="carry_full",
                max_new_tokens=1024,
                progress_every=25,
            )
            ood_sum, _, peak_ood = _eval_rows_resumable(
                model=model,
                tokenizer=tokenizer,
                device=dev,
                rows=parts["ood_full"],
                log_path=d015_logs / f"d015_{lower}_ood_full.jsonl",
                arm=arm_id,
                split_label="ood_full",
                max_new_tokens=1024,
                progress_every=25,
            )
            ret_full = evaluate_retention(
                model=model,
                tokenizer=tokenizer,
                device=dev,
                max_new_tokens=512,
                log_path=ROOT / "runs" / "logs" / f"d015_{lower}_retention.jsonl",
            )
            ret_summary = {k: v for k, v in ret_full.items() if k != "records"}
            ppl_summary = evaluate_perplexity(model=model, tokenizer=tokenizer, device=dev)
            gsm_m3_sum, gsm_m3_recs, peak_m3 = _eval_rows_resumable(
                model=model,
                tokenizer=tokenizer,
                device=dev,
                rows=parts["gsm8k_m3"],
                log_path=d015_logs / f"d015_{lower}_gsm8k_m3.jsonl",
                arm=arm_id,
                split_label="gsm8k_m3",
                max_new_tokens=1024,
                progress_every=50,
            )
            gsm_rest_sum, gsm_rest_recs, peak_rest = _eval_rows_resumable(
                model=model,
                tokenizer=tokenizer,
                device=dev,
                rows=parts["gsm8k_rest"],
                log_path=d015_logs / f"d015_{lower}_gsm8k_rest.jsonl",
                arm=arm_id,
                split_label="gsm8k_rest",
                max_new_tokens=1024,
                progress_every=100,
            )

            gsm_full_sum = _combine_split_summaries(gsm_m3_recs, gsm_rest_recs)
            carry_m3_sum = _compute_log_summary(carry_recs[:50])
            carry_rest_sum = _compute_log_summary(carry_recs[50:])
            peak_mps_bytes = max(peak_carry, peak_ood, peak_m3, peak_rest)
            peak_mps_mb = round(peak_mps_bytes / (1024 * 1024), 2) if dev == "mps" else None
            peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)

            summary = {
                "arm_id": arm_id,
                "editor": spec.editor,
                "track": spec.track,
                "session": spec.session,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "shard_sha256": replay_rec["shard_sha256"],
                "replay_verification": replay_rec,
                "device": dev,
                "dtype": dtype_name,
                "load_sec": round(load_sec, 3),
                "arm_wall_sec": round(time.perf_counter() - t_arm, 3),
                "peak_mps_allocated_mb_midgen": peak_mps_mb,
                "peak_rss_mb": peak_rss_mb,
                "dataset_sha256": {
                    "gsm8k_test": parts["gsm8k_sha256"],
                    "synthetic_test": parts["synthetic_sha256"],
                    "synthetic_ood_test": parts["ood_sha256"],
                },
                "datasets": {
                    "gsm8k_test_m3": gsm_m3_sum,
                    "gsm8k_test_rest": gsm_rest_sum,
                    "gsm8k_test_full": gsm_full_sum,
                    "carry_add_sub_m3": carry_m3_sum,
                    "carry_add_sub_rest": carry_rest_sum,
                    "carry_add_sub_full": carry_sum,
                    "synthetic_ood_test": ood_sum,
                },
                "retention_ifeval": ret_summary,
                "prose_perplexity": ppl_summary,
            }
            (MANIFEST_DIR / f"d015_iso_{lower}_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"[{arm_id}] COMPLETE gsm8k_1319={gsm_full_sum['metrics']['pass_at_1']:.4f} "
                f"(rest={gsm_rest_sum['metrics']['pass_at_1']:.4f}) "
                f"carry_100={carry_sum['metrics']['pass_at_1']:.4f} "
                f"ood_100={ood_sum['metrics']['pass_at_1']:.4f} "
                f"ret={ret_summary['pass_rate']:.3f} ppl={ppl_summary['perplexity']:.2f} "
                f"tok/s={gsm_full_sum['tokens_per_sec']} mps_mb={peak_mps_mb}",
                flush=True,
            )
        finally:
            if model is not None:
                del model
            gc.collect()
            if device == "mps" and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            if tmp_ckpt.exists():
                shutil.rmtree(tmp_ckpt)


def _c5_arm_complete(c5_tag: str, d015_logs: Path, c5_gsm8k_mode: str) -> dict[str, Any] | None:
    summary_p = MANIFEST_DIR / f"d015_c5_{c5_tag}_summary.json"
    if not summary_p.exists():
        return None
    checks = [
        (d015_logs / f"d015_c5_{c5_tag}_carry_full.jsonl", 100),
        (d015_logs / f"d015_c5_{c5_tag}_gsm8k_m3.jsonl", 200),
    ]
    if c5_gsm8k_mode == "full_1319":
        checks.append((d015_logs / f"d015_c5_{c5_tag}_gsm8k_rest.jsonl", 1119))
    for lp, exp_n in checks:
        ok, n = _count_jsonl_ids(lp)
        if not ok or n != exp_n:
            return None
    try:
        return json.loads(summary_p.read_text(encoding="utf-8"))
    except Exception:
        return None


def run_eval_c5(
    isolated_dir: Path,
    arm_ids: list[str],
    seeds: tuple[int, ...],
    c5_gsm8k_mode: str,
    device: str,
    dtype_name: str,
) -> None:
    """Evaluate 3-seed C5 scrambled-donor controls on MPS across all T1/T2 arms."""
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
    verify_p = MANIFEST_DIR / "d015_c5_verification.json"
    if not verify_p.exists():
        run_verify_c5(arm_ids, seeds)
    verify_data = json.loads(verify_p.read_text(encoding="utf-8"))

    parts = _load_stageb_datasets(isolated_dir)
    d015_logs = isolated_dir / "d015_logs"
    d015_logs.mkdir(parents=True, exist_ok=True)
    selected = [a for a in arm_ids if a in C5_ARMS]

    for arm_id in selected:
        spec = ARM_BY_ID[arm_id]
        if arm_id not in verify_data["arms"]:
            raise KeyError(f"{arm_id} missing from {verify_p}; re-run --stage verify_c5")
        arm_ver = verify_data["arms"][arm_id]
        main_sha = str(arm_ver["main_arm_sha256"])

        for seed in seeds:
            c5_tag = f"{arm_id.lower()}_s{seed}"
            if _c5_arm_complete(c5_tag, d015_logs, c5_gsm8k_mode) is not None:
                print(f"[C5 {arm_id} s{seed}] reusing completed summary", flush=True)
                continue

            expected_c5_sha = str(arm_ver["seeds"][str(seed)]["shard_sha256"])
            tmp_ckpt = EDITED_ROOT / f"_tmp_d015_c5_{c5_tag}"
            patch_man = MANIFEST_DIR / f"d015_c5_{c5_tag}_patch.json"
            model = None
            try:
                c5_rec = build_and_verify_c5_arm(
                    arm_id=arm_id,
                    seed=seed,
                    out_dir=tmp_ckpt,
                    patch_manifest_out=patch_man,
                    main_arm_sha=main_sha,
                )
                if c5_rec["shard_sha256"] != expected_c5_sha:
                    raise AssertionError(
                        f"C5 {arm_id} s{seed} SHA mismatch: {c5_rec['shard_sha256']} != {expected_c5_sha}"
                    )

                model, tokenizer, dev, load_sec = load_model_and_tokenizer(
                    tmp_ckpt, device=device, dtype_name=dtype_name
                )
                if dev == "mps" and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()

                t_c5 = time.perf_counter()
                carry_sum, carry_recs, peak_carry = _eval_rows_resumable(
                    model=model,
                    tokenizer=tokenizer,
                    device=dev,
                    rows=parts["carry_full"],
                    log_path=d015_logs / f"d015_c5_{c5_tag}_carry_full.jsonl",
                    arm=f"C5_{c5_tag}",
                    split_label="carry_full",
                    max_new_tokens=1024,
                    progress_every=50,
                )
                gsm_m3_sum, gsm_m3_recs, peak_m3 = _eval_rows_resumable(
                    model=model,
                    tokenizer=tokenizer,
                    device=dev,
                    rows=parts["gsm8k_m3"],
                    log_path=d015_logs / f"d015_c5_{c5_tag}_gsm8k_m3.jsonl",
                    arm=f"C5_{c5_tag}",
                    split_label="gsm8k_m3",
                    max_new_tokens=1024,
                    progress_every=100,
                )
                datasets_out: dict[str, Any] = {
                    "carry_add_sub_m3": _compute_log_summary(carry_recs[:50]),
                    "carry_add_sub_rest": _compute_log_summary(carry_recs[50:]),
                    "carry_add_sub_full": carry_sum,
                    "gsm8k_test_m3": gsm_m3_sum,
                }
                peak_mps_bytes = max(peak_carry, peak_m3)
                if c5_gsm8k_mode == "full_1319":
                    gsm_rest_sum, gsm_rest_recs, peak_rest = _eval_rows_resumable(
                        model=model,
                        tokenizer=tokenizer,
                        device=dev,
                        rows=parts["gsm8k_rest"],
                        log_path=d015_logs / f"d015_c5_{c5_tag}_gsm8k_rest.jsonl",
                        arm=f"C5_{c5_tag}",
                        split_label="gsm8k_rest",
                        max_new_tokens=1024,
                        progress_every=200,
                    )
                    datasets_out["gsm8k_test_rest"] = gsm_rest_sum
                    datasets_out["gsm8k_test_full"] = _combine_split_summaries(gsm_m3_recs, gsm_rest_recs)
                    peak_mps_bytes = max(peak_mps_bytes, peak_rest)

                peak_mps_mb = round(peak_mps_bytes / (1024 * 1024), 2) if dev == "mps" else None
                summary = {
                    "c5_tag": c5_tag,
                    "arm_id": arm_id,
                    "seed": seed,
                    "editor": spec.editor,
                    "track": spec.track,
                    "session": spec.session,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "c5_gsm8k_mode": c5_gsm8k_mode,
                    "verification": c5_rec,
                    "device": dev,
                    "dtype": dtype_name,
                    "load_sec": round(load_sec, 3),
                    "arm_wall_sec": round(time.perf_counter() - t_c5, 3),
                    "peak_mps_allocated_mb_midgen": peak_mps_mb,
                    "datasets": datasets_out,
                }
                (MANIFEST_DIR / f"d015_c5_{c5_tag}_summary.json").write_text(
                    json.dumps(summary, indent=2) + "\n", encoding="utf-8"
                )
                print(
                    f"[C5 {arm_id} s{seed}] COMPLETE gsm8k_m3={gsm_m3_sum['metrics']['pass_at_1']:.4f} "
                    f"carry_100={carry_sum['metrics']['pass_at_1']:.4f} "
                    f"tok/s={gsm_m3_sum['tokens_per_sec']} mps_mb={peak_mps_mb}",
                    flush=True,
                )
            finally:
                if model is not None:
                    del model
                gc.collect()
                if device == "mps" and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
                if tmp_ckpt.exists():
                    shutil.rmtree(tmp_ckpt)


def hierarchical_bootstrap_contrast(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 42,
    paired_sessions: bool = False,
) -> dict[str, Any]:
    """Compute item-cluster and two-stage (session + item) hierarchical bootstrap CIs."""
    a = np.asarray(mat_a, dtype=np.float64)
    b = np.asarray(mat_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("mat_a and mat_b must be 2D arrays of shape (n_sessions, n_items)")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Item dimension mismatch: {a.shape[1]} != {b.shape[1]}")
    s_a, n_items = a.shape
    s_b = b.shape[0]
    if paired_sessions and s_a != s_b:
        raise ValueError(f"paired_sessions=True requires equal session counts, got {s_a} vs {s_b}")

    mean_a = float(a.mean())
    mean_b = float(b.mean())
    delta_pp = round((mean_b - mean_a) * 100.0, 2)

    rng = np.random.default_rng(seed)
    item_idx = rng.integers(0, n_items, size=(n_boot, n_items))

    # Fixed-sessions item-cluster bootstrap
    item_diff = b.mean(axis=0) - a.mean(axis=0)
    boot_item = item_diff[item_idx].mean(axis=1) * 100.0
    item_ci = [round(float(v), 2) for v in np.percentile(boot_item, [2.5, 97.5])]
    p_item_pos = float(np.mean(boot_item <= 0.0))
    p_item_neg = float(np.mean(boot_item >= 0.0))
    item_two_sided_p = round(min(1.0, 2.0 * min(p_item_pos, p_item_neg)), 4)

    # Two-stage (session x item) hierarchical bootstrap
    if paired_sessions:
        sess_idx_a = rng.integers(0, s_a, size=(n_boot, s_a))
        sess_idx_b = sess_idx_a
    else:
        sess_idx_a = rng.integers(0, s_a, size=(n_boot, s_a)) if s_a > 1 else np.zeros((n_boot, 1), dtype=np.int64)
        sess_idx_b = rng.integers(0, s_b, size=(n_boot, s_b)) if s_b > 1 else np.zeros((n_boot, 1), dtype=np.int64)

    boot_hier = np.empty(n_boot, dtype=np.float64)
    for r in range(n_boot):
        cols = item_idx[r]
        mean_a_r = a[sess_idx_a[r]][:, cols].mean()
        mean_b_r = b[sess_idx_b[r]][:, cols].mean()
        boot_hier[r] = (mean_b_r - mean_a_r) * 100.0

    hier_ci = [round(float(v), 2) for v in np.percentile(boot_hier, [2.5, 97.5])]
    p_hier_pos = float(np.mean(boot_hier <= 0.0))
    p_hier_neg = float(np.mean(boot_hier >= 0.0))
    hier_two_sided_p = round(min(1.0, 2.0 * min(p_hier_pos, p_hier_neg)), 4)

    return {
        "n_sessions_a": int(s_a),
        "n_sessions_b": int(s_b),
        "n_items": int(n_items),
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "delta_pp": delta_pp,
        "item_cluster_95ci_pp": item_ci,
        "item_boot_two_sided_p": item_two_sided_p,
        "two_stage_hierarchical_95ci_pp": hier_ci,
        "hierarchical_boot_two_sided_p": hier_two_sided_p,
    }


def _records_to_outcomes(records: list[dict[str, Any]]) -> dict[str, tuple[bool, str | None]]:
    return {str(r["id"]): (bool(r["correct"]), r.get("subskill")) for r in records}


def _load_reused_baseline(arm: str, isolated_dir: Path, parts: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    m3_logs = isolated_dir / "m3_logs"
    full_logs = isolated_dir / "m3_full_logs"
    m3_sum = json.loads((ROOT / "runs" / "manifests" / f"m3_{arm}_summary.json").read_text(encoding="utf-8"))
    full_sum = json.loads((ROOT / "runs" / "manifests" / f"m3_full_{arm}_summary.json").read_text(encoding="utf-8"))

    gsm_m3_recs, _, _ = load_completed_jsonl_records(m3_logs / f"m3_{arm}_gsm8k_test.jsonl")
    gsm_rest_recs, _, _ = load_completed_jsonl_records(full_logs / f"m3_full_{arm}_gsm8k_rest.jsonl")
    syn_recs, _, _ = load_completed_jsonl_records(m3_logs / f"m3_{arm}_synthetic_test.jsonl")
    carry_m3_recs = [r for r in syn_recs if r.get("subskill") == "carry_add_sub"]
    carry_rest_recs, _, _ = load_completed_jsonl_records(full_logs / f"m3_full_{arm}_carry_rest.jsonl")
    ood_recs, _, _ = load_completed_jsonl_records(m3_logs / f"m3_{arm}_synthetic_ood_test.jsonl")
    ret_recs, _, _ = load_completed_jsonl_records(ROOT / "runs" / "logs" / f"m3_{arm}_retention.jsonl")

    if [str(r["id"]) for r in gsm_m3_recs] != [str(r["id"]) for r in parts["gsm8k_m3"]]:
        raise AssertionError(f"[{arm}] reused gsm8k_m3 ID mismatch")
    if [str(r["id"]) for r in gsm_rest_recs] != [str(r["id"]) for r in parts["gsm8k_rest"]]:
        raise AssertionError(f"[{arm}] reused gsm8k_rest ID mismatch")
    if [str(r["id"]) for r in carry_m3_recs + carry_rest_recs] != [str(r["id"]) for r in parts["carry_full"]]:
        raise AssertionError(f"[{arm}] reused carry_full ID mismatch")
    if [str(r["id"]) for r in ood_recs] != [str(r["id"]) for r in parts["ood_full"]]:
        raise AssertionError(f"[{arm}] reused ood_full ID mismatch")
    if [str(r["id"]) for r in ret_recs] != [t.task_id for t in RETENTION_PROMPTS]:
        raise AssertionError(f"[{arm}] reused retention ID mismatch")

    summary = {
        "arm_id": arm,
        "source": "reused_m3_d013",
        "shard_sha256": m3_sum["shard_sha256"],
        "patch_invariants": full_sum.get("patch_invariants"),
        "peak_mps_allocated_mb_midgen": full_sum.get("peak_mps_allocated_mb_midgen"),
        "datasets": {
            "gsm8k_test_m3": _compute_log_summary(gsm_m3_recs),
            "gsm8k_test_rest": _compute_log_summary(gsm_rest_recs),
            "gsm8k_test_full": _combine_split_summaries(gsm_m3_recs, gsm_rest_recs),
            "carry_add_sub_m3": _compute_log_summary(carry_m3_recs),
            "carry_add_sub_rest": _compute_log_summary(carry_rest_recs),
            "carry_add_sub_full": _combine_split_summaries(carry_m3_recs, carry_rest_recs),
            "synthetic_ood_test": _compute_log_summary(ood_recs),
        },
        "retention_ifeval": m3_sum["retention_ifeval"],
        "prose_perplexity": m3_sum["prose_perplexity"],
    }
    outcomes = {
        "gsm8k_test_m3": _records_to_outcomes(gsm_m3_recs),
        "gsm8k_test_rest": _records_to_outcomes(gsm_rest_recs),
        "gsm8k_test_full": _records_to_outcomes(gsm_m3_recs + gsm_rest_recs),
        "carry_add_sub_full": _records_to_outcomes(carry_m3_recs + carry_rest_recs),
        "synthetic_ood_test": _records_to_outcomes(ood_recs),
        "retention_ifeval": _records_to_outcomes(ret_recs),
    }
    return summary, outcomes


def _outcomes_matrix(
    outcomes_list: list[dict[str, tuple[bool, str | None]]],
    ordered_ids: list[str],
) -> np.ndarray:
    rows = [
        [1.0 if outcomes[rid][0] else 0.0 for rid in ordered_ids]
        for outcomes in outcomes_list
    ]
    return np.asarray(rows, dtype=np.float64)


def check_no_forbidden_keys(obj: Any, path_prefix: str = "") -> list[str]:
    """Recursively verify zero raw prompts, answers, or model response texts exist."""
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            full_k = f"{path_prefix}.{k}" if path_prefix else str(k)
            if k in FORBIDDEN_MANIFEST_KEYS:
                hits.append(full_k)
            hits.extend(check_no_forbidden_keys(v, full_k))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(check_no_forbidden_keys(item, f"{path_prefix}[{idx}]"))
    return hits


def run_analyze(
    isolated_dir: Path,
    arm_ids: list[str],
    seeds: tuple[int, ...],
    output_path: Path,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate Stage B main arms + 3-seed C5 controls + reused baselines into aggregate JSON."""
    parts = _load_stageb_datasets(isolated_dir)
    d015_logs = isolated_dir / "d015_logs"

    ordered_ids = {
        "gsm8k_test_m3": [str(r["id"]) for r in parts["gsm8k_m3"]],
        "gsm8k_test_rest": [str(r["id"]) for r in parts["gsm8k_rest"]],
        "gsm8k_test_full": [str(r["id"]) for r in parts["gsm8k_m3"] + parts["gsm8k_rest"]],
        "carry_add_sub_full": [str(r["id"]) for r in parts["carry_full"]],
        "synthetic_ood_test": [str(r["id"]) for r in parts["ood_full"]],
        "retention_ifeval": [t.task_id for t in RETENTION_PROMPTS],
    }

    baselines: dict[str, Any] = {}
    base_outcomes: dict[str, dict[str, dict[str, tuple[bool, str | None]]]] = {}
    for base_arm in REUSED_BASELINES:
        b_sum, b_out = _load_reused_baseline(base_arm, isolated_dir, parts)
        baselines[base_arm] = b_sum
        base_outcomes[base_arm] = b_out

    base_tok_s = float(baselines["C0_raw"]["datasets"]["gsm8k_test_full"]["tokens_per_sec"])
    base_mps_mb = float(baselines["C0_raw"]["peak_mps_allocated_mb_midgen"] or 0.0)

    arms_summary: dict[str, Any] = {}
    arm_outcomes: dict[str, dict[str, dict[str, tuple[bool, str | None]]]] = {}
    for arm_id in arm_ids:
        lower = arm_id.lower()
        summary = _main_arm_complete(arm_id, d015_logs)
        if summary is None:
            raise FileNotFoundError(f"Incomplete Stage B main eval for {arm_id}")

        gsm_m3_recs, _, _ = load_completed_jsonl_records(d015_logs / f"d015_{lower}_gsm8k_m3.jsonl")
        gsm_rest_recs, _, _ = load_completed_jsonl_records(d015_logs / f"d015_{lower}_gsm8k_rest.jsonl")
        carry_recs, _, _ = load_completed_jsonl_records(d015_logs / f"d015_{lower}_carry_full.jsonl")
        ood_recs, _, _ = load_completed_jsonl_records(d015_logs / f"d015_{lower}_ood_full.jsonl")
        ret_recs, _, _ = load_completed_jsonl_records(ROOT / "runs" / "logs" / f"d015_{lower}_retention.jsonl")

        arm_tok_s = float(summary["datasets"]["gsm8k_test_full"]["tokens_per_sec"])
        arm_mps_mb = float(summary["peak_mps_allocated_mb_midgen"] or 0.0)
        summary["efficiency_vs_C0_raw"] = {
            "speed_ratio": round(arm_tok_s / max(base_tok_s, 1e-6), 4),
            "mps_mem_ratio": round(arm_mps_mb / max(base_mps_mb, 1e-6), 4),
        }
        arms_summary[arm_id] = summary
        arm_outcomes[arm_id] = {
            "gsm8k_test_m3": _records_to_outcomes(gsm_m3_recs),
            "gsm8k_test_rest": _records_to_outcomes(gsm_rest_recs),
            "gsm8k_test_full": _records_to_outcomes(gsm_m3_recs + gsm_rest_recs),
            "carry_add_sub_full": _records_to_outcomes(carry_recs),
            "synthetic_ood_test": _records_to_outcomes(ood_recs),
            "retention_ifeval": _records_to_outcomes(ret_recs),
        }

    # Load 3-seed C5 outcomes
    c5_controls: dict[str, Any] = {}
    c5_seed_outcomes: dict[str, dict[int, dict[str, dict[str, tuple[bool, str | None]]]]] = {}
    c5_mean_mats: dict[str, dict[str, np.ndarray]] = {}
    for arm_id in [a for a in arm_ids if a in C5_ARMS]:
        c5_seed_outcomes[arm_id] = {}
        seed_summaries: dict[str, Any] = {}
        gsm_m3_mats: list[np.ndarray] = []
        carry_mats: list[np.ndarray] = []
        for s in seeds:
            c5_tag = f"{arm_id.lower()}_s{s}"
            c5_sum = json.loads((MANIFEST_DIR / f"d015_c5_{c5_tag}_summary.json").read_text(encoding="utf-8"))
            c5_gsm_recs, _, _ = load_completed_jsonl_records(d015_logs / f"d015_c5_{c5_tag}_gsm8k_m3.jsonl")
            c5_car_recs, _, _ = load_completed_jsonl_records(d015_logs / f"d015_c5_{c5_tag}_carry_full.jsonl")
            if [str(r["id"]) for r in c5_gsm_recs] != ordered_ids["gsm8k_test_m3"]:
                raise AssertionError(f"C5 {c5_tag} gsm8k_m3 ID mismatch")
            if [str(r["id"]) for r in c5_car_recs] != ordered_ids["carry_add_sub_full"]:
                raise AssertionError(f"C5 {c5_tag} carry_full ID mismatch")

            c5_out = {
                "gsm8k_test_m3": _records_to_outcomes(c5_gsm_recs),
                "carry_add_sub_full": _records_to_outcomes(c5_car_recs),
            }
            c5_seed_outcomes[arm_id][s] = c5_out
            gsm_m3_mats.append(_outcomes_matrix([c5_out["gsm8k_test_m3"]], ordered_ids["gsm8k_test_m3"])[0])
            carry_mats.append(_outcomes_matrix([c5_out["carry_add_sub_full"]], ordered_ids["carry_add_sub_full"])[0])
            seed_summaries[str(s)] = {
                "shard_sha256": c5_sum["verification"]["shard_sha256"],
                "changed_params": c5_sum["verification"]["changed_params"],
                "rel_frob": c5_sum["verification"]["overall_relative_frobenius_norm"],
                "gsm8k_test_m3": c5_sum["datasets"]["gsm8k_test_m3"]["metrics"],
                "carry_add_sub_full": c5_sum["datasets"]["carry_add_sub_full"]["metrics"],
                "vs_main_arm": {
                    "gsm8k_test_m3": _paired_comparison(
                        c5_out["gsm8k_test_m3"], arm_outcomes[arm_id]["gsm8k_test_m3"], n_boot=n_boot, seed=seed
                    ),
                    "carry_add_sub_full": _paired_comparison(
                        c5_out["carry_add_sub_full"],
                        arm_outcomes[arm_id]["carry_add_sub_full"],
                        n_boot=n_boot,
                        seed=seed,
                    ),
                },
            }

        c5_mean_gsm = np.mean(np.stack(gsm_m3_mats, axis=0), axis=0, keepdims=True)
        c5_mean_car = np.mean(np.stack(carry_mats, axis=0), axis=0, keepdims=True)
        c5_mean_mats[arm_id] = {
            "gsm8k_test_m3": c5_mean_gsm[0],
            "carry_add_sub_full": c5_mean_car[0],
        }
        arm_gsm_mat = _outcomes_matrix([arm_outcomes[arm_id]["gsm8k_test_m3"]], ordered_ids["gsm8k_test_m3"])
        arm_car_mat = _outcomes_matrix([arm_outcomes[arm_id]["carry_add_sub_full"]], ordered_ids["carry_add_sub_full"])

        c5_controls[arm_id] = {
            "seeds": seed_summaries,
            "seed_mean_gsm8k_m3_pass_at_1": round(float(c5_mean_gsm.mean()), 6),
            "seed_mean_carry_full_pass_at_1": round(float(c5_mean_car.mean()), 6),
            "arm_minus_c5_mean": {
                "gsm8k_test_m3": hierarchical_bootstrap_contrast(
                    c5_mean_gsm, arm_gsm_mat, n_boot=n_boot, seed=seed
                ),
                "carry_add_sub_full": hierarchical_bootstrap_contrast(
                    c5_mean_car, arm_car_mat, n_boot=n_boot, seed=seed
                ),
            },
        }

    # Pairwise per-arm comparisons
    endpoints_all = (
        "gsm8k_test_full",
        "gsm8k_test_rest",
        "gsm8k_test_m3",
        "carry_add_sub_full",
        "synthetic_ood_test",
        "retention_ifeval",
    )
    paired: dict[str, Any] = {}
    for arm_id in arm_ids:
        spec = ARM_BY_ID[arm_id]
        c4_key = "C4_act" if spec.track == "T2" else "C4_weights"
        for ref_key in ("C0_raw", "Qwen3.5-2B", "C3", c4_key):
            paired[f"{ref_key}_to_{arm_id}"] = {
                ep: _paired_comparison(base_outcomes[ref_key][ep], arm_outcomes[arm_id][ep], n_boot=n_boot, seed=seed)
                for ep in endpoints_all
            }

    for c1_arm, t1_arm in (
        ("H008_C1", "H008_T1"),
        ("H008_C1", "H009_T1"),
        ("N001_C1", "N001_T1"),
        ("N001_C1", "N002_T1"),
    ):
        if c1_arm in arm_outcomes and t1_arm in arm_outcomes:
            paired[f"{c1_arm}_to_{t1_arm}"] = {
                ep: _paired_comparison(arm_outcomes[c1_arm][ep], arm_outcomes[t1_arm][ep], n_boot=n_boot, seed=seed)
                for ep in endpoints_all
            }

    # Unpooled hierarchical track & subgroup summaries
    groups: tuple[tuple[str, tuple[str, ...], str | None], ...] = (
        ("T1_all", ("H008_T1", "H009_T1", "N001_T1", "N002_T1"), "C4_weights"),
        ("T1_astra63", ("H008_T1", "H009_T1"), "C4_weights"),
        ("T1_neon", ("N001_T1", "N002_T1"), "C4_weights"),
        ("T2_all", ("H010_T2", "H011_T2", "N003_T2", "N004_T2"), "C4_act"),
        ("T2_astra63", ("H010_T2", "H011_T2"), "C4_act"),
        ("T2_neon", ("N003_T2", "N004_T2"), "C4_act"),
        ("C1_all", ("H008_C1", "N001_C1"), "C4_weights"),
    )

    c1_members = [m for m in ("H008_C1", "N001_C1") if m in arm_outcomes]
    track_summaries: dict[str, Any] = {}
    for gname, members, c4_key in groups:
        present = [m for m in members if m in arm_outcomes]
        if len(present) != len(members):
            continue
        ep_out: dict[str, Any] = {}
        for ep in endpoints_all:
            ids = ordered_ids[ep]
            mat_b = _outcomes_matrix([arm_outcomes[m][ep] for m in present], ids)
            mat_c0 = _outcomes_matrix([base_outcomes["C0_raw"][ep]], ids)
            mat_c3 = _outcomes_matrix([base_outcomes["C3"][ep]], ids)
            ep_entry: dict[str, Any] = {
                "session_accs": {m: round(float(mat_b[idx].mean()), 6) for idx, m in enumerate(present)},
                "mean_pass_at_1": round(float(mat_b.mean()), 6),
                "std_pass_at_1": round(float(mat_b.mean(axis=1).std(ddof=1)) if len(present) > 1 else 0.0, 6),
                "vs_C0_raw": hierarchical_bootstrap_contrast(mat_c0, mat_b, n_boot=n_boot, seed=seed),
                "vs_C3": hierarchical_bootstrap_contrast(mat_c3, mat_b, n_boot=n_boot, seed=seed),
            }
            if c4_key is not None:
                mat_c4 = _outcomes_matrix([base_outcomes[c4_key][ep]], ids)
                ep_entry[f"vs_{c4_key}"] = hierarchical_bootstrap_contrast(
                    mat_c4, mat_b, n_boot=n_boot, seed=seed
                )
            if gname != "C1_all" and len(c1_members) == 2:
                mat_c1 = _outcomes_matrix([arm_outcomes[m][ep] for m in c1_members], ids)
                ep_entry["vs_C1_all"] = hierarchical_bootstrap_contrast(
                    mat_c1, mat_b, n_boot=n_boot, seed=seed
                )
            if ep in ("gsm8k_test_m3", "carry_add_sub_full") and all(m in c5_mean_mats for m in present):
                mat_c5 = np.stack([c5_mean_mats[m][ep] for m in present], axis=0)
                ep_entry["vs_paired_C5_mean"] = hierarchical_bootstrap_contrast(
                    mat_c5, mat_b, n_boot=n_boot, seed=seed, paired_sessions=True
                )
            ep_out[ep] = ep_entry

        ppls = [float(arms_summary[m]["prose_perplexity"]["perplexity"]) for m in present]
        track_summaries[gname] = {
            "session_arms": list(present),
            "n_sessions": len(present),
            "c4_comparator": c4_key,
            "prose_perplexity_mean": round(float(np.mean(ppls)), 4),
            "prose_perplexity_range": [round(float(min(ppls)), 4), round(float(max(ppls)), 4)],
            "endpoints": ep_out,
        }

    # Holm-Bonferroni per track (strictly unpooled)
    holm_by_track: dict[str, Any] = {}
    for tr_key, c4_key in (("T1_all", "C4_weights"), ("T2_all", "C4_act")):
        if tr_key in track_summaries:
            holm_by_track[tr_key] = {}
            for ep in ("gsm8k_test_full", "gsm8k_test_rest", "carry_add_sub_full", "synthetic_ood_test"):
                ep_data = track_summaries[tr_key]["endpoints"][ep]
                holm_by_track[tr_key][ep] = holm_bonferroni(
                    {
                        "vs_C1_all_hier": ep_data["vs_C1_all"]["hierarchical_boot_two_sided_p"],
                        f"vs_{c4_key}_hier": ep_data[f"vs_{c4_key}"]["hierarchical_boot_two_sided_p"],
                    }
                )

    # Between-editor contrasts (GPT-6.3 Astra vs Gemini 4 Neon) per track
    editor_contrasts: dict[str, Any] = {}
    for tr_label, astra_arms, neon_arms in (
        ("T1", ("H008_T1", "H009_T1"), ("N001_T1", "N002_T1")),
        ("T2", ("H010_T2", "H011_T2"), ("N003_T2", "N004_T2")),
    ):
        if all(a in arm_outcomes for a in astra_arms + neon_arms):
            editor_contrasts[tr_label] = {
                ep: hierarchical_bootstrap_contrast(
                    _outcomes_matrix([arm_outcomes[m][ep] for m in neon_arms], ordered_ids[ep]),
                    _outcomes_matrix([arm_outcomes[m][ep] for m in astra_arms], ordered_ids[ep]),
                    n_boot=n_boot,
                    seed=seed,
                )
                for ep in endpoints_all
            }
            a_ppls = [float(arms_summary[m]["prose_perplexity"]["perplexity"]) for m in astra_arms]
            n_ppls = [float(arms_summary[m]["prose_perplexity"]["perplexity"]) for m in neon_arms]
            editor_contrasts[tr_label]["prose_perplexity"] = {
                "astra63_mean": round(float(np.mean(a_ppls)), 4),
                "neon_mean": round(float(np.mean(n_ppls)), 4),
                "astra63_minus_neon": round(float(np.mean(a_ppls) - np.mean(n_ppls)), 4),
            }

    # Connor McNemar power on n=1,319 GSM8K for each arm vs C0_raw and vs track C4
    power_analysis: dict[str, Any] = {}
    for arm_id in arm_ids:
        spec = ARM_BY_ID[arm_id]
        c4_key = "C4_act" if spec.track == "T2" else "C4_weights"
        for ref_key in ("C0_raw", c4_key):
            comp = paired[f"{ref_key}_to_{arm_id}"]["gsm8k_test_full"]
            p_disc = (comp["improved"] + comp["regressed"]) / comp["n"]
            power_analysis[f"{ref_key}_to_{arm_id}"] = {
                "observed_discordant_rate_n1319": round(p_disc, 4),
                "power_n1319_alpha05": round(connor_mcnemar_power(p_disc, 1319, 0.05, 0.05), 4),
                "power_n1319_alpha025": round(connor_mcnemar_power(p_disc, 1319, 0.05, 0.025), 4),
            }

    # Preregistered criteria evaluation (Protocol v0.3 / D014)
    criteria_check: dict[str, Any] = {}
    for tr_key, c4_key in (("T1_all", "C4_weights"), ("T2_all", "C4_act")):
        if tr_key in track_summaries:
            eps = track_summaries[tr_key]["endpoints"]
            members = track_summaries[tr_key]["session_arms"]
            speed_ratios = [arms_summary[m]["efficiency_vs_C0_raw"]["speed_ratio"] for m in members]
            mem_ratios = [arms_summary[m]["efficiency_vs_C0_raw"]["mps_mem_ratio"] for m in members]
            gsm_vs_c0 = eps["gsm8k_test_full"]["vs_C0_raw"]["delta_pp"]
            car_vs_c0 = eps["carry_add_sub_full"]["vs_C0_raw"]["delta_pp"]
            adv_c1 = eps["gsm8k_test_full"]["vs_C1_all"]["delta_pp"]
            adv_c4 = eps["gsm8k_test_full"][f"vs_{c4_key}"]["delta_pp"]
            adv_c5 = eps["gsm8k_test_m3"]["vs_paired_C5_mean"]["delta_pp"]
            ood_vs_c0 = eps["synthetic_ood_test"]["vs_C0_raw"]["delta_pp"]
            ret_vs_c0 = eps["retention_ifeval"]["vs_C0_raw"]["delta_pp"]
            criteria_check[tr_key] = {
                "math_gain_ge_5pp_gsm8k_and_pos_carry": gsm_vs_c0 >= 5.0 and car_vs_c0 > 0.0,
                "agent_advantage_over_C1_and_C4_holm_sig": (
                    adv_c1 > 0.0
                    and adv_c4 > 0.0
                    and max(holm_by_track[tr_key]["gsm8k_test_full"].values()) < 0.05
                ),
                "donor_dependence_pos_over_C5": (
                    adv_c5 > 0.0 and eps["gsm8k_test_m3"]["vs_paired_C5_mean"]["hierarchical_boot_two_sided_p"] < 0.05
                ),
                "ood_generalization_pos": ood_vs_c0 > 0.0,
                "retention_drop_le_3pp": ret_vs_c0 >= -3.0,
                "structural_invariants_exact": all(
                    arms_summary[m]["replay_verification"]["total_params"] == 873_438_784
                    and arms_summary[m]["replay_verification"]["frozen_tensors_verified"] == 153
                    for m in members
                ),
                "device_efficiency_within_10pct": (
                    all(0.90 <= s <= 1.10 for s in speed_ratios) and all(r <= 1.10 for r in mem_ratios)
                ),
                "observed_values": {
                    "gsm8k_full_vs_c0_pp": gsm_vs_c0,
                    "carry_full_vs_c0_pp": car_vs_c0,
                    "gsm8k_full_vs_c1_pp": adv_c1,
                    "gsm8k_full_vs_c4_pp": adv_c4,
                    "gsm8k_m3_vs_c5_pp": adv_c5,
                    "ood_vs_c0_pp": ood_vs_c0,
                    "retention_vs_c0_pp": ret_vs_c0,
                    "speed_ratio_range": [min(speed_ratios), max(speed_ratios)],
                    "mps_mem_ratio_range": [min(mem_ratios), max(mem_ratios)],
                },
            }

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "D015_Stage_B_isolated_confirmatory",
        "scope": {
            "gsm8k_test_full_n": 1319,
            "gsm8k_test_m3_n": 200,
            "gsm8k_test_rest_n": 1119,
            "carry_add_sub_full_n": 100,
            "synthetic_ood_test_n": 100,
            "retention_ifeval_n": 30,
            "prose_perplexity_passages_n": 10,
            "c5_seeds": list(seeds),
            "c5_gsm8k_n": 200,
            "c5_carry_n": 100,
            "n_boot": n_boot,
            "bootstrap_seed": seed,
            "raw_logs_location": str(isolated_dir / "d015_logs"),
        },
        "baselines": baselines,
        "arms": arms_summary,
        "c5_controls": c5_controls,
        "paired_comparisons": paired,
        "hierarchical_track_summaries": track_summaries,
        "holm_bonferroni": holm_by_track,
        "editor_contrasts_astra63_vs_neon": editor_contrasts,
        "achieved_mcnemar_power_5pp": power_analysis,
        "preregistered_criteria_check": criteria_check,
    }

    forbidden_hits = check_no_forbidden_keys(report)
    manifest_hits: list[str] = []
    for mp in sorted(MANIFEST_DIR.glob("d015_*.json")):
        manifest_hits.extend(check_no_forbidden_keys(json.loads(mp.read_text(encoding="utf-8")), mp.name))
    if forbidden_hits or manifest_hits:
        raise AssertionError(f"Isolation leak detected in keys: {forbidden_hits + manifest_hits}")
    report["isolation_audit"] = {
        "forbidden_keys_checked": sorted(FORBIDDEN_MANIFEST_KEYS),
        "report_hits": 0,
        "manifest_hits": 0,
        "manifests_audited": len(list(MANIFEST_DIR.glob("d015_*.json"))),
        "passed": True,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    compact = {
        arm_id: {
            "gsm8k_1319": round(arms_summary[arm_id]["datasets"]["gsm8k_test_full"]["metrics"]["pass_at_1"], 4),
            "gsm8k_rest_1119": round(arms_summary[arm_id]["datasets"]["gsm8k_test_rest"]["metrics"]["pass_at_1"], 4),
            "carry_100": round(arms_summary[arm_id]["datasets"]["carry_add_sub_full"]["metrics"]["pass_at_1"], 4),
            "ood_100": round(arms_summary[arm_id]["datasets"]["synthetic_ood_test"]["metrics"]["pass_at_1"], 4),
            "ret_30": round(arms_summary[arm_id]["retention_ifeval"]["pass_rate"], 4),
            "ppl": arms_summary[arm_id]["prose_perplexity"]["perplexity"],
            "tok_s": arms_summary[arm_id]["datasets"]["gsm8k_test_full"]["tokens_per_sec"],
        }
        for arm_id in arm_ids
    }
    print(json.dumps({"arms": compact, "criteria": criteria_check}, indent=2), flush=True)
    return report


def _parse_arms_arg(arms_arg: str | None) -> list[str]:
    if not arms_arg:
        return [spec.arm_id for spec in ARM_SPECS]
    requested = [a.strip() for a in arms_arg.split(",") if a.strip()]
    unknown = [a for a in requested if a not in ARM_BY_ID]
    if unknown:
        raise ValueError(f"Unknown arm IDs: {unknown}")
    return requested


def _parse_seeds_arg(seeds_arg: str) -> tuple[int, ...]:
    return tuple(int(s.strip()) for s in seeds_arg.split(",") if s.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("verify_c5", "eval_main", "eval_c5", "analyze", "all"),
        default="all",
    )
    parser.add_argument("--arms", default=None, help="Optional comma-separated subset of arm IDs")
    parser.add_argument("--c5-seeds", default="42,43,44")
    parser.add_argument("--c5-gsm8k-mode", choices=("m3_200", "full_1319"), default="m3_200")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--isolated-dir", default=str(DEFAULT_ISOLATED_DIR))
    parser.add_argument("--output", default="results/d015_isolated_confirmatory.json")
    args = parser.parse_args()

    arm_ids = _parse_arms_arg(args.arms)
    seeds = _parse_seeds_arg(args.c5_seeds)
    iso_dir = Path(args.isolated_dir)

    if args.stage in ("verify_c5", "all"):
        run_verify_c5(arm_ids, seeds=seeds)
    if args.stage in ("eval_main", "all"):
        run_eval_main(iso_dir, arm_ids=arm_ids, device=args.device, dtype_name=args.dtype)
    if args.stage in ("eval_c5", "all"):
        run_eval_c5(
            iso_dir,
            arm_ids=arm_ids,
            seeds=seeds,
            c5_gsm8k_mode=args.c5_gsm8k_mode,
            device=args.device,
            dtype_name=args.dtype,
        )
    if args.stage in ("analyze", "all"):
        run_analyze(iso_dir, arm_ids=arm_ids, seeds=seeds, output_path=Path(args.output))


if __name__ == "__main__":
    main()
