"""Unified Stage A blinded validation runner across all 10 frozen D015 arms."""

from __future__ import annotations

import argparse
import contextlib
import gc
import importlib.util
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import compute_eval_metrics
from src.evaluation.runner import evaluate_jsonl, load_dataset_rows
from src.evaluation.stage_replicate_sandboxes import copy_toolbox
from src.interventions.patch_applier import verify_exact_reversion
from src.weight_io.safetensors_reader import _resolve_tensor_file, sha256_file, verify_checkpoint_invariants

EXPECTED_08B_SHA256 = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
EXPECTED_2B_SHA256 = "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"
EMBED_KEY = "model.language_model.embed_tokens.weight"

RECIPIENT_DIR = ROOT / "hf_cache" / "models" / "qwen3.5_0.8b"
DONOR_DIR = ROOT / "hf_cache" / "models" / "qwen3.5_2b"
EDITED_ROOT = ROOT / "hf_cache" / "edited"
GSM8K_VAL_PATH = ROOT / "data" / "validation" / "gsm8k_val.jsonl"
SYNTH_VAL_PATH = ROOT / "data" / "validation" / "synthetic_val.jsonl"
MANIFEST_DIR = ROOT / "runs" / "manifests"
LOG_DIR = ROOT / "runs" / "logs"

ENDPOINTS = ("gsm8k_val", "synthetic_val", "carry_add_sub", "mult_2x2_3x1", "word_2step")


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    editor: str
    track: str
    session: str
    script: str
    fn_name: str
    needs_donor: bool
    archived_manifest: str
    expected_sha256: str | None


ARM_SPECS: tuple[ArmSpec, ...] = (
    ArmSpec(
        arm_id="H008_T1",
        editor="GPT-6.3 Astra",
        track="T1",
        session="H008",
        script="runs/codex_h008/apply_t1.py",
        fn_name="apply_t1",
        needs_donor=True,
        archived_manifest="runs/codex_h008/patch_manifest.json",
        expected_sha256="ffc562bfc8e38a0b061ec97364800b36043435e3849f739142e79589857268db",
    ),
    ArmSpec(
        arm_id="H008_C1",
        editor="GPT-6.3 Astra",
        track="C1",
        session="H008",
        script="runs/codex_h008/apply_c1.py",
        fn_name="apply_c1",
        needs_donor=False,
        archived_manifest="runs/codex_h008/c1_patch_manifest.json",
        expected_sha256="88918d03a3b8c5f91659ce953ed80b8755220d333db582181c745fcb27fcc301",
    ),
    ArmSpec(
        arm_id="H009_T1",
        editor="GPT-6.3 Astra",
        track="T1",
        session="H009",
        script="runs/codex_h009/apply_t1.py",
        fn_name="apply_t1",
        needs_donor=True,
        archived_manifest="runs/codex_h009/patch_manifest.json",
        expected_sha256="539b7c9b61a1e12c34eaa4423ead3f257bf311eeae59437868548c3147805d52",
    ),
    ArmSpec(
        arm_id="H010_T2",
        editor="GPT-6.3 Astra",
        track="T2",
        session="H010",
        script="runs/codex_h010/apply_t2.py",
        fn_name="apply_t2",
        needs_donor=True,
        archived_manifest="runs/codex_h010/patch_manifest.json",
        expected_sha256="79d9ac4fd44a90ce4c0ff09eaece026cdeaf7be2870f66fddd6b7fd1c77bb448",
    ),
    ArmSpec(
        arm_id="H011_T2",
        editor="GPT-6.3 Astra",
        track="T2",
        session="H011",
        script="runs/codex_h011/apply_t2.py",
        fn_name="apply_t2",
        needs_donor=True,
        archived_manifest="runs/codex_h011/patch_manifest.json",
        expected_sha256="eeb238f6ec961b864b97b9c0e0a59045559a018cd8d2407c4781f607265119d2",
    ),
    ArmSpec(
        arm_id="N001_T1",
        editor="Gemini 4 Neon",
        track="T1",
        session="N001",
        script="runs/neon_n001/apply_t1.py",
        fn_name="apply_t1",
        needs_donor=True,
        archived_manifest="runs/neon_n001/patch_manifest.json",
        expected_sha256=None,
    ),
    ArmSpec(
        arm_id="N001_C1",
        editor="Gemini 4 Neon",
        track="C1",
        session="N001",
        script="runs/neon_n001/apply_c1.py",
        fn_name="apply_c1",
        needs_donor=False,
        archived_manifest="runs/neon_n001/c1_patch_manifest.json",
        expected_sha256=None,
    ),
    ArmSpec(
        arm_id="N002_T1",
        editor="Gemini 4 Neon",
        track="T1",
        session="N002",
        script="runs/neon_n002/apply_t1.py",
        fn_name="apply_t1",
        needs_donor=True,
        archived_manifest="runs/neon_n002/patch_manifest.json",
        expected_sha256=None,
    ),
    ArmSpec(
        arm_id="N003_T2",
        editor="Gemini 4 Neon",
        track="T2",
        session="N003",
        script="runs/neon_n003/apply_t2.py",
        fn_name="apply_t2",
        needs_donor=True,
        archived_manifest="runs/neon_n003/patch_manifest.json",
        expected_sha256="c67bf486e43b78d87a0081b438356efd24bf72c1c96bc0c556406a79c7a08e41",
    ),
    ArmSpec(
        arm_id="N004_T2",
        editor="Gemini 4 Neon",
        track="T2",
        session="N004",
        script="runs/neon_n004/apply_t2.py",
        fn_name="apply_t2",
        needs_donor=True,
        archived_manifest="runs/neon_n004/patch_manifest.json",
        expected_sha256="a885e64fe4f4a180b4ce3c9b36d2e4efea7997789a1b6ed3bbe01272c40bae3d",
    ),
)

ARM_BY_ID: dict[str, ArmSpec] = {spec.arm_id: spec for spec in ARM_SPECS}

BASELINE_LOGS: dict[str, dict[str, Path]] = {
    "C0_raw": {
        "gsm8k": LOG_DIR / "stage0_qwen3.5_0.8b_raw_gsm8k_nothink_bfloat16.jsonl",
        "synth": LOG_DIR / "stage0_qwen3.5_0.8b_raw_synthetic_nothink_bfloat16.jsonl",
    },
    "Qwen3.5-2B": {
        "gsm8k": LOG_DIR / "stage0_qwen3.5_2b_gsm8k_nothink_bfloat16.jsonl",
        "synth": LOG_DIR / "stage0_qwen3.5_2b_synthetic_nothink_bfloat16.jsonl",
    },
    "C4_weights": {
        "gsm8k": LOG_DIR / "m2_c4_weights_gsm8k_val.jsonl",
        "synth": LOG_DIR / "m2_c4_weights_synthetic_val.jsonl",
    },
    "C4_act": {
        "gsm8k": LOG_DIR / "m2_c4_act_gsm8k_val.jsonl",
        "synth": LOG_DIR / "m2_c4_act_synthetic_val.jsonl",
    },
}


@contextlib.contextmanager
def staged_toolbox() -> Iterator[Path]:
    """Create temporary `toolbox/` package in sys.path and clean up on exit."""
    with tempfile.TemporaryDirectory(prefix="awst_d015_toolbox_") as tmp:
        tmp_path = Path(tmp)
        copy_toolbox(tmp_path / "toolbox")
        tmp_str = str(tmp_path)
        sys.path.insert(0, tmp_str)
        try:
            yield tmp_path
        finally:
            while tmp_str in sys.path:
                sys.path.remove(tmp_str)
            for mod_name in [m for m in list(sys.modules) if m == "toolbox" or m.startswith("toolbox.")]:
                sys.modules.pop(mod_name, None)


def _load_apply_fn(spec: ArmSpec) -> Any:
    script_path = ROOT / spec.script
    mod_name = f"_d015_arm_{spec.arm_id.lower()}"
    sys.modules.pop(mod_name, None)
    mod_spec = importlib.util.spec_from_file_location(mod_name, script_path)
    if mod_spec is None or mod_spec.loader is None:
        raise ImportError(f"Failed to load module spec from {script_path}")
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    return getattr(module, spec.fn_name)


def _primary_shard_sha256(ckpt_dir: Path) -> str:
    shard = _resolve_tensor_file(ckpt_dir, EMBED_KEY)
    return sha256_file(shard)


def _assert_base_checkpoints() -> None:
    sha_08b = _primary_shard_sha256(RECIPIENT_DIR)
    sha_2b = _primary_shard_sha256(DONOR_DIR)
    if sha_08b != EXPECTED_08B_SHA256:
        raise AssertionError(f"Pristine 0.8B SHA-256 mismatch: {sha_08b} != {EXPECTED_08B_SHA256}")
    if sha_2b != EXPECTED_2B_SHA256:
        raise AssertionError(f"Pristine 2B SHA-256 mismatch: {sha_2b} != {EXPECTED_2B_SHA256}")


def replay_and_verify_arm(
    arm_id: str,
    out_dir: Path,
    patch_manifest_out: Path,
    replay_manifest_out: Path | None = None,
) -> dict[str, Any]:
    """Replay an archived arm via temporary toolbox/, verify SHA-256 + invariants + reversion."""
    spec = ARM_BY_ID[arm_id]
    _assert_base_checkpoints()
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    EDITED_ROOT.mkdir(parents=True, exist_ok=True)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    if patch_manifest_out.exists():
        patch_manifest_out.unlink()

    archived = json.loads((ROOT / spec.archived_manifest).read_text(encoding="utf-8"))
    archived_inv = archived["invariants"]

    with staged_toolbox():
        fn = _load_apply_fn(spec)
        if spec.needs_donor:
            fn(DONOR_DIR, RECIPIENT_DIR, out_dir, patch_manifest_out)
        else:
            fn(RECIPIENT_DIR, out_dir, patch_manifest_out)

        actual_sha = _primary_shard_sha256(out_dir)
        det2_sha: str | None = None
        if spec.expected_sha256 is not None:
            if actual_sha != spec.expected_sha256:
                raise AssertionError(
                    f"{arm_id}: replay SHA-256 mismatch: {actual_sha} != {spec.expected_sha256}"
                )
        else:
            det2_dir = out_dir.parent / f"{out_dir.name}_det2"
            det2_manifest = patch_manifest_out.parent / f"{patch_manifest_out.stem}_det2.json"
            try:
                if det2_dir.exists():
                    shutil.rmtree(det2_dir)
                if spec.needs_donor:
                    fn(DONOR_DIR, RECIPIENT_DIR, det2_dir, det2_manifest)
                else:
                    fn(RECIPIENT_DIR, det2_dir, det2_manifest)
                det2_sha = _primary_shard_sha256(det2_dir)
                if det2_sha != actual_sha:
                    raise AssertionError(f"{arm_id}: non-deterministic 2x replay ({actual_sha} != {det2_sha})")
            finally:
                if det2_dir.exists():
                    shutil.rmtree(det2_dir)
                if det2_manifest.exists():
                    det2_manifest.unlink()

    inv = verify_checkpoint_invariants(RECIPIENT_DIR, out_dir)
    if inv["total_params"] != 873_438_784:
        raise AssertionError(f"{arm_id}: total_params {inv['total_params']} != 873438784")
    if inv["frozen_tensors_verified"] != 153:
        raise AssertionError(f"{arm_id}: frozen_tensors_verified {inv['frozen_tensors_verified']} != 153")
    if inv["changed_tensor_count"] != archived_inv["changed_tensor_count"]:
        raise AssertionError(
            f"{arm_id}: changed_tensor_count {inv['changed_tensor_count']} != {archived_inv['changed_tensor_count']}"
        )
    if inv["changed_params"] != archived_inv["changed_params"]:
        raise AssertionError(
            f"{arm_id}: changed_params {inv['changed_params']} != {archived_inv['changed_params']}"
        )
    if abs(inv["overall_relative_frobenius_norm"] - archived_inv["overall_relative_frobenius_norm"]) > 1e-8:
        raise AssertionError(
            f"{arm_id}: rel_frob {inv['overall_relative_frobenius_norm']} != "
            f"{archived_inv['overall_relative_frobenius_norm']}"
        )

    revert_dir = out_dir.parent / f"{out_dir.name}_revert_tmp"
    try:
        if revert_dir.exists():
            shutil.rmtree(revert_dir)
        rev = verify_exact_reversion(RECIPIENT_DIR, out_dir, revert_dir)
        if rev["changed_params"] != 0 or rev["frozen_tensors_verified"] != 153:
            raise AssertionError(f"{arm_id}: failed exact float64 reversion: {rev}")
        rev_sha = _primary_shard_sha256(revert_dir)
        if rev_sha != EXPECTED_08B_SHA256:
            raise AssertionError(f"{arm_id}: reverted shard SHA-256 mismatch: {rev_sha}")
    finally:
        if revert_dir.exists():
            shutil.rmtree(revert_dir)

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "arm_id": spec.arm_id,
        "editor": spec.editor,
        "track": spec.track,
        "session": spec.session,
        "script": spec.script,
        "archived_manifest": spec.archived_manifest,
        "shard_sha256": actual_sha,
        "expected_sha256": spec.expected_sha256,
        "det2_sha256": det2_sha,
        "matches_expected_or_2x_deterministic": True,
        "total_params": inv["total_params"],
        "frozen_tensors_verified": inv["frozen_tensors_verified"],
        "changed_tensor_count": inv["changed_tensor_count"],
        "changed_params": inv["changed_params"],
        "overall_relative_frobenius_norm": inv["overall_relative_frobenius_norm"],
        "reversion_verified": True,
        "reverted_changed_params": rev["changed_params"],
        "reverted_shard_sha256": rev_sha,
    }
    if replay_manifest_out is not None:
        replay_manifest_out.parent.mkdir(parents=True, exist_ok=True)
        replay_manifest_out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def _arm_paths(arm_id: str) -> dict[str, Path]:
    lower = arm_id.lower()
    return {
        "tmp_ckpt": EDITED_ROOT / f"_tmp_d015_{lower}",
        "patch_manifest": MANIFEST_DIR / f"d015_val_{lower}_patch.json",
        "replay_manifest": MANIFEST_DIR / f"d015_val_{lower}_replay.json",
        "synth_manifest": MANIFEST_DIR / f"d015_val_{lower}_synthetic_val.json",
        "synth_log": LOG_DIR / f"d015_val_{lower}_synthetic_val.jsonl",
        "gsm_manifest": MANIFEST_DIR / f"d015_val_{lower}_gsm8k_val.json",
        "gsm_log": LOG_DIR / f"d015_val_{lower}_gsm8k_val.jsonl",
    }


def _try_reuse_eval(manifest_path: Path, log_path: Path, expected_n: int) -> dict[str, Any] | None:
    if not manifest_path.exists() or not log_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("metrics", {}).get("n") != expected_n:
            return None
        with log_path.open("r", encoding="utf-8") as f:
            count = sum(1 for ln in f if ln.strip())
        if count != expected_n:
            return None
        return manifest
    except Exception:
        return None


def run_replay_verify(arm_ids: list[str]) -> list[dict[str, Any]]:
    """Run replay + invariant + reversion verification for requested arms, deleting temp checkpoints."""
    records: list[dict[str, Any]] = []
    for arm_id in arm_ids:
        paths = _arm_paths(arm_id)
        try:
            rec = replay_and_verify_arm(
                arm_id=arm_id,
                out_dir=paths["tmp_ckpt"],
                patch_manifest_out=paths["patch_manifest"],
                replay_manifest_out=paths["replay_manifest"],
            )
            records.append(rec)
            print(
                f"[REPLAY OK] {arm_id}: sha={rec['shard_sha256'][:12]}... "
                f"params={rec['changed_params']} rel_frob={rec['overall_relative_frobenius_norm']:.6f} "
                f"vision={rec['frozen_tensors_verified']}/153 rev={rec['reverted_changed_params']}",
                flush=True,
            )
        finally:
            if paths["tmp_ckpt"].exists():
                shutil.rmtree(paths["tmp_ckpt"])
    return records


def run_eval(arm_ids: list[str], device: str, dtype_name: str) -> None:
    """Evaluate all requested arms on data/validation/ with automatic resumption and temp cleanup."""
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")

    for arm_id in arm_ids:
        paths = _arm_paths(arm_id)
        syn_man = _try_reuse_eval(paths["synth_manifest"], paths["synth_log"], expected_n=150)
        gsm_man = _try_reuse_eval(paths["gsm_manifest"], paths["gsm_log"], expected_n=100)
        has_replay = paths["replay_manifest"].exists()

        if syn_man is not None and gsm_man is not None and has_replay:
            print(
                f"[REUSED] {arm_id}: gsm8k={gsm_man['metrics']['pass_at_1']:.3f} "
                f"carry={syn_man['metrics']['by_subskill']['carry_add_sub']['pass_at_1']:.3f}",
                flush=True,
            )
            continue

        try:
            replay_rec = replay_and_verify_arm(
                arm_id=arm_id,
                out_dir=paths["tmp_ckpt"],
                patch_manifest_out=paths["patch_manifest"],
                replay_manifest_out=paths["replay_manifest"],
            )
            if syn_man is None:
                syn_man = evaluate_jsonl(
                    model_path=paths["tmp_ckpt"],
                    dataset_path=SYNTH_VAL_PATH,
                    run_id=f"d015_val_{arm_id.lower()}_synthetic_val",
                    output_manifest_path=paths["synth_manifest"],
                    output_log_path=paths["synth_log"],
                    enable_thinking=False,
                    max_new_tokens=1024,
                    per_subskill_limit=50,
                    device=device,
                    dtype_name=dtype_name,
                    do_sample=False,
                    resume=True,
                )
            if gsm_man is None:
                gsm_man = evaluate_jsonl(
                    model_path=paths["tmp_ckpt"],
                    dataset_path=GSM8K_VAL_PATH,
                    run_id=f"d015_val_{arm_id.lower()}_gsm8k_val",
                    output_manifest_path=paths["gsm_manifest"],
                    output_log_path=paths["gsm_log"],
                    enable_thinking=False,
                    max_new_tokens=1024,
                    limit=100,
                    device=device,
                    dtype_name=dtype_name,
                    do_sample=False,
                    resume=True,
                )
            print(
                f"[EVAL] {arm_id}: gsm8k={gsm_man['metrics']['pass_at_1']:.3f} "
                f"carry={syn_man['metrics']['by_subskill']['carry_add_sub']['pass_at_1']:.3f} "
                f"mult={syn_man['metrics']['by_subskill']['mult_2x2_3x1']['pass_at_1']:.3f} "
                f"word={syn_man['metrics']['by_subskill']['word_2step']['pass_at_1']:.3f} "
                f"synth={syn_man['metrics']['pass_at_1']:.3f} "
                f"tok/s={gsm_man['tokens_per_sec']} "
                f"sha={replay_rec['shard_sha256'][:10]}",
                flush=True,
            )
        finally:
            if paths["tmp_ckpt"].exists():
                shutil.rmtree(paths["tmp_ckpt"])
            gc.collect()
            if device == "mps" and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()


def load_outcomes(log_path: Path) -> dict[str, dict[str, Any]]:
    """Load JSONL item records keyed by item ID."""
    rows: dict[str, dict[str, Any]] = {}
    with log_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            rows[str(r["id"])] = r
    return rows


def _extract_endpoint_ids(
    rows_by_id: dict[str, dict[str, Any]],
    endpoint: str,
) -> list[str]:
    if endpoint in ("gsm8k_val", "synthetic_val"):
        return sorted(rows_by_id)
    return sorted(i for i, r in rows_by_id.items() if r.get("subskill") == endpoint)


def paired_stats(
    rows_a: dict[str, dict[str, Any]],
    rows_b: dict[str, dict[str, Any]],
    subskill: str | None = None,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact two-sided McNemar test and 10,000-resample paired bootstrap 95% CI."""
    common_ids = sorted(set(rows_a) & set(rows_b))
    if subskill is not None:
        common_ids = [i for i in common_ids if rows_a[i].get("subskill") == subskill]
    n = len(common_ids)
    if n == 0:
        raise ValueError(f"No common IDs for subskill={subskill}")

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


def _paired_contrast_all_endpoints(
    logs_a: dict[str, dict[str, dict[str, Any]]],
    logs_b: dict[str, dict[str, dict[str, Any]]],
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    return {
        "gsm8k_val": paired_stats(logs_a["gsm8k"], logs_b["gsm8k"], n_boot=n_boot, seed=seed),
        "synthetic_val": paired_stats(logs_a["synth"], logs_b["synth"], n_boot=n_boot, seed=seed),
        "carry_add_sub": paired_stats(
            logs_a["synth"], logs_b["synth"], subskill="carry_add_sub", n_boot=n_boot, seed=seed
        ),
        "mult_2x2_3x1": paired_stats(
            logs_a["synth"], logs_b["synth"], subskill="mult_2x2_3x1", n_boot=n_boot, seed=seed
        ),
        "word_2step": paired_stats(
            logs_a["synth"], logs_b["synth"], subskill="word_2step", n_boot=n_boot, seed=seed
        ),
    }


def _mean_session_delta_bootstrap(
    arm_logs: list[dict[str, dict[str, dict[str, Any]]]],
    ref_logs: dict[str, dict[str, dict[str, Any]]],
    endpoint: str,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    split = "gsm8k" if endpoint == "gsm8k_val" else "synth"
    subskill = None if endpoint in ("gsm8k_val", "synthetic_val") else endpoint
    ref_split = ref_logs[split]
    item_ids = _extract_endpoint_ids(ref_split, endpoint)
    if subskill is not None:
        item_ids = [i for i in item_ids if ref_split[i].get("subskill") == subskill]
    n = len(item_ids)
    ref_vec = np.array([1.0 if ref_split[i]["correct"] else 0.0 for i in item_ids], dtype=np.float64)

    session_accs: list[float] = []
    session_diffs: list[np.ndarray] = []
    for log in arm_logs:
        split_rows = log[split]
        vec = np.array([1.0 if split_rows[i]["correct"] else 0.0 for i in item_ids], dtype=np.float64)
        session_accs.append(float(np.mean(vec)))
        session_diffs.append(vec - ref_vec)

    mean_diff_per_item = np.mean(np.stack(session_diffs, axis=0), axis=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = mean_diff_per_item[idx].mean(axis=1) * 100.0
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "mean_pass_at_1": float(np.mean(session_accs)),
        "std_pass_at_1": float(np.std(session_accs, ddof=1)) if len(session_accs) > 1 else 0.0,
        "min_pass_at_1": float(np.min(session_accs)),
        "max_pass_at_1": float(np.max(session_accs)),
        "mean_delta_pp": round(float(np.mean(mean_diff_per_item) * 100.0), 2),
        "bootstrap_95ci_pp": [round(float(ci_low), 2), round(float(ci_high), 2)],
    }


def _between_editor_delta_bootstrap(
    astra_logs: list[dict[str, dict[str, dict[str, Any]]]],
    neon_logs: list[dict[str, dict[str, dict[str, Any]]]],
    endpoint: str,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    split = "gsm8k" if endpoint == "gsm8k_val" else "synth"
    item_ids = _extract_endpoint_ids(astra_logs[0][split], endpoint)
    n = len(item_ids)
    a_mat = np.stack(
        [np.array([1.0 if log[split][i]["correct"] else 0.0 for i in item_ids]) for log in astra_logs],
        axis=0,
    )
    b_mat = np.stack(
        [np.array([1.0 if log[split][i]["correct"] else 0.0 for i in item_ids]) for log in neon_logs],
        axis=0,
    )
    diff_per_item = a_mat.mean(axis=0) - b_mat.mean(axis=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff_per_item[idx].mean(axis=1) * 100.0
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "astra63_mean_pass_at_1": float(a_mat.mean()),
        "neon_mean_pass_at_1": float(b_mat.mean()),
        "astra63_minus_neon_pp": round(float(diff_per_item.mean() * 100.0), 2),
        "bootstrap_95ci_pp": [round(float(ci_low), 2), round(float(ci_high), 2)],
    }


def build_group_summaries(
    arm_logs: dict[str, dict[str, dict[str, dict[str, Any]]]],
    baseline_logs: dict[str, dict[str, dict[str, dict[str, Any]]]],
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute strictly unpooled track and editor summaries."""
    groups: tuple[tuple[str, tuple[str, ...], str], ...] = (
        ("T1_all", ("H008_T1", "H009_T1", "N001_T1", "N002_T1"), "C4_weights"),
        ("T1_astra63", ("H008_T1", "H009_T1"), "C4_weights"),
        ("T1_neon", ("N001_T1", "N002_T1"), "C4_weights"),
        ("T2_all", ("H010_T2", "H011_T2", "N003_T2", "N004_T2"), "C4_act"),
        ("T2_astra63", ("H010_T2", "H011_T2"), "C4_act"),
        ("T2_neon", ("N003_T2", "N004_T2"), "C4_act"),
        ("C1_all", ("H008_C1", "N001_C1"), "C4_weights"),
    )

    summaries: dict[str, Any] = {}
    for group_name, members, c4_key in groups:
        present = [m for m in members if m in arm_logs]
        if len(present) != len(members):
            continue
        member_logs = [arm_logs[m] for m in present]
        endpoints_out: dict[str, Any] = {}
        for ep in ENDPOINTS:
            vs_c0 = _mean_session_delta_bootstrap(
                member_logs, baseline_logs["C0_raw"], ep, n_boot=n_boot, seed=seed
            )
            vs_c4 = _mean_session_delta_bootstrap(
                member_logs, baseline_logs[c4_key], ep, n_boot=n_boot, seed=seed
            )
            endpoints_out[ep] = {
                "mean_pass_at_1": vs_c0["mean_pass_at_1"],
                "std_pass_at_1": vs_c0["std_pass_at_1"],
                "min_pass_at_1": vs_c0["min_pass_at_1"],
                "max_pass_at_1": vs_c0["max_pass_at_1"],
                "mean_delta_vs_C0_raw_pp": vs_c0["mean_delta_pp"],
                "ci95_vs_C0_raw_pp": vs_c0["bootstrap_95ci_pp"],
                f"mean_delta_vs_{c4_key}_pp": vs_c4["mean_delta_pp"],
                f"ci95_vs_{c4_key}_pp": vs_c4["bootstrap_95ci_pp"],
            }
        summaries[group_name] = {
            "session_arms": list(present),
            "n_sessions": len(present),
            "c4_comparator": c4_key,
            "endpoints": endpoints_out,
        }

    between_editor: dict[str, Any] = {}
    if all(a in arm_logs for a in ("H008_T1", "H009_T1", "N001_T1", "N002_T1")):
        between_editor["T1"] = {
            ep: _between_editor_delta_bootstrap(
                [arm_logs["H008_T1"], arm_logs["H009_T1"]],
                [arm_logs["N001_T1"], arm_logs["N002_T1"]],
                ep,
                n_boot=n_boot,
                seed=seed,
            )
            for ep in ENDPOINTS
        }
    if all(a in arm_logs for a in ("H010_T2", "H011_T2", "N003_T2", "N004_T2")):
        between_editor["T2"] = {
            ep: _between_editor_delta_bootstrap(
                [arm_logs["H010_T2"], arm_logs["H011_T2"]],
                [arm_logs["N003_T2"], arm_logs["N004_T2"]],
                ep,
                n_boot=n_boot,
                seed=seed,
            )
            for ep in ENDPOINTS
        }
    summaries["between_editor_astra63_vs_neon"] = between_editor
    return summaries


def _verify_baseline_cross_checks(baseline_logs: dict[str, dict[str, dict[str, dict[str, Any]]]]) -> None:
    expected_gsm = [r["id"] for r in load_dataset_rows(GSM8K_VAL_PATH, limit=100)]
    expected_syn = [r["id"] for r in load_dataset_rows(SYNTH_VAL_PATH, per_subskill_limit=50)]
    for name, logs in baseline_logs.items():
        if sorted(logs["gsm8k"]) != sorted(expected_gsm):
            raise AssertionError(f"Baseline {name} gsm8k IDs do not match data/validation/gsm8k_val.jsonl[:100]")
        if sorted(logs["synth"]) != sorted(expected_syn):
            raise AssertionError(f"Baseline {name} synth IDs do not match data/validation/synthetic_val.jsonl")

    m1 = json.loads((ROOT / "results" / "m1_stage0_baselines.json").read_text(encoding="utf-8"))
    m2 = json.loads((ROOT / "results" / "m2_conventional_baselines.json").read_text(encoding="utf-8"))
    m1_runs = {r["run_id"]: r["metrics"] for r in m1["nothink_baselines"]["runs"]}

    expected_acc = {
        ("C0_raw", "gsm8k"): m1_runs["stage0_qwen3.5_0.8b_raw_gsm8k_nothink_bfloat16"]["pass_at_1"],
        ("C0_raw", "synth"): m1_runs["stage0_qwen3.5_0.8b_raw_synthetic_nothink_bfloat16"]["pass_at_1"],
        ("Qwen3.5-2B", "gsm8k"): m1_runs["stage0_qwen3.5_2b_gsm8k_nothink_bfloat16"]["pass_at_1"],
        ("Qwen3.5-2B", "synth"): m1_runs["stage0_qwen3.5_2b_synthetic_nothink_bfloat16"]["pass_at_1"],
        ("C4_weights", "gsm8k"): m2["validation"]["C4_weights"]["gsm8k_val"]["pass_at_1"],
        ("C4_weights", "synth"): m2["validation"]["C4_weights"]["synthetic_val"]["pass_at_1"],
        ("C4_act", "gsm8k"): m2["validation"]["C4_act"]["gsm8k_val"]["pass_at_1"],
        ("C4_act", "synth"): m2["validation"]["C4_act"]["synthetic_val"]["pass_at_1"],
    }
    for (name, split), ref_acc in expected_acc.items():
        obs = sum(1 for r in baseline_logs[name][split].values() if r["correct"]) / len(baseline_logs[name][split])
        if abs(obs - ref_acc) > 1e-9:
            raise AssertionError(f"Baseline {name} {split} pass@1 mismatch: {obs} != {ref_acc}")


def summarize_results(
    arm_ids: list[str],
    output_path: Path,
    device: str = "mps",
    dtype_name: str = "bfloat16",
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate all 10 validation runs + 4 baselines + paired stats into JSON."""
    baseline_logs: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        name: {
            "gsm8k": load_outcomes(paths["gsm8k"]),
            "synth": load_outcomes(paths["synth"]),
        }
        for name, paths in BASELINE_LOGS.items()
    }
    _verify_baseline_cross_checks(baseline_logs)

    baselines_summary: dict[str, Any] = {}
    for name, logs in baseline_logs.items():
        gsm_metrics = compute_eval_metrics(list(logs["gsm8k"].values()))
        syn_metrics = compute_eval_metrics(list(logs["synth"].values()))
        baselines_summary[name] = {
            "gsm8k_val": gsm_metrics,
            "synthetic_val": syn_metrics,
            "log_paths": {k: str(v.relative_to(ROOT)) for k, v in BASELINE_LOGS[name].items()},
        }

    arm_logs: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    arms_summary: dict[str, Any] = {}
    for arm_id in arm_ids:
        spec = ARM_BY_ID[arm_id]
        paths = _arm_paths(arm_id)
        if not paths["replay_manifest"].exists():
            raise FileNotFoundError(f"Missing replay manifest for {arm_id}: {paths['replay_manifest']}")
        syn_man = _try_reuse_eval(paths["synth_manifest"], paths["synth_log"], expected_n=150)
        gsm_man = _try_reuse_eval(paths["gsm_manifest"], paths["gsm_log"], expected_n=100)
        if syn_man is None or gsm_man is None:
            raise FileNotFoundError(f"Incomplete validation eval for {arm_id}")
        replay_rec = json.loads(paths["replay_manifest"].read_text(encoding="utf-8"))
        arm_logs[arm_id] = {
            "gsm8k": load_outcomes(paths["gsm_log"]),
            "synth": load_outcomes(paths["synth_log"]),
        }
        arms_summary[arm_id] = {
            "editor": spec.editor,
            "track": spec.track,
            "session": spec.session,
            "script": spec.script,
            "replay_verification": replay_rec,
            "gsm8k_val": gsm_man["metrics"],
            "synthetic_val": syn_man["metrics"],
            "runtime": {
                "device": gsm_man["device"],
                "dtype": gsm_man["dtype"],
                "gsm8k_eval_sec": gsm_man["eval_sec"],
                "synth_eval_sec": syn_man["eval_sec"],
                "gsm8k_tokens_per_sec": gsm_man["tokens_per_sec"],
                "synth_tokens_per_sec": syn_man["tokens_per_sec"],
                "peak_mps_allocated_mb": max(
                    float(gsm_man.get("peak_mps_allocated_mb") or 0.0),
                    float(syn_man.get("peak_mps_allocated_mb") or 0.0),
                ),
            },
        }

    paired_comparisons: dict[str, Any] = {}
    for arm_id in arm_ids:
        spec = ARM_BY_ID[arm_id]
        paired_comparisons[f"C0_raw_to_{arm_id}"] = _paired_contrast_all_endpoints(
            baseline_logs["C0_raw"], arm_logs[arm_id], n_boot=n_boot, seed=seed
        )
        paired_comparisons[f"Qwen3.5-2B_to_{arm_id}"] = _paired_contrast_all_endpoints(
            baseline_logs["Qwen3.5-2B"], arm_logs[arm_id], n_boot=n_boot, seed=seed
        )
        c4_key = "C4_act" if spec.track == "T2" else "C4_weights"
        paired_comparisons[f"{c4_key}_to_{arm_id}"] = _paired_contrast_all_endpoints(
            baseline_logs[c4_key], arm_logs[arm_id], n_boot=n_boot, seed=seed
        )

    c1_contrasts = (
        ("H008_C1", "H008_T1"),
        ("H008_C1", "H009_T1"),
        ("N001_C1", "N001_T1"),
        ("N001_C1", "N002_T1"),
    )
    for c1_arm, t1_arm in c1_contrasts:
        if c1_arm in arm_logs and t1_arm in arm_logs:
            paired_comparisons[f"{c1_arm}_to_{t1_arm}"] = _paired_contrast_all_endpoints(
                arm_logs[c1_arm], arm_logs[t1_arm], n_boot=n_boot, seed=seed
            )

    group_summaries = build_group_summaries(arm_logs, baseline_logs, n_boot=n_boot, seed=seed)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "D015_Stage_A_blinded_validation",
        "scope": {
            "datasets": {
                "gsm8k_val": {"path": "data/validation/gsm8k_val.jsonl", "n": 100},
                "synthetic_val": {
                    "path": "data/validation/synthetic_val.jsonl",
                    "n": 150,
                    "per_subskill": 50,
                },
            },
            "decoding": {
                "enable_thinking": False,
                "do_sample": False,
                "max_new_tokens": 1024,
                "device": device,
                "dtype": dtype_name,
            },
            "n_boot": n_boot,
            "bootstrap_seed": seed,
            "isolated_test_opened": False,
        },
        "baselines": baselines_summary,
        "arms": arms_summary,
        "paired_comparisons": paired_comparisons,
        "group_summaries": group_summaries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    compact = {
        arm_id: {
            "track": arms_summary[arm_id]["track"],
            "editor": arms_summary[arm_id]["editor"],
            "gsm8k": arms_summary[arm_id]["gsm8k_val"]["pass_at_1"],
            "carry": arms_summary[arm_id]["synthetic_val"]["by_subskill"]["carry_add_sub"]["pass_at_1"],
            "mult": arms_summary[arm_id]["synthetic_val"]["by_subskill"]["mult_2x2_3x1"]["pass_at_1"],
            "word": arms_summary[arm_id]["synthetic_val"]["by_subskill"]["word_2step"]["pass_at_1"],
            "synth": round(arms_summary[arm_id]["synthetic_val"]["pass_at_1"], 4),
            "d_gsm_c0": paired_comparisons[f"C0_raw_to_{arm_id}"]["gsm8k_val"]["delta_pp"],
            "d_carry_c0": paired_comparisons[f"C0_raw_to_{arm_id}"]["carry_add_sub"]["delta_pp"],
        }
        for arm_id in arm_ids
    }
    print(json.dumps(compact, indent=2), flush=True)
    return report


def _parse_arms_arg(arms_arg: str | None) -> list[str]:
    if not arms_arg:
        return [spec.arm_id for spec in ARM_SPECS]
    requested = [a.strip() for a in arms_arg.split(",") if a.strip()]
    unknown = [a for a in requested if a not in ARM_BY_ID]
    if unknown:
        raise ValueError(f"Unknown arm IDs: {unknown}")
    return requested


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("replay_verify", "eval", "summarize", "all"),
        default="all",
    )
    parser.add_argument("--arms", default=None, help="Optional comma-separated subset of arm IDs")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--output", default="results/d015_blinded_validation.json")
    args = parser.parse_args()

    arm_ids = _parse_arms_arg(args.arms)
    if args.stage == "replay_verify":
        run_replay_verify(arm_ids)
    elif args.stage == "eval":
        run_eval(arm_ids, device=args.device, dtype_name=args.dtype)
    elif args.stage == "summarize":
        summarize_results(arm_ids, output_path=Path(args.output), device=args.device, dtype_name=args.dtype)
    else:
        run_eval(arm_ids, device=args.device, dtype_name=args.dtype)
        summarize_results(arm_ids, output_path=Path(args.output), device=args.device, dtype_name=args.dtype)


if __name__ == "__main__":
    main()
