"""Unit tests for Stage 2 CUDA evaluation runner and statistical analyzer (D017)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.evaluation.analyze_stage2_results import (
    PAIR_ARM_STRUCTURE,
    analyze_stage2_results,
    paired_mcnemar_bootstrap,
)
from src.evaluation.run_stage2_cuda_eval import (
    ALL_ARM_SPECS,
    ARM_BY_ID,
    C5_ARM_SPECS,
    C5_SEEDS,
    DONOR_REF_SPEC,
    MAIN_ARM_SPECS,
    PAIR_BASE_SPECS,
    ROOT,
    EvalTaskSpec,
    Stage2ArmSpec,
    _evaluate_jsonl_task,
    assert_no_isolated_text,
    atomic_write_json,
    evaluate_single_arm,
    get_expected_arm_sha256,
    get_phase_tasks,
    load_resumable_jsonl_safe,
    permute_donor_bundle_tensors,
    select_arms_for_phase,
    shard_arms_balanced,
    validate_phase_paths,
)


# ---------------------------------------------------------------------------
# 1. Arm Registry Completeness & Track Separation
# ---------------------------------------------------------------------------


def test_arm_registry_completeness_and_metadata() -> None:
    assert len(MAIN_ARM_SPECS) == 20
    assert len(C5_ARM_SPECS) == 24
    assert DONOR_REF_SPEC.arm_id == "9b_ref"
    assert len(ALL_ARM_SPECS) == 45

    ids = [s.arm_id for s in ALL_ARM_SPECS]
    assert len(ids) == len(set(ids)), "Duplicate arm IDs detected"

    main_08b = [s for s in MAIN_ARM_SPECS if s.pair == "9b_to_08b"]
    main_2b = [s for s in MAIN_ARM_SPECS if s.pair == "9b_to_2b"]
    assert len(main_08b) == 10
    assert len(main_2b) == 10

    c5_08b = [s for s in C5_ARM_SPECS if s.pair == "9b_to_08b"]
    c5_2b = [s for s in C5_ARM_SPECS if s.pair == "9b_to_2b"]
    assert len(c5_08b) == 12
    assert len(c5_2b) == 12

    # Strict T1 vs T2 separation: no arm shares both tracks and every donor-using arm has 3 C5 seeds
    donor_arms = [s for s in MAIN_ARM_SPECS if s.kind == "session_donor"]
    assert len(donor_arms) == 8
    for arm in donor_arms:
        assert arm.track in ("T1", "T2")
        for seed in C5_SEEDS:
            c5_id = f"{arm.arm_id}_C5_s{seed}"
            assert c5_id in ARM_BY_ID
            c5_spec = ARM_BY_ID[c5_id]
            assert c5_spec.parent_arm_id == arm.arm_id
            assert c5_spec.c5_seed == seed
            assert c5_spec.track == f"C5_{arm.track}"
            assert c5_spec.pair == arm.pair
            assert c5_spec.bundle_dir == arm.bundle_dir

    # Every main arm resolves a 64-hex archived SHA-256
    for spec in MAIN_ARM_SPECS:
        sha = get_expected_arm_sha256(spec)
        assert sha is not None and len(sha) == 64

    # Phase task definitions match strict token/grader invariants
    val_tasks = {t.task_name: t for t in get_phase_tasks("validation")}
    assert val_tasks["gsm8k_val"].max_new_tokens == 1024 and val_tasks["gsm8k_val"].grader == "numeric"
    assert val_tasks["carry_add_sub_val"].expected_n == 50 and val_tasks["carry_add_sub_val"].grader == "numeric"
    assert val_tasks["synthetic_hard_val"].expected_n == 150 and val_tasks["synthetic_hard_val"].grader == "numeric"
    assert val_tasks["math_val"].max_new_tokens == 2048 and val_tasks["math_val"].grader == "symbolic"

    conf_tasks = {t.task_name: t for t in get_phase_tasks("confirmatory_main")}
    assert conf_tasks["gsm8k_test"].expected_n == 1319 and conf_tasks["gsm8k_test"].max_new_tokens == 1024
    assert conf_tasks["math500_test"].expected_n == 500 and conf_tasks["math500_test"].max_new_tokens == 2048
    assert conf_tasks["math500_test"].grader == "symbolic"
    assert conf_tasks["ret_ifeval"].expected_n == 30
    assert conf_tasks["prose_ppl"].expected_n == 10

    c5_tasks = {t.task_name: t for t in get_phase_tasks("confirmatory_c5")}
    assert c5_tasks["gsm8k_test_m3"].expected_n == 200 and c5_tasks["gsm8k_test_m3"].max_new_tokens == 1024
    assert c5_tasks["carry_hard_test"].expected_n == 100 and c5_tasks["carry_hard_test"].max_new_tokens == 1024
    assert c5_tasks["math500_test_100"].expected_n == 100 and c5_tasks["math500_test_100"].stride == 5
    assert c5_tasks["math500_test_100"].max_new_tokens == 2048 and c5_tasks["math500_test_100"].grader == "symbolic"


# ---------------------------------------------------------------------------
# 2. Balanced Parallel Worker Sharding Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_workers", [1, 4, 6, 8, 10])
@pytest.mark.parametrize("phase", ["validation", "confirmatory_main", "confirmatory_c5"])
def test_balanced_worker_sharding_invariants(num_workers: int, phase: str) -> None:
    full_arms = select_arms_for_phase(phase=phase, pair="all")
    shards = [shard_arms_balanced(full_arms, w, num_workers) for w in range(num_workers)]

    # Disjoint union equals full arm list
    flat_ids = [s.arm_id for shard in shards for s in shard]
    assert len(flat_ids) == len(full_arms)
    assert set(flat_ids) == {s.arm_id for s in full_arms}

    # Balanced total load and balanced 0.8B / 2B mix across all workers
    totals = [len(sh) for sh in shards]
    counts_08b = [sum(1 for s in sh if s.pair == "9b_to_08b") for sh in shards]
    counts_2b = [sum(1 for s in sh if s.pair == "9b_to_2b") for sh in shards]

    assert max(totals) - min(totals) <= 1
    assert max(counts_08b) - min(counts_08b) <= 1
    assert max(counts_2b) - min(counts_2b) <= 1
    if num_workers <= 10:
        assert all(c >= 1 for c in counts_08b)
        assert all(c >= 1 for c in counts_2b)


# ---------------------------------------------------------------------------
# 3. Isolation & Zero-Text-Leakage Guards
# ---------------------------------------------------------------------------


def test_isolation_path_guards(tmp_path: Path) -> None:
    ext_iso = tmp_path / "external_iso"
    ext_logs = tmp_path / "external_logs"
    repo_out = ROOT / "runs" / "tmp_test_out"

    # Confirmatory phase succeeds when both isolated_dir and log_dir are external
    validate_phase_paths("confirmatory_main", ext_iso, ext_logs, repo_out, repo_root=ROOT)
    validate_phase_paths("confirmatory_c5", ext_iso, ext_logs, repo_out, repo_root=ROOT)
    validate_phase_paths("confirmatory_9b", ext_iso, ext_logs, repo_out, repo_root=ROOT)

    # Rejects missing isolated_dir
    with pytest.raises(ValueError, match="REQUIRED"):
        validate_phase_paths("confirmatory_main", None, ext_logs, repo_out, repo_root=ROOT)

    # Rejects isolated_dir inside repo
    with pytest.raises(ValueError, match="ISOLATION VIOLATION"):
        validate_phase_paths("confirmatory_main", ROOT / "data", ext_logs, repo_out, repo_root=ROOT)

    # Rejects confirmatory log_dir inside repo
    with pytest.raises(ValueError, match="ISOLATION VIOLATION"):
        validate_phase_paths("confirmatory_c5", ext_iso, ROOT / "runs" / "logs", repo_out, repo_root=ROOT)

    # Validation phase allows in-repo logs and None isolated_dir
    validate_phase_paths("validation", None, ROOT / "runs" / "logs", repo_out, repo_root=ROOT)


def test_assert_no_isolated_text_blocks_leaks(tmp_path: Path) -> None:
    clean_payload = {
        "arm_id": "9b_08b_C0_raw",
        "items": [
            {
                "item_id": "gsm_001",
                "subtask": None,
                "correct": True,
                "truncated": False,
                "looped": False,
                "gen_tokens": 120,
                "elapsed_s": 2.4,
            }
        ],
    }
    assert_no_isolated_text(clean_payload)

    for bad_key in ("prompt", "question", "gold", "gold_answer", "answer", "response_text", "raw_output", "completion"):
        leaky = {"arm_id": "x", "nested": [{bad_key: "secret isolated text"}]}
        with pytest.raises(ValueError, match="ISOLATION GUARD"):
            assert_no_isolated_text(leaky)
        with pytest.raises(ValueError, match="ISOLATION GUARD"):
            atomic_write_json(tmp_path / "bad.json", leaky, enforce_isolation=True)

    # Also rejects unexpected extra field inside compact items list
    bad_item = {
        "items": [
            {
                "item_id": "gsm_001",
                "subtask": None,
                "correct": True,
                "truncated": False,
                "looped": False,
                "gen_tokens": 10,
                "elapsed_s": 0.1,
                "extra_text": "leaked",
            }
        ]
    }
    with pytest.raises(ValueError, match="ISOLATION GUARD"):
        assert_no_isolated_text(bad_item)


# ---------------------------------------------------------------------------
# 4. Task-Level & Item-Level Resumability on Mocked Model
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        return messages[0]["content"]

    def __call__(self, text: str, return_tensors: str = "pt") -> Any:
        class _Batch(dict):
            def to(self, _dev: str) -> "_Batch":
                return self

        return _Batch({"input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long)})

    def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
        val = int(token_ids[0].item())
        return f"Step by step: \\boxed{{{val}}}"


class _FakeModel:
    def __init__(self, call_log: list[str]) -> None:
        self.call_log = call_log

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.call_log.append("generate")
        # Return prompt [10,11,12] + generated [42, eos=2]
        return torch.tensor([[10, 11, 12, 42, 2]], dtype=torch.long)


def test_item_level_and_task_level_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {"id": "q1", "prompt": "What is 40+2?", "answer": "42", "subskill": "carry_hard"},
        {"id": "q2", "prompt": "What is 21*2?", "answer": "42", "subskill": "carry_hard"},
        {"id": "q3", "prompt": "What is 50-8?", "answer": "42", "subskill": "carry_hard"},
    ]
    task = EvalTaskSpec(
        task_name="mock_task",
        kind="jsonl",
        dataset_filename="mock.jsonl",
        max_new_tokens=64,
        grader="numeric",
        expected_n=3,
    )
    log_path = tmp_path / "logs" / "mock_task.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Pre-populate item q1 + a simulated crash-truncated trailing line
    pre_rec = {
        "id": "q1",
        "subskill": "carry_hard",
        "gold_answer": "42",
        "pred_answer": "42",
        "parse_method": "boxed",
        "parse_valid": True,
        "correct": True,
        "truncated": False,
        "repetition_loop": False,
        "input_tokens": 3,
        "generated_tokens": 2,
        "latency_sec": 0.05,
        "response_text": "\\boxed{42}",
    }
    log_path.write_text(json.dumps(pre_rec) + "\n{\"id\": \"q2\", \"partial_crash", encoding="utf-8")

    # Verify safe loader recovers q1 and strips corrupted trailing line
    recovered, done_ids = load_resumable_jsonl_safe(log_path)
    assert len(recovered) == 1 and done_ids == {"q1"}

    calls: list[str] = []
    model = _FakeModel(calls)
    tok = _FakeTokenizer()

    res = _evaluate_jsonl_task(
        model=model,
        tokenizer=tok,
        device="cpu",
        dtype_name="bfloat16",
        arm_id="9b_08b_C0_raw",
        checkpoint_sha256_val="abc123",
        task=task,
        rows=rows,
        dataset_sha256="ds_sha",
        log_path=log_path,
        resume=True,
        progress_every=10,
    )
    # Only q2 and q3 should have called model.generate (q1 was resumed!)
    assert len(calls) == 2
    assert res["n_items"] == 3
    assert res["metrics"]["pass_at_1"] == 1.0
    assert [it["item_id"] for it in res["items"]] == ["q1", "q2", "q3"]
    assert_no_isolated_text(res)

    # Now test task-level skip in evaluate_single_arm when task JSON already matches SHA-256
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    (val_dir / "mock.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    scratch_dir = tmp_path / "scratch"

    dummy_spec = Stage2ArmSpec(
        arm_id="9b_08b_C0_raw",
        pair="9b_to_08b",
        kind="raw",
        track="baseline",
        editor="none",
        session="C0_raw",
        base_dir="hf_cache/models/qwen3.5_0.8b",
    )

    monkeypatch.setattr(
        "src.evaluation.run_stage2_cuda_eval.get_expected_arm_sha256",
        lambda _s, repo_root=ROOT: "sha_match_001",
    )
    monkeypatch.setattr(
        "src.evaluation.run_stage2_cuda_eval.replay_arm_to_dir",
        lambda _s, ckpt_out_dir, scratch_dir, repo_root=ROOT, verify_invariants=True: (
            tmp_path,
            {"checkpoint_sha256": "sha_match_001", "total_params": 873_438_784, "frozen_vision_tensors_verified": 153},
        ),
    )

    loader_calls = {"n": 0}

    def _mock_loader(_ckpt: Path, device: str, dtype_name: str):
        loader_calls["n"] += 1
        return _FakeModel([]), _FakeTokenizer(), "cpu", 0.01

    # First run writes task + arm JSONs
    arm_res1 = evaluate_single_arm(
        spec=dummy_spec,
        phase="validation",
        tasks=(task,),
        device="cpu",
        dtype_name="bfloat16",
        scratch_dir=scratch_dir,
        output_dir=out_dir,
        log_dir=tmp_path / "run_logs",
        validation_dir=val_dir,
        isolated_dir=None,
        resume=True,
        verify_dataset_sha256=False,
        model_loader=_mock_loader,
    )
    assert loader_calls["n"] == 1
    assert arm_res1["tasks"]["mock_task"]["n_items"] == 3

    # Second run with resume=True skips model loading completely
    arm_res2 = evaluate_single_arm(
        spec=dummy_spec,
        phase="validation",
        tasks=(task,),
        device="cpu",
        dtype_name="bfloat16",
        scratch_dir=scratch_dir,
        output_dir=out_dir,
        log_dir=tmp_path / "run_logs",
        validation_dir=val_dir,
        isolated_dir=None,
        resume=True,
        verify_dataset_sha256=False,
        model_loader=_mock_loader,
    )
    assert loader_calls["n"] == 1
    assert arm_res2["checkpoint_sha256"] == "sha_match_001"


# ---------------------------------------------------------------------------
# 5. C5 Permutation Determinism, Norm Preservation, & Distinctness Across Seeds
# ---------------------------------------------------------------------------


def test_c5_permutation_determinism_and_seed_distinctness() -> None:
    rng = torch.Generator().manual_seed(12345)
    # Create structured low-rank 2D tensor + 1D vector + 3D conv1d tensor
    u = torch.randn(64, 4, generator=rng)
    v = torch.randn(4, 128, generator=rng)
    w2d = (u @ v).to(torch.bfloat16)
    w1d = torch.linspace(-2.0, 2.0, steps=256, dtype=torch.bfloat16)
    w3d = torch.randn(32, 1, 4, generator=rng).to(torch.bfloat16)

    bundle = {"w2d": w2d, "w1d": w1d, "w3d": w3d}

    p42_a = permute_donor_bundle_tensors(bundle, arm_id="9b_2b_N008_T1", seed=42)
    p42_b = permute_donor_bundle_tensors(bundle, arm_id="9b_2b_N008_T1", seed=42)
    p43 = permute_donor_bundle_tensors(bundle, arm_id="9b_2b_N008_T1", seed=43)
    p44 = permute_donor_bundle_tensors(bundle, arm_id="9b_2b_N008_T1", seed=44)

    for k in bundle:
        # Exact determinism for identical seed
        assert torch.equal(p42_a[k], p42_b[k])
        # Exact shape, dtype, multiset, and Frobenius norm preservation
        for p in (p42_a[k], p43[k], p44[k]):
            assert p.shape == bundle[k].shape
            assert p.dtype == bundle[k].dtype
            assert torch.equal(torch.sort(p.reshape(-1)).values, torch.sort(bundle[k].reshape(-1)).values)
            assert abs(float(p.float().norm()) - float(bundle[k].float().norm())) < 1e-3
        # Distinct from original and distinct across all 3 seeds
        assert not torch.equal(p42_a[k], bundle[k])
        assert not torch.equal(p42_a[k], p43[k])
        assert not torch.equal(p42_a[k], p44[k])
        assert not torch.equal(p43[k], p44[k])

    # Confirm 2D singular spectrum is genuinely broken (unlike row-only permutation!)
    s_orig = torch.linalg.svdvals(w2d.float())
    s_perm = torch.linalg.svdvals(p42_a["w2d"].float())
    rel_spec_diff = float((s_orig - s_perm).norm() / s_orig.norm())
    assert rel_spec_diff > 0.25


# ---------------------------------------------------------------------------
# 6. End-to-End Statistical Analyzer Verification
# ---------------------------------------------------------------------------


def _make_synthetic_arm_json(
    *,
    arm_id: str,
    pair: str,
    kind: str,
    track: str,
    editor: str,
    session: str,
    device: str,
    task_correct_vecs: dict[str, list[bool]],
    task_subtasks: dict[str, list[str | None]],
    tok_s: float = 45.0,
    vram_mb: float = 2000.0,
    ppl: float | None = 12.5,
    parent_arm_id: str | None = None,
    c5_seed: int | None = None,
) -> dict[str, Any]:
    pair_spec = PAIR_BASE_SPECS[pair]
    tasks_out: dict[str, Any] = {}
    for tname, vec in task_correct_vecs.items():
        subs = task_subtasks[tname]
        items = [
            {
                "item_id": f"{tname}_{i:04d}",
                "subtask": subs[i],
                "correct": bool(vec[i]),
                "truncated": False,
                "looped": False,
                "gen_tokens": 100,
                "elapsed_s": round(100.0 / tok_s, 4),
            }
            for i in range(len(vec))
        ]
        n = len(vec)
        c = sum(1 for v in vec if v)
        tasks_out[tname] = {
            "arm_id": arm_id,
            "task_name": tname,
            "task_kind": "retention" if tname == "ret_ifeval" else "jsonl",
            "checkpoint_sha256": f"sha_{arm_id}",
            "device": device,
            "dtype": "bfloat16",
            "n_items": n,
            "metrics": {
                "n": n,
                "pass_at_1": c / n,
                "pass_rate": c / n,
                "correct_count": c,
                "passed_count": c,
                "truncation_rate": 0.0,
                "repetition_loop_rate": 0.0,
                "avg_output_tokens": 100.0,
            },
            "total_generated_tokens": 100 * n,
            "eval_sec": round(100.0 * n / tok_s, 3),
            "tokens_per_sec": tok_s,
            "peak_gpu_allocated_mb": vram_mb,
            "items": items,
        }

    if ppl is not None:
        tasks_out["prose_ppl"] = {
            "arm_id": arm_id,
            "task_name": "prose_ppl",
            "task_kind": "perplexity",
            "checkpoint_sha256": f"sha_{arm_id}",
            "device": device,
            "dtype": "bfloat16",
            "n_items": 10,
            "metrics": {
                "n_passages": 10,
                "total_predicted_tokens": 450,
                "mean_nll": 2.5,
                "perplexity": ppl,
                "eval_sec": 0.5,
            },
            "eval_sec": 0.5,
            "peak_gpu_allocated_mb": vram_mb,
            "items": [],
        }

    return {
        "schema_version": "stage2_cuda_arm_v1",
        "phase": "confirmatory_main",
        "arm_id": arm_id,
        "pair": pair,
        "kind": kind,
        "track": track,
        "editor": editor,
        "session": session,
        "parent_arm_id": parent_arm_id,
        "c5_seed": c5_seed,
        "device": device,
        "dtype": "bfloat16",
        "enable_thinking": False,
        "do_sample": False,
        "checkpoint_sha256": f"sha_{arm_id}",
        "replay_verification": {
            "total_params": pair_spec["expected_params"],
            "frozen_vision_tensors_verified": pair_spec["expected_vision_tensors"],
            "changed_params": 0 if kind == "raw" else 1024,
            "overall_relative_frobenius_norm": 0.0 if kind == "raw" else 0.002,
            "all_finite": True,
        },
        "overall_tokens_per_sec": tok_s,
        "peak_gpu_allocated_mb": vram_mb,
        "arm_wall_sec": 120.0,
        "tasks": tasks_out,
    }


def test_analyze_stage2_results_confirmatory_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    arms_dir = tmp_path / "eval_out" / "arms"
    arms_dir.mkdir(parents=True)

    # Compact realistic item counts (preserving exact structure & subtask layout)
    n_gsm = 240
    n_carry = 60
    n_hard = 90  # 30 each of carry_hard, mult_hard, word_hard
    n_ood = 50
    n_math = 100
    n_ret = 30

    hard_subtasks = ["carry_hard"] * 30 + ["mult_hard"] * 30 + ["word_hard"] * 30
    main_subtasks = {
        "gsm8k_test": [None] * n_gsm,
        "carry_add_sub_test": ["carry_add_sub"] * n_carry,
        "synthetic_hard_test": hard_subtasks,
        "ood_hard_test": ["ood_hard"] * n_ood,
        "math500_test": ["Algebra"] * n_math,
        "ret_ifeval": ["bullet_count"] * n_ret,
    }

    def _make_vec(n: int, p: float, base: list[bool] | None = None, boost: float = 0.0) -> list[bool]:
        if base is None:
            return [bool(x) for x in (rng.random(n) < p)]
        out = list(base)
        for i in range(n):
            if boost > 0 and not out[i] and rng.random() < boost:
                out[i] = True
            elif boost < 0 and out[i] and rng.random() < (-boost):
                out[i] = False
        return out

    # Build all 20 main arms + 24 C5 arms across both pairs
    for pair in ("9b_to_08b", "9b_to_2b"):
        cfg = PAIR_ARM_STRUCTURE[pair]
        c0_vecs = {
            "gsm8k_test": _make_vec(n_gsm, 0.50),
            "carry_add_sub_test": _make_vec(n_carry, 0.50),
            "synthetic_hard_test": _make_vec(n_hard, 0.40),
            "ood_hard_test": _make_vec(n_ood, 0.40),
            "math500_test": _make_vec(n_math, 0.35),
            "ret_ifeval": _make_vec(n_ret, 0.80),
        }

        pair_specs = [s for s in MAIN_ARM_SPECS if s.pair == pair]
        arm_vecs_store: dict[str, dict[str, list[bool]]] = {}

        for spec in pair_specs:
            if spec.arm_id == cfg["c0_raw"]:
                vecs = c0_vecs
            elif spec.arm_id in cfg["t1_arms"]:
                # Give T1 a strong positive boost (+~12 pp) over C0/C1/C4/C5
                boost = 0.28 if spec.editor == "GPT-6.3 Astra" else 0.18
                vecs = {
                    k: _make_vec(len(v), 0.5, base=v, boost=(0.0 if k == "ret_ifeval" else boost))
                    for k, v in c0_vecs.items()
                }
            elif spec.arm_id in cfg["t2_arms"]:
                # Give T2 a modest/null effect
                vecs = {
                    k: _make_vec(len(v), 0.5, base=v, boost=(0.0 if k == "ret_ifeval" else 0.02))
                    for k, v in c0_vecs.items()
                }
            else:
                # C3, C4_weights, C4_act, C1 near baseline
                vecs = {
                    k: _make_vec(len(v), 0.5, base=v, boost=(-0.02 if k != "ret_ifeval" else 0.0))
                    for k, v in c0_vecs.items()
                }
            arm_vecs_store[spec.arm_id] = vecs
            payload = _make_synthetic_arm_json(
                arm_id=spec.arm_id,
                pair=pair,
                kind=spec.kind,
                track=spec.track,
                editor=spec.editor,
                session=spec.session,
                device="cuda",
                task_correct_vecs=vecs,
                task_subtasks=main_subtasks,
                tok_s=45.0,
                vram_mb=1750.0 if pair == "9b_to_08b" else 4300.0,
                ppl=12.4,
            )
            atomic_write_json(arms_dir / f"{spec.arm_id}.json", payload)

        # Build 12 C5 arms for this pair (matching item IDs from main tasks!)
        for c5_spec in [s for s in C5_ARM_SPECS if s.pair == pair]:
            assert c5_spec.parent_arm_id is not None and c5_spec.c5_seed is not None
            # C5 tasks reuse exact item IDs from main tasks: gsm8k_test[:200], carry_hard (items 0..29 of synthetic_hard_test), math500_test[::5]
            c5_tasks_out: dict[str, Any] = {}
            c5_map = [
                ("gsm8k_test_m3", "gsm8k_test", list(range(200))),
                ("carry_hard_test", "synthetic_hard_test", list(range(30))),
                ("math500_test_100", "math500_test", list(range(0, n_math, 5))),
            ]
            for c5_tname, main_tname, indices in c5_map:
                items = []
                for idx in indices:
                    # Near C0_raw performance (so T1 beats C5 cleanly!)
                    ok = bool(c0_vecs[main_tname][idx])
                    items.append(
                        {
                            "item_id": f"{main_tname}_{idx:04d}",
                            "subtask": main_subtasks[main_tname][idx],
                            "correct": ok,
                            "truncated": False,
                            "looped": False,
                            "gen_tokens": 100,
                            "elapsed_s": 2.2,
                        }
                    )
                n_it = len(items)
                c_it = sum(1 for it in items if it["correct"])
                c5_tasks_out[c5_tname] = {
                    "arm_id": c5_spec.arm_id,
                    "task_name": c5_tname,
                    "task_kind": "jsonl",
                    "checkpoint_sha256": f"sha_{c5_spec.arm_id}",
                    "device": "cuda",
                    "dtype": "bfloat16",
                    "n_items": n_it,
                    "metrics": {
                        "n": n_it,
                        "pass_at_1": c_it / n_it,
                        "correct_count": c_it,
                        "truncation_rate": 0.0,
                        "repetition_loop_rate": 0.0,
                        "avg_output_tokens": 100.0,
                    },
                    "total_generated_tokens": 100 * n_it,
                    "eval_sec": 2.2 * n_it,
                    "tokens_per_sec": 45.0,
                    "peak_gpu_allocated_mb": 1750.0,
                    "items": items,
                }
            c5_payload = {
                "schema_version": "stage2_cuda_arm_v1",
                "phase": "confirmatory_c5",
                "arm_id": c5_spec.arm_id,
                "pair": pair,
                "kind": "c5",
                "track": c5_spec.track,
                "editor": c5_spec.editor,
                "session": c5_spec.session,
                "parent_arm_id": c5_spec.parent_arm_id,
                "c5_seed": c5_spec.c5_seed,
                "device": "cuda",
                "dtype": "bfloat16",
                "checkpoint_sha256": f"sha_{c5_spec.arm_id}",
                "replay_verification": {"all_finite": True},
                "tasks": c5_tasks_out,
            }
            atomic_write_json(arms_dir / f"{c5_spec.arm_id}.json", c5_payload)

    # Also create an unmodified 9b_ref on MPS
    ref_9b_path = tmp_path / "9b_ref.json"
    ref_9b_vecs = {k: [True] * len(v) for k, v in main_subtasks.items()}
    atomic_write_json(
        ref_9b_path,
        _make_synthetic_arm_json(
            arm_id="9b_ref",
            pair="donor_9b",
            kind="raw",
            track="donor_ref",
            editor="none",
            session="9b_ref",
            device="mps",
            task_correct_vecs=ref_9b_vecs,
            task_subtasks=main_subtasks,
            tok_s=28.0,
            vram_mb=18500.0,
            ppl=9.2,
        ),
    )

    out_json = tmp_path / "stage2_isolated_confirmatory.json"
    report = analyze_stage2_results(
        phase="confirmatory",
        input_dir=tmp_path / "eval_out",
        output_path=out_json,
        ref_9b_json=ref_9b_path,
        n_boot=1000,
        seed=42,
    )

    assert out_json.exists()
    assert_no_isolated_text(report)
    assert report["statistical_config"]["tracks_pooled"] is False
    assert set(report["pairs"].keys()) == {"9b_to_08b", "9b_to_2b"}

    # Hardware parity block keeps CUDA recipients and MPS 9b_ref transparent & distinct
    hp = report["hardware_parity"]
    assert hp["recipient_arms_devices"] == ["cuda"]
    assert hp["donor_9b_reference_device"] == "mps"
    assert hp["strict_within_hardware_primary_contrasts"] is True
    assert report["donor_9b_reference"]["device"] == "mps"

    for pair in ("9b_to_08b", "9b_to_2b"):
        p_rep = report["pairs"][pair]
        assert len(p_rep["arms_present"]) == 10

        # Strictly unpooled tracks: T1_all, T2_all, C1_all ONLY (no T1+T2 pooled key!)
        tr = p_rep["hierarchical_track_summaries"]
        assert set(tr.keys()) == {"T1_all", "T2_all", "C1_all"}
        assert tr["T1_all"]["n_sessions"] == 2
        assert tr["T2_all"]["n_sessions"] == 2
        assert tr["C1_all"]["n_sessions"] == 2
        assert tr["T1_all"]["track_pool_policy"] == "strictly_unpooled"
        assert tr["T2_all"]["track_pool_policy"] == "strictly_unpooled"

        # T1_all got boosted above C0_raw and C5_mean
        assert tr["T1_all"]["endpoints"]["gsm8k_test"]["vs_C0_raw"]["delta_pp"] >= 5.0
        assert tr["T1_all"]["vs_paired_C5_mean"]["gsm8k_test_m3"]["delta_pp"] > 0.0
        assert tr["T1_all"]["vs_paired_C5_mean"]["carry_hard_test"]["delta_pp"] > 0.0
        assert tr["T1_all"]["vs_paired_C5_mean"]["math500_test_100"]["delta_pp"] > 0.0

        # All 4 donor-using arms have 3-seed C5 summaries
        assert len(p_rep["c5_controls"]) == 4
        for parent_id, c5_entry in p_rep["c5_controls"].items():
            assert set(c5_entry["seeds"].keys()) == {"42", "43", "44"}
            assert set(c5_entry["arm_minus_c5_mean"].keys()) == {
                "gsm8k_test_m3",
                "carry_hard_test",
                "math500_test_100",
            }

        # Between-editor contrasts present for T1, T2, C1
        assert set(p_rep["editor_contrasts_astra63_vs_neon"].keys()) == {"T1", "T2", "C1"}
        assert p_rep["editor_contrasts_astra63_vs_neon"]["T1"]["endpoints"]["gsm8k_test"]["delta_pp"] > 0.0

        # Holm-Bonferroni present per arm and per track
        assert set(p_rep["holm_bonferroni_by_track"].keys()) == {"T1_all", "T2_all"}
        assert len(p_rep["holm_bonferroni_per_arm"]) == 4

        # Connor power computed on gsm8k_test, math500_test, synthetic_hard_test, carry_hard_test
        assert len(p_rep["achieved_mcnemar_power_5pp"]) == 8  # 4 AWST arms x (C0_raw, C4)
        sample_pow = next(iter(p_rep["achieved_mcnemar_power_5pp"].values()))
        assert set(sample_pow.keys()) == {"gsm8k_test", "math500_test", "synthetic_hard_test", "carry_hard_test"}
        for ep_pow in sample_pow.values():
            assert 0.0 <= ep_pow["power_delta_5pp_holm_alpha025"] <= ep_pow["power_delta_5pp_alpha05"] <= 1.0

        # Preregistered 7-criterion table populated per arm (4) and per track (2)
        crit = p_rep["preregistered_criteria_check"]
        assert len(crit["per_arm"]) == 4
        assert set(crit["per_track"].keys()) == {"T1_all", "T2_all"}
        assert crit["per_track"]["T1_all"]["structural_invariants_exact"] is True
        assert crit["per_track"]["T1_all"]["device_efficiency_within_10pct"] is True
        assert crit["per_track"]["T1_all"]["math_gain_ge_5pp_gsm8k_and_pos_carry"] is True


def test_paired_mcnemar_exact_math() -> None:
    # 100 items: 50 both right, 30 both wrong, 18 improved, 2 regressed -> delta=+16.0 pp
    a = {f"i{i}": (i < 52) for i in range(100)}
    b = {f"i{i}": (i < 50 or 52 <= i < 70) for i in range(100)}
    res = paired_mcnemar_bootstrap(a, b, n_boot=2000, seed=42)
    assert res["n"] == 100
    assert res["improved"] == 18
    assert res["regressed"] == 2
    assert res["both_correct"] == 50
    assert res["both_incorrect"] == 30
    assert res["discordant"] == 20
    assert res["delta_pp"] == 16.0
    assert res["mcnemar_exact_p"] < 0.001
    assert res["bootstrap_95ci_pp"][0] > 0.0
