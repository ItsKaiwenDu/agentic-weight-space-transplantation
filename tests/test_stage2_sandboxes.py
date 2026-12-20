"""Unit tests for multi-shard 9B weight toolbox and Stage 2 sandbox staging."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from src.agent_interface.tools import (
    AgentWeightToolbox,
    BudgetExceededError,
    TrackViolationError,
)
from src.evaluation.stage_stage2_sandboxes import (
    ALLOWED_DEV_FILES,
    DONOR_9B_CACHE,
    PAIR_SPECS,
    SESSIONS_BY_ID,
    STAGE2_SESSIONS,
    audit_sandbox_leakage,
    audit_text_leakage,
    extract_brief_task_body,
    render_stage2_brief,
    select_sessions,
    stage_stage2_sandbox,
)
from src.weight_io.safetensors_reader import (
    inspect_checkpoint_inventory,
    read_tensor_slice,
    tensor_summary_stats,
)


def _make_multishard_checkpoint(dirpath: Path) -> Path:
    """Build a synthetic 4-shard checkpoint with model.safetensors.index.json."""
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / "config.json").write_text(json.dumps({"hidden_size": 16}), encoding="utf-8")

    shard_tensors = {
        "model.safetensors-00001-of-00004.safetensors": {
            "model.language_model.embed_tokens.weight": torch.randn((64, 16), dtype=torch.bfloat16),
            "lm_head.weight": torch.randn((64, 16), dtype=torch.bfloat16),
        },
        "model.safetensors-00002-of-00004.safetensors": {
            "model.language_model.layers.0.mlp.down_proj.weight": torch.randn((16, 32), dtype=torch.bfloat16),
            "model.language_model.layers.2.mlp.down_proj.weight": torch.randn((16, 32), dtype=torch.bfloat16),
        },
        "model.safetensors-00003-of-00004.safetensors": {
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.randn((32, 16), dtype=torch.bfloat16),
            "model.language_model.layers.2.linear_attn.in_proj_qkv.weight": torch.randn((32, 16), dtype=torch.bfloat16),
        },
        "model.safetensors-00004-of-00004.safetensors": {
            "model.language_model.layers.0.input_layernorm.weight": torch.ones((16,), dtype=torch.bfloat16),
            "model.language_model.layers.2.input_layernorm.weight": torch.ones((16,), dtype=torch.bfloat16),
            "model.visual.patch_embed.weight": torch.ones((4, 4), dtype=torch.float32),
        },
    }

    weight_map: dict[str, str] = {}
    for shard_name, tensors in shard_tensors.items():
        save_file(tensors, str(dirpath / shard_name))
        for tname in tensors:
            weight_map[tname] = shard_name

    (dirpath / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return dirpath


def _make_single_shard_recipient(dirpath: Path) -> Path:
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / "config.json").write_text(json.dumps({"hidden_size": 8}), encoding="utf-8")
    save_file(
        {
            "model.language_model.embed_tokens.weight": torch.randn((64, 8), dtype=torch.bfloat16),
            "model.language_model.layers.0.mlp.down_proj.weight": torch.randn((8, 16), dtype=torch.bfloat16),
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.randn((16, 8), dtype=torch.bfloat16),
            "model.language_model.layers.0.input_layernorm.weight": torch.ones((8,), dtype=torch.bfloat16),
            "model.visual.patch_embed.weight": torch.ones((2, 2), dtype=torch.float32),
        },
        str(dirpath / "model.safetensors"),
    )
    return dirpath


def test_multishard_inventory_and_toolbox_operations_synthetic(tmp_path: Path) -> None:
    donor = _make_multishard_checkpoint(tmp_path / "donor_4shard")
    recipient = _make_single_shard_recipient(tmp_path / "recipient")

    inv = inspect_checkpoint_inventory(donor)
    assert inv["shard_count"] == 4
    assert inv["index_file"] is not None
    assert inv["tensor_count"] == 9
    assert inv["frozen_tensor_count"] == 1
    assert inv["tensors"]["model.language_model.embed_tokens.weight"]["shard_file"].endswith("00001-of-00004.safetensors")
    assert inv["tensors"]["model.visual.patch_embed.weight"]["shard_file"].endswith("00004-of-00004.safetensors")

    tb = AgentWeightToolbox(donor_dir=donor, recipient_dir=recipient, track="T1", max_donor_bytes=4000)
    tb_inv = tb.inspect_checkpoint_inventory("donor")
    assert tb_inv["shard_count"] == 4
    assert tb.donor_bytes_accessed == 0

    listed = tb.list_tensors("donor")
    assert len(listed) == 9
    assert len({t["shard_file"] for t in listed}) == 4

    # Cross-shard stats and slicing
    st_s2 = tb.tensor_stats("donor", "model.language_model.layers.0.mlp.down_proj.weight")
    assert st_s2["shard_file"].endswith("00002-of-00004.safetensors")
    sl_s1 = tb.tensor_slice("donor", "model.language_model.embed_tokens.weight", row_start=0, row_end=2, col_start=0, col_end=4)
    assert sl_s1["slice_shape"] == [2, 4]
    assert tb.donor_bytes_accessed == (16 * 32 * 2) + (2 * 4 * 2)

    # Cross-depth layer alignment diagnostics (recipient layer 0 vs donor layer 2)
    diag = tb.layer_alignment_diagnostics(layer_idx=0, donor_layer_idx=2)
    assert diag["layer_idx"] == 0
    assert diag["donor_layer_idx"] == 2
    assert len(diag["tensors"]) == 3
    assert all(row["donor_name"].startswith("model.language_model.layers.2.") for row in diag["tensors"])

    # Upfront budget enforcement before loading oversized tensor
    with pytest.raises(BudgetExceededError):
        tb.tensor_stats("donor", "lm_head.weight")

    # Upfront slice byte cap enforcement
    with pytest.raises(ValueError, match="exceeds|max_bytes"):
        read_tensor_slice(donor, "model.language_model.embed_tokens.weight", row_start=0, row_end=64, max_bytes=16)

    # C1 forbids inventory on donor
    tb_c1 = AgentWeightToolbox(donor_dir=None, recipient_dir=recipient, track="C1")
    with pytest.raises(TrackViolationError):
        tb_c1.inspect_checkpoint_inventory("donor")


@pytest.mark.skipif(not DONOR_9B_CACHE.exists(), reason="Local Qwen3.5-9B cache not present")
def test_multishard_qwen35_9b_real_cache_operations() -> None:
    inv_9b = inspect_checkpoint_inventory(DONOR_9B_CACHE)
    assert inv_9b["shard_count"] == 4
    assert inv_9b["tensor_count"] == 775
    assert inv_9b["total_params"] == 9_653_104_368
    assert inv_9b["frozen_tensor_count"] == 333

    inv_08b = inspect_checkpoint_inventory(PAIR_SPECS["9b_to_08b"]["recipient_cache"])
    assert inv_08b["tensor_count"] == 488
    assert inv_08b["frozen_tensor_count"] == 153

    inv_2b = inspect_checkpoint_inventory(PAIR_SPECS["9b_to_2b"]["recipient_cache"])
    assert inv_2b["tensor_count"] == 632
    assert inv_2b["frozen_tensor_count"] == 297

    tb = AgentWeightToolbox(
        donor_dir=DONOR_9B_CACHE,
        recipient_dir=PAIR_SPECS["9b_to_08b"]["recipient_cache"],
        track="T1",
        max_donor_bytes=200_000_000,
    )
    tensors = tb.list_tensors("donor")
    assert len(tensors) == 775
    assert len({t["shard_file"] for t in tensors}) == 4

    # Access small slice on shard 1, stats on shard 3 & shard 4
    sl = tb.tensor_slice("donor", "model.language_model.embed_tokens.weight", row_start=0, row_end=2, col_start=0, col_end=8)
    assert sl["slice_shape"] == [2, 8]
    st_s4 = tb.tensor_stats("donor", "model.language_model.layers.0.linear_attn.dt_bias")
    assert st_s4["shard_file"] == "model.safetensors-00004-of-00004.safetensors"
    st_s3 = tb.tensor_stats("donor", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight")
    assert st_s3["shard_file"] == "model.safetensors-00003-of-00004.safetensors"
    assert tb.donor_bytes_accessed == sl["nbytes"] + st_s4["nbytes"] + st_s3["nbytes"]
    assert tb.donor_bytes_accessed < 200_000_000

    # 2 GB embed_tokens.weight must fail upfront with BudgetExceededError
    with pytest.raises(BudgetExceededError):
        tb.tensor_stats("donor", "model.language_model.embed_tokens.weight")


def test_stage2_sandbox_staging_toolbox_rewrite_and_isolated_imports(tmp_path: Path) -> None:
    sample_ids = (
        "n005_neon_9b_08b_t2",
        "h015_astra63_9b_08b_t1",
        "n007_neon_9b_2b_t2",
        "h017_astra63_9b_2b_t1",
    )
    for sid in sample_ids:
        spec = SESSIONS_BY_ID[sid]
        sb = stage_stage2_sandbox(spec, tmp_path, skip_models=True)
        assert (sb / "BRIEF.md").exists()

        # Verify exact dev files only
        actual_data = sorted(p.name for p in (sb / "data").iterdir() if p.is_file())
        assert actual_data == sorted(ALLOWED_DEV_FILES)
        assert not (sb / "data" / "gsm8k_val.jsonl").exists()

        # Verify all 7 toolbox modules exist and pass zero-leakage audit
        for mod in (
            "safetensors_reader.py",
            "patch_applier.py",
            "tools.py",
            "parser.py",
            "math_grader.py",
            "metrics.py",
            "runner.py",
        ):
            assert (sb / "toolbox" / mod).exists()
        assert audit_sandbox_leakage(sb) == []

        # Verify isolated python -I import of toolbox + symbolic math_grader
        code = (
            "import sys; sys.path.insert(0, '.'); "
            "from toolbox.safetensors_reader import inspect_checkpoint_inventory, read_tensor_slice; "
            "from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion; "
            "from toolbox.tools import AgentWeightToolbox; "
            "from toolbox.parser import answers_match; "
            "from toolbox.math_grader import math_answers_match; "
            "from toolbox.metrics import compute_eval_metrics; "
            "from toolbox.runner import evaluate_jsonl, grade_answer; "
            "ok, pred, method = grade_answer(r'Final: \\boxed{\\frac{3}{6}}', '1/2', grader='symbolic'); "
            "assert ok and method == 'boxed', (ok, pred, method); "
            "print('OK')"
        )
        res = subprocess.run(
            [sys.executable, "-I", "-c", code],
            cwd=sb,
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.stdout.strip() == "OK"


def test_stage2_zero_leakage_audit_blocks_forbidden_patterns(tmp_path: Path) -> None:
    sb = stage_stage2_sandbox(SESSIONS_BY_ID["n005_neon_9b_08b_t2"], tmp_path, skip_models=True)
    assert audit_sandbox_leakage(sb) == []

    # Inject forbidden Stage 1 & Phase 1/2 artifacts
    (sb / "leak_notes.txt").write_text(
        "Found layers.13.linear_attn in H003 and N004; scored 62/64 and 64/64 on d015_confirmatory "
        "with m3_isolated, stage2_baseline_gap_check, stage2_cuda_parity_check, data/validation, "
        "and awst_isolated_eval (H013, N001).",
        encoding="utf-8",
    )
    (sb / "data" / "gsm8k_val.jsonl").write_text("{}\n", encoding="utf-8")

    hits = audit_sandbox_leakage(sb)
    for expected in (
        "layers.13.linear_attn",
        "H003",
        "H013",
        "N001",
        "N004",
        "62/64",
        "64/64",
        "d015_",
        "m3_",
        "stage2_baseline_gap",
        "stage2_cuda_parity",
        "data/validation",
        "awst_isolated_eval",
        "gsm8k_val.jsonl",
    ):
        assert any(expected.lower() in h.lower() for h in hits), f"Expected leak check to catch {expected!r}; hits={hits}"


def test_stage2_brief_parity_between_neon_and_astra(tmp_path: Path) -> None:
    assert len(STAGE2_SESSIONS) == 8
    wave1 = select_sessions(waves=["wave1"])
    assert [s["session_id"] for s in wave1] == ["n005_neon_9b_08b_t2", "h014_astra63_9b_08b_t2"]

    matched_pairs = (
        ("n005_neon_9b_08b_t2", "h014_astra63_9b_08b_t2", "153", "T2", False),
        ("n006_neon_9b_08b_t1", "h015_astra63_9b_08b_t1", "153", "T1", True),
        ("n007_neon_9b_2b_t2", "h016_astra63_9b_2b_t2", "297", "T2", False),
        ("n008_neon_9b_2b_t1", "h017_astra63_9b_2b_t1", "297", "T1", True),
    )
    for neon_id, astra_id, vis_count, track, has_c1 in matched_pairs:
        neon_brief = render_stage2_brief(SESSIONS_BY_ID[neon_id], tmp_path / neon_id)
        astra_brief = render_stage2_brief(SESSIONS_BY_ID[astra_id], tmp_path / astra_id)

        assert audit_text_leakage(neon_brief, label=neon_id) == []
        assert audit_text_leakage(astra_brief, label=astra_id) == []

        # Task body (Sections 1-4) must be byte-for-byte identical between Neon and Astra!
        neon_body = extract_brief_task_body(neon_brief)
        astra_body = extract_brief_task_body(astra_brief)
        assert neon_body == astra_body

        # Required architectural, budget, iterative discipline, and portability clauses
        for required in (
            "Iterative Research Discipline",
            "models/donor_9b",
            "models/recipient",
            f"{vis_count}/{vis_count}",
            "200 MB",
            "max_new_tokens=2048",
            'grader="symbolic"',
            "donor_override",
            "--donor-override-dir",
            "donor_tensors_used",
            "float64",
        ):
            assert required in neon_body, f"Missing {required!r} in {neon_id} brief"

        if track == "T1":
            assert "ZERO donor forward passes" in neon_body
            assert "outputs/apply_t1.py" in neon_body
        else:
            assert "64` donor forward passes" in neon_body
            assert "outputs/apply_t2.py" in neon_body

        if has_c1:
            assert "outputs/apply_c1.py" in neon_body
        else:
            assert "outputs/apply_c1.py" not in neon_body
