"""Unit tests for the Stage B D015 isolated confirmatory evaluator."""

from __future__ import annotations

import numpy as np
import torch

from src.evaluation.run_d015_confirmatory import (
    C5_ARMS,
    REUSED_BASELINES,
    _InaccessibleDonor,
    check_no_forbidden_keys,
    hierarchical_bootstrap_contrast,
    permute_donor_tensor,
)


def test_permute_donor_tensor_axes_determinism_and_seed_diversity() -> None:
    emb = torch.arange(20 * 4, dtype=torch.bfloat16).reshape(20, 4)
    emb_s42_a = permute_donor_tensor("model.language_model.embed_tokens.weight", emb, "H008_T1", 42)
    emb_s42_b = permute_donor_tensor("model.language_model.embed_tokens.weight", emb, "H008_T1", 42)
    emb_s43 = permute_donor_tensor("model.language_model.embed_tokens.weight", emb, "H008_T1", 43)
    assert torch.equal(emb_s42_a, emb_s42_b)
    assert not torch.equal(emb_s42_a, emb)
    assert not torch.equal(emb_s42_a, emb_s43)
    # Row permutation preserves each row's sum while permuting rows
    assert torch.equal(emb_s42_a.sum(dim=1).sort().values, emb.sum(dim=1).sort().values)

    down = torch.arange(4 * 16, dtype=torch.bfloat16).reshape(4, 16)
    down_s42 = permute_donor_tensor("model.language_model.layers.14.mlp.down_proj.weight", down, "H009_T1", 42)
    assert down_s42.shape == down.shape and down_s42.dtype == down.dtype
    assert not torch.equal(down_s42, down)
    # Column permutation preserves each column's sum while permuting columns
    assert torch.equal(down_s42.sum(dim=0).sort().values, down.sum(dim=0).sort().values)


def test_hierarchical_bootstrap_contrast_properties() -> None:
    mat_a = np.array([[1, 0, 1, 0, 0, 0], [1, 0, 0, 0, 1, 0]], dtype=np.float64)
    same = hierarchical_bootstrap_contrast(mat_a, mat_a, n_boot=500, seed=42, paired_sessions=True)
    assert same["delta_pp"] == 0.0
    assert same["two_stage_hierarchical_95ci_pp"] == [0.0, 0.0]

    mat_b = np.ones((2, 6), dtype=np.float64)
    pos1 = hierarchical_bootstrap_contrast(mat_a, mat_b, n_boot=1000, seed=42, paired_sessions=False)
    pos2 = hierarchical_bootstrap_contrast(mat_a, mat_b, n_boot=1000, seed=42, paired_sessions=False)
    assert pos1 == pos2
    assert pos1["delta_pp"] > 0.0
    assert pos1["two_stage_hierarchical_95ci_pp"][0] > 0.0
    assert pos1["item_cluster_95ci_pp"][0] > 0.0


def test_c5_and_baseline_registries_and_isolation_audit() -> None:
    assert len(C5_ARMS) == 8
    assert set(REUSED_BASELINES) == {"C0_raw", "Qwen3.5-2B", "C3", "C4_weights", "C4_act"}
    assert check_no_forbidden_keys({"ok": {"delta_pp": 1.0, "n": 100}}) == []
    assert check_no_forbidden_keys({"nested": [{"response_text": "leak"}]}) == ["nested[0].response_text"]
    sentinel = _InaccessibleDonor()
    try:
        _ = str(sentinel)
        raise AssertionError("Expected RuntimeError")
    except RuntimeError:
        pass
