"""Unit and integrity tests for Stage 2 conventional baselines (C3, C4_weights, C4_act)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from src.baselines.stage2_baselines import (
    DEFAULT_PAIR_CONFIGS,
    MAX_BUNDLE_BYTES,
    STAGE2_TARGET_LAYERS,
    VALID_ARMS,
    VALID_PAIRS,
    apply_stage2_baseline_bundle,
    build_c3_bundle,
    build_c4_act_bundle_from_activations,
    build_c4_weights_bundle,
    get_qwen35_layer_types,
    load_stage2_dev_calibration_prompts,
    map_32_to_24_layers,
    verify_layer_type_alignment,
)
from src.interventions.patch_applier import verify_exact_reversion
from src.weight_io.safetensors_reader import sha256_file


def test_map_32_to_24_layers_proportional_and_type_aligned() -> None:
    full_map = map_32_to_24_layers()
    assert len(full_map) == 24
    assert list(full_map.keys()) == list(range(24))

    donor_layers = list(full_map.values())
    # Strictly monotonic and unique donor indices in [0, 31]
    assert donor_layers == sorted(set(donor_layers))
    assert donor_layers[0] == 0
    assert donor_layers[-1] == 31

    # Check exact cycle mapping: [0, 1, 3, 4, 6, 7]
    expected_cycles = [0, 1, 3, 4, 6, 7]
    for c, dc in enumerate(expected_cycles):
        for k in range(4):
            assert full_map[4 * c + k] == 4 * dc + k

    # Check target layers 8..23 (cycles 2..5 -> donor cycles 3, 4, 6, 7)
    target_map = map_32_to_24_layers(STAGE2_TARGET_LAYERS)
    assert list(target_map.keys()) == list(range(8, 24))
    assert list(target_map.values()) == [12, 13, 14, 15, 16, 17, 18, 19, 24, 25, 26, 27, 28, 29, 30, 31]

    # Strict layer-type alignment (linear -> linear, full -> full)
    align = verify_layer_type_alignment(
        full_map,
        get_qwen35_layer_types(32),
        get_qwen35_layer_types(24),
    )
    assert align["strict_type_match"] is True
    assert align["matched_counts"] == {"linear_attention": 18, "full_attention": 6}

    target_align = verify_layer_type_alignment(target_map)
    assert target_align["strict_type_match"] is True
    assert target_align["matched_counts"] == {"linear_attention": 12, "full_attention": 4}

    # Verify against real Qwen3.5 config.json files if present locally
    d_cfg = Path("hf_cache/models/qwen3.5_9b/config.json")
    for r_cfg in (
        Path("hf_cache/models/qwen3.5_0.8b/config.json"),
        Path("hf_cache/models/qwen3.5_2b/config.json"),
    ):
        if d_cfg.exists() and r_cfg.exists():
            d_types = json.loads(d_cfg.read_text())["text_config"]["layer_types"]
            r_types = json.loads(r_cfg.read_text())["text_config"]["layer_types"]
            res = verify_layer_type_alignment(full_map, d_types, r_types)
            assert res["strict_type_match"] is True


def test_verify_layer_type_alignment_rejects_mismatch() -> None:
    # Layer 0 is linear_attention, layer 3 is full_attention -> must fail!
    bad_map = {0: 3}
    with pytest.raises(AssertionError, match="Layer-type mismatches"):
        verify_layer_type_alignment(bad_map)


def test_dev_calibration_prompts_guard_and_counts() -> None:
    prompts = load_stage2_dev_calibration_prompts(n_carry_hard=32, n_gsm8k=32)
    assert len(prompts) == 64
    assert sum(1 for p in prompts if p["source"] == "carry_hard_dev") == 32
    assert sum(1 for p in prompts if p["source"] == "gsm8k_dev") == 32

    with pytest.raises(ValueError, match="data/development/"):
        load_stage2_dev_calibration_prompts(
            synth_hard_dev_path="data/validation/synthetic_val.jsonl",
            gsm8k_dev_path="data/development/gsm8k_dev.jsonl",
        )


def _make_synthetic_stage2_pair(tmp_path: Path) -> tuple[Path, Path, dict[int, int]]:
    """Create tiny 32-layer-style / 24-layer-style synthetic checkpoints for layers {8->12, 11->15}."""
    don = tmp_path / "donor_9b_tiny"
    rec = tmp_path / "rec_08b_tiny"
    don.mkdir()
    rec.mkdir()

    layer_mapping = {8: 12, 11: 15}  # 1 linear_attention + 1 full_attention
    g = torch.Generator(device="cpu").manual_seed(123)

    specs = [
        (don, 32, 32, 64, [12, 15]),
        (rec, 24, 16, 24, [8, 11]),
    ]
    for ckpt_dir, n_layers, h, inter, layers in specs:
        cfg = {
            "model_type": "qwen3_5",
            "text_config": {
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": n_layers,
                "full_attention_interval": 4,
                "layer_types": get_qwen35_layer_types(n_layers),
            },
        }
        (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        tensors = {
            "model.visual.blocks.0.weight": torch.ones((4, 4), dtype=torch.bfloat16),
            "model.visual.patch_embed.weight": torch.full((3, 3), 0.5, dtype=torch.bfloat16),
            "model.language_model.embed_tokens.weight": torch.randn((128, h), generator=g, dtype=torch.bfloat16),
        }
        for l in layers:
            tensors[f"model.language_model.layers.{l}.mlp.gate_proj.weight"] = torch.randn(
                (inter, h), generator=g, dtype=torch.bfloat16
            )
            tensors[f"model.language_model.layers.{l}.mlp.up_proj.weight"] = torch.randn(
                (inter, h), generator=g, dtype=torch.bfloat16
            )
            tensors[f"model.language_model.layers.{l}.mlp.down_proj.weight"] = torch.randn(
                (h, inter), generator=g, dtype=torch.bfloat16
            )
        save_file(tensors, str(ckpt_dir / "model.safetensors"))

    return don, rec, layer_mapping


def test_synthetic_c3_c4_weights_c4_act_replay_and_exact_reversion(tmp_path: Path) -> None:
    don, rec, layer_mapping = _make_synthetic_stage2_pair(tmp_path)
    bundles_dir = tmp_path / "bundles"
    manifests_dir = tmp_path / "manifests"

    # 1. Build C3
    m_c3 = build_c3_bundle(
        pair="9b_to_08b",
        donor_dir=don,
        recipient_dir=rec,
        bundle_path=bundles_dir / "c3_bundle.safetensors",
        manifest_path=manifests_dir / "c3_manifest.json",
        layer_mapping=layer_mapping,
        alpha=0.05,
        seed=42,
        svd_rank=8,
    )
    assert m_c3["donor_forward_passes"] == 0
    assert m_c3["gradient_steps"] == 0
    assert m_c3["target_tensor_count"] == 2  # down_proj only across 2 layers

    # 2. Build C4_weights
    m_c4w = build_c4_weights_bundle(
        pair="9b_to_08b",
        donor_dir=don,
        recipient_dir=rec,
        bundle_path=bundles_dir / "c4_weights_bundle.safetensors",
        manifest_path=manifests_dir / "c4_weights_manifest.json",
        layer_mapping=layer_mapping,
        alpha=0.05,
        seed=42,
        svd_rank=8,
        sample_tokens=64,
    )
    assert m_c4w["donor_forward_passes"] == 0
    assert m_c4w["gradient_steps"] == 0
    assert m_c4w["target_tensor_count"] == 6  # gate, up, down across 2 layers

    # 3. Build C4_act from synthetic activations
    g = torch.Generator(device="cpu").manual_seed(99)
    n_tok = 96
    donor_acts = {
        "total_tokens": n_tok,
        "layers": {
            d_l: {
                "x": torch.randn((n_tok, 32), generator=g, dtype=torch.bfloat16),
                "h": torch.randn((n_tok, 64), generator=g, dtype=torch.bfloat16),
                "y": torch.randn((n_tok, 32), generator=g, dtype=torch.bfloat16),
            }
            for d_l in (12, 15)
        },
    }
    rec_acts = {
        "total_tokens": n_tok,
        "layers": {
            r_l: {
                "x": torch.randn((n_tok, 16), generator=g, dtype=torch.bfloat16),
                "h": torch.randn((n_tok, 24), generator=g, dtype=torch.bfloat16),
                "y": torch.randn((n_tok, 16), generator=g, dtype=torch.bfloat16),
            }
            for r_l in (8, 11)
        },
    }
    dummy_prompts = [
        {"id": f"dev_carry_hard_{i:04d}", "source": "carry_hard_dev", "prompt": f"1+{i}"}
        for i in range(4)
    ]
    m_c4a = build_c4_act_bundle_from_activations(
        pair="9b_to_08b",
        donor_dir=don,
        recipient_dir=rec,
        donor_acts=donor_acts,
        recipient_acts=rec_acts,
        prompts=dummy_prompts,
        bundle_path=bundles_dir / "c4_act_bundle.safetensors",
        manifest_path=manifests_dir / "c4_act_manifest.json",
        layer_mapping=layer_mapping,
        alpha=0.05,
        seed=42,
        svd_rank=8,
    )
    assert m_c4a["donor_forward_passes"] == 4
    assert m_c4a["gradient_steps"] == 0
    assert m_c4a["target_tensor_count"] == 6

    # Delete donor directory to prove standalone replay does NOT need 9B on disk!
    shutil.rmtree(don)
    assert not don.exists()

    for arm, expected_changed_tensors in (("c3", 2), ("c4_weights", 6), ("c4_act", 6)):
        b_path = bundles_dir / f"{arm}_bundle.safetensors"
        m_path = manifests_dir / f"{arm}_manifest.json"
        out1 = tmp_path / f"replay1_{arm}"
        out2 = tmp_path / f"replay2_{arm}"
        rev = tmp_path / f"reverted_{arm}"

        r1 = apply_stage2_baseline_bundle(
            pair="9b_to_08b",
            arm=arm,
            recipient_dir=rec,
            out_dir=out1,
            bundle_path=b_path,
            manifest_path=m_path,
        )
        r2 = apply_stage2_baseline_bundle(
            pair="9b_to_08b",
            arm=arm,
            recipient_dir=rec,
            out_dir=out2,
            bundle_path=b_path,
            manifest_path=m_path,
        )
        # 2x bit-exact deterministic replay
        assert r1["checkpoint_replay_sha256"] == r2["checkpoint_replay_sha256"]
        assert r1["shard_sha256s"] == r2["shard_sha256s"]
        assert r1["invariants"]["frozen_tensors_verified"] == 2
        assert r1["invariants"]["changed_tensor_count"] == expected_changed_tensors
        assert r1["invariants"]["changed_params"] > 0
        assert r1["invariants"]["overall_relative_frobenius_norm"] < 0.15

        # Exact float64 reversion
        rev_inv = verify_exact_reversion(base_dir=rec, edited_dir=out1, reverted_dir=rev)
        assert rev_inv["changed_params"] == 0


def test_stage2_verification_summary_manifest_integrity() -> None:
    summary_path = Path("runs/stage2_baselines/verification_summary.json")
    if not summary_path.exists():
        pytest.skip("runs/stage2_baselines/verification_summary.json not built yet")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["layer_type_alignment"]["strict_type_match"] is True
    assert summary["hyperparameters"]["alpha"] == pytest.approx(0.05)
    assert summary["hyperparameters"]["c4_act_calibration_prompts"] == 64

    verifications = summary["verifications"]
    for pair in VALID_PAIRS:
        assert pair in verifications
        cfg = DEFAULT_PAIR_CONFIGS[pair]
        for arm in VALID_ARMS:
            assert arm in verifications[pair]
            entry = verifications[pair][arm]
            assert entry["gradient_steps"] == 0
            assert entry["deterministic_2x_replay_verified"] is True
            assert entry["exact_reversion_verified"] is True
            assert entry["exact_reversion_changed_params"] == 0
            assert entry["total_params"] == cfg["expected_total_params"]
            assert entry["frozen_tensors_verified"] == cfg["expected_vision_tensors"]
            assert entry["bundle_size_bytes"] <= MAX_BUNDLE_BYTES
            assert entry["forward_sanity"]["all_finite"] is True
            assert entry["forward_sanity"]["nan_count"] == 0
            assert entry["forward_sanity"]["inf_count"] == 0

            expected_fwd = 64 if arm == "c4_act" else 0
            assert entry["donor_forward_passes"] == expected_fwd

            expected_tensors = 16 if arm == "c3" else 48
            assert entry["changed_tensor_count"] == expected_tensors

            # Cross-check individual manifest JSON and on-disk bundle SHA-256
            m_path = Path("runs/stage2_baselines") / pair / f"{arm}_manifest.json"
            assert m_path.exists()
            m_data = json.loads(m_path.read_text(encoding="utf-8"))
            assert m_data["bundle_sha256"] == entry["bundle_sha256"]
            assert m_data["verification"]["checkpoint_replay_sha256"] == entry["checkpoint_replay_sha256"]

            b_path = Path(entry["bundle_path"])
            if b_path.exists():
                assert b_path.stat().st_size <= MAX_BUNDLE_BYTES
                assert sha256_file(b_path) == entry["bundle_sha256"]
