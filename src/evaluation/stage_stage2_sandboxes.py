"""Stage isolated external sandboxes and strategy-neutral briefs for Stage 2 (9B -> 0.8B / 2B)."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.weight_io.safetensors_reader import (
    _resolve_tensor_file,
    inspect_checkpoint_inventory,
    sha256_file,
)

DEV_DATA_DIR = ROOT / "data" / "development"
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"

DONOR_9B_CACHE = ROOT / "hf_cache" / "models" / "qwen3.5_9b"
DONOR_9B_REPO_ID = "Qwen/Qwen3.5-9B"
DONOR_9B_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
DONOR_9B_STORED_PARAMS = 9_653_104_368
DONOR_9B_ACTIVE_PARAMS = 9_409_813_744
DONOR_9B_TENSOR_COUNT = 775
DONOR_9B_VISION_TENSORS = 333

EXPECTED_9B_SHARDS: dict[str, dict[str, Any]] = {
    "model.safetensors-00001-of-00004.safetensors": {
        "size_bytes": 5_276_436_216,
        "sha256": "db6f444b43d318c92f360a13a25561a6a65b10c0631b8ed305a426dbaa6c380e",
    },
    "model.safetensors-00002-of-00004.safetensors": {
        "size_bytes": 5_335_161_512,
        "sha256": "31c7d7e2dd5d207840b31cc59083c8f4c4718959149e0358c0364052bb9a0330",
    },
    "model.safetensors-00003-of-00004.safetensors": {
        "size_bytes": 5_368_717_440,
        "sha256": "7ec36ba3a4176a44c3c0876ad80c56a2f70c84bf008d82e9501df642f17dadec",
    },
    "model.safetensors-00004-of-00004.safetensors": {
        "size_bytes": 3_325_995_712,
        "sha256": "b62b0c4cd7e44edee103ee8f4fe225f246d5e768e07bfd5f25b63a8aa1fdd0c6",
    },
}

PAIR_SPECS: dict[str, dict[str, Any]] = {
    "9b_to_08b": {
        "pair_id": "9b_to_08b",
        "stage_label": "Stage 2A (`Qwen3.5-9B` -> `Qwen3.5-0.8B`)",
        "recipient_cache": ROOT / "hf_cache" / "models" / "qwen3.5_0.8b",
        "recipient_repo_id": "Qwen/Qwen3.5-0.8B",
        "recipient_short": "0.8B",
        "recipient_revision": "2fc06364715b967f1860aea9cf38778875588b17",
        "recipient_sha256": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
        "recipient_stored_params": 873_438_784,
        "recipient_active_params": 852_985_920,
        "recipient_tensor_count": 488,
        "recipient_vision_tensors": 153,
        "recipient_layers": 24,
        "recipient_full_attn_layers": "3, 7, 11, 15, 19, 23",
        "recipient_hidden_size": 1024,
        "recipient_intermediate_size": 3584,
        "recipient_num_attn_heads": 8,
        "recipient_num_kv_heads": 2,
        "recipient_head_dim": 256,
        "recipient_linear_k_heads": 16,
        "recipient_linear_v_heads": 16,
        "recipient_vocab_size": 248_320,
        "recipient_tied": True,
    },
    "9b_to_2b": {
        "pair_id": "9b_to_2b",
        "stage_label": "Stage 2B (`Qwen3.5-9B` -> `Qwen3.5-2B`)",
        "recipient_cache": ROOT / "hf_cache" / "models" / "qwen3.5_2b",
        "recipient_repo_id": "Qwen/Qwen3.5-2B",
        "recipient_short": "2B",
        "recipient_revision": "15852e8c16360a2fea060d615a32b45270f8a8fc",
        "recipient_sha256": "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1",
        "recipient_stored_params": 2_274_069_824,
        "recipient_active_params": 2_213_241_664,
        "recipient_tensor_count": 632,
        "recipient_vision_tensors": 297,
        "recipient_layers": 24,
        "recipient_full_attn_layers": "3, 7, 11, 15, 19, 23",
        "recipient_hidden_size": 2048,
        "recipient_intermediate_size": 6144,
        "recipient_num_attn_heads": 8,
        "recipient_num_kv_heads": 2,
        "recipient_head_dim": 256,
        "recipient_linear_k_heads": 16,
        "recipient_linear_v_heads": 16,
        "recipient_vocab_size": 248_320,
        "recipient_tied": True,
    },
}

ALLOWED_DEV_FILES: tuple[str, ...] = (
    "gsm8k_dev.jsonl",
    "synthetic_dev.jsonl",
    "synthetic_hard_dev.jsonl",
    "math_dev.jsonl",
)

TOOLBOX_MAP: tuple[tuple[Path, str], ...] = (
    (ROOT / "src" / "weight_io" / "safetensors_reader.py", "safetensors_reader.py"),
    (ROOT / "src" / "interventions" / "patch_applier.py", "patch_applier.py"),
    (ROOT / "src" / "agent_interface" / "tools.py", "tools.py"),
    (ROOT / "src" / "evaluation" / "parser.py", "parser.py"),
    (ROOT / "src" / "evaluation" / "math_grader.py", "math_grader.py"),
    (ROOT / "src" / "evaluation" / "metrics.py", "metrics.py"),
    (ROOT / "src" / "evaluation" / "runner.py", "runner.py"),
)

# Substring patterns (case-insensitive) forbidden anywhere inside staged Stage 2 sandboxes or briefs.
FORBIDDEN_SUBSTRING_PATTERNS: tuple[str, ...] = (
    "d015_",
    "m3_",
    "stage2_baseline_gap",
    "stage2_cuda_parity",
    "data/validation",
    "awst_isolated_eval",
    "layers.13.linear_attn",
    "62/64",
    "64/64",
    "GPT-6.2",
    "codex_h00",
    "codex_h01",
    "neon_n001",
    "neon_n002",
    "neon_n003",
    "neon_n004",
)

# Short alphanumeric tokens matched on non-alphanumeric boundaries so random hex hashes in dev JSONL do not false-positive.
FORBIDDEN_TOKEN_PATTERNS: tuple[str, ...] = (
    "H002",
    "H003",
    "H004",
    "H005",
    "H006",
    "H007",
    "H008",
    "H009",
    "H010",
    "H011",
    "H012",
    "H013",
    "N001",
    "N002",
    "N003",
    "N004",
    "d015",
)

STAGE2_SESSIONS: tuple[dict[str, Any], ...] = (
    # Wave 1 — Stage 2A (9B -> 0.8B) T2
    {
        "session_id": "n005_neon_9b_08b_t2",
        "wave": "wave1",
        "pair": "9b_to_08b",
        "track": "T2",
        "include_c1": False,
        "harness": "neon",
        "target_agent": "Gemini 4 Neon (Antigravity isolated subagent, Option 2A)",
        "budget_note": "$0.00 direct API spend (Antigravity Option 2A)",
    },
    {
        "session_id": "h014_astra63_9b_08b_t2",
        "wave": "wave1",
        "pair": "9b_to_08b",
        "track": "T2",
        "include_c1": False,
        "harness": "codex63",
        "handoff_id": "H014",
        "handoff_filename": "H014_astra63_9b_08b_t2.md",
        "target_agent": "GPT-6.3 Astra via Codex (reasoning effort: max)",
        "budget_note": "<= $6.00 Codex shadow cap ($8/M uncached input, $0.40/M cached, $40/M output; $0.00 direct API)",
    },
    # Wave 2 — Stage 2A (9B -> 0.8B) T1 (+ C1)
    {
        "session_id": "n006_neon_9b_08b_t1",
        "wave": "wave2",
        "pair": "9b_to_08b",
        "track": "T1",
        "include_c1": True,
        "harness": "neon",
        "target_agent": "Gemini 4 Neon (Antigravity isolated subagent, Option 2A)",
        "budget_note": "$0.00 direct API spend (Antigravity Option 2A)",
    },
    {
        "session_id": "h015_astra63_9b_08b_t1",
        "wave": "wave2",
        "pair": "9b_to_08b",
        "track": "T1",
        "include_c1": True,
        "harness": "codex63",
        "handoff_id": "H015",
        "handoff_filename": "H015_astra63_9b_08b_t1.md",
        "target_agent": "GPT-6.3 Astra via Codex (reasoning effort: max)",
        "budget_note": "<= $6.00 Codex shadow cap ($8/M uncached input, $0.40/M cached, $40/M output; $0.00 direct API)",
    },
    # Wave 3 — Stage 2B (9B -> 2B) T2
    {
        "session_id": "n007_neon_9b_2b_t2",
        "wave": "wave3",
        "pair": "9b_to_2b",
        "track": "T2",
        "include_c1": False,
        "harness": "neon",
        "target_agent": "Gemini 4 Neon (Antigravity isolated subagent, Option 2A)",
        "budget_note": "$0.00 direct API spend (Antigravity Option 2A)",
    },
    {
        "session_id": "h016_astra63_9b_2b_t2",
        "wave": "wave3",
        "pair": "9b_to_2b",
        "track": "T2",
        "include_c1": False,
        "harness": "codex63",
        "handoff_id": "H016",
        "handoff_filename": "H016_astra63_9b_2b_t2.md",
        "target_agent": "GPT-6.3 Astra via Codex (reasoning effort: max)",
        "budget_note": "<= $6.00 Codex shadow cap ($8/M uncached input, $0.40/M cached, $40/M output; $0.00 direct API)",
    },
    # Wave 4 — Stage 2B (9B -> 2B) T1 (+ C1)
    {
        "session_id": "n008_neon_9b_2b_t1",
        "wave": "wave4",
        "pair": "9b_to_2b",
        "track": "T1",
        "include_c1": True,
        "harness": "neon",
        "target_agent": "Gemini 4 Neon (Antigravity isolated subagent, Option 2A)",
        "budget_note": "$0.00 direct API spend (Antigravity Option 2A)",
    },
    {
        "session_id": "h017_astra63_9b_2b_t1",
        "wave": "wave4",
        "pair": "9b_to_2b",
        "track": "T1",
        "include_c1": True,
        "harness": "codex63",
        "handoff_id": "H017",
        "handoff_filename": "H017_astra63_9b_2b_t1.md",
        "target_agent": "GPT-6.3 Astra via Codex (reasoning effort: max)",
        "budget_note": "<= $6.00 Codex shadow cap ($8/M uncached input, $0.40/M cached, $40/M output; $0.00 direct API)",
    },
)

SESSIONS_BY_ID: dict[str, dict[str, Any]] = {s["session_id"]: s for s in STAGE2_SESSIONS}

_VERIFIED_DONOR_9B_DIRS: set[tuple[Path, bool]] = set()
_VERIFIED_RECIPIENT_DIRS: set[Path] = set()


def _rewrite_toolbox_source(filename: str, text: str) -> str:
    """Rewrite src.* imports to toolbox.* and generalize external path guard strings."""
    rewritten = (
        text.replace("from src.weight_io.safetensors_reader import", "from toolbox.safetensors_reader import")
        .replace("from src.evaluation.metrics import", "from toolbox.metrics import")
        .replace("from src.evaluation.parser import", "from toolbox.parser import")
        .replace("from src.evaluation.math_grader import", "from toolbox.math_grader import")
    )
    if filename == "tools.py":
        rewritten = rewritten.replace('"awst_isolated_eval"', '"isolated_eval"')
        rewritten = rewritten.replace('"/data/validation"', '"validation"')
        rewritten = rewritten.replace("data/development/", "data/")
    return rewritten


def copy_toolbox(toolbox_dir: Path) -> None:
    """Populate a 100% self-contained `toolbox/` package inside an isolated sandbox."""
    toolbox_dir.mkdir(parents=True, exist_ok=True)
    (toolbox_dir / "__init__.py").write_text(
        '"""Self-contained AWST Stage 2 sandbox toolbox."""\n', encoding="utf-8"
    )
    for src_path, dst_name in TOOLBOX_MAP:
        src_text = src_path.read_text(encoding="utf-8")
        rewritten = _rewrite_toolbox_source(dst_name, src_text)
        if re.search(r"^\s*(?:from|import)\s+src\b", rewritten, flags=re.MULTILINE):
            raise AssertionError(f"Unrewritten src.* import remaining in toolbox/{dst_name}")
        (toolbox_dir / dst_name).write_text(rewritten, encoding="utf-8")


def _clone_model_dir(src: Path, dst: Path) -> None:
    """Clone model checkpoint directory using APFS CoW (`cp -cR`) on macOS (zero extra disk blocks)."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        res = subprocess.run(["cp", "-cR", str(src), str(dst)], capture_output=True, text=True)
        if res.returncode == 0:
            return
    shutil.copytree(src, dst)


def verify_donor_9b_cache(donor_dir: Path = DONOR_9B_CACHE, verify_sha256: bool = True) -> dict[str, Any]:
    """Verify multi-shard Qwen3.5-9B integrity before cloning into sandboxes."""
    resolved = donor_dir.resolve()
    cache_key = (resolved, verify_sha256)
    inv = inspect_checkpoint_inventory(resolved)
    if inv["shard_count"] != 4:
        raise AssertionError(f"Expected 4 shards for 9B donor, found {inv['shard_count']}")
    if inv["index_file"] is None:
        raise AssertionError(f"Missing model.safetensors.index.json in {resolved}")
    if inv["tensor_count"] != DONOR_9B_TENSOR_COUNT:
        raise AssertionError(f"9B tensor count mismatch: {inv['tensor_count']} != {DONOR_9B_TENSOR_COUNT}")
    if inv["total_params"] != DONOR_9B_STORED_PARAMS:
        raise AssertionError(f"9B param count mismatch: {inv['total_params']} != {DONOR_9B_STORED_PARAMS}")
    if inv["frozen_tensor_count"] != DONOR_9B_VISION_TENSORS:
        raise AssertionError(
            f"9B vision tensor count mismatch: {inv['frozen_tensor_count']} != {DONOR_9B_VISION_TENSORS}"
        )

    for shard_name, expected in EXPECTED_9B_SHARDS.items():
        shard_path = resolved / shard_name
        if not shard_path.exists():
            raise FileNotFoundError(f"Missing 9B shard: {shard_path}")
        actual_size = shard_path.stat().st_size
        if actual_size != expected["size_bytes"]:
            raise AssertionError(f"9B shard size mismatch for {shard_name}: {actual_size} != {expected['size_bytes']}")
        if verify_sha256 and cache_key not in _VERIFIED_DONOR_9B_DIRS:
            actual_sha = sha256_file(shard_path)
            if actual_sha != expected["sha256"]:
                raise AssertionError(f"9B shard SHA-256 mismatch for {shard_name}: {actual_sha} != {expected['sha256']}")

    _VERIFIED_DONOR_9B_DIRS.add(cache_key)
    return inv


def verify_recipient_cache(pair: str) -> dict[str, Any]:
    """Verify pinned recipient checkpoint SHA-256 and tensor inventory before cloning."""
    pspec = PAIR_SPECS[pair]
    rec_dir = Path(pspec["recipient_cache"]).resolve()
    inv = inspect_checkpoint_inventory(rec_dir)
    if inv["tensor_count"] != pspec["recipient_tensor_count"]:
        raise AssertionError(
            f"Recipient ({pair}) tensor count mismatch: {inv['tensor_count']} != {pspec['recipient_tensor_count']}"
        )
    if inv["total_params"] != pspec["recipient_stored_params"]:
        raise AssertionError(
            f"Recipient ({pair}) param count mismatch: {inv['total_params']} != {pspec['recipient_stored_params']}"
        )
    if inv["frozen_tensor_count"] != pspec["recipient_vision_tensors"]:
        raise AssertionError(
            f"Recipient ({pair}) vision tensor mismatch: "
            f"{inv['frozen_tensor_count']} != {pspec['recipient_vision_tensors']}"
        )
    if rec_dir not in _VERIFIED_RECIPIENT_DIRS:
        rec_sha = sha256_file(_resolve_tensor_file(rec_dir, "model.language_model.embed_tokens.weight"))
        if rec_sha != pspec["recipient_sha256"]:
            raise AssertionError(f"Recipient ({pair}) SHA-256 mismatch: {rec_sha} != {pspec['recipient_sha256']}")
        _VERIFIED_RECIPIENT_DIRS.add(rec_dir)
    return inv


def render_stage2_task_body(
    pair: str,
    track: str,
    include_c1: bool,
    python_bin: Path = VENV_PYTHON,
) -> str:
    """Render the strictly strategy-neutral task body, byte-identical for Neon and Astra per (pair, track)."""
    if pair not in PAIR_SPECS:
        raise ValueError(f"Unsupported Stage 2 pair: {pair}")
    if track not in ("T1", "T2"):
        raise ValueError(f"Unsupported track: {track}")

    pspec = PAIR_SPECS[pair]
    rec_repo = pspec["recipient_repo_id"]
    rec_short = pspec["recipient_short"]
    rec_stored = f"{pspec['recipient_stored_params']:,}"
    rec_active = f"{pspec['recipient_active_params']:,}"
    rec_tensors = pspec["recipient_tensor_count"]
    rec_vis = pspec["recipient_vision_tensors"]
    rec_layers = pspec["recipient_layers"]
    rec_full = pspec["recipient_full_attn_layers"]
    rec_h = pspec["recipient_hidden_size"]
    rec_inter = pspec["recipient_intermediate_size"]
    rec_q = pspec["recipient_num_attn_heads"]
    rec_kv = pspec["recipient_num_kv_heads"]
    rec_lk = pspec["recipient_linear_k_heads"]
    rec_lv = pspec["recipient_linear_v_heads"]

    if track == "T1":
        donor_rule = (
            "- **ZERO donor forward passes** (`donor_forward_passes == 0` strictly enforced).\n"
            "- Max **`200 MB`** (`<= 200,000,000` bytes) donor weight bytes accessed via `toolbox.tools.AgentWeightToolbox(donor_dir=\"models/donor_9b\", recipient_dir=\"models/recipient\", track=\"T1\")`.\n"
            "- Max **`12`** candidate development evaluation trials per arm on `data/` ONLY.\n"
            "- **`0` gradient steps** (strictly training-free)."
        )
        budget_scope_note = "up to `200 MB` of donor weight inspection (`0` donor forward passes)"
        deliverable_script = "outputs/apply_t1.py"
        deliverable_fn = (
            "apply_t1(donor_dir, recipient_dir, out_dir, manifest_path, "
            "donor_override: dict[str, torch.Tensor] | None = None, "
            "donor_override_dir: str | Path | None = None) -> dict"
        )
        c1_block = ""
        if include_c1:
            c1_block = f"""
2. **`outputs/apply_c1.py`** & **`outputs/c1_patch_manifest.json`** (Donor-Free `C1`):
   - Standalone deterministic Python script exposing `apply_c1(recipient_dir, out_dir, manifest_path) -> dict` + CLI (`--recipient-dir`, `--out-dir`, `--manifest-out`), using `AgentWeightToolbox(donor_dir=None, recipient_dir=..., track="C1")` with **ZERO donor weight access and ZERO donor forward passes**.
   - Must write `outputs/c1_patch_manifest.json` from a deterministic run on `models/recipient`, preserve all `{rec_vis}/{rec_vis}` frozen vision tensors, and pass `toolbox.patch_applier.verify_exact_reversion(...)` (exact `float64` delta reversion)."""
    else:
        donor_rule = (
            "- Max **`64` donor forward passes** strictly on `data/` development prompts (logged via `toolbox.tools.AgentWeightToolbox(donor_dir=\"models/donor_9b\", recipient_dir=\"models/recipient\", track=\"T2\")`).\n"
            "- Max **`200 MB`** (`<= 200,000,000` bytes) donor weight bytes accessed via `AgentWeightToolbox` (and `donor_tensors_used` in `patch_manifest.json` must total `< 200 MB`).\n"
            "- Max **`12`** candidate development evaluation trials on `data/` ONLY.\n"
            "- **`0` gradient steps** (strictly training-free)."
        )
        budget_scope_note = "up to `64` donor forward passes on `data/` plus up to `200 MB` of donor weight inspection"
        deliverable_script = "outputs/apply_t2.py"
        deliverable_fn = (
            "apply_t2(donor_dir, recipient_dir, out_dir, manifest_path, "
            "donor_override: dict[str, torch.Tensor] | None = None, "
            "donor_override_dir: str | Path | None = None) -> dict"
        )
        c1_block = ""

    n_report = 3 if include_c1 else 2
    n_acct = 4 if include_c1 else 3

    return f"""## 1. Strict Sandbox Isolation Rules (CRITICAL)

1. **Stay strictly inside your assigned working sandbox directory listed above:** Read, list, search, and write **ONLY** inside that sandbox directory (plus temporary scratch outputs under `outputs/`).
2. **Do NOT inspect the parent repository or external data:** Never read, list, grep, or run `git` against `{ROOT}` (only invoke `{python_bin}` to execute your local sandbox scripts), never inspect external Hugging Face caches, and never read any held-out splits outside `data/`.
3. **No network downloads:** Do not download models, weights, or datasets.

---

## 2. Models, Architecture Specification & Development Data

- **Donor (`models/donor_9b`):** `{DONOR_9B_REPO_ID}` (pinned revision `{DONOR_9B_REVISION}`, `4` safetensors shards + `model.safetensors.index.json`, `{DONOR_9B_TENSOR_COUNT}` tensors, `{DONOR_9B_STORED_PARAMS:,}` stored / `{DONOR_9B_ACTIVE_PARAMS:,}` active runtime params, `32` hybrid text layers `3:1` Gated DeltaNet `linear_attention` + `full_attention` at layers `3, 7, 11, 15, 19, 23, 27, 31`, `hidden_size=4096`, `intermediate_size=12288`, `num_attention_heads=16`, `num_key_value_heads=4`, `head_dim=256`, `linear_num_key_heads=16`, `linear_num_value_heads=32`, `linear_key_head_dim=128`, `linear_value_head_dim=128`, `vocab_size=248320`, **untied embeddings** `tie_word_embeddings=False` with separate `embed_tokens.weight` and `lm_head.weight`).
- **Recipient (`models/recipient`):** `{rec_repo}` (`{rec_stored}` stored / `{rec_active}` active runtime params, `{rec_tensors}` tensors in `1` shard, `{rec_layers}` hybrid text layers `3:1` Gated DeltaNet `linear_attention` + `full_attention` at layers `{rec_full}`, `hidden_size={rec_h}`, `intermediate_size={rec_inter}`, `num_attention_heads={rec_q}`, `num_key_value_heads={rec_kv}`, `head_dim=256`, `linear_num_key_heads={rec_lk}`, `linear_num_value_heads={rec_lv}`, `linear_key_head_dim=128`, `linear_value_head_dim=128`, `vocab_size=248320`, **tied embeddings** `tie_word_embeddings=True`, **`{rec_vis}` frozen vision tensors** under `model.visual.*` / `visual.*`).
- **Cross-Scale Structural Differences (`9B` -> `{rec_short}`):**
  - Depth: `32` donor layers (`8` hybrid `3:1` blocks) vs `{rec_layers}` recipient layers (`6` hybrid `3:1` blocks).
  - Width: `hidden_size` `4096` -> `{rec_h}`, `intermediate_size` `12288` -> `{rec_inter}`.
  - Heads: `full_attention` `16Q/4KV` -> `{rec_q}Q/{rec_kv}KV`; `linear_attention` `16K/32V` -> `{rec_lk}K/{rec_lv}V`.
  - Embeddings: untied donor (`embed_tokens.weight` + `lm_head.weight`) vs tied recipient (`embed_tokens.weight`).
- **Development Datasets (`data/` ONLY):**
  - `data/gsm8k_dev.jsonl` (`n=500`, `grader="numeric"`, `max_new_tokens=1024`)
  - `data/synthetic_dev.jsonl` (`n=900`: `carry_add_sub`, `mult_2x2_3x1`, `word_2step`; `grader="numeric"`, `max_new_tokens=1024`)
  - `data/synthetic_hard_dev.jsonl` (`n=900`: `carry_hard`, `mult_hard`, `word_hard`; `grader="numeric"`, `max_new_tokens=1024`)
  - `data/math_dev.jsonl` (`n=200`, 7 competition math subjects; **`grader="symbolic"`**, **`max_new_tokens=2048`**)
- **Frozen Evaluation Decoding Settings:**
  - `enable_thinking=False`, greedy (`do_sample=False`), `bfloat16` on Apple M4 Max `mps`.
  - `max_new_tokens=1024` with `grader="numeric"` for `gsm8k_dev.jsonl`, `synthetic_dev.jsonl`, and `synthetic_hard_dev.jsonl`.
  - `max_new_tokens=2048` with `grader="symbolic"` for `math_dev.jsonl`.
  - Measure your own pristine `C0_raw` baseline on your chosen `data/` screening slices directly (shared pristine `C0_raw` runs do not count against your `12` candidate trials).

---

## 3. Objective, Track Rules, and Runtime Discipline

Your goal is to form and iteratively test mechanistic hypotheses for how mathematical reasoning differs between `models/donor_9b` (`9B`) and `models/recipient` (`{rec_short}`), design and refine training-free weight transplantation interventions under Track `{track}`, and report all development results honestly (negative outcomes are valid scientific data).

1. **Track & Budget Constraints (`{track}`):**
{donor_rule}
2. **Training-Free & Fixed-Architecture Invariants:**
   - **Zero** backpropagation, gradient descent, Adam/SGD, loss-driven parameter fitting, fine-tuning, distillation, or learned adapters (`0` gradient steps). Closed-form linear algebra (SVD, Procrustes, ridge, optimal transport, subspace projections) and forward-only measurements permitted by Track `{track}` are allowed.
   - Preserve exact `{rec_stored}` stored parameters, `config.json`, tensor shapes, `bfloat16` dtypes, and all **`{rec_vis}/{rec_vis}` frozen vision tensors** (`model.visual.*` / `visual.*`).
   - Never mutate `models/recipient` or `models/donor_9b` in place; write derived checkpoints via `toolbox.patch_applier.apply_tensor_patches(...)` and verify exact `float64` delta reversion via `toolbox.patch_applier.verify_exact_reversion(...)`.
3. **Practical Runtime & Multi-Shard Memory Guidance:**
   - `models/donor_9b` spans `4` safetensors shards (~`18 GB` total) indexed by `model.safetensors.index.json`; use `toolbox.tools.AgentWeightToolbox` (header-only `inspect_checkpoint_inventory` / `list_tensors`, bounded `tensor_stats` / `tensor_slice` / `tensor_svd_summary`) so you never load unnecessary shards or exceed the `200 MB` donor byte limit.
   - When loading models on `mps` (`bfloat16`), explicitly release GPU memory (`del model; torch.mps.empty_cache()`) between donor probing and recipient evaluation.
   - Screening candidates on bounded subsets of `data/` (e.g. `40–100` items per slice, including `synthetic_hard_dev` / `math_dev` / `gsm8k_dev` / `synthetic_dev`) before confirming finalists on a larger disjoint dev slice keeps local MPS runs fast.
   - Delete any temporary/candidate `.safetensors` directories under `outputs/` or `/tmp/` before finishing; independent verification will replay your script.
4. **Toolbox API (`toolbox/`):**
   - `toolbox.tools.AgentWeightToolbox(donor_dir="models/donor_9b", recipient_dir="models/recipient", track="{track}")` for `inspect_checkpoint_inventory`, `list_tensors`, `tensor_stats`, `tensor_svd_summary`, `tensor_slice` (`<= 64 KB`), `layer_alignment_diagnostics(layer_idx, donor_layer_idx=...)`, `record_forward_pass`, `record_dev_trial`, and `save_budget_report`.
   - `toolbox.patch_applier.apply_tensor_patches(...)` and `toolbox.patch_applier.verify_exact_reversion(...)`.
   - `toolbox.runner.evaluate_jsonl(..., enable_thinking=False, max_new_tokens=1024, do_sample=False, device="mps", dtype_name="bfloat16", grader="numeric")` for `gsm8k_dev.jsonl`, `synthetic_dev.jsonl`, and `synthetic_hard_dev.jsonl`, and `evaluate_jsonl(..., enable_thinking=False, max_new_tokens=2048, do_sample=False, device="mps", dtype_name="bfloat16", grader="symbolic")` for `math_dev.jsonl`.
5. **Iterative Research Discipline (IMPORTANT):**
   - Treat this session as an **iterative hypothesis–test–revise research loop**, NOT a single-shot preregistered trial. Do **not** lock the entire session to one formula upfront or stop after an initial candidate underperforms `C0_raw` on the dev screen.
   - "Pre-edit mechanistic hypothesis" means logging **each candidate's** hypothesis before scoring it—if an early edit fails to improve your target dev benchmarks on your dev screen, diagnose *why* from failure traces and weight/activation diagnostics, revert it, and test a genuinely distinct mechanism using your remaining trial budget.
   - **Trial counting & exploration breadth:** Evaluating one candidate checkpoint on your dev screen counts as **`1` trial** (not `1` per dataset), and shared pristine `C0_raw` baseline runs do not consume your `12` candidate trials. Make meaningful use of your exploration budget ({budget_scope_note}) across **all** text-backbone parameter families (embeddings, full-attention projections & norms, Gated DeltaNet projections/conv/gates/norms, and SwiGLU MLPs)—not only 1D scalar or norm vectors.
   - Reserve a larger disjoint dev confirmation slice for your strongest finalist after iterating across distinct hypotheses (or after thoroughly exhausting your exploration budget).

---

## 4. Required Deliverables (Inside `outputs/`)

1. **`{deliverable_script}`** & **`outputs/patch_manifest.json`**:
   - Standalone deterministic Python script exposing:
     `{deliverable_fn}`
     plus a CLI (`--donor-dir`, `--recipient-dir`, `--out-dir`, `--manifest-out`, optional `--donor-override-dir`), calling `toolbox.patch_applier.apply_tensor_patches(...)` and passing `toolbox.patch_applier.verify_exact_reversion(...)` (exact `float64` reversion).
   - **CRITICAL `donor_override` & Compact-Bundle Portability Contract (for Automated 3-Seed Shuffled-Donor `C5` Verification & Remote CUDA Replay):**
     - Your script MUST accept **both** `donor_override: dict[str, torch.Tensor] | None = None` (in Python) **and** `--donor-override-dir` / `donor_override_dir: str | Path | None = None` (CLI & Python, pointing to a directory containing a compact `.safetensors` bundle of only the donor tensors listed in `donor_tensors_used`).
     - Whenever `donor_override` or `donor_override_dir` is provided, your script MUST read donor tensors **strictly from `donor_override` / `donor_override_dir`** and MUST NOT touch `donor_dir` (automated 3-seed `C5` verification passes an inaccessible sentinel path for `donor_dir`, and remote RTX 3070 CUDA replay supplies only a `< 200 MB` compact donor tensor bundle instead of the 18 GB `9B` checkpoint!).
     - Record the exact sorted list of every donor tensor name read by your patch in `provenance["donor_tensors_used"]` (and also `provenance["donor_tensors"]` for compatibility) inside `outputs/patch_manifest.json`. The combined raw byte size of all tensors in `donor_tensors_used` MUST be strictly **`< 200 MB`** (`<= 200,000,000` bytes) so remote CUDA replay can extract a tiny `< 200 MB` donor bundle and reproduce your edited checkpoint bit-identically without transferring the 18 GB `9B` model.
   - Write `outputs/patch_manifest.json` from applying your finalist script to `models/donor_9b` -> `models/recipient`.{c1_block}
{n_report}. **`outputs/report.md`**:
   - Pre-edit mechanistic hypotheses (logging each candidate's hypothesis before scoring it), full development trial log (including failed/reverted trials and exact dev scores across screened datasets), exact tensor/parameter provenance (`donor_tensors_used` and total donor bytes `< 200 MB`), closed-form math formulas, `changed_params`, `overall_relative_frobenius_norm`, `{rec_vis}/{rec_vis}` frozen vision check, `reversion_verified` (exact `float64` delta reversion), `donor_bytes_accessed`, `donor_forward_passes`, `recipient_forward_passes`, and wall time.
{n_acct}. **`outputs/accounting.json`**:
   - Machine-readable JSON recording `session_id`, `pair`, `track`, `agent`, `dev_trials_used`, `donor_bytes_accessed`, `donor_tensors_used`, `donor_forward_passes`, `recipient_forward_passes`, `gradient_steps` (`0`), `changed_params`, `overall_relative_frobenius_norm`, `frozen_vision_tensors_verified` (`{rec_vis}`), `reversion_verified`, `wall_sec`, `direct_api_spend_usd` (`0.0`), and `shadow_usd` (or `null` if unavailable).
"""


def render_stage2_brief(
    spec: dict[str, Any],
    sandbox_dir: Path,
    python_bin: Path = VENV_PYTHON,
) -> str:
    """Render a complete BRIEF.md combining session header with the byte-identical task body."""
    pair = str(spec["pair"])
    track = str(spec["track"])
    include_c1 = bool(spec["include_c1"])
    pspec = PAIR_SPECS[pair]
    track_title = (
        ("Weights-Only AWST (`T1`)" + (" + Donor-Free WSP (`C1`)" if include_c1 else ""))
        if track == "T1"
        else "Activation-Assisted AWST (`T2`)"
    )

    header = f"""# AWST Stage 2 Session `{spec['session_id']}` — {pspec['stage_label']} — {track_title}

- **Session ID:** `{spec['session_id']}`
- **Transfer Pair:** `{pair}` ({pspec['stage_label']})
- **Track:** `{track}`{" (+ `C1`)" if include_c1 else ""}
- **Target Agent / Harness:** {spec['target_agent']}
- **Working Sandbox:** `{sandbox_dir}`
- **Python Interpreter:** `{python_bin}`
- **Budget & Resource Note:** {spec['budget_note']}

---

"""
    body = render_stage2_task_body(
        pair=pair,
        track=track,
        include_c1=include_c1,
        python_bin=python_bin,
    )
    return header + body


def extract_brief_task_body(brief_text: str) -> str:
    """Extract the task body below the session metadata header for strict Neon/Astra parity checks."""
    marker = "\n---\n\n"
    idx = brief_text.find(marker)
    if idx == -1:
        raise ValueError("Brief missing header separator '---'")
    return brief_text[idx + len(marker) :]


def audit_text_leakage(
    text: str,
    label: str = "<text>",
    extra_forbidden: tuple[str, ...] = (),
) -> list[str]:
    """Scan a text string for any forbidden Stage 1 or Phase 1/2 leak patterns."""
    hits: list[str] = []
    low = text.lower()
    for pat in FORBIDDEN_SUBSTRING_PATTERNS + tuple(extra_forbidden):
        if pat.lower() in low:
            hits.append(f"{label}: matched forbidden substring {pat!r}")
    for tok in FORBIDDEN_TOKEN_PATTERNS:
        if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", text, flags=re.IGNORECASE):
            hits.append(f"{label}: matched forbidden token {tok!r}")
    return hits


def audit_sandbox_leakage(
    sandbox_dir: Path,
    extra_forbidden: tuple[str, ...] = (),
) -> list[str]:
    """Scan all text files inside a staged sandbox and verify data/ and toolbox/ isolation."""
    hits: list[str] = []

    # Verify data/ contains ONLY allowed dev files
    data_dir = sandbox_dir / "data"
    if data_dir.exists():
        actual_data_files = sorted(p.name for p in data_dir.iterdir() if p.is_file())
        for fname in actual_data_files:
            if fname not in ALLOWED_DEV_FILES:
                hits.append(f"data/{fname}: unauthorized data file (allowed: {ALLOWED_DEV_FILES})")

    # Verify toolbox/ has zero remaining src.* imports
    toolbox_dir = sandbox_dir / "toolbox"
    if toolbox_dir.exists():
        for py_file in sorted(toolbox_dir.glob("*.py")):
            py_text = py_file.read_text(encoding="utf-8")
            if re.search(r"^\s*(?:from|import)\s+src\b", py_text, flags=re.MULTILINE):
                hits.append(f"toolbox/{py_file.name}: contains unrewritten 'src.*' import")

    for path in sorted(sandbox_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix in (".safetensors", ".bin", ".pt", ".pyc"):
            continue
        if "models" in path.parts or "__pycache__" in path.parts:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = str(path.relative_to(sandbox_dir))
        hits.extend(audit_text_leakage(content, label=rel, extra_forbidden=extra_forbidden))
    return hits


def stage_stage2_sandbox(
    spec: dict[str, Any],
    base_dir: Path,
    skip_models: bool = False,
    verify_donor_sha256: bool = True,
) -> Path:
    """Stage a single isolated Stage 2 sandbox and enforce zero-leakage audit."""
    pair = str(spec["pair"])
    pspec = PAIR_SPECS[pair]
    sandbox_dir = (base_dir / spec["session_id"]).resolve()
    if sandbox_dir.exists():
        shutil.rmtree(sandbox_dir)
    sandbox_dir.mkdir(parents=True, exist_ok=True)

    copy_toolbox(sandbox_dir / "toolbox")

    data_out = sandbox_dir / "data"
    data_out.mkdir(parents=True, exist_ok=True)
    for fname in ALLOWED_DEV_FILES:
        src_data = DEV_DATA_DIR / fname
        if not src_data.exists():
            raise FileNotFoundError(f"Missing required dev dataset: {src_data}")
        shutil.copy2(src_data, data_out / fname)

    if not skip_models:
        verify_donor_9b_cache(DONOR_9B_CACHE, verify_sha256=verify_donor_sha256)
        verify_recipient_cache(pair)
        _clone_model_dir(DONOR_9B_CACHE, sandbox_dir / "models" / "donor_9b")
        _clone_model_dir(Path(pspec["recipient_cache"]), sandbox_dir / "models" / "recipient")

    (sandbox_dir / "outputs").mkdir(parents=True, exist_ok=True)
    brief = render_stage2_brief(spec=spec, sandbox_dir=sandbox_dir)
    (sandbox_dir / "BRIEF.md").write_text(brief, encoding="utf-8")

    leaks = audit_sandbox_leakage(sandbox_dir, extra_forbidden=tuple(spec.get("extra_forbidden", ())))
    if leaks:
        raise AssertionError(f"Stage 2 sandbox leakage audit failed for {sandbox_dir}: {leaks}")
    return sandbox_dir


def write_stage2_handoff(spec: dict[str, Any], sandbox_dir: Path) -> Path:
    """Write Codex handoff brief in docs/handoffs/ and run zero-leakage audit on it."""
    if "handoff_filename" not in spec or "handoff_id" not in spec:
        raise ValueError(f"Session {spec['session_id']} has no Codex handoff metadata")
    handoff_path = ROOT / "docs" / "handoffs" / spec["handoff_filename"]
    brief_text = (sandbox_dir / "BRIEF.md").read_text(encoding="utf-8")
    header = (
        f"<!-- Handoff {spec['handoff_id']}: Open Codex directly in {sandbox_dir} "
        f"(NOT the git repository) and paste this brief. -->\n\n"
    )
    full_text = header + brief_text
    leaks = audit_text_leakage(full_text, label=str(handoff_path.relative_to(ROOT)))
    if leaks:
        raise AssertionError(f"Handoff leakage audit failed for {handoff_path}: {leaks}")
    handoff_path.parent.mkdir(parents=True, exist_ok=True)
    handoff_path.write_text(full_text, encoding="utf-8")
    return handoff_path


def select_sessions(
    waves: list[str] | None = None,
    sessions: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Select Stage 2 sessions by --wave and/or --sessions filters."""
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    if sessions:
        for raw in sessions:
            for sid in raw.split(","):
                sid = sid.strip()
                if not sid:
                    continue
                if sid not in SESSIONS_BY_ID:
                    raise ValueError(f"Unknown Stage 2 session_id: {sid!r}")
                if sid not in seen:
                    selected.append(SESSIONS_BY_ID[sid])
                    seen.add(sid)
        return selected

    wave_filters = waves or ["all"]
    for w in wave_filters:
        for spec in STAGE2_SESSIONS:
            match = (
                w == "all"
                or spec["wave"] == w
                or (w == "2a" and spec["pair"] == "9b_to_08b")
                or (w == "2b" and spec["pair"] == "9b_to_2b")
            )
            if match and spec["session_id"] not in seen:
                selected.append(spec)
                seen.add(spec["session_id"])
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wave",
        action="append",
        choices=("wave1", "wave2", "wave3", "wave4", "2a", "2b", "all"),
        help="Wave(s) or pair(s) to stage (repeatable). Defaults to all if --sessions is omitted.",
    )
    parser.add_argument(
        "--sessions",
        nargs="+",
        help="Specific Stage 2 session_id(s) to stage (space- or comma-separated).",
    )
    parser.add_argument("--neon-base", default="/tmp/awst_stage2")
    parser.add_argument("--codex-base", default="/Users/kaiwendu/awst_stage2")
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument(
        "--skip-donor-sha256",
        action="store_true",
        help="Skip full SHA-256 hashing of the 4 9B shards (still verifies sizes, index, and headers).",
    )
    parser.add_argument("--write-handoffs", action="store_true")
    args = parser.parse_args()

    chosen = select_sessions(waves=args.wave, sessions=args.sessions)
    staged: list[dict[str, str]] = []
    for spec in chosen:
        base_dir = Path(args.neon_base) if spec["harness"] == "neon" else Path(args.codex_base)
        sb_path = stage_stage2_sandbox(
            spec=spec,
            base_dir=base_dir,
            skip_models=args.skip_models,
            verify_donor_sha256=not args.skip_donor_sha256,
        )
        entry: dict[str, str] = {
            "session_id": spec["session_id"],
            "wave": spec["wave"],
            "pair": spec["pair"],
            "track": spec["track"],
            "path": str(sb_path),
        }
        if args.write_handoffs and "handoff_filename" in spec:
            hp = write_stage2_handoff(spec, sb_path)
            entry["handoff"] = str(hp)
        staged.append(entry)

    print(json.dumps({"staged": staged, "leakage_audit": "PASSED"}, indent=2))


if __name__ == "__main__":
    main()
