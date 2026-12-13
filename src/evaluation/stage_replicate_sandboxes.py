"""Stage isolated external sandboxes and strategy-neutral briefs for D014 N=4 replication."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.weight_io.safetensors_reader import _resolve_tensor_file, sha256_file

EXPECTED_08B_SHA256 = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
EXPECTED_2B_SHA256 = "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"

RECIPIENT_CACHE = ROOT / "hf_cache" / "models" / "qwen3.5_0.8b"
DONOR_CACHE = ROOT / "hf_cache" / "models" / "qwen3.5_2b"
DEV_DATA_DIR = ROOT / "data" / "development"
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"

TOOLBOX_MAP: tuple[tuple[Path, str], ...] = (
    (ROOT / "src" / "weight_io" / "safetensors_reader.py", "safetensors_reader.py"),
    (ROOT / "src" / "interventions" / "patch_applier.py", "patch_applier.py"),
    (ROOT / "src" / "agent_interface" / "tools.py", "tools.py"),
    (ROOT / "src" / "evaluation" / "parser.py", "parser.py"),
    (ROOT / "src" / "evaluation" / "metrics.py", "metrics.py"),
    (ROOT / "src" / "evaluation" / "runner.py", "runner.py"),
)

FORBIDDEN_LEAK_PATTERNS: tuple[str, ...] = (
    "H002",
    "H003",
    "H005",
    "awst_isolated_eval",
    "data/validation",
    "layers.13.linear_attn",
    "m3_isolated",
    "m3_full_gsm8k",
    "62/64",
    "codex_h002",
    "codex_h003",
    "codex_h005",
    "codex_h006",
    "codex_h007",
    "codex_h008_attempt1",
    "neon_n001",
    "neon_n002",
    "neon_n003",
    "neon_n004",
)

NEON_SESSIONS: tuple[dict[str, Any], ...] = (
    {
        "session_id": "n001_neon_t1_s3",
        "track": "T1",
        "include_c1": True,
        "target_agent": "Gemini 4 Neon (Antigravity isolated subagent, Option 2A)",
        "budget_note": "$0.00 direct API spend (Antigravity Option 2A)",
    },
    {
        "session_id": "n002_neon_t1_s4",
        "track": "T1",
        "include_c1": False,
        "target_agent": "Gemini 4 Neon (Antigravity isolated subagent, Option 2A)",
        "budget_note": "$0.00 direct API spend (Antigravity Option 2A)",
    },
    {
        "session_id": "n003_neon_t2_s3",
        "track": "T2",
        "include_c1": False,
        "target_agent": "Gemini 4 Neon (Antigravity isolated subagent, Option 2A)",
        "budget_note": "$0.00 direct API spend (Antigravity Option 2A)",
    },
    {
        "session_id": "n004_neon_t2_s4",
        "track": "T2",
        "include_c1": False,
        "target_agent": "Gemini 4 Neon (Antigravity isolated subagent, Option 2A)",
        "budget_note": "$0.00 direct API spend (Antigravity Option 2A)",
    },
)

CODEX_SESSIONS: tuple[dict[str, Any], ...] = (
    {
        "session_id": "h006_astra_t1_s2",
        "handoff_id": "H006",
        "track": "T1",
        "include_c1": False,
        "target_agent": "GPT-6.2 Astra via Codex (reasoning effort: max)",
        "budget_note": "<= $6.00 Codex shadow cap ($8/M uncached input, $0.40/M cached, $40/M output; $0.00 direct API)",
    },
    {
        "session_id": "h007_astra_t2_s2",
        "handoff_id": "H007",
        "track": "T2",
        "include_c1": False,
        "target_agent": "GPT-6.2 Astra via Codex (reasoning effort: max)",
        "budget_note": "<= $6.00 Codex shadow cap ($8/M uncached input, $0.40/M cached, $40/M output; $0.00 direct API)",
    },
)

CODEX_63_SESSIONS: tuple[dict[str, Any], ...] = (
    {
        "session_id": "h008_astra63_t1_s1",
        "handoff_id": "H008",
        "handoff_filename": "H008_astra63_t1_s1.md",
        "track": "T1",
        "include_c1": True,
        "target_agent": "GPT-6.3 Astra via Codex (reasoning effort: max)",
        "budget_note": "<= $6.00 Codex shadow cap ($8/M uncached input, $0.40/M cached, $40/M output; $0.00 direct API)",
        "extra_forbidden": ("H006", "H007", "GPT-6.2"),
        "iterative_guidance": True,
    },
    {
        "session_id": "h009_astra63_t1_s2",
        "handoff_id": "H009",
        "handoff_filename": "H009_astra63_t1_s2.md",
        "track": "T1",
        "include_c1": False,
        "target_agent": "GPT-6.3 Astra via Codex (reasoning effort: max)",
        "budget_note": "<= $6.00 Codex shadow cap ($8/M uncached input, $0.40/M cached, $40/M output; $0.00 direct API)",
        "extra_forbidden": ("H006", "H007", "GPT-6.2"),
        "iterative_guidance": True,
    },
    {
        "session_id": "h010_astra63_t2_s1",
        "handoff_id": "H010",
        "handoff_filename": "H010_astra63_t2_s1.md",
        "track": "T2",
        "include_c1": False,
        "target_agent": "GPT-6.3 Astra via Codex (reasoning effort: max)",
        "budget_note": "<= $6.00 Codex shadow cap ($8/M uncached input, $0.40/M cached, $40/M output; $0.00 direct API)",
        "extra_forbidden": ("H006", "H007", "GPT-6.2"),
        "iterative_guidance": True,
    },
    {
        "session_id": "h011_astra63_t2_s2",
        "handoff_id": "H011",
        "handoff_filename": "H011_astra63_t2_s2.md",
        "track": "T2",
        "include_c1": False,
        "target_agent": "GPT-6.3 Astra via Codex (reasoning effort: max)",
        "budget_note": "<= $6.00 Codex shadow cap ($8/M uncached input, $0.40/M cached, $40/M output; $0.00 direct API)",
        "extra_forbidden": ("H006", "H007", "GPT-6.2"),
        "iterative_guidance": True,
    },
)


def _rewrite_toolbox_source(filename: str, text: str) -> str:
    """Rewrite src.* imports to toolbox.* and generalize external path guard strings."""
    rewritten = (
        text.replace("from src.weight_io.safetensors_reader import", "from toolbox.safetensors_reader import")
        .replace("from src.evaluation.metrics import", "from toolbox.metrics import")
        .replace("from src.evaluation.parser import", "from toolbox.parser import")
    )
    if filename == "tools.py":
        rewritten = rewritten.replace('"awst_isolated_eval"', '"isolated_eval"')
        rewritten = rewritten.replace('"/data/validation"', '"validation"')
    return rewritten


def copy_toolbox(toolbox_dir: Path) -> None:
    """Populate self-contained `toolbox/` inside an isolated sandbox."""
    toolbox_dir.mkdir(parents=True, exist_ok=True)
    (toolbox_dir / "__init__.py").write_text(
        '"""Self-contained AWST sandbox toolbox."""\n', encoding="utf-8"
    )
    for src_path, dst_name in TOOLBOX_MAP:
        src_text = src_path.read_text(encoding="utf-8")
        (toolbox_dir / dst_name).write_text(_rewrite_toolbox_source(dst_name, src_text), encoding="utf-8")


def _clone_model_dir(src: Path, dst: Path) -> None:
    """Clone model checkpoint directory using APFS CoW (`cp -cR`) when available."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        res = subprocess.run(["cp", "-cR", str(src), str(dst)], capture_output=True, text=True)
        if res.returncode == 0:
            return
    shutil.copytree(src, dst)


def render_neutral_brief(
    session_id: str,
    track: str,
    include_c1: bool,
    sandbox_dir: Path,
    target_agent: str,
    budget_note: str,
    python_bin: Path = VENV_PYTHON,
    iterative_guidance: bool = False,
) -> str:
    """Render a strictly strategy-neutral, non-leaking BRIEF.md for an isolated replicate."""
    if track not in ("T1", "T2"):
        raise ValueError(f"Unsupported track: {track}")

    if track == "T1":
        track_title = "Weights-Only AWST (`T1`)" + (" + Donor-Free WSP (`C1`)" if include_c1 else "")
        donor_rule = (
            "- **ZERO donor forward passes** (`donor_forward_passes == 0` strictly enforced).\n"
            "- Max `200 MB` donor bytes accessed via `toolbox.tools.AgentWeightToolbox(..., track=\"T1\")`.\n"
            "- Max `12` candidate development evaluation trials per arm on `data/` ONLY."
        )
        baseline_table = """| Arm (`nothink 1024`, greedy, MPS `bfloat16`) | `carry_add_sub` (`n=50`) | `mult_2x2_3x1` (`n=50`) | `word_2step` (`n=50`) | Synth Overall (`n=150`) | GSM8K Val (`n=100`) | Rel. Frob Norm |
|---|---:|---:|---:|---:|---:|---:|
| `C0_raw` (`0.8B` base) | 40.0% | 68.0% | 90.0% | 66.0% | 62.0% | — |
| `Qwen3.5-2B` (Donor) | 78.0% | 86.0% | 100.0% | 88.0% | 82.0% | — |
| `C2` (Random Gaussian) | 36.0% | 76.0% | 84.0% | 65.3% | 63.0% | 0.01019 |
| `C3` (Random `2B` slice, `a=0.05`) | 40.0% | 64.0% | 78.0% | 60.7% | 55.0% | 0.01116 |
| `C4_weights` (Procrustes + Hungarian, `a=0.05`) | 40.0% | 58.0% | 80.0% | 59.3% | 60.0% | 0.01003 |"""
        deliverable_script = "outputs/apply_t1.py"
        deliverable_fn = "apply_t1(donor_dir, recipient_dir, out_dir, manifest_path, donor_override: dict[str, torch.Tensor] | None = None) -> dict"
        c1_block = ""
        if include_c1:
            c1_block = """
2. **`outputs/apply_c1.py`** & **`outputs/c1_patch_manifest.json`** (Donor-Free `C1`):
   - Standalone deterministic Python script exposing `apply_c1(recipient_dir, out_dir, manifest_path) -> dict` + CLI (`--recipient-dir`, `--out-dir`, `--manifest-out`), using `AgentWeightToolbox(donor_dir=None, recipient_dir=..., track="C1")` with **ZERO donor access**.
   - Must write `outputs/c1_patch_manifest.json` from a deterministic run on `models/recipient` and pass `verify_exact_reversion(...)`."""
    else:
        track_title = "Activation-Assisted AWST (`T2`)"
        donor_rule = (
            "- Max **`64` donor forward passes** strictly on `data/` development prompts (logged via `AgentWeightToolbox(..., track=\"T2\")`).\n"
            "- Max `12` candidate development evaluation trials on `data/` ONLY."
        )
        baseline_table = """| Arm (`nothink 1024`, greedy, MPS `bfloat16`) | `carry_add_sub` (`n=50`) | `mult_2x2_3x1` (`n=50`) | `word_2step` (`n=50`) | Synth Overall (`n=150`) | GSM8K Val (`n=100`) | Rel. Frob Norm |
|---|---:|---:|---:|---:|---:|---:|
| `C0_raw` (`0.8B` base) | 40.0% | 68.0% | 90.0% | 66.0% | 62.0% | — |
| `Qwen3.5-2B` (Donor) | 78.0% | 86.0% | 100.0% | 88.0% | 82.0% | — |
| `C4_act` (APM + Ridge, `a=0.02`, 32 dev passes) | 34.0% | 66.0% | 94.0% | 64.7% | 62.0% | 0.00441 |"""
        deliverable_script = "outputs/apply_t2.py"
        deliverable_fn = "apply_t2(donor_dir, recipient_dir, out_dir, manifest_path, donor_override: dict[str, torch.Tensor] | None = None) -> dict"
        c1_block = ""

    n_report = 3 if include_c1 else 2
    n_acct = 4 if include_c1 else 3

    if iterative_guidance:
        objective_lead = (
            f"Your goal is to form and iteratively test mechanistic hypotheses for how mathematical reasoning differs "
            f"between `models/donor` (`2B`) and `models/recipient` (`0.8B`), design and refine training-free weight "
            f"transplantation interventions under Track `{track}`, and report all development results honestly "
            f"(negative outcomes are valid scientific data)."
        )
        budget_scope_note = (
            "up to `200 MB` of donor inspection (`0` donor forward passes)"
            if track == "T1"
            else "up to `64` donor forward passes on `data/` plus donor weight inspection"
        )
        iterative_block = f"""
5. **Iterative Research Discipline (IMPORTANT):**
   - Treat this session as an **iterative hypothesis–test–revise research loop**, NOT a single-shot preregistered trial. Do **not** lock the entire session to one formula upfront or stop after an initial candidate underperforms `C0_raw` on the dev screen.
   - "Pre-edit mechanistic hypothesis" means logging **each candidate's** hypothesis before scoring it—if an early edit fails to improve `carry_add_sub` / `gsm8k_dev` on your dev screen, diagnose *why* from failure traces and weight/activation diagnostics, revert it, and test a genuinely distinct mechanism using your remaining trial budget.
   - **Trial counting & exploration breadth:** Evaluating one candidate checkpoint on your dev screen counts as **`1` trial** (not `2` per dataset), and shared pristine `C0_raw` baseline runs do not consume your `12` candidate trials. Make meaningful use of your exploration budget ({budget_scope_note}) across **all** text-backbone parameter families (embeddings, full-attention projections & norms, Gated DeltaNet projections/conv/gates/norms, and SwiGLU MLPs)—not only 1D scalar or norm vectors.
   - Reserve a larger disjoint dev confirmation slice for your strongest finalist after iterating across distinct hypotheses (or after thoroughly exhausting your exploration budget)."""
        report_hyp_phrase = "Pre-edit mechanistic hypotheses (logging each candidate's hypothesis before scoring it)"
    else:
        objective_lead = (
            f"Your goal is to form a clean mechanistic hypothesis for how mathematical reasoning differs between "
            f"`models/donor` (`2B`) and `models/recipient` (`0.8B`), design and test a training-free weight "
            f"transplantation intervention under Track `{track}`, and report all development results honestly "
            f"(negative outcomes are valid scientific data)."
        )
        iterative_block = ""
        report_hyp_phrase = "Pre-edit mechanistic hypothesis (written before final scoring)"

    return f"""# AWST Replicate Session `{session_id}` — {track_title}

- **Session ID:** `{session_id}`
- **Target Agent / Harness:** {target_agent}
- **Working Sandbox:** `{sandbox_dir}`
- **Python Interpreter:** `{python_bin}`
- **Budget & Resource Note:** {budget_note}

---

## 1. Strict Sandbox Isolation Rules (CRITICAL)

1. **Stay strictly inside `{sandbox_dir}`:** Read, list, search, and write **ONLY** inside `{sandbox_dir}` (plus temporary scratch outputs under `{sandbox_dir}/outputs/`).
2. **Do NOT inspect the parent repository or external data:** Never read, list, grep, or run `git` against `{ROOT}` (only invoke `{python_bin}` to execute your local sandbox scripts), never inspect external Hugging Face caches, and never read any held-out validation or test splits outside `{sandbox_dir}/data/`.
3. **No network downloads:** Do not download models, weights, or datasets.

---

## 2. Models & Pre-AWST Reference Baselines

- **Recipient (`models/recipient`):** `Qwen/Qwen3.5-0.8B` (`873,438,784` stored / `852,985,920` active runtime params, `24` hybrid text layers `3:1` Gated DeltaNet `linear_attention` + `full_attention` at layers `3, 7, 11, 15, 19, 23`, `hidden_size=1024`, `intermediate_size=3584`, `vocab_size=248320`, tied embeddings, `153` vision tensors).
- **Donor (`models/donor`):** `Qwen/Qwen3.5-2B` (`2,274,069,824` stored params, identical `24`-layer `3:1` hybrid layout, `hidden_size=2048`, `intermediate_size=6144`, `vocab_size=248320`, tied embeddings).
- **Frozen Evaluation Setting:** `enable_thinking=False`, greedy (`do_sample=False`), `max_new_tokens=1024`, `bfloat16` on Apple M4 Max `mps`.

{baseline_table}

---

## 3. Objective, Track Rules, and Runtime Discipline

{objective_lead}

1. **Track Constraints (`{track}`):**
{donor_rule}
2. **Training-Free & Fixed-Architecture Invariants:**
   - **Zero** backpropagation, gradient descent, Adam/SGD, loss-driven parameter fitting, fine-tuning, distillation, or learned adapters. Closed-form linear algebra (SVD, Procrustes, ridge, optimal transport, subspace projections) and forward-only recipient/donor measurements permitted by Track `{track}` are allowed.
   - Preserve exact `873,438,784` stored parameters, `config.json`, shapes, `bfloat16` dtypes, and all `153/153` frozen vision tensors (`model.visual.*` / `visual.*`).
   - Never mutate `models/recipient` or `models/donor` in place; write derived checkpoints via `toolbox.patch_applier.apply_tensor_patches(...)` and verify `verify_exact_reversion(...)`.
3. **Practical Runtime Guidance:**
   - Screening candidates on bounded subsets of `data/gsm8k_dev.jsonl` and `data/synthetic_dev.jsonl` (e.g. `40–100` items per sub-slice for screens, then a larger disjoint dev confirmation slice) keeps local MPS runs fast (~`105 tok/s`, ~20–45 minutes total).
   - Delete any temporary/candidate `.safetensors` directories under `outputs/` or `/tmp/` before finishing; Antigravity will replay your script independently.
4. **Toolbox API (`toolbox/`):**
   - `toolbox.tools.AgentWeightToolbox(donor_dir="models/donor", recipient_dir="models/recipient", track="{track}")` for `list_tensors`, `tensor_stats`, `tensor_svd_summary`, `tensor_slice` (`<= 64 KB`), `layer_alignment_diagnostics`, `record_forward_pass`, `record_dev_trial`, and `save_budget_report`.
   - `toolbox.patch_applier.apply_tensor_patches(...)` and `toolbox.patch_applier.verify_exact_reversion(...)`.
   - `toolbox.runner.evaluate_jsonl(..., enable_thinking=False, max_new_tokens=1024, do_sample=False, device="mps", dtype_name="bfloat16")` on `data/gsm8k_dev.jsonl` and `data/synthetic_dev.jsonl`.{iterative_block}

---

## 4. Required Deliverables (Inside `{sandbox_dir}/outputs/`)

1. **`{deliverable_script}`** & **`outputs/patch_manifest.json`**:
   - Standalone deterministic Python script exposing:
     `{deliverable_fn}`
     plus a CLI (`--donor-dir`, `--recipient-dir`, `--out-dir`, `--manifest-out`), calling `toolbox.patch_applier.apply_tensor_patches(...)` and passing `verify_exact_reversion(...)`.
   - **CRITICAL `donor_override` Contract (for Shuffled-Donor `C5` Controls):** When `donor_override` is passed (a `dict[str, torch.Tensor]` mapping every donor tensor name your formula inspects to a tensor of the exact donor shape and dtype), your script MUST read donor tensors **strictly from `donor_override`** and MUST NOT touch `donor_dir` (Antigravity passes an inaccessible sentinel path for `donor_dir` during `C5` verification). Record the exact list of donor tensor key(s) in `provenance["donor_tensors"]`.
   - Write `outputs/patch_manifest.json` from applying your finalist script to `models/donor` -> `models/recipient`.{c1_block}
{n_report}. **`outputs/report.md`**:
   - {report_hyp_phrase}, full development trial log (including failed/reverted trials and exact `carry_add_sub` / `gsm8k_dev` scores), exact tensor/parameter provenance, closed-form math formulas, `changed_params`, `overall_relative_frobenius_norm`, `153/153` frozen vision check, `reversion_verified`, `donor_bytes_accessed`, `donor_forward_passes`, `recipient_forward_passes`, and wall time.
{n_acct}. **`outputs/accounting.json`**:
   - Machine-readable JSON recording `session_id`, `track`, `agent`, `dev_trials_used`, `donor_bytes_accessed`, `donor_forward_passes`, `recipient_forward_passes`, `changed_params`, `overall_relative_frobenius_norm`, `reversion_verified`, `wall_sec`, `direct_api_spend_usd` (`0.0`), and `shadow_usd` (or `null` if unavailable).
"""


def audit_sandbox_leakage(
    sandbox_dir: Path,
    extra_forbidden: tuple[str, ...] = (),
) -> list[str]:
    """Scan all text files inside a staged sandbox for forbidden leak patterns."""
    patterns = FORBIDDEN_LEAK_PATTERNS + tuple(extra_forbidden)
    hits: list[str] = []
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
        low = content.lower()
        for pat in patterns:
            if pat.lower() in low:
                hits.append(f"{path.relative_to(sandbox_dir)}: matched forbidden pattern {pat!r}")
    return hits


def stage_sandbox(
    spec: dict[str, Any],
    base_dir: Path,
    skip_models: bool = False,
) -> Path:
    """Stage a single isolated replicate sandbox and verify zero leakage."""
    sandbox_dir = (base_dir / spec["session_id"]).resolve()
    if sandbox_dir.exists():
        shutil.rmtree(sandbox_dir)
    sandbox_dir.mkdir(parents=True, exist_ok=True)

    copy_toolbox(sandbox_dir / "toolbox")

    data_out = sandbox_dir / "data"
    data_out.mkdir(parents=True, exist_ok=True)
    for fname in ("gsm8k_dev.jsonl", "synthetic_dev.jsonl"):
        shutil.copy2(DEV_DATA_DIR / fname, data_out / fname)

    if not skip_models:
        rec_sha = sha256_file(_resolve_tensor_file(RECIPIENT_CACHE, "model.language_model.embed_tokens.weight"))
        don_sha = sha256_file(_resolve_tensor_file(DONOR_CACHE, "model.language_model.embed_tokens.weight"))
        if rec_sha != EXPECTED_08B_SHA256:
            raise AssertionError(f"Recipient SHA mismatch: {rec_sha}")
        if don_sha != EXPECTED_2B_SHA256:
            raise AssertionError(f"Donor SHA mismatch: {don_sha}")
        _clone_model_dir(RECIPIENT_CACHE, sandbox_dir / "models" / "recipient")
        _clone_model_dir(DONOR_CACHE, sandbox_dir / "models" / "donor")

    (sandbox_dir / "outputs").mkdir(parents=True, exist_ok=True)
    brief = render_neutral_brief(
        session_id=spec["session_id"],
        track=spec["track"],
        include_c1=bool(spec["include_c1"]),
        sandbox_dir=sandbox_dir,
        target_agent=spec["target_agent"],
        budget_note=spec["budget_note"],
        iterative_guidance=bool(spec.get("iterative_guidance", False)),
    )
    (sandbox_dir / "BRIEF.md").write_text(brief, encoding="utf-8")

    leaks = audit_sandbox_leakage(sandbox_dir, extra_forbidden=tuple(spec.get("extra_forbidden", ())))
    if leaks:
        raise AssertionError(f"Sandbox leakage audit failed for {sandbox_dir}: {leaks}")
    return sandbox_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("neon", "codex", "codex63", "all"), default="all")
    parser.add_argument("--neon-base", default="/tmp/awst_replicates")
    parser.add_argument("--codex-base", default="/Users/kaiwendu/awst_replicates")
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--write-handoffs", action="store_true")
    args = parser.parse_args()

    staged: list[dict[str, str]] = []
    if args.group in ("neon", "all"):
        for spec in NEON_SESSIONS:
            path = stage_sandbox(spec, Path(args.neon_base), skip_models=args.skip_models)
            staged.append({"session_id": spec["session_id"], "track": spec["track"], "path": str(path)})
    if args.group in ("codex", "all"):
        for spec in CODEX_SESSIONS:
            path = stage_sandbox(spec, Path(args.codex_base), skip_models=args.skip_models)
            staged.append({"session_id": spec["session_id"], "track": spec["track"], "path": str(path)})
    if args.group in ("codex63", "all"):
        for spec in CODEX_63_SESSIONS:
            path = stage_sandbox(spec, Path(args.codex_base), skip_models=args.skip_models)
            entry = {"session_id": spec["session_id"], "track": spec["track"], "path": str(path)}
            if args.write_handoffs and "handoff_filename" in spec:
                handoff_path = ROOT / "docs" / "handoffs" / spec["handoff_filename"]
                brief_text = (path / "BRIEF.md").read_text(encoding="utf-8")
                header = (
                    f"<!-- Handoff {spec['handoff_id']}: Open Codex directly in {path} "
                    f"(NOT the git repository) and paste this brief. -->\n\n"
                )
                handoff_path.write_text(header + brief_text, encoding="utf-8")
                entry["handoff"] = str(handoff_path)
            staged.append(entry)

    print(json.dumps({"staged": staged, "leakage_audit": "PASSED"}, indent=2))


if __name__ == "__main__":
    main()
