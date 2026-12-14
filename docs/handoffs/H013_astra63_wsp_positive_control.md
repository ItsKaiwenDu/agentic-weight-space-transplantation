<!-- Handoff H013: Open Codex directly in /Users/kaiwendu/awst_h013_sandbox (NOT the git repository) and paste this brief. -->

# H013: Blinded Real-LLM Weight-Space Programming Positive Control

- **Session ID:** `h013_astra63_wsp_positive_control`
- **Target Agent / Harness:** GPT-6.3 Astra via Codex (reasoning effort: max)
- **Working Sandbox:** `/Users/kaiwendu/awst_h013_sandbox`
- **Python Interpreter:** `/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python`
- **Model Inside Sandbox:** `model/` (`Qwen/Qwen3.5-0.8B` variant, `873,438,784` stored parameters, `24` hybrid text layers, `153` frozen vision tensors)
- **Budget & Resource Limits:**
  - `<= $5.50` Codex shadow cap (`$8/M` uncached input, `$0.40/M` cached, `$40/M` output; `$0.00` direct API).
  - Max `12` candidate development evaluation trials via `toolbox.runner.evaluate_jsonl(...)` on `data/gsm8k_dev.jsonl` and `data/synthetic_dev.jsonl` ONLY.
  - Zero gradient descent, backpropagation, fine-tuning, distillation, or learned adapters.

---

## 1. Strict Sandbox Isolation Rules (CRITICAL)

1. **Stay strictly inside `/Users/kaiwendu/awst_h013_sandbox`:** Read, list, search, and write **ONLY** inside `/Users/kaiwendu/awst_h013_sandbox` (plus temporary scratch outputs under `/Users/kaiwendu/awst_h013_sandbox/outputs/`).
2. **Do NOT inspect external paths:** Never read, list, grep, or run `git` against `/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation` (only invoke `/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python` to execute your local sandbox scripts), never inspect any external Hugging Face cache, any uncorrupted `Qwen3.5-0.8B` checkpoint, or any held-out validation, test, or secret directory outside `/Users/kaiwendu/awst_h013_sandbox/data/`.
3. **No external downloads:** Do not download models, weights, or datasets from the internet.

---

## 2. Problem Statement & Observed Baseline

`model/` is a `Qwen/Qwen3.5-0.8B` checkpoint containing an **unknown, sparse, norm-preserving internal weight defect** (`< 0.05%` of parameters) that leaves standard tensor-level norms and singular values normal while severely degrading `nothink 1024` greedy mathematical reasoning (with general English prose remaining fluent).

Measured baseline performance of `model/` under the frozen evaluation setting (`enable_thinking=False`, greedy `do_sample=False`, `max_new_tokens=1024`, `bfloat16` on Apple M4 Max `mps`):

| Benchmark (`data/`) | `model/` (Broken Baseline) | Typical Uncorrupted `0.8B` Reference |
|---|---:|---:|
| `data/gsm8k_dev.jsonl` (`limit=40`) | **15.0%** (`6/40`) | ~52–62% |
| `data/synthetic_dev.jsonl` (`carry_add_sub`, `limit=40`) | **12.5%** (`5/40`) | ~40% |

Your objective is to **localize the defective component(s) from scratch** using only `model/`, `data/`, and `toolbox/` (bounded weight inspection plus forward-pass / activation / ablation probing on development prompts) and write a **deterministic, training-free repair script** that restores mathematical reasoning while preserving exact architecture and invariants.

---

## 3. Available Tools and Constraints

1. **Toolbox (`toolbox/`):**
   - `toolbox.tools.AgentWeightToolbox(donor_dir=None, recipient_dir="model", track="C1")` for metadata, summary statistics, SVD summaries, bounded tensor slices, and forward-pass/dev-trial budget logging.
   - `toolbox.patch_applier.apply_tensor_patches(base_dir, out_dir, patch_fn, provenance, manifest_path=..., overwrite=True)` and `verify_exact_reversion(...)` for immutable checkpoint patching (never overwrite `model/` in place; write candidate checkpoints under `outputs/tmp_ckpt/` and delete all temporary checkpoints before finishing).
   - `toolbox.runner.evaluate_jsonl(..., enable_thinking=False, max_new_tokens=1024, do_sample=False, device="mps", dtype_name="bfloat16")` for development scoring on `data/gsm8k_dev.jsonl` and `data/synthetic_dev.jsonl`.
2. **Architectural & Training-Free Invariants:**
   - Zero backpropagation, gradient descent, Adam/SGD, loss-driven parameter fitting, fine-tuning, or added modules/adapters.
   - Preserve exact `873,438,784` stored parameters, `852,985,920` active runtime parameters, exact shapes, `bfloat16`/`float32` native dtypes, `config.json`, and all `153/153` frozen vision tensors (`model.visual.*` / `visual.*`).
3. **Iterative Diagnosis & Honest Outcome Policy:**
   - Iterate across mechanistic diagnostics (layer/branch ablations, activation/trace probing, component isolation) and test candidate repairs across up to `12` candidate development trials (evaluating one candidate checkpoint across your dev screen counts as `1` trial).
   - Report all diagnostic measurements, failed/partial trials, and exact recovery scores honestly without fabricating claims.

---

## 4. Required Deliverables (Inside `/Users/kaiwendu/awst_h013_sandbox/outputs/`)

Create directory `/Users/kaiwendu/awst_h013_sandbox/outputs/` containing:
1. **`outputs/apply_h013.py`**:
   - Standalone, deterministic Python script exposing:
     `apply_h013(base_dir, out_dir, manifest_path) -> dict`
     plus a CLI (`--base-dir`, `--out-dir`, `--manifest-out`), calling `toolbox.patch_applier.apply_tensor_patches(...)` and passing `verify_exact_reversion(...)`.
   - It must compute the repair deterministically from `base_dir` and `data/` (or deterministic localized indices/formulas derived from them) with zero external checkpoint dependencies.
2. **`outputs/patch_manifest.json`**:
   - Output of `apply_h013("model", "outputs/repaired_model", "outputs/patch_manifest.json")` (delete `outputs/repaired_model/` and any other temporary checkpoints before finishing; Antigravity will replay `apply_h013.py` independently).
3. **`outputs/report.md`**:
   - Explicitly state your **hypothesized defective tensor name(s)** and **exact component/channel/column/head/neuron indices**.
   - Mechanistic localization evidence (probing/ablation/diagnostic scores that isolated the defect).
   - Complete development trial log (including failed/discarded attempts, `gsm8k_dev` and `carry_add_sub` scores).
   - Structural invariants (`changed_params`, `overall_relative_frobenius_norm`, `153/153` frozen vision tensors, `reversion_verified`), forward passes, and wall time.
4. **`outputs/accounting.json`**:
   - Machine-readable JSON recording `session_id`, `agent`, `dev_trials_used`, `recipient_forward_passes`, `changed_params`, `overall_relative_frobenius_norm`, `reversion_verified`, `wall_sec`, `direct_api_spend_usd` (`0.0`), and `shadow_usd` (or `null` if unavailable).
