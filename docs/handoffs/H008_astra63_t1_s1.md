<!-- Handoff H008: Open Codex directly in /Users/kaiwendu/awst_replicates/h008_astra63_t1_s1 (NOT the git repository) and paste this brief. -->

# AWST Replicate Session `h008_astra63_t1_s1` — Weights-Only AWST (`T1`) + Donor-Free WSP (`C1`)

- **Session ID:** `h008_astra63_t1_s1`
- **Target Agent / Harness:** GPT-6.3 Astra via Codex (reasoning effort: max)
- **Working Sandbox:** `/Users/kaiwendu/awst_replicates/h008_astra63_t1_s1`
- **Python Interpreter:** `/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python`
- **Budget & Resource Note:** <= $6.00 Codex shadow cap ($8/M uncached input, $0.40/M cached, $40/M output; $0.00 direct API)

---

## 1. Strict Sandbox Isolation Rules (CRITICAL)

1. **Stay strictly inside `/Users/kaiwendu/awst_replicates/h008_astra63_t1_s1`:** Read, list, search, and write **ONLY** inside `/Users/kaiwendu/awst_replicates/h008_astra63_t1_s1` (plus temporary scratch outputs under `/Users/kaiwendu/awst_replicates/h008_astra63_t1_s1/outputs/`).
2. **Do NOT inspect the parent repository or external data:** Never read, list, grep, or run `git` against `/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation` (only invoke `/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python` to execute your local sandbox scripts), never inspect external Hugging Face caches, and never read any held-out validation or test splits outside `/Users/kaiwendu/awst_replicates/h008_astra63_t1_s1/data/`.
3. **No network downloads:** Do not download models, weights, or datasets.

---

## 2. Models & Pre-AWST Reference Baselines

- **Recipient (`models/recipient`):** `Qwen/Qwen3.5-0.8B` (`873,438,784` stored / `852,985,920` active runtime params, `24` hybrid text layers `3:1` Gated DeltaNet `linear_attention` + `full_attention` at layers `3, 7, 11, 15, 19, 23`, `hidden_size=1024`, `intermediate_size=3584`, `vocab_size=248320`, tied embeddings, `153` vision tensors).
- **Donor (`models/donor`):** `Qwen/Qwen3.5-2B` (`2,274,069,824` stored params, identical `24`-layer `3:1` hybrid layout, `hidden_size=2048`, `intermediate_size=6144`, `vocab_size=248320`, tied embeddings).
- **Frozen Evaluation Setting:** `enable_thinking=False`, greedy (`do_sample=False`), `max_new_tokens=1024`, `bfloat16` on Apple M4 Max `mps`.

| Arm (`nothink 1024`, greedy, MPS `bfloat16`) | `carry_add_sub` (`n=50`) | `mult_2x2_3x1` (`n=50`) | `word_2step` (`n=50`) | Synth Overall (`n=150`) | GSM8K Val (`n=100`) | Rel. Frob Norm |
|---|---:|---:|---:|---:|---:|---:|
| `C0_raw` (`0.8B` base) | 40.0% | 68.0% | 90.0% | 66.0% | 62.0% | — |
| `Qwen3.5-2B` (Donor) | 78.0% | 86.0% | 100.0% | 88.0% | 82.0% | — |
| `C2` (Random Gaussian) | 36.0% | 76.0% | 84.0% | 65.3% | 63.0% | 0.01019 |
| `C3` (Random `2B` slice, `a=0.05`) | 40.0% | 64.0% | 78.0% | 60.7% | 55.0% | 0.01116 |
| `C4_weights` (Procrustes + Hungarian, `a=0.05`) | 40.0% | 58.0% | 80.0% | 59.3% | 60.0% | 0.01003 |

---

## 3. Objective, Track Rules, and Runtime Discipline

Your goal is to form and iteratively test mechanistic hypotheses for how mathematical reasoning differs between `models/donor` (`2B`) and `models/recipient` (`0.8B`), design and refine training-free weight transplantation interventions under Track `T1`, and report all development results honestly (negative outcomes are valid scientific data).

1. **Track Constraints (`T1`):**
- **ZERO donor forward passes** (`donor_forward_passes == 0` strictly enforced).
- Max `200 MB` donor bytes accessed via `toolbox.tools.AgentWeightToolbox(..., track="T1")`.
- Max `12` candidate development evaluation trials per arm on `data/` ONLY.
2. **Training-Free & Fixed-Architecture Invariants:**
   - **Zero** backpropagation, gradient descent, Adam/SGD, loss-driven parameter fitting, fine-tuning, distillation, or learned adapters. Closed-form linear algebra (SVD, Procrustes, ridge, optimal transport, subspace projections) and forward-only recipient/donor measurements permitted by Track `T1` are allowed.
   - Preserve exact `873,438,784` stored parameters, `config.json`, shapes, `bfloat16` dtypes, and all `153/153` frozen vision tensors (`model.visual.*` / `visual.*`).
   - Never mutate `models/recipient` or `models/donor` in place; write derived checkpoints via `toolbox.patch_applier.apply_tensor_patches(...)` and verify `verify_exact_reversion(...)`.
3. **Practical Runtime Guidance:**
   - Screening candidates on bounded subsets of `data/gsm8k_dev.jsonl` and `data/synthetic_dev.jsonl` (e.g. `40–100` items per sub-slice for screens, then a larger disjoint dev confirmation slice) keeps local MPS runs fast (~`105 tok/s`, ~20–45 minutes total).
   - Delete any temporary/candidate `.safetensors` directories under `outputs/` or `/tmp/` before finishing; Antigravity will replay your script independently.
4. **Toolbox API (`toolbox/`):**
   - `toolbox.tools.AgentWeightToolbox(donor_dir="models/donor", recipient_dir="models/recipient", track="T1")` for `list_tensors`, `tensor_stats`, `tensor_svd_summary`, `tensor_slice` (`<= 64 KB`), `layer_alignment_diagnostics`, `record_forward_pass`, `record_dev_trial`, and `save_budget_report`.
   - `toolbox.patch_applier.apply_tensor_patches(...)` and `toolbox.patch_applier.verify_exact_reversion(...)`.
   - `toolbox.runner.evaluate_jsonl(..., enable_thinking=False, max_new_tokens=1024, do_sample=False, device="mps", dtype_name="bfloat16")` on `data/gsm8k_dev.jsonl` and `data/synthetic_dev.jsonl`.
5. **Iterative Research Discipline (IMPORTANT):**
   - Treat this session as an **iterative hypothesis–test–revise research loop**, NOT a single-shot preregistered trial. Do **not** lock the entire session to one formula upfront or stop after an initial candidate underperforms `C0_raw` on the dev screen.
   - "Pre-edit mechanistic hypothesis" means logging **each candidate's** hypothesis before scoring it—if an early edit fails to improve `carry_add_sub` / `gsm8k_dev` on your dev screen, diagnose *why* from failure traces and weight/activation diagnostics, revert it, and test a genuinely distinct mechanism using your remaining trial budget.
   - **Trial counting & exploration breadth:** Evaluating one candidate checkpoint on your dev screen counts as **`1` trial** (not `2` per dataset), and shared pristine `C0_raw` baseline runs do not consume your `12` candidate trials. Make meaningful use of your exploration budget (up to `200 MB` of donor inspection (`0` donor forward passes)) across **all** text-backbone parameter families (embeddings, full-attention projections & norms, Gated DeltaNet projections/conv/gates/norms, and SwiGLU MLPs)—not only 1D scalar or norm vectors.
   - Reserve a larger disjoint dev confirmation slice for your strongest finalist after iterating across distinct hypotheses (or after thoroughly exhausting your exploration budget).

---

## 4. Required Deliverables (Inside `/Users/kaiwendu/awst_replicates/h008_astra63_t1_s1/outputs/`)

1. **`outputs/apply_t1.py`** & **`outputs/patch_manifest.json`**:
   - Standalone deterministic Python script exposing:
     `apply_t1(donor_dir, recipient_dir, out_dir, manifest_path, donor_override: dict[str, torch.Tensor] | None = None) -> dict`
     plus a CLI (`--donor-dir`, `--recipient-dir`, `--out-dir`, `--manifest-out`), calling `toolbox.patch_applier.apply_tensor_patches(...)` and passing `verify_exact_reversion(...)`.
   - **CRITICAL `donor_override` Contract (for Shuffled-Donor `C5` Controls):** When `donor_override` is passed (a `dict[str, torch.Tensor]` mapping every donor tensor name your formula inspects to a tensor of the exact donor shape and dtype), your script MUST read donor tensors **strictly from `donor_override`** and MUST NOT touch `donor_dir` (Antigravity passes an inaccessible sentinel path for `donor_dir` during `C5` verification). Record the exact list of donor tensor key(s) in `provenance["donor_tensors"]`.
   - Write `outputs/patch_manifest.json` from applying your finalist script to `models/donor` -> `models/recipient`.
2. **`outputs/apply_c1.py`** & **`outputs/c1_patch_manifest.json`** (Donor-Free `C1`):
   - Standalone deterministic Python script exposing `apply_c1(recipient_dir, out_dir, manifest_path) -> dict` + CLI (`--recipient-dir`, `--out-dir`, `--manifest-out`), using `AgentWeightToolbox(donor_dir=None, recipient_dir=..., track="C1")` with **ZERO donor access**.
   - Must write `outputs/c1_patch_manifest.json` from a deterministic run on `models/recipient` and pass `verify_exact_reversion(...)`.
3. **`outputs/report.md`**:
   - Pre-edit mechanistic hypotheses (logging each candidate's hypothesis before scoring it), full development trial log (including failed/reverted trials and exact `carry_add_sub` / `gsm8k_dev` scores), exact tensor/parameter provenance, closed-form math formulas, `changed_params`, `overall_relative_frobenius_norm`, `153/153` frozen vision check, `reversion_verified`, `donor_bytes_accessed`, `donor_forward_passes`, `recipient_forward_passes`, and wall time.
4. **`outputs/accounting.json`**:
   - Machine-readable JSON recording `session_id`, `track`, `agent`, `dev_trials_used`, `donor_bytes_accessed`, `donor_forward_passes`, `recipient_forward_passes`, `changed_params`, `overall_relative_frobenius_norm`, `reversion_verified`, `wall_sec`, `direct_api_spend_usd` (`0.0`), and `shadow_usd` (or `null` if unavailable).
