<!-- Handoff H017: Open Codex directly in /Users/kaiwendu/awst_stage2/h017_astra63_9b_2b_t1 (NOT the git repository) and paste this brief. -->

# AWST Stage 2 Session `h017_astra63_9b_2b_t1` — Stage 2B (`Qwen3.5-9B` -> `Qwen3.5-2B`) — Weights-Only AWST (`T1`) + Donor-Free WSP (`C1`)

- **Session ID:** `h017_astra63_9b_2b_t1`
- **Transfer Pair:** `9b_to_2b` (Stage 2B (`Qwen3.5-9B` -> `Qwen3.5-2B`))
- **Track:** `T1` (+ `C1`)
- **Target Agent / Harness:** GPT-6.3 Astra via Codex (reasoning effort: max)
- **Working Sandbox:** `/Users/kaiwendu/awst_stage2/h017_astra63_9b_2b_t1`
- **Python Interpreter:** `/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python`
- **Budget & Resource Note:** <= $6.00 Codex shadow cap ($8/M uncached input, $0.40/M cached, $40/M output; $0.00 direct API)

---

## 1. Strict Sandbox Isolation Rules (CRITICAL)

1. **Stay strictly inside your assigned working sandbox directory listed above:** Read, list, search, and write **ONLY** inside that sandbox directory (plus temporary scratch outputs under `outputs/`).
2. **Do NOT inspect the parent repository or external data:** Never read, list, grep, or run `git` against `/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation` (only invoke `/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python` to execute your local sandbox scripts), never inspect external Hugging Face caches, and never read any held-out splits outside `data/`.
3. **No network downloads:** Do not download models, weights, or datasets.

---

## 2. Models, Architecture Specification & Development Data

- **Donor (`models/donor_9b`):** `Qwen/Qwen3.5-9B` (pinned revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, `4` safetensors shards + `model.safetensors.index.json`, `775` tensors, `9,653,104,368` stored / `9,409,813,744` active runtime params, `32` hybrid text layers `3:1` Gated DeltaNet `linear_attention` + `full_attention` at layers `3, 7, 11, 15, 19, 23, 27, 31`, `hidden_size=4096`, `intermediate_size=12288`, `num_attention_heads=16`, `num_key_value_heads=4`, `head_dim=256`, `linear_num_key_heads=16`, `linear_num_value_heads=32`, `linear_key_head_dim=128`, `linear_value_head_dim=128`, `vocab_size=248320`, **untied embeddings** `tie_word_embeddings=False` with separate `embed_tokens.weight` and `lm_head.weight`).
- **Recipient (`models/recipient`):** `Qwen/Qwen3.5-2B` (`2,274,069,824` stored / `2,213,241,664` active runtime params, `632` tensors in `1` shard, `24` hybrid text layers `3:1` Gated DeltaNet `linear_attention` + `full_attention` at layers `3, 7, 11, 15, 19, 23`, `hidden_size=2048`, `intermediate_size=6144`, `num_attention_heads=8`, `num_key_value_heads=2`, `head_dim=256`, `linear_num_key_heads=16`, `linear_num_value_heads=16`, `linear_key_head_dim=128`, `linear_value_head_dim=128`, `vocab_size=248320`, **tied embeddings** `tie_word_embeddings=True`, **`297` frozen vision tensors** under `model.visual.*` / `visual.*`).
- **Cross-Scale Structural Differences (`9B` -> `2B`):**
  - Depth: `32` donor layers (`8` hybrid `3:1` blocks) vs `24` recipient layers (`6` hybrid `3:1` blocks).
  - Width: `hidden_size` `4096` -> `2048`, `intermediate_size` `12288` -> `6144`.
  - Heads: `full_attention` `16Q/4KV` -> `8Q/2KV`; `linear_attention` `16K/32V` -> `16K/16V`.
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

Your goal is to form and iteratively test mechanistic hypotheses for how mathematical reasoning differs between `models/donor_9b` (`9B`) and `models/recipient` (`2B`), design and refine training-free weight transplantation interventions under Track `T1`, and report all development results honestly (negative outcomes are valid scientific data).

1. **Track & Budget Constraints (`T1`):**
- **ZERO donor forward passes** (`donor_forward_passes == 0` strictly enforced).
- Max **`200 MB`** (`<= 200,000,000` bytes) donor weight bytes accessed via `toolbox.tools.AgentWeightToolbox(donor_dir="models/donor_9b", recipient_dir="models/recipient", track="T1")`.
- Max **`12`** candidate development evaluation trials per arm on `data/` ONLY.
- **`0` gradient steps** (strictly training-free).
2. **Training-Free & Fixed-Architecture Invariants:**
   - **Zero** backpropagation, gradient descent, Adam/SGD, loss-driven parameter fitting, fine-tuning, distillation, or learned adapters (`0` gradient steps). Closed-form linear algebra (SVD, Procrustes, ridge, optimal transport, subspace projections) and forward-only measurements permitted by Track `T1` are allowed.
   - Preserve exact `2,274,069,824` stored parameters, `config.json`, tensor shapes, `bfloat16` dtypes, and all **`297/297` frozen vision tensors** (`model.visual.*` / `visual.*`).
   - Never mutate `models/recipient` or `models/donor_9b` in place; write derived checkpoints via `toolbox.patch_applier.apply_tensor_patches(...)` and verify exact `float64` delta reversion via `toolbox.patch_applier.verify_exact_reversion(...)`.
3. **Practical Runtime & Multi-Shard Memory Guidance:**
   - `models/donor_9b` spans `4` safetensors shards (~`18 GB` total) indexed by `model.safetensors.index.json`; use `toolbox.tools.AgentWeightToolbox` (header-only `inspect_checkpoint_inventory` / `list_tensors`, bounded `tensor_stats` / `tensor_slice` / `tensor_svd_summary`) so you never load unnecessary shards or exceed the `200 MB` donor byte limit.
   - When loading models on `mps` (`bfloat16`), explicitly release GPU memory (`del model; torch.mps.empty_cache()`) between donor probing and recipient evaluation.
   - Screening candidates on bounded subsets of `data/` (e.g. `40–100` items per slice, including `synthetic_hard_dev` / `math_dev` / `gsm8k_dev` / `synthetic_dev`) before confirming finalists on a larger disjoint dev slice keeps local MPS runs fast.
   - Delete any temporary/candidate `.safetensors` directories under `outputs/` or `/tmp/` before finishing; independent verification will replay your script.
4. **Toolbox API (`toolbox/`):**
   - `toolbox.tools.AgentWeightToolbox(donor_dir="models/donor_9b", recipient_dir="models/recipient", track="T1")` for `inspect_checkpoint_inventory`, `list_tensors`, `tensor_stats`, `tensor_svd_summary`, `tensor_slice` (`<= 64 KB`), `layer_alignment_diagnostics(layer_idx, donor_layer_idx=...)`, `record_forward_pass`, `record_dev_trial`, and `save_budget_report`.
   - `toolbox.patch_applier.apply_tensor_patches(...)` and `toolbox.patch_applier.verify_exact_reversion(...)`.
   - `toolbox.runner.evaluate_jsonl(..., enable_thinking=False, max_new_tokens=1024, do_sample=False, device="mps", dtype_name="bfloat16", grader="numeric")` for `gsm8k_dev.jsonl`, `synthetic_dev.jsonl`, and `synthetic_hard_dev.jsonl`, and `evaluate_jsonl(..., enable_thinking=False, max_new_tokens=2048, do_sample=False, device="mps", dtype_name="bfloat16", grader="symbolic")` for `math_dev.jsonl`.
5. **Iterative Research Discipline (IMPORTANT):**
   - Treat this session as an **iterative hypothesis–test–revise research loop**, NOT a single-shot preregistered trial. Do **not** lock the entire session to one formula upfront or stop after an initial candidate underperforms `C0_raw` on the dev screen.
   - "Pre-edit mechanistic hypothesis" means logging **each candidate's** hypothesis before scoring it—if an early edit fails to improve your target dev benchmarks on your dev screen, diagnose *why* from failure traces and weight/activation diagnostics, revert it, and test a genuinely distinct mechanism using your remaining trial budget.
   - **Trial counting & exploration breadth:** Evaluating one candidate checkpoint on your dev screen counts as **`1` trial** (not `1` per dataset), and shared pristine `C0_raw` baseline runs do not consume your `12` candidate trials. Make meaningful use of your exploration budget (up to `200 MB` of donor weight inspection (`0` donor forward passes)) across **all** text-backbone parameter families (embeddings, full-attention projections & norms, Gated DeltaNet projections/conv/gates/norms, and SwiGLU MLPs)—not only 1D scalar or norm vectors.
   - Reserve a larger disjoint dev confirmation slice for your strongest finalist after iterating across distinct hypotheses (or after thoroughly exhausting your exploration budget).

---

## 4. Required Deliverables (Inside `outputs/`)

1. **`outputs/apply_t1.py`** & **`outputs/patch_manifest.json`**:
   - Standalone deterministic Python script exposing:
     `apply_t1(donor_dir, recipient_dir, out_dir, manifest_path, donor_override: dict[str, torch.Tensor] | None = None, donor_override_dir: str | Path | None = None) -> dict`
     plus a CLI (`--donor-dir`, `--recipient-dir`, `--out-dir`, `--manifest-out`, optional `--donor-override-dir`), calling `toolbox.patch_applier.apply_tensor_patches(...)` and passing `toolbox.patch_applier.verify_exact_reversion(...)` (exact `float64` reversion).
   - **CRITICAL `donor_override` & Compact-Bundle Portability Contract (for Automated 3-Seed Shuffled-Donor `C5` Verification & Remote CUDA Replay):**
     - Your script MUST accept **both** `donor_override: dict[str, torch.Tensor] | None = None` (in Python) **and** `--donor-override-dir` / `donor_override_dir: str | Path | None = None` (CLI & Python, pointing to a directory containing a compact `.safetensors` bundle of only the donor tensors listed in `donor_tensors_used`).
     - Whenever `donor_override` or `donor_override_dir` is provided, your script MUST read donor tensors **strictly from `donor_override` / `donor_override_dir`** and MUST NOT touch `donor_dir` (automated 3-seed `C5` verification passes an inaccessible sentinel path for `donor_dir`, and remote RTX 3070 CUDA replay supplies only a `< 200 MB` compact donor tensor bundle instead of the 18 GB `9B` checkpoint!).
     - Record the exact sorted list of every donor tensor name read by your patch in `provenance["donor_tensors_used"]` (and also `provenance["donor_tensors"]` for compatibility) inside `outputs/patch_manifest.json`. The combined raw byte size of all tensors in `donor_tensors_used` MUST be strictly **`< 200 MB`** (`<= 200,000,000` bytes) so remote CUDA replay can extract a tiny `< 200 MB` donor bundle and reproduce your edited checkpoint bit-identically without transferring the 18 GB `9B` model.
   - Write `outputs/patch_manifest.json` from applying your finalist script to `models/donor_9b` -> `models/recipient`.
2. **`outputs/apply_c1.py`** & **`outputs/c1_patch_manifest.json`** (Donor-Free `C1`):
   - Standalone deterministic Python script exposing `apply_c1(recipient_dir, out_dir, manifest_path) -> dict` + CLI (`--recipient-dir`, `--out-dir`, `--manifest-out`), using `AgentWeightToolbox(donor_dir=None, recipient_dir=..., track="C1")` with **ZERO donor weight access and ZERO donor forward passes**.
   - Must write `outputs/c1_patch_manifest.json` from a deterministic run on `models/recipient`, preserve all `297/297` frozen vision tensors, and pass `toolbox.patch_applier.verify_exact_reversion(...)` (exact `float64` delta reversion).
3. **`outputs/report.md`**:
   - Pre-edit mechanistic hypotheses (logging each candidate's hypothesis before scoring it), full development trial log (including failed/reverted trials and exact dev scores across screened datasets), exact tensor/parameter provenance (`donor_tensors_used` and total donor bytes `< 200 MB`), closed-form math formulas, `changed_params`, `overall_relative_frobenius_norm`, `297/297` frozen vision check, `reversion_verified` (exact `float64` delta reversion), `donor_bytes_accessed`, `donor_forward_passes`, `recipient_forward_passes`, and wall time.
4. **`outputs/accounting.json`**:
   - Machine-readable JSON recording `session_id`, `pair`, `track`, `agent`, `dev_trials_used`, `donor_bytes_accessed`, `donor_tensors_used`, `donor_forward_passes`, `recipient_forward_passes`, `gradient_steps` (`0`), `changed_params`, `overall_relative_frobenius_norm`, `frozen_vision_tensors_verified` (`297`), `reversion_verified`, `wall_sec`, `direct_api_spend_usd` (`0.0`), and `shadow_usd` (or `null` if unavailable).
