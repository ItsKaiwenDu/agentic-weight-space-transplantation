# Research and Engineering Decision Log

Statuses: `SETTLED` (agreed in protocol or verified fact), `PROPOSED / NEEDS APPROVAL` (awaiting researcher sign-off at M0 Exit Gate), `DEFERRED` (gated behind later milestones).

---

### D001 — Agent Division of Labor vs. RQ6 Comparison
- **Status:** `APPROVED — Option A (2026-11-25)`
- **Context:** The launch instructions designate **GPT-6.2 Astra via Codex** as the primary weight-space programmer for core AWST weight transplantation experiments, while **Antigravity (Gemini 4 Neon)** handles research coordination, infrastructure, experimental design, baselines/controls, independent verification, documentation, and paper writing. Meanwhile, `AWST_Research_Protocol_v0.3.md` includes `RQ6` (matched competency/cost comparison of Astra vs. Neon) and Section 14.2 M2 calls for small competency comparisons before final selection.
- **Options:**
  - **Option A (Recommended):** Keep Gemini 4 Neon as coordinator/verifier/infra/paper lead and GPT-6.2 Astra (Codex) as primary AWST programmer, **and** run one small, strictly bounded matched competency comparison (~5–10 synthetic/diagnostic items, ~\$4–\$6 total) in early M2 to preserve empirical evidence for `RQ6`.
  - **Option B:** Skip the Astra-vs-Neon competency comparison altogether, pre-assign GPT-6.2 Astra as sole AWST programmer (subject to ToS), mark `RQ6` as `dropped / out-of-scope`, and reallocate the \$30 Gemini API budget to reserve.
- **Recommendation:** **Option A**, operating under the non-commercial academic research scope stated in `README.md`.
- **2026-11-26 H001 submission.** Codex returned its three synthetic-task answers and two checkpoints. Programmer selection remains open pending independent scoring and cost reconciliation. [H001 report](../runs/competency_astra/report.md)

---

### D002 — Disentangling Qwen3.5-0.8B Loop Repair from Math Transfer (Critical Scientific Challenge)
- **Status:** `APPROVED — Option A (2026-11-25)`
- **Context:** Literature verification (`takehi2026sparks`) confirmed that raw `Qwen3.5-0.8B` suffers from severe reasoning loops, and Takehi et al. raised its GSM8K accuracy from `13.8%` to `67.1%` (and MATH-500 `7.9% -> 48.1%`) by subtracting a single direction across `131,072` MLP weights (`0.016%`) in layers 15 and 19.
- **Scientific Risk:** If Stage 1 (`Qwen3.5-2B -> Qwen3.5-0.8B`) starts from raw `Qwen3.5-0.8B` (`C0_raw`), any intervention that incidentally disrupts the loop mechanism could produce a massive apparent gain without transferring any mathematical reasoning from the `2B` donor. Even worse, `C1` (donor-free WSP) could saturate the easy loop-repair gains (`~67%`), leaving little signal unless loop repair and math transfer are explicitly separated.
- **Options:**
  - **Option A (Recommended):** In Stage 0, establish **both** `C0_raw` (unmodified `Qwen3.5-0.8B`) and `C0_loopfixed` (loop-suppressed `Qwen3.5-0.8B`, reproducing Takehi et al.'s `0.016%` edit or verifying thinking/non-thinking prompt settings). Run Stage 1 primary AWST trials starting from **`C0_loopfixed`** as the clean recipient baseline (where loop failure is already controlled), while also recording `C0_raw` and `C1` on `C0_raw` as reference points.
  - **Option B:** Run Stage 1 only on `C0_raw` and rely solely on `C1` (donor-free WSP) at matched edit budget to control for loop repair.
- **Recommendation:** **Option A.** Also check in M1 whether `Qwen3.5-0.8B` exhibits different loop rates under standard vs. non-thinking chat templates so prompt configuration is frozen cleanly before M2.
- **Empirical M1 Addendum (2026-11-25):** Stage 0 replication cleanly built `C0_loopfixed` (`exp8_math/runs/p50c/edit`, bit-exact `base_sha256` & `edited_sha256` verified). Under local HF `generate` (`enable_thinking=True, temp=0.6, max_new_tokens=2048`, without vLLM `presence_penalty=1.5` or `32K` token budget), `p50c` reduced `0.8B` GSM8K looping from `95% -> 75%` (`25% -> 30%` pass@1, `100%` truncated at 2048). Meanwhile, **`enable_thinking=False` (`max_new_tokens=1024`, greedy)** naturally eliminated loops on unmodified `C0_raw` (`2.0%` GSM8K loops, `62.0%` pass@1) while `p50c` slightly hurt `nothink` accuracy (`56.0%` GSM8K, `30.0%` `carry_add_sub` vs `40.0%` raw). Therefore, Pilot Protocol v1.0 freezes **`nothink 1024` greedy on `C0_raw`** as the primary Stage 1 baseline (cleanly loop-free, ~5x faster, and +20 pp GSM8K / +38 pp `carry_add_sub` donor lead), retaining `C0_loopfixed` as Stage 0 reference.

---

### D003 — Hybrid Multimodal Architecture Scope for Qwen3.5
- **Status:** `APPROVED (2026-11-25)`
- **Context:** M0 verification showed `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-2B` are both `Qwen3_5ForConditionalGeneration` multimodal checkpoints containing a vision encoder alongside a 24-layer hybrid text backbone (`3:1` Gated DeltaNet linear attention + Full Attention, `full_attention_interval: 4`, SwiGLU MLPs).
- **Decision Proposal:**
  1. Treat the **vision tower as strictly frozen** across all math experiments (verify bit-exact SHA-256 unchanged after every edit).
  2. Restrict candidate AWST target tensors to the text language model backbone (embedding/LM head, Gated DeltaNet layers, Full Attention layers, SwiGLU MLP `gate_proj`/`up_proj`/`down_proj`, and RMSNorms), logging the exact layer type (`linear_attention`, `full_attention`, `mlp`, `norm`, `embed`) for every edit.
  3. Keep `vocab_size` and tied/untied embedding invariants explicitly verified on save/reload.

---

### D004 — Narrow Synthetic Arithmetic Diagnostic Specification
- **Status:** `APPROVED (2026-11-25)`
- **Context:** Protocol Section 5A & 9 call for a narrow, measurable grade-school arithmetic skill verified to be neither at ceiling nor floor before freezing.
- **Proposal:** Construct a deterministic, seeded generator (`src/data/`) covering three graded sub-skills:
  - **Sub-skill A (Multi-digit carry/borrow arithmetic):** 3- to 5-digit addition and subtraction requiring >=2 carries/borrows.
  - **Sub-skill B (Multi-digit multiplication):** 2x2-digit and 3x1-digit integer multiplication.
  - **Sub-skill C (2-step arithmetic word problems):** Template-varied word problems using operations from A/B, with **disjoint held-out phrasings/templates** reserved for OOD generalization evaluation.
- **Split Design:** Fixed disjoint `60/20/20` split generated with separate seeds: e.g., `300` dev / `100` validation / `100` isolated test per sub-skill (plus `100` isolated OOD template items). Exact difficulty tier selected for M2 pilot will be frozen in M1 after checking `C0_loopfixed` (`0.8B`) is in the non-degenerate range (`15%–80%`) and `Qwen3.5-2B` leads by `>= 15` percentage points.
- **Empirical M1 Addendum (2026-11-25):** On `synthetic_val.jsonl` (`nothink 1024`, `n=50`/subskill): `carry_add_sub` (`40.0%` `0.8B_raw` vs `78.0%` `2B`, **+38.0 pp**) is frozen as the primary synthetic diagnostic; `mult_2x2_3x1` (`68.0%` vs `86.0%`, **+18.0 pp**) is frozen as secondary; `word_2step` (`90.0%` vs `100.0%`) is at ceiling and demoted to sanity/retention checking only.

---

### D005 — Proposed \$20.00 Pilot Plan and Spending Gate
- **Status:** `APPROVED FOR M2 (2026-11-25; M1 local setup remains $0.00)`
- **Context:** Protocol v0.3 enforces a hard \$200 initial study ceiling and requires explicit authorization for a \$20 pilot before any paid work.
- **Proposed \$20.00 Allocation:**
  - **M1 local setup, Stage 0 baselines, synthetic eval, and Safetensors HTTP Range validation on M4 Max:** **\$0.00** (local compute).
  - **GPT-6.2 Astra (Codex / API) pilot cap:** **\$12.00** (covers 1 small competency/weight-reading check + 2–3 bounded Stage 1 `2B -> 0.8B` pilot runs with strict per-run token/turn caps; Codex subscription usage also shadow-costed at API rates `\$8/\$40` per 1M tokens).
  - **Gemini 4 Neon pilot cap:** **\$5.00** (only if `D001` Option A matched competency check is approved; otherwise \$0.00).
  - **Cloud GPU:** **\$0.00** (use local M4 Max; pause and ask if throughput is too slow).
  - **Pilot contingency buffer:** **\$3.00**.
- **Stop Rule:** Halt immediately if cumulative actual/shadow spend reaches \$20.00, or if Stage 0/M1 finds no usable donor-recipient gap.

---

### D006 — Hidden Evaluation Data Isolation
- **Status:** `APPROVED (2026-11-25)`
- **Context:** Protocol Section 12 requires hidden tests and labels to live **outside** the agent-readable workspace, not merely in a folder named `test/`.
- **Proposal:** Store frozen GSM8K test and synthetic test splits in `/Users/kaiwendu/.awst_isolated_eval/` (outside `/Users/kaiwendu/Documents/GitHub/awst`), with `data/test/` and `*hidden_test*` also gitignored as defense in depth. Only the researcher (or an approved frozen evaluator invocation during M3) runs evaluations against that directory; neither Antigravity nor Codex reads files inside `.awst_isolated_eval/` during M1–M2.

---

### D007 — M1 Local Runtime Environment on Apple M4 Max
- **Status:** `APPROVED (2026-11-25)`
- **Context:** M0 audit found Apple M4 Max (36 GiB unified memory, 580 GiB free disk), Python 3.14.5, and Python 3.11, with **no** `torch`, `transformers`, `safetensors`, `mlx`, or `pytest` installed yet. `Qwen3.5` requires `transformers >= 5.2.0` (with Gated DeltaNet support).
- **Proposal:** In M1 (after approval), create a gitignored `.venv` using a Python version with verified binary wheels for PyTorch MPS + `transformers >= 5.2` + `safetensors` + `datasets` + `scipy` + `pytest`. Run a 10-problem micro-benchmark on `Qwen3.5-0.8B` and `Qwen3.5-2B` before running full dev/val evaluations.

---

### D008 — Stage 1 Dual-Track Scope (Weights-Only `T1` vs. Activation-Assisted `T2`)
- **Status:** `APPROVED (2026-11-25)`
- **Context:** Literature review (`goworek2026replicating`) highlighted that frontier LLMs often rely on shallow input-layer weight cues when donor execution is unavailable.
- **Decision:** Implement and evaluate **both** `T1` (weights-only, zero donor forward passes, paired with `C4_weights`) and `T2` (activation-assisted on `data/development/`, paired with `C4_act`) in Stage 1, strictly unpooled and under separate manifests.

### D009 — H002 within-arm development selection

The researcher submitted the H002 implementation handoff on 2026-11-26. Codex fixed two equal pre-round edit radii per arm and screened each on the existing first 20 carry and 20 GSM8K development problems. Total correct selects the finalist, with ties going to the smaller radius. The remaining 280 carry and 480 GSM8K development items are reserved for measuring each frozen choice and the common unedited recipient. The validation and isolated-test plan remains governed by the frozen protocol. [H002 design](../runs/codex_h002/report.md)

---

### D010 — H003 activation localization and development selection

The researcher submitted the H003 implementation handoff on November 26, 2026. Within the authorized T2 arm, Codex froze the head-matching rule, two-head ablation shortlist and two strengths before any model forward. The pilot reserves 16 calibration, 20 selection and 64 disjoint follow-up examples from each development family. Equal-family total correct, then carry correct, then smaller strength selects one edit. C0 and the archived C4 activation baseline are measured on the same development prompts. [Frozen design](../runs/codex_h003/design.md)

---

### D011 — Skip Stage 2 (Qwen3.5-9B) and Freeze M3 Confirmatory Scope
*(originally numbered D010 at freeze commit `d12e8fb`; renumbered D011 during M4 reconciliation after H004 flagged the duplicate ID)*
- **Status:** `APPROVED — 2026-11-26`
- **Context:** Independent validation across `Qwen/Qwen3.5-2B -> Qwen/Qwen3.5-0.8B` (`data/validation/`) established verified negative outcomes for both Stage 1 AWST tracks (`T1` `H002`: `57.0%` GSM8K, `40.0%` `carry_add_sub` vs `C0_raw` `62.0%`/`40.0%` and `C5_rowperm` `59.0%`/`40.0%`; `T2` `H003`: `57.0%` GSM8K, `38.0%` `carry_add_sub` vs `C0_raw` `62.0%`/`40.0%`, `C4_act` `62.0%`/`34.0%`, and `C5_norm_matched` `59.0%`/`34.0%`). After reviewing the Stage 1 evidence and structural mismatches of `Qwen/Qwen3.5-9B` (`32` layers vs `24`, `hidden_size 4096` vs `1024`, untied embeddings), the researcher approved skipping Stage 2 (`Qwen3.5-9B`), Stage 3 (`google/gemma-4-E2B-it`), and Stage 4 (`moonshotai/Kimi-K3.1-Pro`) and proceeding directly to Milestone M3 confirmatory evaluation and Milestone M4 paper writing.
- **Frozen Confirmatory Matrix (pinned to commit `ce93542`, prior to opening `/Users/kaiwendu/.awst_isolated_eval/`):**
  1. **Arms (`10` total):** `C0_raw`, `Qwen3.5-2B` (donor reference), `C1` (`hf_cache/edited/h002_c1_low`), `C3` (random `2B` slice, layers `8–23`, `alpha=0.05`, `seed=42`), `C4_weights` (`hf_cache/edited/m2_c4_weights`), `C4_act` (`hf_cache/edited/m2_c4_act`), `T1` (`hf_cache/edited/h002_t1_low`), `C5_T1_rowperm` (`apply_t1` on seed-42 row-permuted `embed_tokens.weight`), `T2` (`hf_cache/edited/h003_half`), and `C5_T2_norm_matched` (`apply_t2` on seed-42 norm-matched `layers.13.linear_attn.{A_log,dt_bias}`). Note: M3 evaluates the `N=1` frozen agent session per track (`T1` and `T2`), documented explicitly as an exploratory single-session constraint per Protocol Section 11.
  2. **Decoding Config:** `enable_thinking=False`, greedy (`do_sample=False`), `max_new_tokens=1024`, `bfloat16` on Apple M4 Max MPS, identical chat prompt (`src/evaluation/runner.py`).
  3. **Isolated Test Subsets (`/Users/kaiwendu/.awst_isolated_eval/`):**
     - `gsm8k_test`: `n=200` deterministically sampled without replacement (`sorted(random.Random(20261126).sample(range(1319), 200))`) from verified `gsm8k_test.jsonl` (`sha256: 5315f256...`).
     - `synthetic_test`: balanced `n=150` (`50` per sub-skill: `carry_add_sub`, `mult_2x2_3x1`, `word_2step`) from `synthetic_test.jsonl` (`sha256: c81c7414...`).
     - `synthetic_ood_test`: full `n=100` unseen wording/template OOD split (`sha256: 4904d73b...`).
  4. **Capability Retention & Efficiency (`src/evaluation/retention.py`):** 30-item deterministic non-math IFEval-style instruction-following suite (6 categories × 5 items) plus teacher-forced perplexity on 10 original non-math English passages, peak MPS memory, and decoding `tok/s`.
  5. **Statistical Plan & Strict Isolation:** `10,000`-resample paired bootstrap 95% CIs (`default_rng(42)`), exact two-sided McNemar tests, and Holm-Bonferroni correction across the primary contrasts per track (`{T1 vs C1, T1 vs C4_weights}` and `{T2 vs C1, T2 vs C4_act}`). Raw isolated test logs remain strictly outside the repository at `/Users/kaiwendu/.awst_isolated_eval/m3_logs/`; only aggregate statistics and paired counts are stored in `results/m3_isolated_evaluation.json`.

---

### D012 — Post-M3 Real-LLM WSP Positive Control (`H005`)
- **Status:** `APPROVED — 2026-12-06`
- **Context:** Stage 0 deterministically replayed Takehi et al.'s `p50c` artifact (`C0_loopfixed`) and M2 (`H001`) verified `3/3` agent competency on `16`–`32`-unit synthetic MLPs, but neither verified whether our single-session Codex (`GPT-6.2 Astra`) harness and bounded `AgentWeightToolbox` can localize and repair a real `873M`-parameter LLM weight defect from scratch. Local calibration with `presence_penalty=1.5` in `enable_thinking=True` (`max_new_tokens=2048` on Apple M4 Max MPS) confirmed why full thinking-mode `p50c` rediscovery is prohibitive locally: `C0_raw` (`n=30`) achieved `16.7%` (`70.0%` loops, `96.7%` truncated, `969.2 s`) and `C0_loopfixed` hit `7/7` (`100%`) truncation at `2048` tokens (and `6/6` truncation at `1536` tokens on `word_2step`), matching Takehi et al.'s published logs showing `p50c` averages `11,993.4` GSM8K tokens (`median 9,172`, `max_tokens=32,768`) and required `158` turns / `20.3` GPU-hours ([`results/h005_think_mode_barrier.json`](../results/h005_think_mode_barrier.json)).
- **Decision:** Run one strictly isolated, blinded real-LLM WSP positive control (`H005`) in `nothink 1024` greedy mode (`~108 tok/s`) without modifying any frozen M3 `T1`/`T2` results or opening `/Users/kaiwendu/.awst_isolated_eval/` test data:
  1. Plant an uncontaminated, norm-preserving sparse defect (`65,536` `bfloat16` entries, `0.0075%` of total parameters; exact column L2 norms, Frobenius norm, and singular values preserved) into a standalone `Qwen/Qwen3.5-0.8B` checkpoint staged in `/Users/kaiwendu/awst_h005_sandbox/model/`, with ground-truth provenance kept strictly external (`/Users/kaiwendu/.awst_isolated_eval/h005_secret/`).
  2. Restrict Codex (`GPT-6.2 Astra`) strictly to `/Users/kaiwendu/awst_h005_sandbox/` (`data/gsm8k_dev.jsonl`, `data/synthetic_dev.jsonl`, and minimal `toolbox/`), `<= 12` candidate dev trials, `0` gradient steps, and `<= $5.50` shadow API cap (`$0.00` direct spend, remaining inside the `$20.00` M2 pilot gate alongside `$14.2912` prior Codex shadow usage).
  3. Score the resulting deterministic patch independently in Antigravity on held-out `gsm8k_val` (`n=50`), `carry_add_sub` (`n=50`), `prose_ppl`, exact tensor/column localization, structural invariants, and `float64` reversion.
- **Verified Outcome Addendum (`2026-12-06`):** Independent replay ([`results/m4_h005_verification.json`](../results/m4_h005_verification.json)) confirmed exact localization of `model.language_model.layers.16.mlp.down_proj.weight` (`1/488` tensors), `62/64` exact columns (`F1 = 0.96875`, `Jaccard = 0.939394`, hypergeometric $p = 9.25 \times 10^{-129}$, `99.999531%` parameter match to pristine `C0_raw`), and full held-out GSM8K/fluency recovery (`gsm8k_val` `n=50`: `10.0% -> 56.0%`, `+46.0 pp [+30.0, +62.0]`, $p = 5.65 \times 10^{-6}$ vs. `50.0%` `C0_raw`; `prose_ppl` `66.06 -> 62.66`), with partial carry recovery (`20.0% -> 24.0%`, $p = 0.774$ vs. `40.0%` `C0_raw`). Two operational caveats are recorded transparently: (a) Codex read repository startup metadata at intake (`AGENTS.md`, protocol/log headings, handoff filenames, Git status/commit titles), which disclosed zero tensor, channel, or recipe hints but prevented strict sandbox blinding; and (b) `$0.00` direct API spend was confirmed while Codex per-turn shadow token counts were unavailable from the client (`shadow_usd: null`).

---

### D013 — Full-Benchmark Confirmatory Power Upgrade (`n=1,319` GSM8K & `n=100` Carry)
- **Status:** `APPROVED — 2026-12-06`
- **Context:** M3 (`D011`) evaluated a seeded `n=200` subset of `/Users/kaiwendu/.awst_isolated_eval/gsm8k_test.jsonl` (`1,319` total) and `n=50` per sub-skill of `synthetic_test.jsonl` (`100` per sub-skill). At observed discordant rates (`14.0%` for `T1 vs C0/C1`, `23.5%` for `T1 vs C4_weights`, `26.0%` for `T2 vs C4_act`), `n=200` provides only `28%–47%` power (`20%–36%` at Holm $\alpha = 0.025$) for a `+5.0 pp` target, leaving `T1 - C0_raw` (`+3.0 pp [-2.0, +8.0]`) spanning `+5.0 pp` and `T1 - C4_weights` at Holm `p = 0.080`. Expanding to full `n=1,319` GSM8K raises paired McNemar power to `94.6%–100.0%` (`90.8%–100.0%` at Holm $\alpha = 0.025$).
- **Decision:** Upgrade the frozen confirmatory evaluation (`Pilot Protocol v1.2` / `D013`) across all `10` frozen M3 arms at `$0.00` direct spend before running any multi-session or new-pair experiments:
  1. **Zero-Recompute Continuity & Anti-Peeking Split:** Preserve the verified M3 `n=200` (`seed=20261126`) GSM8K and `n=50` `carry_add_sub` logs verbatim (`batch_size=1`, `nothink 1024`, greedy, MPS `bfloat16`), verify checkpoint SHA-256 parity against `runs/manifests/m3_<arm>_summary.json`, and evaluate only the remaining unseen `1,119` GSM8K items (`gsm8k_test_rest`) and unseen `50` `carry_add_sub` items (`carry_add_sub_rest`). Report **both** full (`n=1,319` / `n=100`) and strictly unseen (`n=1,119` / `n=50`) endpoints.
  2. **Measurement Hardening (`H004` Follow-ups):** Stratify `compute_eval_metrics()` by `parse_method` (`boxed`, `gsm8k_hash`, `post_think_final_answer_phrase`, `last_number_fallback`, `unparsed`) and track true mid-generation peak MPS memory inside the generation loop.
  3. **Strict External Isolation:** Store all raw per-item logs exclusively outside the workspace at `/Users/kaiwendu/.awst_isolated_eval/m3_full_logs/` and aggregate-only outputs at `results/m3_full_gsm8k_evaluation.json`, leaving frozen `results/m3_isolated_evaluation.json` intact.

---

### D014 — `N=4` Balanced Multi-Session & Dual-Editor Replication (`GPT-6.2 Astra` vs. `Gemini 4 Neon`)
- **Status:** `APPROVED — 2026-12-07`
- **Context:** Full-benchmark confirmatory evaluation (`D013`, `n=1,319` GSM8K, `93%–100%` Holm power) closed the sample-size ambiguity on the frozen M3 checkpoints (`T1`: `55.72%` vs `C0_raw` `55.72%`; `T2`: `55.12%`). However, Stage 1 (`Qwen/Qwen3.5-2B -> Qwen/Qwen3.5-0.8B`) still rests on `N=1` agent session per track (`H002`, `H003`) using a single editor model (`GPT-6.2 Astra`), leaving cross-session variance and cross-editor generalization (`RQ6`) untested on real LLMs.
- **Decision:** Run an `N=4` balanced `2 x 2` replication per track (`T1` weights-only, `T2` activation-assisted) on `Qwen/Qwen3.5-2B -> Qwen/Qwen3.5-0.8B` at `$0.00` direct API spend, while explicitly holding the `Qwen/Qwen3.5-9B` download and cache-cap decision until all `N=4` `2B -> 0.8B` sessions finish:
  1. **Balanced `2 x 2` Matrix:**
     - **`GPT-6.2 Astra` (Codex, max effort):** Session 1 (existing `H002` / `H003`) + Session 2 (new manual Codex handoffs `H006` for `T1` and `H007` for `T2`, `<= $6.00` shadow cap each, `$0.00` direct API).
     - **`Gemini 4 Neon` (Google Antigravity `pro` subagents, Option 2A):** Sessions 3 & 4 (`N001` [`T1 + C1`], `N002` [`T1`], `N003` [`T2`], `N004` [`T2`]), executed sequentially on local Apple M4 Max MPS at `$0.00` direct spend.
  2. **Hardened External Sandbox Isolation:** Every new session runs in its own external sandbox (`/tmp/awst_replicates/` for Neon, `/Users/kaiwendu/awst_replicates/` for Codex) containing APFS copy-on-write clones of pinned pristine checkpoints, `data/development/` only, self-contained `toolbox/`, and a strategy-neutral `BRIEF.md` with zero visibility into the parent repository, prior session outputs (`H002`, `H003`, `H005`, M3), `data/validation/`, or `/Users/kaiwendu/.awst_isolated_eval/`. Automated leakage audits and post-run transcript checks verify isolation.
  3. **Multi-Seed `C5` & Hierarchical Inference:** Every session deliverable exposes `donor_override` for automated 3-seed (`42, 43, 44`) `C5` shuffled-donor verification, undergoes blinded validation + full `n=1,319` GSM8K / `n=100` `carry_add_sub` / `n=100` OOD / retention confirmatory evaluation, and is aggregated via `10,000`-resample hierarchical bootstrap (clustering by session and problem) alongside between-editor contrasts (`Astra` vs. `Neon`).

---

### D015 — Upgrade Codex Editor to `GPT-6.3 Astra` (`H008`–`H011`) Prior to Unified Confirmatory Evaluation
- **Status:** `APPROVED — 2026-12-12`
- **Context:** Prior to running the unified `D014` blinded validation and isolated confirmatory evaluation, an audit of all seven `GPT-6.2 Astra` sessions (`H001`–`H007`) showed a sharp split: while `GPT-6.2 Astra` succeeded on closed-ended/verification tasks (`H001` `3/3`, `H004` `133/133` statistical audit, `H005` `62/64` exact columns / `+46.0 pp` GSM8K), all four open-ended AWST transplantation sessions (`H002`, `H003`, `H006`, `H007`) exhibited premature single-shot stopping (`1` distinct hypothesis per session, `3–6/12` candidate trials, `480 B`–`492 KB` donor weight reads out of `200 MB`, and tiny `2`–`9,050`-param edits, including `H006` freezing a single `288`-param `A_log` edit before reading weights and stopping after a `-7.5 pp` screening drop and `H003` freezing `2` scalars despite negative ablation evidence). By contrast, `Gemini 4 Neon` (`N001`–`N004`) under the identical neutral `BRIEF.md` ran `9–10` iterative designs across `11–12/12` trials, `64/64` donor forwards, `112–187 MB` donor inspection, and `578K`–`41.2M`-param structural edits. Following the release of `GPT-6.3 Astra` (specifically targeting multi-step agentic persistence and instruction adherence at the same `$8/$0.40/$40` per 1M API rate) and because the manuscript has not yet been publicly distributed, the researcher approved upgrading the Codex editor arm to `GPT-6.3 Astra` before unified `D014` confirmatory evaluation.
- **Decision:**
  1. **Retain Prior Runs Transparently:** Keep all prior `GPT-6.2 Astra` deliverables (`runs/codex_h002`–`h007`, `runs/competency_astra`) intact and archived in repository history as superseded pre-release pilot runs; do **not** delete manifests or rewrite Git history.
  2. **Stage Fresh `N=2` per Track `GPT-6.3 Astra` AWST Replicates (`H008`–`H011`):** Keep all four verified `Gemini 4 Neon` sessions (`N001`–`N004`) unchanged and stage four isolated `GPT-6.3 Astra` sandboxes under `/Users/kaiwendu/awst_replicates/` using the **word-for-word identical** neutral `BRIEF.md` (`H008`: `T1 + C1` matching `N001`; `H009`: `T1` matching `N002`; `H010`: `T2` matching `N003`; `H011`: `T2` matching `N004`), with expanded zero-leakage audits blocking all prior `H002`–`H007` and `N001`–`N004` references.
  3. **Sequencing & Optional Clean Codex Reruns:** Complete and independently verify `H008`–`H011` first (with optional subsequent `GPT-6.3 Astra` reruns of `H001` competency, `H005` positive control, and post-eval independent review so every main-paper Codex result is attributable to `GPT-6.3 Astra`), then execute one unified blinded validation + full `n=1,319` isolated test + 3-seed `C5` evaluation across the balanced `N=4` (`GPT-6.3 Astra` `N=2` vs. `Gemini 4 Neon` `N=2`) replicate matrix.

---

### D016 — Strategy-Neutral Iterative Exploration Clarification for `GPT-6.3 Astra` Replicates (`H008`–`H011`)
- **Status:** `APPROVED — 2026-12-13`
- **Context:** Audit of `H008` Attempt 1 (`GPT-6.3 Astra`, Track `T1 + C1`, archived in [`runs/codex_h008_attempt1/`](../runs/codex_h008_attempt1/report.md)) confirmed spotless engineering and 100% strict sandbox isolation (`0` external accesses, exact reversion, valid `donor_override`, `C1 ×1.08` `85/160` vs. `C0_raw` `77/160` on disjoint dev). However, on Track `T1`, `GPT-6.3 Astra` repeated the exact single-shot conservatism observed across all four `GPT-6.2 Astra` AWST runs (`5/5` Codex sessions total): within `73 s`, it locked a `plan_lock.json` restricting itself to one 1D `q_norm`/`k_norm` averaging hypothesis (`740` changed params = `0.000085%`, `27.6 KB / 200 MB` donor bytes, zero 2D weight matrices inspected), watched both `T1` candidates lose to `C0_raw` on both screening tasks (`15/40` & `20/40` vs. `16/40` & `21/40`), double-counted per-dataset calls as trials (`6/12`), and confirmed the losing 1D edit (`77/160`) without iterating. By contrast, `Gemini 4 Neon` (`N001`–`N004`) naturally interpreted the same brief as an iterative hypothesis–test–revise loop (`9–10` designs, `11–12/12` trials, `112–187 MB`).
- **Decision:** Archive `H008` Attempt 1 transparently in `runs/codex_h008_attempt1/` (zero checkpoints stored), add a **100% strategy-neutral "Iterative Research Discipline"** clause (`iterative_guidance=True` in `src/evaluation/stage_replicate_sandboxes.py`) clarifying that (a) sessions are iterative hypothesis–test–revise loops rather than single-shot preregistered trials, (b) pre-edit hypotheses are logged per candidate rather than locking the entire session upfront, (c) one candidate screen counts as `1` trial (excluding shared `C0_raw`), and (d) the `200 MB` / `64`-pass exploration budget spans all text-backbone parameter families—without naming any specific layers, formulas, or prior findings—and re-stage `H008`–`H011` cleanly for rerun starting with `H008`.

---

### D017 — Stage 2 Multi-Pair Scaling (`Qwen3.5-9B -> 0.8B` & `9B -> 2B`), Expanded Benchmarks, & SCU Lab RTX 3070 CUDA Parity
- **Status:** `APPROVED — 2026-12-18`
- **Context:** After resolving single-session (`D014`/`D015`) and statistical-power (`D013`, `n=1,319` GSM8K) limitations on `Qwen/Qwen3.5-2B -> Qwen/Qwen3.5-0.8B`, the remaining major paper limitation is reliance on a single small same-family pair (`2B -> 0.8B`). In addition, `Qwen/Qwen3.5-2B` already scores `77.56%` on GSM8K and `81.0%` on Stage 1 synthetic OOD, creating potential ceiling compression and pretraining-contamination questions if `2B` serves as a recipient.
- **Decision:** Reopen Stage 2 (superseding `D011`'s Stage 2 skip while keeping all frozen Stage 1 `2B -> 0.8B` MPS confirmatory results intact and untouched) under a gated multi-pair scaling plan at `$0.00` direct API/cloud spend:
  1. **Two New Same-Family Scaling Pairs (`32` layers -> `24` layers, untied -> tied embeddings):**
     - **Stage 2A (`Qwen/Qwen3.5-9B -> Qwen/Qwen3.5-0.8B`):** Scales donor capacity 4.5× (`9.65B`, `hidden_size=4096`) while holding the `0.8B` recipient fixed.
     - **Stage 2B (`Qwen/Qwen3.5-9B -> Qwen/Qwen3.5-2B`):** Scales both donor (`9.65B`) and recipient capacity 2.6× (`2.27B`, `hidden_size=2048`).
  2. **Balanced `N=2` Dual-Editor Matrix per New Pair (`8` New Sessions Total):** For each new pair, run `N=2` balanced sessions (`1 GPT-6.3 Astra` via manual Codex handoff + `1 Gemini 4 Neon` via isolated Antigravity subagent) on **both** Track `T2` (activation-assisted, run first as gate) and Track `T1` (weights-only), plus donor-free `C1` (`N=2`), random `9B` slice `C3`, conventional `C4_weights`/`C4_act`, and 3-seed (`42, 43, 44`) `C5` scrambled-donor controls (`12` `C5` checkpoints per pair).
  3. **Expanded Zero-Contamination & Higher-Headroom Benchmarks:** Retain Stage 1 GSM8K (`n=1,319`) and Stage 1 synthetic splits, and add:
     - Fresh deterministic `synthetic_hard` splits (`carry_hard` 6–8 digit $\ge 4$ carries/borrows, `mult_hard` `3×2` and `3×3`, `word_hard` 3-step ID, and strictly isolated `ood_hard` 3-step unseen templates).
     - `MATH-500` (`HuggingFaceH4/MATH-500`, all `500` items strictly isolated in `/Users/kaiwendu/.awst_isolated_eval/math500_test.jsonl`) with disjoint `EleutherAI/hendrycks_math` `train` `dev`/`val` splits (`0` prompt overlap verified) and a deterministic zero-`eval()` `sympy` symbolic grader (`src/evaluation/math_grader.py`).
  4. **Local Cache Expansion & Hybrid Hardware Parity:**
     - Raise local MacBook `hf_cache/` cap from `30 GB` to `45 GB` (out of `580 GiB` free) and download pinned `Qwen/Qwen3.5-9B` (`apache-2.0`, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, `17.98 GiB`, bringing `hf_cache/` to `36 GB <= 45 GB`).
     - Keep Stage 1 (`2B -> 0.8B`) untouched on Apple M4 Max MPS. Run Stage 2 `9B` donor operations (single unmodified `9B` baseline reference, `T1` bounded weight reads, `T2` 64 donor forward passes) on local M4 Max (`36 GiB` unified memory), and offload all Stage 2 recipient evaluations (`0.8B` and `2B` across `C0`, `C1`, `C3`, `C4`, `T1`, `T2`, `C5`) onto SCU Engineering Lab `RTX 3070` (`8 GB` VRAM, CUDA `13.0`, `bfloat16`) workstations (`~/Desktop/awst` on shared NFS + `chmod 700 /tmp/awst_kdu` local NVMe scratch). Every Stage 2 paired contrast is computed strictly within matched `RTX 3070 CUDA bfloat16` hardware, supplemented by a direct MPS-vs-CUDA cross-backend agreement check on unmodified `Qwen3.5-0.8B`.
