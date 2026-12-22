# Frozen Pilot Protocol v1.0 (2026-11-25)

> [!IMPORTANT]
> **Status: FROZEN PILOT PROTOCOL v1.0** — Frozen after Milestone M1 baseline & invariant verification, prior to opening any isolated test set in `/Users/kaiwendu/.awst_isolated_eval/`. Any post-freeze change to primary endpoints, models, or decoding settings requires a versioned protocol amendment in `docs/decisions.md` and `docs/preregistration.md` (labeling any affected prior runs exploratory).

---

## 1. Research Questions and Hypotheses

- **RQ1 (Primary):** Can AI agents selectively identify, extract, adapt, and transplant grade-school mathematical reasoning capabilities from a larger pretrained donor (`Qwen/Qwen3.5-2B`, then `Qwen/Qwen3.5-9B` if justified) into a smaller recipient (`Qwen/Qwen3.5-0.8B`) without gradient-based training or changing architecture/parameter count?
- **RQ2:** Does agent-directed transplantation (`T1`/`T2`) outperform conventional algorithm-directed transfer (`C4`) under matched resource constraints?
- **RQ3:** Does access to a stronger donor (`T1`/`T2`) provide measurable benefit beyond donor-free AI weight editing of the recipient alone (`C1`)?
- **RQ4 (Stage 3, gated):** Can the method generalize across model families (`Qwen/Qwen3.5-9B -> google/gemma-4-E2B-it`)?
- **RQ5 (Stage 4, optional gated):** Can bounded weights-only remote access support useful transfer without downloading the full donor?
- **RQ6 (Exploratory, `D001` Option A):** How do permitted agents (`GPT-6.2 Astra` vs. `Gemini 4 Neon`) compare per unit of cost and compute on diagnostic weight-space tasks?

**Primary Hypothesis (`H1`):** On frozen held-out evaluation, AWST (`T1` in weights-only track; `T2` evaluated separately in activation-assisted track) achieves higher exact-answer `pass@1` than both donor-free AI editing (`C1`) and a matched conventional donor-transfer baseline (`C4`), while preserving recipient architecture and parameter count.  
**Null Hypothesis (`H0`):** Expected difference `T1 - C1 <= 0` or `T1 - C4 <= 0` on the primary endpoint.

**Secondary Hypotheses:**
- **H2 (Generalization & Mechanism):** Gains persist on unseen problems/OOD templates and are not solely explained by reduced repetition, truncation, or answer-format changes.
- **H3 (Alignment):** Alignment-aware donor adaptation outperforms unaligned direct slice copying (`C3`).
- **H4 (Selective Remote Access):** Selective tensor retrieval achieves measurable gains using substantially fewer donor bytes than a full checkpoint download (M1 verified `9,892.98x` byte reduction on `Qwen/Qwen3.5-0.8B` via HTTP `206`).

---

## 2. Pinned Checkpoints and Verified Architecture Compatibility

| Role | Repo ID | Pinned HF Revision | Primary Shard SHA-256 | Total Params | Text Backbone Params | Vision Params (Frozen) |
|---|---|---|---|---:|---:|---:|
| **Recipient (`C0_raw`)** | `Qwen/Qwen3.5-0.8B` (Apache 2.0) | `2fc06364715b967f1860aea9cf38778875588b17` | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` | `873,438,784` | `772,845,888` | `100,592,896` (153 tensors) |
| **Stage 0 Loop-Fix Ref (`C0_loopfixed`)** | `Qwen/Qwen3.5-0.8B` + `exp8_math/runs/p50c/edit` | `2fc06364715b967f1860aea9cf38778875588b17` | Deterministic patch (`130,188` bf16 entries in L15/L19 `down_proj`, rel Frob `0.002379`, bit-exact reversion verified) | `873,438,784` | `772,845,888` | `100,592,896` (153/153 SHA-256 unchanged) |
| **Stage 1 Donor** | `Qwen/Qwen3.5-2B` (Apache 2.0) | `15852e8c16360a2fea060d615a32b45270f8a8fc` | `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1` | `2,274,069,824` | `1,942,653,248` | `331,416,576` |

**Verified Structural Compatibility (`configs/models/`):**
- Both checkpoints share **identical** depth (`24` text layers, `3:1` Gated DeltaNet `linear_attention` + `full_attention`), `num_attention_heads=8`, `num_key_value_heads=2`, `head_dim=256`, `linear_conv_kernel_dim=4`, `linear_key_head_dim=128`, `linear_value_head_dim=128`, `linear_num_key_heads=16`, `linear_num_value_heads=16`, `vocab_size=248320`, `tie_word_embeddings=true`, and `bfloat16` storage.
- They differ in `hidden_size` (`1024` vs. `2048`, exact `2:1` width ratio) and `intermediate_size` (`3584` vs. `6144`).
- **Scope (`D003`):** Vision tower is strictly frozen (all 153 vision tensors must pass bit-exact SHA-256 verification after every edit).

---

## 3. Measured Stage 0 & Stage 1 Baselines (Apple M4 Max MPS, `bfloat16`)

### 3.1 Primary Operating Mode (`enable_thinking=False`, Greedy `do_sample=False`, `max_new_tokens=1024`)

| Model | Synthetic Overall (`n=150`) | `carry_add_sub` (`n=50`) | `mult_2x2_3x1` (`n=50`) | `word_2step` (`n=50`) | GSM8K Val (`n=100`) | Loop Rate (Synth / GSM8K) | Speed (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-0.8B` (`C0_raw`)** | **66.0%** | **40.0%** | **68.0%** | 90.0% | **62.0%** | 6.0% / 2.0% | 109.4–109.8 |
| **`Qwen3.5-0.8B` (`C0_loopfixed`)** | **61.3%** | **30.0%** | **62.0%** | 92.0% | **56.0%** | 2.0% / 1.0% | 110.0 |
| **`Qwen3.5-2B` (Donor)** | **88.0%** | **78.0%** | **86.0%** | 100.0% | **82.0%** | 6.7% / 2.0% | 63.4–63.9 |
| **Donor Lead (`2B - C0_raw`)** | **+22.0 pp** | **+38.0 pp** | **+18.0 pp** | +10.0 pp (ceiling) | **+20.0 pp** | — | — |

### 3.2 Stage 0 `think`-Mode Replication Reference (`enable_thinking=True`, `max_new_tokens=2048`)
- Greedy (`n=10–12` dev micro-benchmark): `0.8B_raw` hits `90.0%–91.7%` loops; `0.8B_loopfixed` still hits `80.0%–91.7%` loops; `2B` hits `25.0%–40.0%` loops.
- Seeded sampling (`n=20` GSM8K val; `temp=0.6, top_p=0.95, top_k=20, seed=42`, without vLLM `presence_penalty=1.5` and `32K` token budget): `0.8B_raw` `pass@1 = 25.0%` (`95.0%` loops, `100%` trunc) vs. `0.8B_loopfixed` `pass@1 = 30.0%` (`75.0%` loops, `100%` trunc).
- **Conclusion (`D002` Empirical Addendum):** Takehi et al.'s `p50c` edit reduces `think`-mode looping (`95% -> 75%`) but relies on `presence_penalty=1.5` and `32K` context for its full `67.1%` GSM8K jump, and slightly hurts `nothink` accuracy (`62% -> 56%`). By contrast, **`enable_thinking=False` (`max_new_tokens=1024`, greedy)** naturally eliminates the reasoning-loop confound (`2.0%` GSM8K loops on `C0_raw`), runs ~5x faster locally, and preserves clean **+20.0 pp** GSM8K and **+38.0 pp** `carry_add_sub` gaps.

---

## 4. Frozen Stage 1 Experimental Configuration

- **Primary Recipient Base:** `Qwen/Qwen3.5-0.8B` (`C0_raw`, revision `2fc06364715b967f1860aea9cf38778875588b17`).
- **Frozen Inference Config:** `enable_thinking=False`, `do_sample=False` (greedy), `max_new_tokens=1024`, `bfloat16` on Apple M4 Max MPS, identical chat prompt (`src/evaluation/runner.py`).
- **Frozen Narrow Arithmetic Diagnostic (`D004`):**
  - Primary sub-skill: **`carry_add_sub`** (`C0_raw = 40.0%`, `2B = 78.0%`, `+38.0 pp` gap).
  - Secondary sub-skill: **`mult_2x2_3x1`** (`C0_raw = 68.0%`, `2B = 86.0%`, `+18.0 pp` gap).
  - Retention/sanity check only: `word_2step` (`90.0%` vs `100.0%`, at ceiling).
- **Frozen Confirmatory Benchmark:** `gsm8k` (`C0_raw = 62.0%`, `2B = 82.0%`, `+20.0 pp` gap).
- **Frozen Dataset Checksums (`data/dataset_manifest.json`):**
  - In-repo dev/val: `synthetic_dev.jsonl` (`900`, `c2e41927...`), `synthetic_val.jsonl` (`300`, `cd5e3b7f...`), `gsm8k_dev.jsonl` (`500`, `6e2fbfa1...`), `gsm8k_val.jsonl` (`200`, `4aa4ef28...`).
  - Isolated external (`/Users/kaiwendu/.awst_isolated_eval/`): `synthetic_test.jsonl` (`300`, `c81c7414...`), `synthetic_ood_test.jsonl` (`100`, `4904d73b...`), `gsm8k_test.jsonl` (`1319`, `5315f256...`).
- **Pilot Sample Sizes (M2):** Screen candidates on `dev`; validate finalists on `n=50` `carry_add_sub` + `n=50` `mult_2x2_3x1` + `n=100` `gsm8k_val`. Reserve `/Users/kaiwendu/.awst_isolated_eval/` strictly for frozen M3 confirmatory evaluation (`synthetic_test`, `synthetic_ood_test`, and `gsm8k_test` full `1319` items or a preregistered power-verified subset if multi-arm runtimes require).

---

## 5. Experimental Arms, Track Separation, and Budget Accounting

| Arm | Description | Controls For |
|---|---|---|
| `C0` (`C0_raw`) | Unmodified `Qwen/Qwen3.5-0.8B` (`nothink 1024`) | Primary baseline |
| `C1` | Donor-free AI weight editing on `C0_raw` | Generic WSP / self-repair |
| `C2` | Random perturbations on `C0_raw` (matched edit count & Frobenius norm) | Nonspecific noise/regularization |
| `C3` | Random compatible `Qwen3.5-2B` donor tensor slices (matched transfer budget) | Informed donor component selection |
| `C4` | Conventional algorithmic donor transfer (weights-only SVD/alignment for `T1`; APM / OT-merge for `T2`) | Advantage over algorithmic transfer |
| `C5` | AWST transformation applied to shuffled/unrelated donor values (matched shape & scale) | Genuine donor information vs. scale/structure |
| `T1` | Agent-directed donor selection & adaptation (weights-only; **no donor forward passes**) | Primary AWST track |
| `T2` | Agent-directed donor selection & adaptation (activation-assisted, **evaluated separately**) | Activation-assisted extension |

**Tracks `T1` and `T2` are never pooled.** Every run logs edited tensor names, changed parameter count, relative Frobenius norm, dev trials evaluated, forward passes, generated tokens, agent input/output/reasoning tokens, donor bytes accessed, wall time, and exact USD cost (including Codex shadow API cost).

---

## 6. Statistical Analysis Plan and Success Criteria

- **Replicates:** Target `>= 3` independent agent sessions in the M2 pilot and `>= 5` independent sessions per key arm (`C1`, `C4`, `C5`, `T1`) in confirmatory runs.
- **Inference:** Paired effect sizes (percentage-point difference) with **95% confidence intervals** via paired/hierarchical bootstrap clustering by agent run and problem. Holm-Bonferroni correction across the two primary contrasts (`T1 vs C1` and `T1 vs C4`). Supplementary McNemar's test for single-checkpoint paired comparisons.
- **Reversion Check:** Revert winning `T1`/`T2` edits in `float64` (`verify_exact_reversion`) and verify gain disappears.

| Criterion | Provisional Confirmatory Threshold |
|---|---|
| Mathematical gain | `>= +5` pp over `C0_raw` on primary GSM8K endpoint (and positive gain on `carry_add_sub`) |
| Agent & donor advantage | Statistically supported advantage over `C1` and `C4` (Holm-adjusted) |
| Donor dependence | Meaningful advantage over `C5`; gain vanishes upon reversion |
| Generalization | Positive transfer on unseen `synthetic_ood_test` templates |
| Capability retention | `<= 3` pp drop on `word_2step` / IFEval / general retention sample |
| Structural invariant | Bit-exact identical parameter count (`873,438,784`), shapes, runtime graph, `153/153` frozen vision tensors, 0 gradient steps |
| Device efficiency | Peak memory (`~2.37 GB` MPS) and latency (`~109 tok/s`) on M4 Max within `10%` of `C0_raw` |

---

## 7. \$20.00 Pilot Gate and Go / No-Go Criteria

- **M1 Go-Criteria Status (ALL SATISFIED):**
  1. Reproducible baselines established on M4 Max MPS (`109 tok/s` `0.8B`, `64 tok/s` `2B`, zero NaNs).
  2. Donor `Qwen/Qwen3.5-2B` leads `Qwen/Qwen3.5-0.8B` by **+38.0 pp** on `carry_add_sub` (`40% -> 78%`), **+18.0 pp** on `mult_2x2_3x1` (`68% -> 86%`), and **+20.0 pp** on `gsm8k_val` (`62% -> 82%`).
  3. Remote HTTP `206` reader verified bit-exact at `9,893x` byte reduction.
- **M2 Authorized Pilot Scope (`D008`):** Stage 1 evaluates both `T1` (weights-only, paired with `C4_weights`) and `T2` (activation-assisted, paired with `C4_act`) strictly unpooled within the authorized \$20.00 pilot gate.

---

## 8. Milestone M3 Confirmatory Freeze Addendum (2026-11-26)

Per researcher approval recorded in [`docs/decisions.md`](decisions.md#d011--skip-stage-2-qwen35-9b-and-freeze-m3-confirmatory-scope) (`D011`; originally `D010` at freeze commit `d12e8fb`, renumbered in `docs/decisions.md` without altering any frozen protocol parameter), Stage 2 (`Qwen/Qwen3.5-9B`), Stage 3 (`google/gemma-4-E2B-it`), and Stage 4 (`moonshotai/Kimi-K3.1-Pro`) are skipped following verified negative Stage 1 validation results on both `T1` and `T2`. Before opening any file inside `/Users/kaiwendu/.awst_isolated_eval/`, the M3 confirmatory evaluation is frozen as follows:

- **Frozen 10 Arms:** `C0_raw`, `Qwen3.5-2B`, `C1`, `C3` (`alpha=0.05`, layers `8–23`, `seed=42`), `C4_weights`, `C4_act`, `T1`, `C5_T1_rowperm` (`seed=42`), `T2`, and `C5_T2_norm_matched` (`seed=42`). Single-session (`N=1` per track) replication scope is noted explicitly per Section 6 / Protocol Section 11.
- **Frozen Isolated Test Splits (`/Users/kaiwendu/.awst_isolated_eval/`):**
  - `gsm8k_test.jsonl`: `n=200` deterministically sampled via `sorted(random.Random(20261126).sample(range(1319), 200))`.
  - `synthetic_test.jsonl`: `n=150` balanced (`50` per sub-skill: `carry_add_sub`, `mult_2x2_3x1`, `word_2step`).
  - `synthetic_ood_test.jsonl`: full `n=100`.
- **Retention & Perplexity (`src/evaluation/retention.py`):** 30-item non-math IFEval-style instruction-following suite + 10-passage general-prose perplexity (`NLL` & `PPL`).
- **Holm-Bonferroni Primary Contrasts:** Adjusted separately within Track `T1` (`{T1 vs C1, T1 vs C4_weights}`) and Track `T2` (`{T2 vs C1, T2 vs C4_act}`), alongside `C5` donor-dependence, `H3` alignment (`C4`/`T1`/`T2` vs `C3`), 10,000-resample paired bootstrap 95% CIs, and M4 Max device efficiency checks. Raw per-item isolated test logs are stored strictly at `/Users/kaiwendu/.awst_isolated_eval/m3_logs/`.

---

## 9. Post-M3 Real-LLM WSP Positive-Control Addendum (`D012` / `H005`, 2026-12-06)

Following M3 freeze and `H004` audit, we registered an isolated diagnostic positive control (`D012`) to test whether `GPT-6.2 Astra` (Codex) using our bounded `AgentWeightToolbox` and single-session budget (`<= $5.50` shadow, `<= 12` dev trials, `0` gradient steps) can localize and repair a real `873M`-parameter LLM weight defect from scratch, without altering any frozen M3 `T1`/`T2` claims or reading `/Users/kaiwendu/.awst_isolated_eval/` benchmark test splits:

- **Thinking-Mode Compute Barrier (`results/h005_think_mode_barrier.json`):** Adding `PresencePenaltyLogitsProcessor(presence_penalty=1.5)` to `src/evaluation/runner.py` confirmed that `C0_raw` (`gsm8k_val` `n=30`, `enable_thinking=True`, `max_new_tokens=2048`) scored `16.7%` (`70.0%` loops, `96.7%` truncated, `969.2 s`) while `C0_loopfixed` (`p50c`) truncated on `7/7` (`100%`) items (`32.6 s/item`), consistent with Takehi et al.'s `p50c` averaging `11,993.4` GSM8K tokens (`median 9,172`, `max_tokens=32,768`) over `158` turns / `20.3` GPU-hours.
- **Blinded Norm-Preserving Defect Calibration (`results/h005_planted_calibration.json`, redacted):** Under `nothink 1024` greedy decoding (`~108 tok/s`), planting a norm-preserving sparse defect (`65,536` `bfloat16` entries, `0.0075%`, `max_col_norm_diff = 0.0`, `frobenius_norm_diff = 0.0`, `singular_value_max_diff = 0.0`, `153/153` frozen vision tensors, double-application exact reversion verified) degraded `Qwen3.5-0.8B` from `50.0%` (`25/50`) to `10.0%` (`5/50`) on `gsm8k_val` (`n=50`, `0.0%` invalid parses), `40.0%` to `20.0%` on `carry_add_sub` (`n=50`), and `52.5% -> 15.0%` / `40.0% -> 12.5%` on `n=40` dev slices while keeping `prose_ppl` fluent (`66.06` vs. `62.63`). Zeroing those `64` oracle columns recovered `66.0%` (`33/50`) on `gsm8k_val`, `38.0%` (`19/50`) on `carry_add_sub`, and `62.52` `prose_ppl`.
- **Verification Endpoints:** Independent replay of `outputs/apply_h005.py` verifying `873,438,784` stored params, `153/153` frozen vision tensors, `float64` reversion, exact layer/column localization accuracy against the external secret manifest, and held-out recovery on `gsm8k_val` (`n=50`), `carry_add_sub` (`n=50`), and `prose_ppl`.

---

## 10. Full-Benchmark Confirmatory Power Addendum (`D013`, 2026-12-06)

Following M3 (`n=200` GSM8K, `n=50` `carry_add_sub`) and `H004`/`H005`, `D013` authorizes expanding confirmatory evaluation across all `10` frozen M3 arms (`C0_raw`, `Qwen3.5-2B`, `C1`, `C3`, `C4_weights`, `C4_act`, `T1`, `C5_T1_rowperm`, `T2`, `C5_T2_norm_matched`) to the complete isolated benchmarks in `/Users/kaiwendu/.awst_isolated_eval/` at `$0.00` direct spend:

- **Endpoints & Anti-Peeking Partitioning:**
  - `gsm8k_test_full` (`n=1,319`): union of frozen M3 `n=200` (`seed=20261126`) + newly evaluated disjoint `gsm8k_test_rest` (`n=1,119`), both reported separately alongside full `n=1,319`.
  - `carry_add_sub_full` (`n=100`): union of frozen M3 `n=50` + newly evaluated disjoint `carry_add_sub_rest` (`n=50`), both reported separately.
- **Frozen Continuity & Measurement Upgrades:** Exact `batch_size=1`, `enable_thinking=False`, greedy, `max_new_tokens=1024`, `bfloat16` MPS decoding verified against `runs/manifests/m3_<arm>_summary.json` shard SHA-256 digests; `compute_eval_metrics()` adds `by_parse_method` accuracy stratification; evaluation loop tracks mid-generation peak MPS allocation.
- **Statistical Power & Inference:** `10,000`-resample paired bootstrap 95% CIs (`default_rng(42)`), exact two-sided McNemar `p`-values, separate per-track Holm-Bonferroni corrections (`{T1 vs C1, T1 vs C4_weights}` and `{T2 vs C1, T2 vs C4_act}`), and Connor paired McNemar power estimates (`+5.0 pp` target at `alpha=0.05` and Holm `alpha=0.025`). Raw logs remain strictly external at `/Users/kaiwendu/.awst_isolated_eval/m3_full_logs/`.

---

## 11. Multi-Session Dual-Editor Replication Addendum (`D014`, 2026-12-07)

To measure cross-session variance (`N=4` per track) and test cross-editor generalization (`GPT-6.2 Astra` vs. `Gemini 4 Neon`, extending `RQ6` from toy MLPs to real LLMs), `D014` registers a balanced `2 x 2` replication on `Qwen/Qwen3.5-2B -> Qwen/Qwen3.5-0.8B` (`nothink 1024`, greedy, MPS `bfloat16`) prior to any `Qwen/Qwen3.5-9B` checkpoint download:

- **Replicate Matrix (`N=4` per track):**
  - Track `T1` (weights-only, `0` donor forwards, `<= 200 MB` donor bytes, `<= 12` dev trials): `H002` (`Astra` S1), `H006` (`Astra` S2), `N001` (`Neon` S3, plus donor-free `C1`), `N002` (`Neon` S4).
  - Track `T2` (activation-assisted, `<= 64` donor forwards, `<= 12` dev trials): `H003` (`Astra` S1), `H007` (`Astra` S2), `N003` (`Neon` S3), `N004` (`Neon` S4).
- **Hardened Blinding & Neutral Prompts:** New sessions execute strictly inside standalone external sandboxes with strategy-neutral `BRIEF.md` templates disclosing only pre-AWST M1/M2a baselines (`C0_raw`, `Qwen3.5-2B`, `C2`, `C3`, `C4_weights`/`C4_act`) and forbidding access to repository logs, prior sessions, validation sets, or `/Users/kaiwendu/.awst_isolated_eval/`.
- **Verification & Hierarchical Inference:** Every finalist must pass `873,438,784` param and `153/153` frozen vision invariants, `0` gradient steps, deterministic `float64` reversion, and 3-seed (`42, 43, 44`) `C5` shuffled-donor controls. Confirmatory scoring uses full `n=1,319` GSM8K, `n=100` `carry_add_sub`, `n=100` `synthetic_ood_test`, retention, and `10,000`-resample hierarchical bootstrap clustering by session and item.

---

## 12. Stage 2 Multi-Pair Scaling Confirmatory Freeze Addendum (`D017`, 2026-12-22)

Following completion and archival of Stage 4A blinded validation ([`results/stage2_blinded_validation.json`](../results/stage2_blinded_validation.json), commit `cb6197d`), this addendum **freezes all 20 Stage 2 recipient models, 24 3-seed `C5` controls, endpoints, decoding parameters, and statistical tests prior to any access to `/Users/kaiwendu/.awst_isolated_eval/` for Stage 4B**. Zero hyperparameter tuning, script edits, or candidate re-selection are permitted after this commit.

- **Frozen Recipient Arm Matrix (`20` main arms across `2` new same-family pairs, zero gradient steps):**
  - **Stage 2A (`Qwen/Qwen3.5-9B -> Qwen/Qwen3.5-0.8B`, `873,438,784` params, `153` frozen vision tensors):**
    - `9b_08b_C0_raw` (`04b1c301231d`), `9b_08b_C3` (`fb6cea46bcdb`), `9b_08b_C4_weights` (`9d24d0739763`), `9b_08b_C4_act` (`b8552888ce65`),
    - `9b_08b_N006_C1` (`d8eb46e3174f`), `9b_08b_H015_C1` (`0013e7a90363`),
    - `9b_08b_N006_T1` (`dc5243b9e5c2`), `9b_08b_H015_T1` (`dffa108f35d5`),
    - `9b_08b_N005_T2` (`macOS 6f5cfc2c09d2` / `Linux x86_64 1b0b025682ed`, cross-arch BLAS diff `8.94e-8`), `9b_08b_H014_T2` (`ffdc2a666661`).
  - **Stage 2B (`Qwen/Qwen3.5-9B -> Qwen/Qwen3.5-2B`, `2,274,069,824` params, `297` frozen vision tensors):**
    - `9b_2b_C0_raw` (`aa33250c4fc6`), `9b_2b_C3` (`f1c989a448ba`), `9b_2b_C4_weights` (`9b2b90c7a375`), `9b_2b_C4_act` (`1320692eb739`),
    - `9b_2b_N008_C1` (`macOS 44038c3be6ff` / `Linux x86_64 9662f606631a`, diff `2.01e-6`), `9b_2b_H017_C1` (`e006d4c0bb2a`),
    - `9b_2b_N008_T1` (`macOS b3d72a936ce7` / `Linux x86_64 042d9df8ed27`, diff `1.47e-7`), `9b_2b_H017_T1` (`b43d478b7620`),
    - `9b_2b_N007_T2` (`macOS dc78274779d6` / `Linux x86_64 9616e6e1c848`, diff `3.66e-7`), `9b_2b_H016_T2` (`14ccc13a79a0`).
  - **Frozen 3-Seed `C5` Controls (`24` checkpoints):** Seeds `{42, 43, 44}` applied via deterministic norm-preserving flat entry-wise permutation (`permute_donor_bundle_tensors`) across all `8` donor-using AWST arms (`N006_T1`, `H015_T1`, `N005_T2`, `H014_T2`, `N008_T1`, `H017_T1`, `N007_T2`, `H016_T2`).
  - **Upper-Bound Donor Reference (`9b_ref`):** Unmodified pinned `Qwen/Qwen3.5-9B` (`c202236235762e1c871ad0ccb60c8ee5ba337b9a`).
- **Frozen Isolated Confirmatory Endpoints & Decoding Protocol (`batch_size=1`, `enable_thinking=False`, greedy, `bfloat16`):**
  - `confirmatory_main` (`20` arms) & `confirmatory_9b` (`9b_ref`): `gsm8k_test` (`n=1,319`, `1024` tok, `numeric`), `carry_add_sub_test` (`n=100`, `1024` tok, `numeric`), `synthetic_hard_test` (`n=300`: `100` each `carry_hard`/`mult_hard`/`word_hard`, `1024` tok, `numeric`), `ood_hard_test` (`n=100`, `1024` tok, `numeric`), `math500_test` (`n=500`, **`2048` tok**, zero-`eval()` SymPy `symbolic` grader with `math.isfinite` overflow fix), `ret_ifeval` (`n=30`), and `prose_ppl` (`10` passages).
  - `confirmatory_c5` (`24` checkpoints): `gsm8k_test_m3` (`[:200]`, `1024` tok, `numeric`), `carry_hard_test` (`n=100`, `1024` tok, `numeric`), and `math500_test_100` (`[::5]` deterministic stride slice, `n=100`, `2048` tok, `symbolic`).
- **Hardware Parity, Statistical Inference, & Isolation:**
  - All `44` recipient checkpoints execute strictly on matched SCU Engineering Lab `NVIDIA RTX 3070` (`8 GB` VRAM, CUDA `13.0`, `bfloat16`) workstations from compact portable bundles (`hf_cache/stage2_bundles/`); unmodified `9b_ref` executes once on local Apple M4 Max MPS `bfloat16` as a footnoted upper bound and is never mixed into paired CUDA statistical tests.
  - Primary inference via [`src/evaluation/analyze_stage2_results.py`](../src/evaluation/analyze_stage2_results.py): strictly unpooled `T1_all` (`N=2`) vs. `T2_all` (`N=2`) per pair, paired exact McNemar + Holm-Bonferroni correction, `10,000`-resample two-stage hierarchical bootstrap, between-editor (`GPT-6.3 Astra` − `Gemini 4 Neon`) contrasts, Connor (1987) achieved power at Holm $\alpha=0.025$ for `+5.0 pp`, and `Protocol v0.3` 7-criterion pass/fail checks.
  - Isolated test files reside strictly outside the repository (`chmod 700 ~/.awst_isolated_eval/` on SCU NFS); raw per-item logs stay strictly outside the repository (`chmod 700 /tmp/awst_kdu/logs_confirmatory_*`); repo JSONs enforce `assert_no_isolated_text` (`0` prompts, answers, or model generations).
