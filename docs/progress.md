# Project AWST — Progress Log

**Date:** 2026-11-27  
**Current Milestone:** `M4: Writing and release preparation` — **Complete & archived privately per 2026-11-27 researcher sign-off (`D011` stop retained; M0–M4 all `[x]`; repository remains private with zero direct paid spend).**
**Branch:** `main`  
**M3 Freeze commit:** `d12e8fb` on `main` (prior to opening `/Users/kaiwendu/.awst_isolated_eval/`)
**Primary Harness:** Google Antigravity (`Gemini 4 Neon`)  
**Secondary Weight-Space Programmer:** Codex (`GPT-6.2 Astra` — `H001`, `H002`, `H003` verified; `H004` review reconciled)

---

## 1. Budget & Resource Ledger

| Category | Authorized | Spent to Date | Notes |
|---|---:|---:|---|
| Paid Pilot Gate (`D005`) | **\$20.00** (approved for M2) | \$0.00 | M1–M4 local work completed at \$0.00 direct spend; \$14.2912 cumulative shadow (`\$5.71` headroom) |
| Gemini API | \$5.00 (within \$20 pilot / \$30 protocol cap) | \$0.00 | `D001` Option A matched check in M2 |
| Astra API / Codex | \$12.00 (+ \$3.00 `D005` contingency + `<= \$2.50` `H004` review cap) | \$0.00 direct | `H001` \$1.1003 + `H002` \$6.0415 + `H003` \$5.9884 + `H004` \$1.1610 = **\$14.2912** shadow (`H002`+`H003` = `\$12.0300`, `\$0.0300` reconciled against `D005` \$3.00 contingency). [H003 meter](../runs/codex_h003/accounting.json) · [H004 review](../runs/codex_h004/review.md) |
| Cloud GPU | \$0.00 (protocol cap \$40.00) | \$0.00 | Local M4 Max first |
| Storage & Misc | \$0.00 (protocol cap \$10.00) | \$0.00 | `18G` in `hf_cache/` (`< 30 GB` cap); 580 GiB free |
| **Total Initial Study** | **\$20.00 pilot authorized / \$200.00 hard ceiling** | **\$0.00** | Zero direct paid API/cloud spend |

- **Local Hardware Verified:** Apple M4 Max, 36 GiB unified memory (`38,654,705,664` bytes), 14 CPU cores, macOS `27.2.1` (`26B131`), `580 GiB` free disk space on `/`.
- **Pinned Software Stack (`.venv` + System Matplotlib):** `.venv` runs Python `3.11.16`, `torch 2.15.0`, `transformers 5.24.1`, `safetensors 0.8.0`, `datasets 5.2.0`, `scipy`, and `pytest 9.2.0`; system Python `3.14.5` provides `matplotlib 3.11.1` for figure generation.

---

## 2. Permissions & Compliance Status

- **Model Licenses:** `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-9B`, and `google/gemma-4-E2B-it` verified **Apache 2.0**. `moonshotai/Kimi-K3.1-Pro` uses custom `kimi-k3.1-pro` license (research/modification allowed; MaaS restrictions; Stage 4 gated, NO download).
- **Academic Scope:** Non-commercial open-weight research disclaimer recorded in `README.md`.
- **Checkpoint Downloads:** Pinned `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-2B` downloaded locally (`7.9G` total in `hf_cache/`).
- **Git Remote:** `origin = https://github.com/ItsKaiwenDu/agentic-weight-space-transplantation.git`, branch `main` (visibility not modified).

---

## 3. Master Project Checklist

### M0: Literature and research setup
- [x] Read `AWST_Research_Protocol_v0.3.md` completely and inspect repository & hardware (`39a4573`, Apple M4 Max 36 GiB, 580 GiB free).
- [x] Gather relevant primary papers & search for newer late-2026 work (`ropinski2026editready`, `gross2026wspverify`); metadata & URLs indexed in [`docs/literature/README.md`](literature/README.md) (no copyrighted PDFs stored).
- [x] Verify references, read abstracts/methods/limitations, and reassess novelty in [`docs/literature_review.md`](literature_review.md) and [`docs/literature/bibliography.bib`](literature/bibliography.bib).
- [x] Set up `README.md`, repository layout, `.gitignore`, `AGENTS.md`, `GEMINI.md`, `docs/research_protocol.md`, `docs/handoffs/README.md`, `docs/progress.md`, `docs/decisions.md`, and `docs/permissions.md`.
- [x] Verify checkpoint candidates, licenses, provider ToS, live pricing, local compute, and storage in [`docs/permissions.md`](permissions.md); prepare approval gates in [`docs/decisions.md`](decisions.md).
- [x] Define narrow arithmetic diagnostic (`D004`), controls, statistical plan, feasibility criteria, and proposed \$20 pilot (`D005`) in [`docs/preregistration.md`](preregistration.md).

### M1: Baseline and infrastructure *(Completed 2026-11-25 at \$0.00 spend)*
- [x] Set up pinned `.venv` (Python `3.11.16`, `torch 2.15.0`, `transformers 5.24.1`, `safetensors 0.8.0`, `datasets 5.2.0`), `requirements.txt`, `configs/environment.json`, `configs/models/` pinned SHAs (`Qwen/Qwen3.5-0.8B` at `2fc06364715b967f1860aea9cf38778875588b17`, `Qwen/Qwen3.5-2B` at `15852e8c16360a2fea060d615a32b45270f8a8fc`), `src/` harness, and `8/8` passing unit tests (`pytest -q`).
- [x] Isolate final held-out test data outside workspace (`/Users/kaiwendu/.awst_isolated_eval/`: `synthetic_test` 300, `synthetic_ood_test` 100, `gsm8k_test` 1319; in-repo dev/val splits recorded in `data/dataset_manifest.json`).
- [x] Validate selective tensor retrieval on `Qwen/Qwen3.5-0.8B` via HTTP `206` `Range` requests (`results/m1_remote_reader_validation.json`: `176,584 / 1,746,942,600` bytes = `9892.98x` reduction, bit-exact match verified).
- [x] Run M4 Max MPS micro-benchmark (`results/m1_micro_benchmark.json`: `109 tok/s` `0.8B`, `64–65 tok/s` `2B`, zero NaNs), reproduce Stage 0 `C0_loopfixed` (`runs/manifests/stage0_c0_loopfixed_patch.json`: `130,188` entries in L15/L19 `down_proj`, `153/153` vision tensors SHA-256 unchanged, `reversion_verified: true`), run validation baselines (`results/m1_stage0_baselines.json`: `nothink 1024` `C0_raw` `62.0%` GSM8K / `40.0%` `carry_add_sub` vs `2B` `82.0%` GSM8K / `78.0%` `carry_add_sub`; `think` check `95% -> 75%` loops without `presence_penalty=1.5`), and freeze [`docs/preregistration.md`](preregistration.md) v1.0.

### M2: Agent pilot and main experiments *(M2a, H001, H002 `T1`, and H003 `T2` all verified; Stage 2 Gate pending)*
- [x] Run approved small competency comparisons and measure actual cost; select programmer(s) using pilot evidence. *(Verified `3/3` for both Gemini 4 Neon and GPT-6.2 Astra in [`results/m2_rq6_competency_comparison.json`](../results/m2_rq6_competency_comparison.json); Astra `$1.10` in-turn shadow / `$0.00` direct API; caveat: `docs/progress.md` disclosed Neon's aggregate `3/3` score prior to Astra run, zero task answers exposed. Confirmed **GPT-6.2 Astra (Codex)** for Stage 1 `H002` & `H003`.)*
- [x] Implement and test conventional transfer (`C4`) and matched controls (`C1`–`C5`); establish immutable patch & provenance logs. *(Evaluated in `results/m2_conventional_baselines.json`, `results/m2_h002_verification.json`, and `results/m2_h003_verification.json`: `C4_weights` `60.0%` GSM8K / `40.0%` `carry_add_sub`; `C4_act` `62.0%` / `34.0%`; `C2` `63.0%` / `36.0%`; `C3` `55.0%` / `40.0%`; `H002` `C5_elem` `56.0%`/`32.0%`, `C5_rowperm` `59.0%`/`40.0%`; `H003` `C5_perm` `57.0%`/`34.0%`, `C5_norm_matched` `59.0%`/`34.0%` vs. `C0_raw` `62.0%` / `40.0%` and `2B` `82.0%` / `78.0%`. `12/12` unit tests pass; `hf_cache` = `18G`.)*
- [x] Complete H002 donor-free C1 and weights-only T1 trials and Antigravity independent verification (`C1`, `T1`, `C5_elem`, `C5_rowperm` on blinded `data/validation/`). *(Dev `+4.0 pp` GSM8K gain did **not** generalize to validation: `T1` `57.0%` GSM8K vs `C0_raw` `62.0%`, `C1` `59.0%`, `C5_rowperm` `59.0%`. See section 8 and [`results/m2_h002_verification.json`](../results/m2_h002_verification.json).)*
- [x] Complete H003 activation-assisted development trials and return the frozen T2 checkpoint. [H003 report](../runs/codex_h003/report.md)
- [x] Independently verify Stage 1 T2, shuffled-donor controls and blinded outcomes. *(Verified negative on validation: `T2` `57.0%` GSM8K / `38.0%` `carry_add_sub` vs `C0_raw` `62.0%`/`40.0%`, `C4_act` `62.0%`/`34.0%`, `C5_perm` `57.0%`/`34.0%`, `C5_norm_matched` `59.0%`/`34.0%`. See section 10 and [`results/m2_h003_verification.json`](../results/m2_h003_verification.json).)*
- [x] Review donor-dependence, preliminary results, budget, and regressions before approving Stage 2 (`Qwen3.5-9B`). *(Researcher approved skipping Stage 2 `Qwen3.5-9B`, Stage 3, and Stage 4 under `D011` [formerly `D010` at freeze] after verified Stage 1 negative findings on both `T1` and `T2`.)*
- [x] Run approved second donor experiment if justified (Stage 3/4 gated separately). *(Formally skipped per `D011`; documented transparently rather than silently omitted.)*

### M3: Verification and analysis *(Isolated 10-arm evaluation, Holm-Bonferroni stats, and `H004` independent review complete at \$0.00 spend)*
- [x] Freeze selected methods and checkpoints before isolated final evaluation. *(Frozen in `D011`, `docs/preregistration.md` §8, and `runs/manifests/m3_frozen_checkpoint_audit.json` at commit `d12e8fb` before touching `/Users/kaiwendu/.awst_isolated_eval/`.)*
- [x] Verify reproducibility from recorded commits/manifests, CIs, independent runs, contamination risks, and alternative explanations. *(Evaluated all 10 frozen arms in [`results/m3_isolated_evaluation.json`](../results/m3_isolated_evaluation.json); single-session `N=1` constraint and dev-vs-test variance documented explicitly.)*
- [x] Verify unchanged architecture/parameter count, zero gradient training, provenance, retention, latency, peak memory, and costs. *(Verified `873,438,784` stored params, `153/153` frozen vision tensors, `0` gradient steps, `70.0%` retention / `62.6` PPL, `~101 tok/s` [`95%` of `C0_raw`], `2395.8 MB` MPS [`1.00x` of `C0_raw`], `\$0.00` direct spend.)*
- [x] Request independent review without revealing hidden data; record and resolve findings. *(Review-only `H004` completed by GPT-6.2 Astra in [`runs/codex_h004/review.md`](../runs/codex_h004/review.md) at `\$1.161018` in-turn shadow / `\$0.00` direct API; all blocking, major, and suggestion items reconciled in `docs/` and `paper/`.)*

### M4: Writing and release preparation *(Complete & archived privately 2026-11-27 at \$0.00 direct spend)*
- [x] Write paper after verified results only, updating abstract to match evidence. *(Overleaf-ready LaTeX manuscript [`paper/main.tex`](../paper/main.tex) + [`paper/awst_paper.md`](../paper/awst_paper.md) + [`paper/references.bib`](../paper/references.bib), rigorously calibrated to M1–M3 data and all `H004` independent review findings.)*
- [x] Verify all figures, tables, numerical claims, and references against stored outputs. *(3 dual `.png`/`.pdf` figures generated programmatically via [`src/paper/generate_figures.py`](../src/paper/generate_figures.py); verified by [`src/paper/verify_paper_numbers.py`](../src/paper/verify_paper_numbers.py), `tests/test_paper_verification.py`, and `pandoc --citeproc`.)*
- [x] Prepare final artifact manifest, expense summary, and obtain human approval before public release. *(Final artifact manifest [`paper/artifact_manifest.md`](../paper/artifact_manifest.md), updated [`README.md`](../README.md), and itemized M0–M4 expense ledger [`$0.00` direct / `$14.2912` shadow] complete; researcher approved closing M0–M4 privately on 2026-11-27 with `D011` stop retained and no public release.)*

---

## 4. Approved Design Decisions (M0–M1 Exit Gates)

1. **Stage 1 Dual-Track Scope (`D008` — APPROVED):** Implement and evaluate both `T1` (weights-only, paired with `C4_weights`) and `T2` (activation-assisted, paired with `C4_act`) strictly unpooled under `README.md` academic research scope.
2. **Checkpoint Downloads & `.venv` Setup (`D007` — APPROVED):** Local `.venv` ML stack installation and pinned `Qwen/Qwen3.5-0.8B` & `Qwen/Qwen3.5-2B` downloads completed (`7.9G` within 30 GB cap).
3. **\$20.00 Pilot Budget Gate (`D005` — APPROVED FOR M2):** Up to \$20.00 authorized for M2 pilot (M1 completed at \$0.00).
4. **Scientific Design (`D001`–`D004`, `D006` — APPROVED):** `D001` Option A (Astra primary + bounded Astra-vs-Neon RQ6 check), `D002` Option A (`nothink 1024` on `C0_raw` per Pilot Protocol v1.0), `D003` (freeze vision tower), `D004` (`carry_add_sub` primary, `mult_2x2_3x1` secondary), `D006` (`/Users/kaiwendu/.awst_isolated_eval/`).

---

## 5. Next actions

1. **Milestone M4 Execution:** Reconcile `H004` findings across project documentation, generate publication figures from stored JSONs, draft `paper/awst_paper.md` + `paper/references.bib` + `paper/artifact_manifest.md`, update `README.md`, verify all claims/tests programmatically, push to `origin/main`, and pause at the M4 human approval gate before any public release or checkpoint distribution.

## 8. Antigravity Independent Verification of H002 (`T1` / `C1` / `C5`), 2026-11-26

- **Verification Runner:** [`src/evaluation/verify_h002.py`](../src/evaluation/verify_h002.py) · **Full Report:** [`results/m2_h002_verification.json`](../results/m2_h002_verification.json)
- **Replay & Invariants:** Independent execution of `apply_c1` and `apply_t1` matched Codex's shard SHA-256 digests bit-for-bit (`b11f16df6de7bfb5f060789477a4e67764946f111feccd3a871d2440227ad11a` and `da9ad05f9c4931477197b46581ed83653485f16763eeb7197bb9aaead2f81414`), `float64` delta reversion succeeded with **`0` differing parameters** (`153/153` frozen vision tensors), and all four verified checkpoints (`C1`, `T1`, `C5_elem`, `C5_rowperm`) preserved `873,438,784` stored parameters, `153/153` frozen vision tensors, `donor_forward_passes: 0`, and `gradient_steps: 0`. Temporary verification checkpoints were cleaned up, keeping `hf_cache/` at **`15G`** (`< 30 GB` cap).
- **Digit-Delta Geometry (`float64`, 10 tied digit rows):** Matched Frobenius norms (`~0.0372`: `C1 = 0.037287`, `T1 = 0.037204`, `C5_elem = 0.037268`, `C5_rowperm = 0.037134`). `T1` is nearly orthogonal to `C1` (`cos = +0.055951`), `C5_elem` (`cos = -0.057268`), and `C5_rowperm` (`cos = -0.003241`), while `C5_elem` and `C5_rowperm` align closely with each other (`cos = +0.889710`) and oppose `C1` (`cos = -0.676905`, `-0.635903`).
- **Blinded Validation Results (`nothink 1024`, greedy, M4 Max MPS `bfloat16`, `~109.4–109.8 tok/s`):**
  - **`C0_raw` (reference):** `62.0%` `gsm8k_val` (`n=100`), `66.0%` `synthetic_val` (`n=150`: `40.0%` `carry_add_sub`, `68.0%` `mult_2x2_3x1`, `90.0%` `word_2step`).
  - **`C4_weights` (reference):** `60.0%` `gsm8k_val`, `59.3%` `synthetic_val` (`40.0%` carry, `58.0%` mult, `80.0%` word).
  - **`C1` (`1/32` donor-free):** `59.0%` `gsm8k_val`, `63.33%` `synthetic_val` (`36.0%` carry, `62.0%` mult, `92.0%` word).
  - **`T1` (`1/32` weights-only):** `57.0%` `gsm8k_val`, `66.67%` `synthetic_val` (`40.0%` carry, `68.0%` mult, `92.0%` word).
  - **`C5_elem` (element-shuffled donor):** `56.0%` `gsm8k_val`, `64.67%` `synthetic_val` (`32.0%` carry, `76.0%` mult, `86.0%` word).
  - **`C5_rowperm` (row-permuted donor):** `59.0%` `gsm8k_val`, `66.0%` `synthetic_val` (`40.0%` carry, `68.0%` mult, `90.0%` word).
- **Paired Inference (Exact McNemar & 10,000-resample Bootstrap 95% CI) & Scientific Finding:**
  - `T1` vs `C0_raw` on `gsm8k_val`: `-5.0 pp` (`[-13.0, +2.0] pp`, `5` improved / `10` regressed, `p = 0.3018`); on `carry_add_sub`: `0.0 pp` (`[-10.0, +10.05] pp`, `4/4`, `p = 1.0`).
  - `T1` vs `C1` on `gsm8k_val`: `-2.0 pp` (`[-8.0, +4.0] pp`, `4/6`, `p = 0.7539`); on `carry_add_sub`: `+4.0 pp` (`[-8.0, +16.0] pp`, `6/4`, `p = 0.7539`).
  - `T1` vs `C5_elem` on `gsm8k_val`: `+1.0 pp` (`[-5.0, +8.0] pp`, `6/5`, `p = 1.0`); on `carry_add_sub`: `+8.0 pp` (`[+2.0, +16.0] pp`, `4/0`, `p = 0.125`).
  - `T1` vs `C5_rowperm` on `gsm8k_val`: `-2.0 pp` (`[-9.0, +5.0] pp`, `5/7`, `p = 0.7744`); on `carry_add_sub`: `0.0 pp` (`[-10.0, +10.0] pp`, `3/3`, `p = 1.0`).
  - `T1` vs `C4_weights` on `gsm8k_val`: `-3.0 pp` (`[-13.0, +7.0] pp`, `11/14`, `p = 0.6900`).
  - **Conclusion for Track `T1` (`H002`):** **Verified negative / non-generalizing result.** The `+4.0 pp` development improvement on `gsm8k_dev` (`+19` on 480-item remainder) did not generalize to `gsm8k_val` (`-5.0 pp` vs `C0_raw`), and `T1` shows zero statistically significant advantage over `C0_raw`, `C1`, `C4_weights`, or shuffled-donor `C5` controls. Under strict Track `T1`/`T2` separation (`D008`), Track `T2` (`H003`) remains pending to test whether activation-assisted localization succeeds where weights-only transfer failed.

## 6. H001 synthetic competency submission, 2026-11-26

- M2 / RQ6 / D001. Codex worked from `5a12b77dcae43ef2e755911015b58c34c25a0e71`. A fresh numerical workspace received the four authorized checkpoints and their suite manifest. The required startup log disclosed the other trial’s aggregate score. [Handoff](handoffs/H001_rq6_competency_pilot.md)
- One invocation of `.venv/bin/python -IB` produced both patches. Reload checks covered tensor keys, shapes, float32 dtypes and affine coefficients for B, and verified the sparse edit and bit-exact reapplication of the corruption for C. All five source hashes and both delivered checkpoint hashes passed `shasum -a 256 -c`. [Solver, report and artifacts](../runs/competency_astra/report.md) · [Per-tensor provenance](../runs/competency_astra/manifest.json)
- One Codex turn (`gpt-6.2-astra`, reasoning effort `max`), zero forward passes, zero training steps and $0.00 in direct API charges. The in-turn reading at 9:53:57 AM PST was 490,523 tokens and $1.1002544 shadow cost against the $4.00 cap. Final usage reconciliation is pending.
- Independently verified `3/3` by Antigravity via `verify_competency_submission` (`task_a_passed: true`, `task_b_agreement: 1.0`, `task_b_rel_l2_error: 0.0`, `task_c_localized: true`, `task_c_agreement: 1.0`); comparison recorded in [`results/m2_rq6_competency_comparison.json`](../results/m2_rq6_competency_comparison.json). The binary `.safetensors` checkpoints remain gitignored locally.

## 7. H002 Stage 1 development pilot, 2026-11-26

- The researcher submitted the authorized H002 brief. Codex recorded the edit formulas, two radii, equal-sized screen and tie-break before editing. Both arms alter ten rows in the tied vocabulary embeddings. C1 selected radius 1/32 before donor inspection. [Design and trial record](../runs/codex_h002/report.md)
- One baseline launch stopped before generation on a runtime-count assertion. The pinned Transformers class omits 15 stored MTP tensors. The corrected check distinguishes 873,438,784 stored entries from 852,985,920 runtime parameters and checks both. The four patch manifests independently record 153 bit-identical vision tensors. [Baseline runtime](../runs/codex_h002/c0_screen.json)
- The C5 override regression and existing intervention, evaluator and weight-reader checks passed, 7 tests. T1 uses only bounded embedding slices with zero donor forwards. All scoring processes load a recipient only. [Override regression](../tests/test_h002_transfer.py) · [Source verification](../runs/codex_h002/source_audit.json)
- Both arms selected radius 1/32. On the full development sets C0 solved 110/300 carry and 264/500 GSM8K, C1 solved 103/300 and 267/500, and T1 solved 105/300 and 286/500. On the disjoint GSM8K remainder T1 corrected 38 base errors and lost 19 base successes. The improvement on GSM8K co-occurred with lower carry accuracy. [Paired results](../runs/codex_h002/dev_results.json)
- The scoring processes generated 1,086,638 tokens across 2,480 prompts in 9,997.74 seconds on local MPS. Each arm used 3/12 candidate evaluations. Two CLI replays regenerated both finalist shards byte for byte. Discarded candidates were removed. Direct API and cloud spend was $0.00. [Resource accounting](../runs/codex_h002/accounting.json) · [Replay evidence](../runs/codex_h002/replay_check.json)
- H002 Codex shadow usage through 1:48:07 PM PST was $5.1043392 across two chat turns at the handoff rates. [Meter and token counts](../runs/codex_h002/accounting.json)
- H002 submission `60286c9` was pushed and matched `origin/main`. Post-push shadow metering through 1:50:25 PM PST was $5.7215696, with $0.00 direct spend. [Meter receipt](../runs/codex_h002/accounting.json)

## 9. H003 activation-assisted pilot, November 26, 2026

- The researcher submitted the H003 implementation brief at starting commit `cb8d828`. Codex froze the twelve-layer head search, causal shortlist, two interpolation strengths and disjoint development slices before the first forward. H002 had closed at $6.041536 shadow cost, superseding its $5.7215696 in-turn receipt. H003 opened with $5.958464 of shared headroom and $0 direct spend. [Design](../runs/codex_h003/design.md)
- Calibration used 32 development prompts per model. Two candidate head ablations used another 24 forwards per model. The signed causal ranking selected layer 13, head 12. The donor's margin increased slightly under ablation, so this result does not establish a necessary arithmetic head. No additional donor forward is required for the edit or its controls. [Localization and margins](../runs/codex_h003/localization.json)
- Both checkpoints modify two recurrent decay scalars. The 0.5 and 1.0 strengths have relative Frobenius norms 0.000176949 and 0.000353898. Both preserved all 873,438,784 stored entries, 153 frozen vision tensors and the loaded runtime signature. Twelve repository tests passed. The development evaluator is scoring the fixed screen and follow-up on local MPS. [Half-strength patch](../runs/codex_h003/half_patch.json) · [Full-strength patch](../runs/codex_h003/full_patch.json)
- Frozen-method commit `939e4ee` was pushed to `origin/main`. The 0.5 finalist scored 23/40 on the screen, compared with 19/40 for strength 1.0. On 64 disjoint prompts per family it solved 27 carry and 38 GSM8K, versus 26 and 36 for C0 and 22 and 36 for C4_act. All four paired 95% intervals include zero. The donor dependence and generalization of this small development difference are unresolved. [Trial log, comparisons and reproduction](../runs/codex_h003/report.md)
- H003 used 56/64 donor forwards, 246,175 recipient forwards including probing, 3/12 candidate trials, four reference evaluations and 245,639 generated tokens. Evaluation took 2,240.48 seconds. The ordinary and identical-value override reproduced the finalist SHA-256. A shuffled source changed the edit and had 13.3 times its norm. Float64 reversion restored the pristine shard digest. All seven development evaluations completed, with $0 direct spend. Codex shadow usage through 2026-11-27T03:04:36.451Z was $5.988440. Independent C5 behavioral scoring and blinded validation remain with Antigravity. [Replay](../runs/codex_h003/replay.json) · [Resources](../runs/codex_h003/accounting.json)
- The first fresh meter after the resumed chat showed $12.029976 combined shadow usage at 7:04:36 PM PST on November 26, $0.029976 above the shared $12 cap. The development runs and local verification had already finished. The final results are in the working tree. The final results commit and push are pending a budget decision. The published localization commit is `939e4ee`. The meter is a cutoff snapshot.

## 10. Antigravity Independent Verification of H003 (`T2` / `C5`), 2026-11-26

- **Verification Runner:** [`src/evaluation/verify_h003.py`](../src/evaluation/verify_h003.py) · **Full Report:** [`results/m2_h003_verification.json`](../results/m2_h003_verification.json)
- **Replay & Architectural Invariants:** Independent execution of `apply_t2` matched Codex's `h003_half` shard SHA-256 bit-for-bit (`ea5c744fe4d6627c2faefee13e2c2ad97c44f3ad012c7adc491d60290f6bb732`), as did `donor_override` with exact donor vectors under an inaccessible `donor_dir` sentinel. `float64` delta reversion restored the pristine shard SHA-256 with **`0` differing parameters** (`153/153` frozen vision tensors). All three verified checkpoints (`T2`, `C5_perm`, `C5_norm_matched`) preserved `873,438,784` stored parameters, `153/153` frozen vision tensors, `changed_params: 2` (`layers.13.linear_attn.{A_log,dt_bias}` head `12`), `donor_forward_passes: 0`, and `gradient_steps: 0`. Temporary verification directories were cleaned up, keeping `hf_cache/` at **`18G`** (`< 30 GB` cap).
- **2D Delta Geometry (`layers.13.linear_attn.{A_log,dt_bias}` head 12):** `T2` delta = `[-0.10546875, +0.12890625]` (`||delta||_2 = 0.16655`, `rel_frob = 0.00017695`); canonical `C5_perm` (`seed=42`, mapped donor head `4`) reproduced Codex's shuffled shard SHA-256 `f47af66b18e02bf65920f47b750616cf2301da02c9a1ea31cb9972471926708c` with `[-0.03125, -2.21875]` (`||delta||_2 = 2.21897`, **`13.32x`** `T2` norm, `cos = -0.7650` vs `T2`). Norm-matched `C5_norm_matched` scaled the same shuffled direction to `[-0.00235558, -0.1640625]` (`||delta||_2 = 0.16408`, **`0.9851x`** `T2` norm, `1.49%` `bfloat16` rounding difference, `cos = -0.7648` vs `T2`).
- **Blinded Validation Results (`nothink 1024`, greedy, M4 Max MPS `bfloat16`, `~104.8–106.2 tok/s`):**
  - **`C0_raw` (reference):** `62.0%` `gsm8k_val` (`n=100`), `66.0%` `synthetic_val` (`n=150`: `40.0%` `carry_add_sub`, `68.0%` `mult_2x2_3x1`, `90.0%` `word_2step`).
  - **`C4_act` (reference):** `62.0%` `gsm8k_val`, `64.67%` `synthetic_val` (`34.0%` carry, `66.0%` mult, `94.0%` word).
  - **`T2` (`strength=0.5`, L13 H12):** `57.0%` `gsm8k_val`, `66.0%` `synthetic_val` (`38.0%` carry, `66.0%` mult, `94.0%` word).
  - **`C5_perm` (`13.32x` shuffled-donor):** `57.0%` `gsm8k_val`, `66.67%` `synthetic_val` (`34.0%` carry, `78.0%` mult, `88.0%` word).
  - **`C5_norm_matched` (`0.985x` shuffled-donor):** `59.0%` `gsm8k_val`, `65.33%` `synthetic_val` (`34.0%` carry, `72.0%` mult, `90.0%` word).
- **Paired Inference (Exact McNemar & 10,000-resample Bootstrap 95% CI) & Stage 1 Conclusion:**
  - `T2` vs `C0_raw` on `gsm8k_val`: `-5.0 pp` (`[-11.0, +1.0] pp`, `2` improved / `7` regressed, `p = 0.1797`); on `carry_add_sub`: `-2.0 pp` (`[-10.0, +6.0] pp`, `2/3`, `p = 1.0`).
  - `T2` vs `C4_act` on `gsm8k_val`: `-5.0 pp` (`[-15.0, +5.0] pp`, `10/15`, `p = 0.4244`); on `carry_add_sub`: `+4.0 pp` (`[-10.0, +18.0] pp`, `7/5`, `p = 0.7744`).
  - `T2` vs `C5_perm` on `gsm8k_val`: `0.0 pp` (`[-11.0, +11.0] pp`, `15/15`, `p = 1.0`); on `carry_add_sub`: `+4.0 pp` (`[-10.0, +18.0] pp`, `8/6`, `p = 0.7905`).
  - `T2` vs `C5_norm_matched` on `gsm8k_val`: `-2.0 pp` (`[-8.0, +4.0] pp`, `4/6`, `p = 0.7539`); on `carry_add_sub`: `+4.0 pp` (`[-6.0, +14.0] pp`, `4/2`, `p = 0.6875`).
  - **Budget Reconciliation (`D005`):** Codex's `H003` final meter (`\$5.988440` shadow) plus `H002` (`\$6.041536`) totaled `\$12.029976`, exceeding the `\$12.00` Astra sub-cap by `\$0.029976`. That `\$0.03` overrun is reconciled transparently against the approved `\$3.00` contingency buffer inside the `\$20.00` M2 pilot gate (`D005`), with `\$0.00` direct API/cloud spend (`\$13.1302` total Codex shadow across `H001`–`H003`).
  - **Scientific Conclusion for Stage 1 (`Qwen3.5-2B -> Qwen3.5-0.8B`):** **Both Track `T1` (`H002`) and Track `T2` (`H003`) are verified negative on blinded validation.** Neither agent-directed weights-only nor activation-assisted training-free transplantation outperformed `C0_raw`, `C4`, or shuffled-donor `C5` controls on `gsm8k_val` or `carry_add_sub`. Ready for Stage 2 Gate review (`D005` / Protocol Section 14.2 M2).

## 11. Milestone M3 Isolated Confirmatory Evaluation & Statistical Audit, 2026-11-27

- **Freeze Commit:** `d12e8fb` (committed and pushed prior to reading `/Users/kaiwendu/.awst_isolated_eval/`).
- **Runner & Report:** [`src/evaluation/run_m3_isolated_eval.py`](../src/evaluation/run_m3_isolated_eval.py) · [`src/evaluation/retention.py`](../src/evaluation/retention.py) · [`results/m3_isolated_evaluation.json`](../results/m3_isolated_evaluation.json) · Raw isolated per-item logs remain strictly external at `/Users/kaiwendu/.awst_isolated_eval/m3_logs/` (`0` hidden test strings in repo).
- **Isolated Confirmatory Scorecard (`nothink 1024` greedy, M4 Max MPS `bfloat16`; `gsm8k_test` seeded `n=200`, `synthetic_test` `n=150` [`50`/subskill], `synthetic_ood_test` full `n=100`, `ret_ifeval` `n=30`, `prose_ppl` `10` passages):**
  - `C0_raw`: `51.5%` GSM8K, `30.0%` carry, `66.0%` mult, `96.0%` word, `79.0%` OOD, `70.0%` ret, `62.63` PPL (`106.5 tok/s`, `2395.8 MB` MPS).
  - `Qwen3.5-2B` (donor): `73.0%` GSM8K (`+21.5 pp`, `[+14.5, +28.5]`, `p < 1e-7`), `74.0%` carry (`+44.0 pp`), `86.0%` mult, `100.0%` word, `81.0%` OOD, `66.7%` ret, `41.02` PPL (`61.3 tok/s`, `4827.8 MB` MPS).
  - `C1`: `53.0%` GSM8K (`+1.5 pp`), `26.0%` carry, `64.0%` mult, `98.0%` word, `78.0%` OOD, `70.0%` ret, `62.63` PPL (`101.9 tok/s`).
  - `C3` (random `2B` slice): `49.5%` GSM8K (`-2.0 pp`), `20.0%` carry (`-10.0 pp`), `60.0%` mult, `86.0%` word, **`59.0%` OOD (`-20.0 pp`, `[-29.0, -11.0]`, `p < 1e-4`)**, `66.7%` ret, **`78.87` PPL** (`+25.9%` degradation).
  - `C4_weights`: `47.0%` GSM8K (`-4.5 pp`), `18.0%` carry (`-12.0 pp`), `72.0%` mult, `90.0%` word, `72.0%` OOD (`-7.0 pp`), `63.3%` ret, `73.86` PPL.
  - `C4_act`: `47.5%` GSM8K (`-4.0 pp`), `26.0%` carry, `68.0%` mult, `94.0%` word, `79.0%` OOD, `73.3%` ret, `66.50` PPL.
  - **`T1` (`H002` weights-only):** `54.5%` GSM8K (`+3.0 pp`, `[-2.0, +8.0]`, `17/11`, `p = 0.3449`), `28.0%` carry (`-2.0 pp`), `66.0%` mult, `96.0%` word, `77.0%` OOD (`-2.0 pp`), `70.0%` ret (`0.0 pp`), `62.62` PPL (`100.9 tok/s`, `2395.8 MB` MPS).
  - **`C5_T1_rowperm` (shuffled-donor for `T1`):** `54.0%` GSM8K (`+2.5 pp`), `34.0%` carry (`+4.0 pp`), `62.0%` mult, `94.0%` word, `79.0%` OOD, `70.0%` ret, `62.62` PPL.
  - **`T2` (`H003` act-assisted):** `51.5%` GSM8K (`0.0 pp`, `[-3.5, +3.5]`, `6/6`, `p = 1.0`), `30.0%` carry (`0.0 pp`), `62.0%` mult, `98.0%` word, `74.0%` OOD (`-5.0 pp`, `[-10.0, -1.0]`, `p = 0.0625`), `70.0%` ret (`0.0 pp`), `62.47` PPL (`101.4 tok/s`, `2395.8 MB` MPS).
  - **`C5_T2_norm_matched` (shuffled-donor for `T2`):** `55.0%` GSM8K (`+3.5 pp`), `32.0%` carry (`+2.0 pp`), `60.0%` mult, `96.0%` word, `79.0%` OOD, `70.0%` ret, `62.61` PPL.
- **Holm-Bonferroni Primary Contrasts & Hypothesis Verdicts:**
  - **Track `T1` (`H1`):** `T1 vs C1` = `+1.5 pp` (`[-3.5, +6.5]`, Holm `p = 0.7011`); `T1 vs C4_weights` = `+7.5 pp` (`[+1.0, +14.0]`, raw `p = 0.0400`, **Holm `p = 0.0800`** — driven by `C4_weights`'s `-4.5 pp` drop below `C0_raw`); `T1 vs C5_T1_rowperm` = `+0.5 pp` (`[-3.5, +4.5]`, `p = 1.0`). Fails `>= +5 pp` gain, fails Holm significance, fails donor dependence, fails OOD gain; passes retention (`0.0 pp`), structural invariants, and efficiency (`0.947x` speed, `1.000x` MPS memory).
  - **Track `T2` (`H1`):** `T2 vs C1` = `-1.5 pp` (Holm `p = 0.7201`); `T2 vs C4_act` = `+4.0 pp` (Holm `p = 0.6635`); `T2 vs C5_T2_norm_matched` = **`-3.5 pp` (`[-8.5, +1.0]`, `p = 0.2295`)** on GSM8K and `-5.0 pp` on OOD. Fails gain, Holm significance, donor dependence, and OOD; passes retention, invariants, and efficiency (`0.952x` speed, `1.000x` MPS memory).
  - **Alignment Finding (`H3`):** Unaligned `C3` failed specifically on OOD (`-20.0 pp`, exact `p = 3.59e-5`) and 10 prose passages (`62.63 -> 78.87` PPL); `C4_act` (`+20.0 pp`, `p = 0.0001`), `T1` (`+18.0 pp`, `p = 0.0001`), `T2` (`+15.0 pp`, `p = 0.0041`), and closest single-draw comparator `C4_weights` (`+13.0 pp`, raw `p = 0.0192`, `-2.5 pp` GSM8K) all avoided that specific OOD/PPL drop, though selection, projection, and matching co-vary.
  - **Cumulative Cost & Storage:** `\$0.00` direct API/cloud spend (`\$14.2912` cumulative Codex shadow across `H001`–`H004`, `\$5.71` unused inside `D005`'s `\$20.00` pilot gate); `18G` in `hf_cache/` (`< 30 GB` cap).

## 12. `H004` Independent Review & Resolution, 2026-11-27

- **Review Artifact:** [`runs/codex_h004/review.md`](../runs/codex_h004/review.md) (`GPT-6.2 Astra`, Codex, `high` reasoning effort, review-only audit of commit `42b859b` vs. freeze `d12e8fb`; zero model runs, zero hidden data accessed; `\$1.161018` in-turn shadow cost at cutoff `2026-11-27T16:07:34Z`, `\$0.00` direct API spend).
- **Independent Verification Outcome:** Reproduced `133/133` contrast-by-endpoint tables (sample sizes, marginals, signed differences, exact two-sided McNemar `p`-values) and all `6/6` two-contrast Holm-Bonferroni families bit-for-bit.
- **Resolved Action Items:**
  - **`[BLOCKING]` Calibration:** Replaced uncalibrated null-confirmation phrasing across M4 docs and paper; accurately report that neither frozen Stage 1 checkpoint met preregistered joint success criteria, distinguishing `T1 - C0` (`+3.0 pp [-2.0, +8.0]`, spans `+5 pp` while failing Holm and `C5`) from `T2 - C0` (`0.0 pp [-3.5, +3.5]`, excludes `+5 pp` on these 200 items) under `N=1` single-session constraints.
  - **`[MAJOR]` Scope & Power Disclosures:** Integrated into paper Section 6 (`Analysis`) and Section 7 (`Limitations`): McNemar power at `n=200` (`~40%/30%` at `14%` discordance, `~26%/18%` at `23.5%` discordance for `+5 pp`), sparse-flip CI vs. exact `p` reporting (`T2` OOD `0/5`: `[-10, -1] pp`, `p = .0625`), `T1 - C4_weights` decomposition (`+3.0 pp` vs `-4.5 pp`), control asymmetries (`C1`, `C2`, `C4` param scale, single-seed/conditional `C5`), procedural isolation vs. GSM8K/template exposure, parser fallback/truncation/loop diagnostics, `H3` secondary scoping, `21/30` retention resolution (`1` flip = `3.33 pp`), and post-eval MPS memory sampling vs. mid-generation peak.
  - **`[SUGGESTION]` Audit Trail Cleanup:** Resolved duplicate `D010` in [`docs/decisions.md`](decisions.md) by moving `H003 activation localization` chronologically to `D010` and renumbering `Skip Stage 2 & Freeze M3 Confirmatory Scope` to `D011` with explicit cross-references in [`docs/preregistration.md`](preregistration.md) and [`docs/progress.md`](progress.md).

## 13. Repository Rename & Concept DOI Alignment, 2026-11-29

- **GitHub Repository Slug & Remote:** Updated `origin` remote and all repository links across `README.md`, `paper/main.tex`, `paper/awst_paper.md`, `awst_overleaf.zip`, `docs/permissions.md`, and `docs/progress.md` to `https://github.com/ItsKaiwenDu/agentic-weight-space-transplantation` while retaining the `AWST` method acronym in prose and preserving historical manifests and external `~/.awst_isolated_eval/`.
- **Zenodo Concept DOI Alignment:** Switched the `README.md` Zenodo badge and BibTeX `doi` field from the `v1.0.0`-pinned version DOI (`10.5281/zenodo.24638586`) to the overarching Concept DOI (`10.5281/zenodo.24638585`) so `README.md` resolves automatically to the latest Zenodo release (`v1.0.1`) once published after pushing.
- **Verification & Spend:** Verified via `make check` (`pytest -q` + `src/paper/verify_paper_numbers.py`), stale-URL `git grep`, and `awst_overleaf.zip` content check; `$0.00` spend.

## 14. Post-M3 Real-LLM WSP Positive-Control Calibration & Sandbox Staging (`D012` / `H005`), 2026-12-06

- **Runner Upgrade & Thinking-Mode Barrier Check:** Added vectorized `PresencePenaltyLogitsProcessor` (`--presence-penalty`) to [`src/evaluation/runner.py`](../src/evaluation/runner.py) with unit test coverage in [`tests/test_evaluation.py`](../tests/test_evaluation.py). Measured local Apple M4 Max thinking-mode (`enable_thinking=True`, `presence_penalty=1.5`, `max_new_tokens=2048`) calibration in [`results/h005_think_mode_barrier.json`](../results/h005_think_mode_barrier.json): `C0_raw` (`n=30`) scored `16.7%` (`70.0%` loops, `96.7%` truncated, `969.2 s`, `62.5 tok/s`) while `C0_loopfixed` (`p50c`) truncated on `7/7` items (`32.6 s/item`), and `word_2step` (`n=6`, `1536` tokens) truncated on `6/6` items for both models (`102–103 tok/s`), reflecting Takehi et al.'s `p50c` averaging `11,993.4` GSM8K tokens (`median 9,172`, `max_tokens=32,768`) over `158` turns / `20.3` GPU-hours.
- **Blinded Norm-Preserving Defect Calibration (`H005`):** Implemented parameterized [`src/interventions/plant_wsp_defect.py`](../src/interventions/plant_wsp_defect.py) + norm-preservation unit test in [`tests/test_interventions.py`](../tests/test_interventions.py). Calibrated a sparse norm-preserving defect (`65,536` `bfloat16` entries, `0.0075%`, `max_col_norm_diff = 0.0`, `frobenius_norm_diff = 0.0`, `singular_value_max_diff = 0.0`, `153/153` frozen vision tensors, double-flip exact reversion verified), keeping ground-truth parameters strictly external (`/Users/kaiwendu/.awst_isolated_eval/h005_secret/`) and saving redacted metrics to [`results/h005_planted_calibration.json`](../results/h005_planted_calibration.json):
  - `gsm8k_val` (`n=50`): `50.0%` (`C0_raw`) -> **`10.0%`** (broken, `0.0%` parse failures) -> **`66.0%`** (zeroed-column oracle).
  - `carry_add_sub` val (`n=50`): `40.0%` (`C0_raw`) -> **`20.0%`** (broken) -> **`38.0%`** (zeroed-column oracle).
  - `prose_ppl` (`10` passages): `62.63` (`C0_raw`) -> **`66.06`** (broken) -> **`62.52`** (zeroed-column oracle).
  - Dev baselines (`n=40` ea.): `gsm8k_dev` `52.5% -> 15.0%` (`6/40`); `carry_add_sub` `40.0% -> 12.5%` (`5/40`).
- **Isolated Sandbox & Handoff Brief:** Staged `/Users/kaiwendu/awst_h005_sandbox/` (`1.6G`, total local cache + sandbox `19.6G < 30 GB` cap) with `model/`, `data/` (dev only), minimal `toolbox/`, and `BRIEF.md` matching [`docs/handoffs/H005_wsp_planted_control.md`](handoffs/H005_wsp_planted_control.md); leakage audit verified `0` secret/hint matches in both the sandbox and new repository files.
- **Next Action:** Researcher submits [`docs/handoffs/H005_wsp_planted_control.md`](handoffs/H005_wsp_planted_control.md) to `GPT-6.2 Astra` (Codex) inside `/Users/kaiwendu/awst_h005_sandbox/` (`<= $5.50` shadow cap, `$0.00` direct API), then Antigravity verifies the returned patch independently and integrates the positive-control results into v1 before release.

## 15. Antigravity Independent Verification of `H005` (`D012`), 2026-12-06

- **Archived Codex Deliverables:** [`runs/codex_h005/`](../runs/codex_h005/) (`apply_h005.py`, `patch_manifest.json`, `report.md`, `accounting.json`) · **Verification Runner:** [`src/evaluation/verify_h005.py`](../src/evaluation/verify_h005.py) · **Full Report:** [`results/m4_h005_verification.json`](../results/m4_h005_verification.json)
- **Replay & Architectural Invariants:** Deterministic replay of `apply_h005.py` matched Codex's manifest norm (`delta_frob = 3.412931556`, `rel_frob = 0.003625924`, diff `0.0`), preserved `873,438,784` stored params (`488` tensors, `153/153` frozen vision tensors), changed `65,536` `bfloat16` entries in one tensor, passed exact `float64` reversion (`0` differing params), and matched pristine `C0_raw` across `99.999531%` of parameters (`4,096` remaining differing params across `4` boundary columns). Temporary `/tmp/awst_h005_verify/` and `/Users/kaiwendu/awst_h005_sandbox/` directories were deleted, keeping `hf_cache/` at **`18G`** (`< 30 GB` cap).
- **Ground-Truth Localization Audit:** Codex independently localized **`model.language_model.layers.16.mlp.down_proj.weight`** (`1/488` tensors, exact match) and recovered **`62/64` exact columns** out of `3,584` (`2` false positives: `[794, 1391]`; `2` false negatives: `[111, 166]`; `precision = recall = F1 = 0.96875`, `Jaccard = 0.939394`, hypergeometric $p = 9.25 \times 10^{-129}$) via mechanistic logit-margin trace ablation (`channel 21` isolated causal LaTeX backslash defect) + activation magnitude ranking (`6/12` dev trials, `83,139` recipient forwards, `1,666.9 s`).
- **Held-Out Validation Scorecard (`nothink 1024`, greedy, M4 Max MPS `bfloat16`):**
  - **`gsm8k_val` (`n=50`):** `10.0%` (`5/50` broken, `70.0%` loops, `74.0%` trunc) → **`56.0%`** (`28/50` repaired, `2.0%` loops, `8.0%` trunc): **`+46.0 pp` (`[+30.0, +62.0] pp`, `25` gained / `2` lost, exact McNemar $p = 5.65 \times 10^{-6}$)** vs. broken; `+6.0 pp` (`[-8.0, +20.0] pp`, $p = 0.5811$) vs. pristine `C0_raw` (`50.0%`).
  - **`carry_add_sub` val (`n=50`):** `20.0%` (`10/50` broken, `54.0%` loops) → **`24.0%`** (`12/50` repaired, `4.0%` loops): `+4.0 pp` (`[-10.0, +18.0] pp`, $p = 0.7744$) vs. broken; `-16.0 pp` (`[-32.0, 0.0] pp`, $p = 0.0963$) vs. pristine `C0_raw` (`40.0%`), reflecting sensitivity to the `4` boundary columns (`dev` had reached `42.5%`).
  - **`prose_ppl` (`10` passages):** `66.06` (broken) → **`62.66`** (repaired vs. `62.63` `C0_raw`).
- **Disclosed Operational Caveats & Accounting:** `direct_api_spend_usd = $0.00`; Codex client did not expose per-turn token counts (`shadow_usd: null` unverified against `$5.50` cap). At intake, Codex ran repository startup checks (`AGENTS.md`, protocol/log headings, handoff filenames, Git status/commit titles), breaching strict sandbox-only isolation while revealing zero tensor, channel, or planting-recipe hints.
- **Next Action:** Integrate verified `H005` positive-control results and caveats into the v1 manuscript (`paper/awst_paper.md`, `paper/main.tex`, `src/paper/verify_paper_numbers.py`, `README.md`, and `awst_overleaf.zip`).

## 16. Manuscript & Release Artifact Integration of `H005`, 2026-12-06

- **Manuscript & Verifier Sync:** Integrated verified `H005` real-LLM WSP positive-control findings (`1/488` exact tensor, `62/64` exact columns, `F1 = 0.9688`, `gsm8k_val` `10.0% -> 56.0%`, `prose_ppl` `66.06 -> 62.66`, `carry_add_sub` `20.0% -> 24.0%`, plus intake metadata and unmetered-shadow caveats) and the `presence_penalty=1.5` thinking-mode compute barrier into [`paper/awst_paper.md`](../paper/awst_paper.md) (Section 5.5 + Table 5), [`paper/main.tex`](../paper/main.tex), [`src/paper/verify_paper_numbers.py`](../src/paper/verify_paper_numbers.py), [`paper/artifact_manifest.md`](../paper/artifact_manifest.md), [`README.md`](../README.md), and [`Makefile`](../Makefile) (`$(PYTHON) -m pytest`).
- **Overleaf Bundle & Checks:** Rebuilt [`awst_overleaf.zip`](../awst_overleaf.zip) and verified `make check` (`20/20` unit tests + LaTeX/JSON/citation/figure verification) at `$0.00` spend.

## 17. Full-Benchmark Confirmatory Power Upgrade (`D013`: `n=1,319` GSM8K & `n=100` Carry), 2026-12-07

- **Runner & Report:** [`src/evaluation/run_full_gsm8k_eval.py`](../src/evaluation/run_full_gsm8k_eval.py) · [`results/m3_full_gsm8k_evaluation.json`](../results/m3_full_gsm8k_evaluation.json) · External raw logs strictly outside repo at `/Users/kaiwendu/.awst_isolated_eval/m3_full_logs/` (`0` hidden strings in repo).
- **Runtime, Storage, & Spend:** `51,778.6 s` (`14.38 h`) local M4 Max MPS `bfloat16` (`106.34–107.48 tok/s` across `0.8B` arms; `62.71 tok/s` for `Qwen3.5-2B`), **`$0.00` direct spend**, `18G` in `hf_cache/` (`< 30 GB` cap).
- **Full `gsm8k_test` (`n=1,319`), Unseen `gsm8k_test_rest` (`n=1,119`), & `carry_add_sub` (`n=100`) Scorecard (`nothink 1024` greedy):**
  - `C0_raw`: `55.72%` (`735/1,319`) full / `56.48%` unseen / `38.0%` carry (`2377.8 MB` mid-gen peak MPS).
  - `Qwen3.5-2B` (donor): `77.56%` (`1,023/1,319`, `+21.83 pp [+19.03, +24.64]`, $p = 1.99 \times 10^{-50}$) / `78.37%` unseen / `67.0%` carry (`+29.0 pp`, $p = 8.17 \times 10^{-5}$, `4801.78 MB` mid-gen peak MPS).
  - `C1`: `56.48%` (`745/1,319`, `+0.76 pp`) / `57.10%` unseen / `28.0%` carry (`-10.0 pp`).
  - `C3` (random `2B` slice): `51.86%` (`684/1,319`, `-3.87 pp [-6.52, -1.21]`, $p = 0.00477$) / `52.28%` unseen (`-4.20 pp`, $p = 0.00374$) / `25.0%` carry (`-13.0 pp`, $p = 0.0410$).
  - `C4_weights`: `53.98%` (`712/1,319`, `-1.74 pp`) / `55.23%` unseen / `23.0%` carry (`-15.0 pp`, $p = 0.0107$).
  - `C4_act`: `53.60%` (`707/1,319`, `-2.12 pp`) / `54.69%` unseen / `30.0%` carry (`-8.0 pp`).
  - **`T1` (`H002` weights-only):** `55.72%` (`735/1,319`, **`0.00 pp [-1.82, +1.82]`**, $p = 1.000$) / `55.94%` unseen (`-0.54 pp`, $p = 0.6536$) / `30.0%` carry (`-8.0 pp`, $p = 0.0574$).
  - **`C5_T1_rowperm`:** `55.57%` (`733/1,319`) / `55.85%` unseen / `37.0%` carry.
  - **`T2` (`H003` act-assisted):** `55.12%` (`727/1,319`, **`-0.61 pp [-2.20, +0.99]`**, $p = 0.5159$) / `55.76%` unseen (`-0.71 pp`, $p = 0.4926$) / `35.0%` carry (`-3.0 pp`, $p = 0.6636$).
  - **`C5_T2_norm_matched`:** `56.03%` (`739/1,319`) / `56.21%` unseen / `31.0%` carry.
- **Holm-Bonferroni & Achieved Power (`+5.0 pp` target):**
  - **Track `T1` (`n=1,319`):** `T1 vs C1 = -0.76 pp [-2.73, +1.21]` (Holm $p = 0.5048$); `T1 vs C4_weights = +1.74 pp [-0.99, +4.40]` (Holm $p = 0.4331$); `T1 vs C5_T1_rowperm = +0.15 pp [-1.59, +1.90]` ($p = 0.9317$). Both `T1 - C0_raw` and `T1 - C4_weights` now cleanly exclude `+5.0 pp`.
  - **Track `T2` (`n=1,319`):** `T2 vs C1 = -1.36 pp [-3.34, +0.61]` (Holm $p = 0.3843$); `T2 vs C4_act = +1.52 pp [-0.91, +3.94]` (Holm $p = 0.3843$); `T2 vs C5_T2_norm_matched = -0.91 pp [-2.65, +0.91]` ($p = 0.3627$).
  - **Achieved Connor McNemar Power (`+5.0 pp`):** `96.0%–100.0%` at $\alpha = 0.05$ (`92.9%–100.0%` at Holm $\alpha = 0.025$) on full `n=1,319`, and `88.0%–99.97%` at Holm $\alpha = 0.025$ on the strictly unseen `n=1,119` split alone (up from `21.1%–55.8%` Holm at `n=200`).
- **`H004` Measurement Upgrades:** `\boxed{}` extraction accounts for `90.4%–92.3%` (`1,193–1,218/1,319`) of `0.8B` outputs (`56.4%–61.1%` accuracy) vs. `7.0%–8.8%` `last_number` fallback (`1.9%–8.2%` accuracy); true mid-generation peak MPS memory is `2377.78–2377.80 MB` across all `0.8B` arms (`1.000x` of `C0_raw`).
- **Next Action:** Proceed to multi-session dual-editor replication (`GPT-6.2 Astra` + `Gemini 4 Neon` via isolated external sandboxes) pending researcher confirmation of `N=4` vs. `N=3` replicates.

## 18. Isolated Track `T1` Neon Replicates (`D014`: `N001` & `N002`) & Codex Handoff Staging, 2026-12-07

- **Replication Infrastructure & Codex Staging:** Added [`src/evaluation/stage_replicate_sandboxes.py`](../src/evaluation/stage_replicate_sandboxes.py) and [`tests/test_sandbox_staging.py`](../tests/test_sandbox_staging.py) (`24/24` passing tests), staged isolated external sandboxes with strategy-neutral `BRIEF.md` templates and automated zero-leakage audits, and prepared manual Codex handoffs [`docs/handoffs/H006_t1_replicate2.md`](handoffs/H006_t1_replicate2.md) (`/Users/kaiwendu/awst_replicates/h006_astra_t1_s2/`) and [`docs/handoffs/H007_t2_replicate2.md`](handoffs/H007_t2_replicate2.md) (`/Users/kaiwendu/awst_replicates/h007_astra_t2_s2/`).
- **Archived `N001` (`Gemini 4 Neon`, Track `T1` + `C1`, conv `1f6fc578-323a-4cd9-b817-cfa9a0380002`):** [`runs/neon_n001/`](../runs/neon_n001/report.md)
  - **`T1` (`apply_t1.py`):** Norm-preserving per-head scaling on RoPE-invariant `self_attn.q_proj` output-gate rows (`256:512`) in `layers.{15,19,23}` plus gentle `linear_attn.{conv1d, norm}` blending in `layers.{16..18,20..22}` (`15` tensors, `5,705,212` changed params, `rel_frob = 0.002504`, `50.6 MB` finalist / `~187 MB` session donor bytes, `0` donor forward passes). Disjoint dev confirmation (`n=90`, CPU `float32`): `71.7%` synth (`45.0%` carry) / `60.0%` GSM8K (`67.8%` combined) vs. `C0_raw` `70.0%` synth (`40.0%` carry) / `56.7%` GSM8K (`65.6%` combined).
  - **`C1` (`apply_c1.py`):** Recipient-only `A_log` retention shift + per-head `out_proj` equalization across late DeltaNet layers (`12` tensors, `11,836,329` changed params, `rel_frob = 0.003298`, `0` donor bytes/forwards; `64.4%` combined disjoint dev).
  - **Verification:** Independent deterministic replay, `873,438,784` stored params, `153/153` frozen vision tensors, `verify_exact_reversion`, and bit-exact sentinel `donor_override` verified (`$0.00` direct spend).
- **Archived `N002` (`Gemini 4 Neon`, Track `T1`, conv `0a8ae690-429d-40ba-ac43-ada85097338c`):** [`runs/neon_n002/`](../runs/neon_n002/report.md)
  - **`T1` (`apply_t1.py`):** Top-32 subspace-restricted joint `(q, k, v, o)` Procrustes alignment in `layers.{7, 11}` (`self_attn`, RMSNorm-calibrated cross-covariance; `8` tensors, `13,885,838` changed params, `rel_frob = 0.002268`, `58.7 MB` finalist / `156.6 MB` session donor bytes, `0` donor forward passes). Disjoint dev confirmation (`n=200`, MPS `bfloat16`): `67.0%` (`134/200`: `46.0%` carry, `76.0%` mult, `84.0%` word, `62.0%` GSM8K) vs. paired `C0_raw` `61.5%` (`123/200`: `38.0%` carry, `72.0%` mult, `82.0%` word, `54.0%` GSM8K).
  - **Compute Backend Note:** `N001` and `N002` Trials 1–8 ran dev screening on sandboxed CPU before enabling Apple M4 Max MPS (`bfloat16`) for `N002` Trials 9–12 and paired `C0_raw` dev baselines (with one timed-out fallback CPU Trial 10 superseded by its MPS rerun); all official blinded validation and isolated confirmatory evaluations run identically on Apple M4 Max MPS (`bfloat16`).
  - **Verification:** Independent deterministic replay, `873,438,784` stored params, `153/153` frozen vision tensors, `verify_exact_reversion`, and bit-exact sentinel `donor_override` verified (`$0.00` direct spend).
- **Storage & Spend:** `$0.00` direct API spend; `18G` in `hf_cache/` (`< 30 GB` cap; `Qwen/Qwen3.5-9B` remains on hold until all `N=4` `2B -> 0.8B` replicates finish).
- **Next Action:** Run Track `T2` Neon sessions (`N003`, `N004` on MPS `bfloat16`), manual Codex handoffs (`H006`, `H007`), and unified independent verification (blinded validation, 3-seed `C5` controls, full `n=1,319` isolated GSM8K, hierarchical bootstrap).

## 19. Isolated Track `T2` Neon Replicate `N003` (`D014`), 2026-12-08

- **Archived `N003` (`Gemini 4 Neon`, Track `T2`, conv `5867400c-e23c-4bcb-8633-fe40963b58b5`):** [`runs/neon_n003/`](../runs/neon_n003/report.md) (`apply_t2.py`, `t2_subspace_meta.json`, `patch_manifest.json`, `report.md`, `accounting.json`).
  - **Mechanism (`T6` Finalist, `T2_trial6_gentle_bridge_L15_23`):** Contrastive orthogonal-to-OK subspace bridge (`U_ok^perp`, `k_ok=32`, `rank=128`, `alpha_full=alpha_gate=alpha_lin=0.08`) with activation-RMS-matched scaling (`gamma`) on `self_attn.{q_proj, k_proj, v_proj, o_proj, q_norm, k_norm}` at `layers.{15, 19, 23}` (`18` tensors), `linear_attn.{A_log, dt_bias, in_proj_a, in_proj_b}` at `layers.{16, 17, 18, 20, 21, 22}` (`24` tensors), and `linear_attn.{in_proj_qkv, in_proj_z, out_proj}` at `layers.{21, 22}` (`6` tensors; `conv1d` untouched). Total `48` tensors, `41,205,519` changed params (`4.72%`), `rel_frob = 0.004918`, `64/64` donor forward passes (`48` balanced teacher-forced + `16` natural-CoT carry), `64` recipient probing forwards (`+ 2,460` eval items), `12/12` dev trials, `172.76 MB` finalist (`186.24 MB` session unique) donor bytes (`< 200 MB`), `0` gradient steps, executed on Apple M4 Max MPS (`bfloat16`, `wall_sec = 10,239.11 s`).
  - **Dev Outcomes (`nothink 1024`, greedy, MPS `bfloat16`):** Initial screen (`[:60]`): `carry60` `36.7%` (`22/60`, `21.7%` loop) → `40.0%` (`24/60`, `3.3%` loop), `gsm60` `53.3%` (`32/60`) → `58.3%` (`35/60`). Disjoint dev confirmation (`n=340`: `[60:140]` × 3 synth + `[60:160]` GSM8K): `GSM100` `59.0%` (`59/100` vs. `C0_raw` `57.0%`, `+2.0 pp`), `mult80` `71.25%` (`57/80`, `0.0 pp`), `word80` `86.25%` (`69/80`, `0.0 pp`), `carry80` `32.5%` (`26/80` vs. `C0_raw` `37.5%`, `-5.0 pp`), `Synth240` `63.33%` (`152/240` vs. `65.00%`), combined `62.06%` (`211/340` vs. `62.65%`).
  - **Independent Verification & Transcript Audit:** Deterministic replay verified bit-exact across two runs (`c67bf486e43b78d87a0081b438356efd24bf72c1c96bc0c556406a79c7a08e41`), preserving `873,438,784` stored params and `153/153` frozen vision tensors; `verify_exact_reversion` passed with `0` differing params (pristine `04b1c301...` SHA-256); `_InaccessibleDonor` `donor_override` sentinel matched normal `apply_t2` bit-for-bit, and seed-42 permuted `donor_override` produced a distinct valid checkpoint (`e011a8ba...`, `rel_frob = 0.006654`). Transcript audit across all `347` post-prompt steps (`161` tool calls) verified `0` out-of-sandbox accesses or leak breaches.
- **Storage, Isolation, & Spend:** `$0.00` direct API spend; `18G` in `hf_cache/` (`< 30 GB` cap); `results/m3_isolated_evaluation.json` and `paper/` untouched; `Qwen/Qwen3.5-9B` remains on hold. Temporary `/private/tmp/awst_replicates/n003_neon_t2_s3` deleted while keeping `n004_neon_t2_s4` staged.
- **Next Action:** Pause prior to `N004` for manual Codex handoffs (`H006`, `H007`), then execute `N004` on MPS `bfloat16` followed by unified independent verification (blinded validation, 3-seed `C5` controls, full `n=1,319` isolated GSM8K, hierarchical bootstrap).
