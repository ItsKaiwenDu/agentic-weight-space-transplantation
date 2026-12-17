# Agentic Weight-Space Transplantation on Language Models

**Author:** Kaiwen Du (College of Arts and Sciences, Santa Clara University)  
**Date:** December 16, 2026

## Abstract

Recent work shows that AI agents can inspect a language model's weights and apply targeted edits without training. We test whether frontier coding agents can go further and *transplant* mathematical reasoning from a larger donor model (`Qwen/Qwen3.5-2B`) into a smaller, fixed-architecture recipient (`Qwen/Qwen3.5-0.8B`) with zero gradient updates—a paradigm we term **Agentic Weight-Space Transplantation (AWST)**.

Under a preregistered protocol targeting grade-school math, we run a balanced $N=4$ per-track replication ($2 \times 2$ across `GPT-6.3 Astra` and `Gemini 4 Neon`) comparing two strictly unpooled tracks: **weights-only AWST** (`T1`, zero donor forward passes) and **activation-assisted AWST** (`T2`, $\le 64$ donor forward passes), alongside two donor-free self-edits (`C1`), unedited (`C0_raw`), random-slice (`C3`), algorithmic (`C4_weights`, `C4_act`), and 24 three-seed scrambled-donor controls (`C5`). Across the full isolated GSM8K test set ($n=1{,}319$, 94.9%–99.9% Connor power at Holm $\alpha=0.025$), neither track transferred genuine math capability: `T1` averaged **54.38%** ($-$1.35 pp vs. `C0_raw` **55.72%**, hierarchical 95% CI [$-$3.15, +0.47], $p=0.146$) and `T2` averaged **55.97%** (+0.25 pp, [$-$1.55, +2.08], $p=0.812$), while `C1` averaged 54.55% ($-$1.18 pp) and the donor reached **77.56%**. Every individual arm excluded a +5.0 pp gain (maximum upper 95% CI bound +3.64 pp on `N004_T2`), and both editors converged to indistinguishable near-null GSM8K transfer (<0.7 pp apart). One apparent carry-arithmetic jump (`H008_T1`: 56.0% vs. 38.0%, $p=0.0039$) was matched identically by its donor-free control (`H008_C1`: 56.0%, $p=0.0029$) via formatting-token damping with zero donor bytes, while scrambled-donor controls showed alignment sensitivity without yielding positive transfer above `C0_raw`. Conversely, unaligned donor copying (`C3`) suffered a $-$20.0 pp out-of-distribution collapse (**59.0%**) and +16.24 perplexity increase (**78.87** vs. **62.63**) that sparse and aligned edits avoided. Finally, in a strictly blinded real-LLM positive control (`H013`) planting a norm-preserving 64-column sign flip into `Qwen/Qwen3.5-0.8B`, `GPT-6.3 Astra` localized the exact 1/488 tensor and 64/64 columns ($F_1 = 1.0000$, $p = 7.41 \times 10^{-139}$) and restored pristine weights bit-for-bit (`0` differing parameters; GSM8K validation 10.0% $\rightarrow$ 50.0%, +40.0 pp, $p = 3.59 \times 10^{-5}$), ruling out harness incapacity and isolating cross-model transplantation as the core barrier. We also verify bit-exact HTTP 206 byte-range retrieval (9,892.98x byte reduction).

---

## 1. Introduction

Transferring specialized capabilities from large pretrained language models into compact on-device models ordinarily requires gradient-based fine-tuning, knowledge distillation, or large-scale activation-driven pruning and merging [@fan2026apm; @cui2026transport]. Recent work on **Weight-Space Programming (WSP)** demonstrates that frontier reasoning models can directly inspect serialized weight matrices, write interpretable weight programs, and execute surgical parameter edits that alter downstream behavior [@takehi2026sparks; @li2026weightcode]. In the motivating case study, Takehi et al. [@takehi2026sparks] reported raising `Qwen3.5-0.8B` GSM8K accuracy from 13.8% to 67.1% by subtracting a single vector direction across 131,072 MLP entries (0.016% of parameters).

Yet single-model WSP repairs primarily *unblock* latent capabilities by suppressing repetitive reasoning loops rather than importing missing circuits [@takehi2026sparks]. Moreover, follow-up replication warns that frontier LLMs succeed most reliably when reading or writing shallow input-layer representations rather than deep internal algorithms [@goworek2026replicating], and that standard empirically risk-minimized (ERM) checkpoints resist direct weight perturbation unless trained specifically for editability [@ropinski2026editready]. Whether an autonomous AI programmer can extend WSP across model boundaries—identifying stronger circuits in a larger *donor*, resolving width and basis mismatches, and transplanting that capability into a fixed-architecture *recipient* without gradient descent—remains untested under multi-session, high-power controls.

We investigate five research questions for AWST:

- **RQ1 (Primary feasibility):** Can AI agents selectively identify, adapt, and transplant grade-school math reasoning from a larger donor (`Qwen/Qwen3.5-2B` [@qwen2026qwen35_2b]) into a smaller fixed-architecture recipient (`Qwen/Qwen3.5-0.8B` [@qwen2026qwen35_08b]) without gradient-based training?
- **RQ2 (Agent vs. algorithm):** Does agent-directed transplantation (`T1`, `T2`) outperform matched conventional algorithmic transfer (`C4_weights`, `C4_act`)?
- **RQ3 (Donor vs. self-repair):** Does donor access outperform donor-free agent weight editing of the recipient alone (`C1`)?
- **RQ4 (Selective remote weight access):** Can bounded HTTP 206 byte-range requests fetch and verify target weight slices without downloading full multi-gigabyte model shards?
- **RQ5 (Cross-editor comparison):** How do two frontier agent editors (`GPT-6.3 Astra` and `Gemini 4 Neon`) compare under identical strategy-neutral isolation on both synthetic weight-space competency tasks and the balanced $N=4$ per-track real-LLM AWST matrix?

To pass our preregistered feasibility bar, a transplanted track had to gain at least +5 percentage points (pp) over `C0_raw` on isolated GSM8K (and improve carry arithmetic), beat both donor-free `C1` and algorithmic `C4` under track-level Holm-Bonferroni correction, outperform scrambled-donor `C5` controls, generalize to out-of-distribution (OOD) word problems, preserve non-math instruction-following within 3 pp, and keep the recipient architecture completely unchanged.

**Contributions and Scope.** This study makes four contributions: (1) a preregistered, strictly isolated dual-track protocol separating weights-only (`T1`) and activation-assisted (`T2`) AWST from reasoning-loop confounds across a balanced $N=4$ per-track matrix (`GPT-6.3 Astra` $N=2$ vs. `Gemini 4 Neon` $N=2$); (2) full-benchmark confirmatory evidence ($n=1{,}319$ GSM8K, 94.9%–99.9% Connor power at Holm $\alpha=0.025$) ruling out +5.0 pp math transfer across all 10 frozen arms (spanning 9.2K to 41.2M edited parameters) while revealing that the sole +18.0 pp carry gain is reproduced identically without donor weights (`H008_C1` = `H008_T1` = 56.0%); (3) 24 three-seed scrambled-donor controls (`C5`) distinguishing donor-alignment sensitivity from genuine capability gain, alongside evidence that aligned and sparse edits avoid the $-$20.0 pp OOD collapse and +16.24 perplexity penalty of unaligned copying (`C3`), plus 9,892.98x HTTP 206 byte reduction; and (4) strictly blinded toy (`H012`) and real-LLM (`H013`) positive controls demonstrating 64/64 exact column localization ($F_1=1.0000$) and bit-exact pristine restoration (0 differing parameters), establishing that single-model surgical weight debugging succeeds where cross-model AWST stalls.

---

## 2. Related Work

**Weight-Space Programming and Verification.** Takehi et al. [@takehi2026sparks] introduced Weight-Space Programming (WSP), showing GPT-6 Astra could write small policy networks and locate loop-inducing MLP directions in `Qwen3.5-0.8B` via bounded slice inspection and development forward passes, while noting cross-model circuit grafting as future work. Concurrent studies sharpen both the promise and boundaries of WSP. *WeightCode* [@li2026weightcode] shows LLMs can synthesize reusable closed-form weight-editing programs conditioned on task demonstrations, though cross-seed transfer was examined only within identical architectures. Goworek et al. [@goworek2026replicating] replicate WSP on synthetic tasks and show that LLM weight reading relies heavily on decoding input-layer weight patterns rather than mechanistic comprehension of deeper circuits, a direct warning for weights-only transplantation (`T1`). Ropinski and Kranz [@ropinski2026editready] find that standard ERM vision networks resist direct LLM edits unless pretrained with *Edit-Ready Training*, and Gross [@gross2026wspverify] combines WSP with formal verification to detect policy regressions. AWST operationalizes non-training verification via bit-exact structural invariants, `float64` reversion tests, and held-out retention suites.

**Training-Free Model Merging and Cross-Scale Transfer.** Independently trained networks occupy distinct coordinate bases and permutation symmetries, causing naive averaging or index-matched slicing to degrade performance unless neurons are aligned by weights or activations, as shown in *Git Re-Basin* [@ainsworth2023gitrebasin] and *ZipIt!* [@stoica2024zipit]. Extending to heterogeneous widths and architectures without gradient training, *Activation-Prune-Merge (APM)* [@fan2026apm] prunes salient donor dimensions from task-conditioned activation maps and merges them into smaller recipients, while *Transport and Merge* [@cui2026transport] computes neuron correspondences across distinct architectures via Optimal Transport over calibration activations. Consequently, training-free cross-scale transfer is not novel by itself; rather, AWST tests whether *agent-directed* inspection and closed-form adaptation can match or surpass algorithmic alignment baselines (`C4`) while preserving donor-specific utility (`T1`/`T2` > `C5`).

**Safetensors Remote Metadata Parsing.** Hugging Face [@huggingface2026safetensors] documents inspecting Safetensors tensor headers via HTTP `Range` requests (`bytes=0-7` length prefix followed by JSON metadata). AWST evaluates whether exact HTTP 206 byte-range fetching can materialize isolated weight tensors without downloading entire multi-gigabyte checkpoints.

---

## 3. Method

### 3.1 Operational Definitions and Track Separation

Following our preregistered protocol, we enforce four core rules for AWST:

- **Donor (`Qwen/Qwen3.5-2B`):** Pretrained open-weight checkpoint demonstrating superior mathematical reasoning (+21.83 pp isolated GSM8K lead over the recipient at $n=1{,}319$).
- **Recipient (`Qwen/Qwen3.5-0.8B`):** Smaller fixed-architecture checkpoint whose existing parameter tensors may be updated into derived directories without changing parameter count (873,438,784 stored entries), tensor shapes, layer count (24 text layers), tokenizer, or runtime graph, and with zero gradient or backpropagation steps.
- **Weights-Only Track (`T1`):** The editing agent may inspect donor and recipient checkpoint metadata, summary statistics, and bounded tensor slices ($\le 200$ MB payload cap) and run recipient forward passes on development prompts, but executes **zero donor forward passes**.
- **Activation-Assisted Track (`T2`):** A strictly separate track permitting bounded donor forward passes ($\le 64$ prompts) on development data alongside weight inspection. Tracks `T1` and `T2` run in isolated agent sessions under separate manifests and are never pooled.

### 3.2 Hardened Sandbox Isolation, Toolbox, and Reproducibility

Every replicate session ran inside a fresh external sandbox containing APFS copy-on-write clones of the pinned pristine checkpoints, development splits only (`data/development/`), a self-contained `toolbox/`, and a word-for-word identical strategy-neutral brief clarified with iterative hypothesis-test-revise discipline (`D016`) and up to 12 development candidate trials. Automated pre-run leakage audits and post-run full-transcript audits verified zero access to the parent repository, prior sessions, validation data, or external isolated test splits.

Agents inspect checkpoints through `AgentWeightToolbox`, which enforces byte-read budgets, forward-pass counters, and tensor-slice limits so raw multi-million-entry matrices are never serialized into prompt context. Every patch writes derived `.safetensors` shards without mutating cached checkpoints, preserving 873,438,784 parameters and bit-exact SHA-256 invariance across all 153 multimodal vision tensors. Independent replay scripts verify deterministic shard reproduction, `float64` delta reversion (0 differing parameters), and `_InaccessibleDonor` `donor_override` sentinel execution.

### 3.3 Agent Intervention Catalog (10 Frozen `D015` Arms) and Control Arms

Across all 8 core AWST sessions (`H008`–`H011` by `GPT-6.3 Astra`; `N001`–`N004` by `Gemini 4 Neon`) plus the 2 paired donor-free `C1` sessions (`H008_C1`, `N001_C1`), both editors conducted deep multi-hypothesis searches (9–12 dev trials, 69.1–186.2 MB donor reads in `T1`/`T2`, 64/64 donor forwards in `T2`) spanning every text-backbone family (embeddings, Gated DeltaNet, full attention, and SwiGLU MLPs):

| Arm | Track | Editor | Trials | Target Families | Tensors | Changed Params (`rel_frob`) | Closed-Form Mechanism |
|---|---|---|---:|---|---:|---:|---|
| `H008_T1` | `T1` | Astra 6.3 | 9/12 | Tied `embed_tokens` (9 layout rows) | 1 | 9,204 (3.06e-4) | SPD Gram mix (0.5) + radial coupling gain (0.8491) |
| `H009_T1` | `T1` | Astra 6.3 | 9/12 | SwiGLU L14,17,18,22 + `embed` (10 ops) | 13 | 37,095 (5.48e-4) | Procrustes-aligned SwiGLU ($\alpha=0.22$) + operator-digit |
| `N001_T1` | `T1` | Neon | 10/12 | Full-attn L15,19,23 `q_proj` + DeltaNet L16–22 | 15 | 5,705,212 (2.50e-3) | Norm-preserving head scale + `conv1d`/`norm` blend |
| `N002_T1` | `T1` | Neon | 12/12 | Full-attn L7,11 (`q,k,v,o`) | 8 | 13,885,838 (2.27e-3) | Top-32 RMSNorm-calibrated joint Procrustes alignment |
| `H010_T2` | `T2` | Astra 6.3 | 11/12 | Full-attn L7,11,23 `v_proj` | 3 | 1,484,730 (8.60e-4) | Digit-contrast ridge transfer ($\alpha=0.40, \lambda=0.10$) |
| `H011_T2` | `T2` | Astra 6.3 | 9/12 | DeltaNet L1,2,4,6,18,20 (8 heads) | 24 | 17,511 (1.02e-3) | Digit-conditioned decay, `in_proj_a`, & `conv1d` |
| `N003_T2` | `T2` | Neon | 12/12 | Full-attn L15,19,23 + DeltaNet L16–22 | 48 | 41,205,519 (4.92e-3) | Contrastive $U_{\text{ok}}^{\perp}$ subspace ridge bridge ($\alpha=0.08$) |
| `N004_T2` | `T2` | Neon | 11/12 | All 18 DeltaNet layers (`A_log,dt,a,b`) | 72 | 578,070 (5.73e-3) | $\alpha=0.45$ gate blend + rank-64 ridge on `in_proj_{a,b}` |
| `H008_C1` | `C1` | Astra 6.3 | 5/12 | Tied `embed_tokens` (9 layout rows) | 1 | 9,216 (4.10e-4) | Donor-free gain scaling (0.84 / 0.78) on layout tokens |
| `N001_C1` | `C1` | Neon | 4/12 | DeltaNet L16–22 `A_log` + `out_proj` | 12 | 11,836,329 (3.30e-3) | Donor-free retention shift + per-head equalization |

We compare all 10 arms against five fixed reference baselines reused verbatim from our M3/`D013` evaluation (`C0_raw`, `Qwen3.5-2B`, `C3` random 2B slice [173.20M params, `rel_frob` = $1.12 \times 10^{-2}$], `C4_weights` [172.51M, $1.00 \times 10^{-2}$], `C4_act` [168.33M, $4.41 \times 10^{-3}$]; Stage 0 also calibrated `C0_loopfixed` with 130,188 changed params [@takehi2026sparks]) plus 24 three-seed scrambled-donor controls (`C5` across seeds `{42, 43, 44}` using `_InaccessibleDonor`, permuting rows of `embed_tokens.weight`, columns of `mlp.down_proj.weight`, and axis 0 of all other donor tensors).

### 3.4 Remote Selective Safetensors Retrieval

Our HTTP `Range` client reads the 8-byte header-length prefix (`bytes=0-7`), parses the JSON metadata header (`bytes=8-59847`), and fetches only exact tensor byte spans over HTTP 206 Partial Content responses [@huggingface2026safetensors].

---

## 4. Experimental Setup

- **Harnesses & Isolation:** `Gemini 4 Neon` coordinated infrastructure, baselines, independent verification, and `N001`–`N004`. `GPT-6.3 Astra` (Codex, reasoning effort `max`) executed `H008`–`H013` via researcher-mediated manual handoffs. Earlier exploratory `GPT-6.2 Astra` pilot runs (`H001`–`H007`) and `H008` Attempt 1 remain transparently archived in repository history and `docs/progress.md`.
- **Hardware & Cache:** Apple M4 Max (36 GiB unified memory, 14 CPU cores) in PyTorch MPS `bfloat16` (`batch_size=1`), keeping local disk cache at **18 GB** (< 30 GB cap). `Qwen/Qwen3.5-0.8B` holds `873,438,784` stored / `852,985,920` active runtime params (153 frozen vision tensors).
- **Loop-Free Decoding:** Greedy no-thinking decoding (`enable_thinking=False`, `max_new_tokens=1024`) cut `C0_raw` GSM8K loops from 95.0% to 2.0%, lifted validation pass@1 from 25.0% (`think 2048`) to 62.0%, and preserved a +20.0 pp GSM8K / +38.0 pp carry lead for `2B`.
- **Datasets & Statistical Plan:** Stage A blinded validation used `gsm8k_val` ($n=100$) and `synthetic_val` ($n=150$). Stage B isolated confirmatory evaluation ran on external `<external_eval_dir>/` (`gsm8k_test` $n=1{,}319$ = $200$ pre-frozen `seed=20261126` + $1{,}119$ unseen remainder; `carry_add_sub` $n=100$; `synthetic_ood_test` $n=100$; `30`-item IFEval retention; `10`-passage prose perplexity across 557 predicted tokens), with 3-seed `C5` evaluated on `gsm8k_test_m3` ($n=200$) and `carry_add_sub` ($n=100$). We report exact McNemar $p$-values, Connor (1987) power, 10,000-resample item-cluster and two-stage hierarchical bootstrap 95% CIs, and track-isolated Holm-Bonferroni corrections.

---

## 5. Results

### 5.1 Calibration, HTTP 206 Retrieval, and Strictly Blinded Toy Competency

| Evaluation / Metric | `C0_raw` (0.8B) | `C0_loopfixed` (`p50c`) | `Qwen3.5-2B` (Donor) | Notes / Reference |
|---|---:|---:|---:|---|
| `gsm8k_val` ($n=100$, `nothink 1024`) | 62.0% | 56.0% | 82.0% (+20.0 pp) | Calibration baseline |
| `carry_add_sub` ($n=50$, `nothink 1024`) | 40.0% | 30.0% | 78.0% (+38.0 pp) | Primary synthetic diagnostic |
| `mult_2x2_3x1` / `word_2step` ($n=50$ ea.) | 68.0% / 90.0% | 62.0% / 92.0% | 86.0% / 100.0% | `word_2step` near ceiling |
| `think 2048` GSM8K ($n=20$, no `pres_pen`) | 25.0% (95% loop) | 30.0% (75% loop) | — | Both 100% trunc. (103–104 tok/s) |
| `RQ5` Blinded Toy Suite (`H012` vs. Neon) | Neon: 3/3 (0.0 L2) | Astra 6.3: 3/3 (0.0 L2) | — | 1 turn, 0 fwds, `$0.00` direct |
| HTTP 206 Retrieval (`Qwen 0.8B`) | 176,584 / 1,746,942,600 B | **9,892.98x red.** | `bit_exact_match: true` | `input_layernorm` + `down_proj` slice |

### 5.2 Stage A Blinded Validation Across All 10 Frozen Arms

On blinded validation (`data/validation/`, $n=100$ GSM8K, $n=150$ synthetic), `T1` averaged **59.25%** GSM8K ($-$2.75 pp vs. 62.0% `C0_raw`) and **41.00%** carry (+1.00 pp), `T2` averaged **61.50%** GSM8K ($-$0.50 pp) and **39.00%** carry ($-$1.00 pp), and donor-free `C1` averaged **64.00%** GSM8K (+2.00 pp) and **47.00%** carry (+7.00 pp; `H008_C1` reached 52.0% carry and 75.3% synthetic, $p=0.0201$).

![Stage A blinded validation vs. Stage B full isolated confirmatory Pass-at-1 across all 10 D015 arms](figures/fig1_split_trajectory.png)

### 5.3 Stage B Full Isolated Confirmatory Scorecard ($n=1{,}319$ GSM8K)

| Arm | Track | Editor | GSM8K `1319` | $\Delta$ vs. `C0_raw` (95% CI, $p$) | Unseen `1119` | Carry `100` | OOD `100` | Ret `30` | PPL | `tok/s` |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `C0_raw` | Base | — | 55.72% | — | 56.48% | 38.0% | 79.0% | 70.0% | 62.63 | 107.32 |
| `Qwen3.5-2B` | Donor | — | **77.56%** | +21.83 [+19.03, +24.64] (1.99e-50) | **78.37%** | **67.0%** | **81.0%** | 66.7% | 41.02 | 62.71 |
| `C3` | Rand `2B` | — | 51.86% | $-$3.87 [$-$6.52, $-$1.21] (0.0048) | 52.28% | 25.0% | **59.0%** | 66.7% | **78.87** | 106.72 |
| `C4_weights` | `C4` | — | 53.98% | $-$1.74 [$-$4.55, +1.06] (0.2448) | 55.23% | 23.0% | 72.0% | 63.3% | 73.86 | 107.48 |
| `C4_act` | `C4` | — | 53.60% | $-$2.12 [$-$4.85, +0.68] (0.1456) | 54.69% | 30.0% | 79.0% | 73.3% | 66.50 | 107.41 |
| `H008_T1` | `T1` | Astra 6.3 | 54.97% | $-$0.76 [$-$3.11, +1.59] (0.5646) | 55.85% | **56.0%** | 76.0% | 70.0% | 62.88 | 108.56 |
| `H009_T1` | `T1` | Astra 6.3 | 54.28% | $-$1.44 [$-$3.26, +0.38] (0.1374) | 54.51% | 35.0% | 75.0% | 66.7% | 62.49 | 104.74 |
| `N001_T1` | `T1` | Neon | 53.98% | $-$1.74 [$-$3.71, +0.23] (0.1017) | 54.60% | 32.0% | 82.0% | 70.0% | 62.43 | 104.65 |
| `N002_T1` | `T1` | Neon | 54.28% | $-$1.44 [$-$4.02, +1.14] (0.2913) | 55.32% | 43.0% | 73.0% | 66.7% | 64.77 | 104.54 |
| `H010_T2` | `T2` | Astra 6.3 | 54.89% | $-$0.83 [$-$2.73, +1.06] (0.4307) | 55.41% | 39.0% | 75.0% | 66.7% | 62.65 | 104.73 |
| `H011_T2` | `T2` | Astra 6.3 | 56.41% | +0.68 [$-$1.21, +2.58] (0.5360) | 56.75% | 33.0% | 79.0% | 73.3% | 62.63 | 104.69 |
| `N003_T2` | `T2` | Neon | 55.72% | +0.00 [$-$1.97, +1.90] (1.0000) | 56.39% | 28.0% | 75.0% | 66.7% | 62.14 | 104.71 |
| `N004_T2` | `T2` | Neon | 56.86% | +1.14 [$-$1.29, +3.64] (0.3862) | 57.46% | 37.0% | 76.0% | 70.0% | 62.86 | 103.30 |
| `H008_C1` | `C1` | Astra 6.3 | 54.66% | $-$1.06 [$-$3.34, +1.21] (0.3975) | 55.05% | **56.0%** | 74.0% | 70.0% | 62.96 | 104.68 |
| `N001_C1` | `C1` | Neon | 54.44% | $-$1.29 [$-$3.56, +0.99] (0.2904) | 55.05% | 34.0% | 77.0% | 66.7% | 63.18 | 104.60 |

- **Unpooled Hierarchical Contrasts ($n=1{,}319$ GSM8K):** `T1_all` ($N=4$) averaged **54.38%** ($-$1.35 pp vs. `C0_raw`, two-stage hierarchical 95% CI [$-$3.15, +0.47], $p=0.1458$; $-$0.17 pp vs. `C1_all`, Holm $p=1.0000$; +0.40 pp vs. `C4_weights`, Holm $p=1.0000$). `T2_all` ($N=4$) averaged **55.97%** (+0.25 pp vs. `C0_raw`, [$-$1.55, +2.08], $p=0.8116$; +1.42 pp vs. `C1_all`, Holm $p=0.1562$; +2.37 pp vs. `C4_act`, uncorrected $p=0.0412$, Holm $p=0.0824$). `C1_all` ($N=2$) averaged **54.55%** ($-$1.18 pp vs. `C0_raw`). Connor power at Holm $\alpha=0.025$ reached **94.89%–99.94%** vs. `C0_raw` (88.98%–97.55% vs. track `C4`).
- **Between-Editor (`GPT-6.3 Astra` $-$ `Gemini 4 Neon`):** Track `T1` GSM8K **+0.49 pp** ([$-$1.67, +2.65], $p=0.6612$); Track `T2` GSM8K **$-$0.64 pp** ([$-$3.03, +1.67], $p=0.6102$).
- **Carry Arithmetic:** `H008_T1` (+18.0 pp, 56.0%, $p=0.0039$) and donor-free `H008_C1` (+18.0 pp, 56.0%, $p=0.0029$) match identically ($p=1.0000$), while `T1_all` averaged 41.50% (+3.50 pp) and `T2_all` averaged 34.25% ($-$3.75 pp).

![Stage B isolated confirmatory contrasts, hierarchical CIs, and 3-seed C5 sensitivity](figures/fig2_m3_forest_contrasts.png)

![Edit scale vs. OOD robustness and prose fluency across all 10 D015 arms, C4, and C3](figures/fig3_edit_magnitude_vs_ood_ppl.png)

### 5.4 Three-Seed `C5` Controls and Preregistered Criteria

Across 24 three-seed `C5` checkpoints, `T1` outperformed paired `C5` by +18.92 pp on `gsm8k_test_m3` ($p=0.0084$) and +25.50 pp on carry ($p=0.0002$), and `T2` by +14.63 pp ($p=0.0226$) and +11.33 pp ($p=0.0404$). However, absolute `C5` scores (`H008_T1` 1.50% GSM8K / 0.00% carry; `N004_T2` 11.83% GSM8K / 8.33% carry) show this reflects donor-alignment sensitivity rather than positive math transfer above `C0_raw`. Both tracks passed **4/7** preregistered criteria (`C5` alignment dependence, retention $\le 3$ pp loss, structural invariants, device efficiency within 10%) and missed **3/7** (+5 pp GSM8K gain, Holm-significant `C1`+`C4` advantage, positive OOD gain), at **`$0.00`** direct API/cloud spend and **18 GB** local cache.

### 5.5 Strictly Blinded Real-LLM WSP Positive Control (`H013`)

In an external sandbox with strict blinding, `GPT-6.3 Astra` localized a planted norm-preserving 64-column sign flip (`65,536` params, 0.0075%) to `model.language_model.layers.16.mlp.down_proj.weight` (**1/488** exact tensor) and recovered **64/64 exact columns** ($F_1 = \text{Jaccard} = 1.0000$, $p = 7.41 \times 10^{-139}$, `1/12` trials, `36,065` forwards, `937.9 s`), achieving **bit-exact pristine restoration** (**`0` differing parameters** out of 873,438,784), lifting `gsm8k_val` ($n=50$) from **10.0% $\rightarrow$ 50.0%** (+40.0 pp, $p = 3.59 \times 10^{-5}$), `carry_add_sub` from **20.0% $\rightarrow$ 40.0%** (+20.0 pp, $p = 0.00635$), and prose perplexity from **66.06 $\rightarrow$ 62.63**.

---

## 6. Analysis & Conclusion

Across a balanced, dual-editor, high-power evaluation of `Qwen/Qwen3.5-2B` $\rightarrow$ `Qwen/Qwen3.5-0.8B` ($N=4$ per track across `GPT-6.3 Astra` and `Gemini 4 Neon`, $n=1{,}319$ GSM8K, 24 three-seed `C5` controls), training-free AWST did not transfer mathematical reasoning across model scales even across edits spanning 9.2K to 41.2M parameters. Both frontier editors converged within 0.7 pp of `C0_raw`, the sole +18.0 pp carry jump proved donor-free formatting cleanup (`H008_C1` = `H008_T1` = 56.0%), and `H013` demonstrated exact 64/64 surgical restoration—pinpointing incompatible multi-layer ERM representations rather than harness capability as the core barrier to gradient-free cross-model transplantation.

---

## References

See [`references.bib`](references.bib) for complete BibTeX entries (`@takehi2026sparks`, `@fan2026apm`, `@cui2026transport`, `@li2026weightcode`, `@goworek2026replicating`, `@ainsworth2023gitrebasin`, `@stoica2024zipit`, `@ropinski2026editready`, `@gross2026wspverify`, `@qwen2026qwen35_08b`, `@qwen2026qwen35_2b`, `@qwen2026qwen35_9b`, `@google2026gemma4e2b`, `@moonshot2026kimik31pro`, `@huggingface2026safetensors`).
