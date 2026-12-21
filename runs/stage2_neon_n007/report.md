# AWST Stage 2B (`Qwen3.5-9B` -> `Qwen3.5-2B`) — Track `T2` Research Report (`n007_neon_9b_2b_t2`)

## 1. Executive Summary

- **Session ID:** `n007_neon_9b_2b_t2`
- **Transfer Pair:** `Qwen/Qwen3.5-9B` (32 layers, `hidden=4096`, `intermediate=12288`, `16Q/4KV` full-attn, `16K/32V` DeltaNet, untied embeddings) $\to$ `Qwen/Qwen3.5-2B` (24 layers, `hidden=2048`, `intermediate=6144`, `8Q/2KV` full-attn, `16K/16V` DeltaNet, tied embeddings, 297 frozen vision tensors).
- **Track & Constraints:** Track `T2` (activation-assisted, strictly training-free, `0` gradient steps, $\le 64$ donor forward passes, $\le 200\text{ MB}$ donor bytes accessed and in `donor_tensors_used`, $\le 12$ candidate dev trials).
- **Finalist Method:** **Subspace-Confined Orthogonal Procrustes Transplantation (SCOPT)** targeting the peak-alignment final-layer shared vocabulary-readout SwiGLU MLP projection (`D-L31.mlp.down_proj.weight` $\to$ `R-L23.mlp.down_proj.weight`, rank $k=64$, blend $\alpha=0.12$, exact subspace Frobenius norm preservation).
- **Key Scientific Findings (Reported Honestly):**
  1. **Cross-Scale Representation Geometry:** Paired teacher-forced probing on 32 dev math prompts revealed remarkably strong cross-scale linear alignment (`CKA = 0.90–0.955`, held-out Ridge $R^2(D \to R) = 0.81\text{–}0.96$) across layers, with internal operator alignment peaking sharply at the **final layer (`R-L23 <-> D-L31`)** immediately preceding the shared 248,320-token vocabulary readout (`mlp.down_proj` $R^2(D \to R) = 0.8192$, `self_attn.o_proj` $R^2(D \to R) = 0.7295$, `self_attn.v_proj` head Procrustes cosine $0.978\text{–}0.986$).
  2. **The Nullspace-Shrinkage Bug & SCOPT Solution:** Naive cross-scale ridge projection $(1-\alpha)W_r + \alpha(A W_d B)$ shrinks $W_r$ on the uncalibrated nullspace $(I - P_{\text{in}})$ and inflates probe-subspace norms under norm matching (catastrophically increasing unseen NLL by $+0.59$ on `mlp.down_proj`). Confining updates strictly to an orthonormal rank-$k$ input/output bi-subspace via partial isometries (`SCOPT`) eliminated nullspace collateral damage and produced **clear donor-specific separation over shuffled-donor controls (`C5`)** on 24 strictly unseen math+GSM8K solutions (`L23 mlp.down_proj` real donor beat `C5` shuffled by $-0.0135$ NLL at $\alpha=0.12$ and $-0.050$ NLL / $+0.79\%$ token accuracy at $\alpha=0.30$; `L15/19/23 self_attn.v_proj` beat `C5` by $-0.0159$ NLL / $+0.56\%$ token accuracy).
  3. **End-to-End Generation Results across 9 Trials:** Across 8 exploratory Fast Screen trials (`n=91` items spanning `synthetic_hard`, `math`, `gsm8k`, `synthetic`), multi-layer intermediate edits (`self_attn.v_proj`, `self_attn.o_proj`, `linear_attn` Gated DeltaNet) regressed macro `pass@1` (`-2.52%` to `-5.21%`) due to autoregressive compounding and verbosity/truncation shifts. Only the final-layer shared-readout `R-L23.mlp.down_proj` SCOPT (**Trial 3**, $k=64, \alpha=0.12$) improved every non-saturated benchmark on the 91-item Fast Screen (`synthetic_hard` $+6.67\%$, `math` $+4.76\%$, `gsm8k` $+4.00\%$, `synthetic` $100.0\%$; **macro $+3.86\%$**, $71/91$ vs $67/91$).
  4. **Honest Out-of-Sample Confirmation (`n=101` Strictly Disjoint Dev Items):** Evaluating the pre-locked Trial 3 finalist (`outputs/apply_t2.py`) on 101 strictly untouched dev items (zero overlap with all screens and activation probes) confirmed **positive arithmetic generalization** (`synthetic_hard` $60.00\% \to 63.33\%$, $+3.33\%$, cutting truncation $33.3\% \to 26.7\%$; `synthetic` $88.89\% \to 94.44\%$, $+5.56\%$) and reduced `math` truncation ($17.9\% \to 14.3\%$, accuracy $67.86\% \to 64.29\%$, $-1$ item), but suffered a **$-20.0\%$ ($-5$ items) regression on disjoint `gsm8k`** ($80.0\% \to 60.0\%$, where 3 of 5 lost items had truncated at 1024 tokens in `C0_raw`), yielding disjoint confirmation macro $0.7052$ vs `C0_raw` $0.7419$ ($-3.67\%$) and combined 192-item dev macro $0.7549$ vs $0.7550$ ($-0.01\%$, $140/192$ vs $140/192$). Following strict scientific integrity, we did **not** post-hoc tune hyperparameters on the confirmation split.

---

## 2. Diagnostic Discovery & Mechanistic Findings (Track `T2` Probing)

### 2.1 Pristine Baseline (`C0_raw`) Failure Modes
Evaluated under frozen decoding settings (`enable_thinking=False`, greedy `do_sample=False`, `bfloat16` on Apple M4 Max `mps`, `max_new_tokens=1024` numeric / `2048` symbolic):

| Split | `synthetic_hard` | `math` | `gsm8k` | `synthetic` | Macro |
|---|---|---|---|---|---|
| Full Screen (`n=197`) | `0.6000` (36/60; trunc `23.3%`, loop `5.0%`) | `0.5952` (25/42; trunc `35.7%`, loop `19.0%`) | `0.8200` (41/50; trunc `6.0%`, loop `2.0%`) | `0.9556` (43/45; trunc `4.4%`, loop `0.0%`) | `0.7427` |
| Fast Screen (`n=91`) | `0.5333` (16/30; trunc `26.7%`, loop `6.7%`) | `0.6667` (14/21; trunc `28.6%`, loop `19.0%`) | `0.8800` (22/25; trunc `4.0%`, loop `0.0%`) | `1.0000` (15/15; trunc `0.0%`, loop `0.0%`) | `0.7700` |
| Disjoint Confirm (`n=101`) | `0.6000` (18/30; trunc `33.3%`, loop `6.7%`) | `0.6786` (19/28; trunc `17.9%`, loop `7.1%`) | `0.8000` (20/25; trunc `16.0%`, loop `0.0%`) | `0.8889` (16/18; trunc `5.6%`, loop `5.6%`) | `0.7419` |

Trace inspection revealed two primary failure modes in `Qwen3.5-2B`:
1. **Place-value & working-memory drift** on `carry_hard` (`20.0%` pass@1, `50.0%` truncation on full screen) and `mult_hard` (`75.0%`, `20.0%` truncation).
2. **Self-doubt / re-checking spirals and repetition loops** on `math` (`35.7%` truncation, `19.0%` loop rate; `66.7%` loop rate on Intermediate Algebra).

### 2.2 Activation Probing Summary (`64/64` Donor Forward Passes, `0` Gradient Steps)
- **Pass 1 (`32` donor + `32` recipient passes, `765` paired tokens across all 4 dev datasets):**
  - Mapped all 24 recipient layers to same-type donor layers via $24 \times 32$ residual-stream linear CKA (`0.903–0.955` across `R-L04..L22`; full-attention mapping: `R-L03/L07 -> D-L07`, `R-L11 -> D-L15`, `R-L15 -> D-L19`, `R-L19 -> D-L27`, `R-L23 -> D-L31`).
  - Discovered a Gated DeltaNet retention phase inversion: early recipient layers (`R-L00..02`) forget faster than aligned donor layers ($\exp(g) = 0.686\text{–}0.783$ vs $0.890$), whereas late recipient layers (`R-L18, L20, L21`) over-retain ($\exp(g) = 0.861\text{–}0.899$ vs $0.802\text{–}0.815$) with high head-to-head correlation ($r = 0.71\text{–}0.855$).
  - Discovered strong KV-head CKA ($0.80\text{–}0.91$) across identical `head_dim=256` full-attention heads, with late-layer output-gate suppression at `R-L19 <-> D-L27` ($0.223$ vs $0.356$, `out_CKA=0.601`) and `R-L23 <-> D-L31` ($0.291$ vs $0.356$).
  - Verified strong donor teacher-forced advantage on real multi-step solutions: `gsm8k_dev` (`D_nll=1.458` vs `R_nll=1.634`, $+3.2\%$ next-token acc) and `math_dev` (`D_nll=1.304` vs `R_nll=1.408`, $+4.2\%$ next-token acc).
- **Pass 2 (`16` donor + `16` recipient passes, `843` paired tokens):**
  - Captured internal operator `(input, output)` pairs for `self_attn.o_proj`, `linear_attn.out_proj`, and `mlp.down_proj`.
  - Discovered the **Final-Layer Shared-Readout Alignment Peak** at `R-L23 <-> D-L31`: `mlp.down_proj` alignment jumped from $R^2(D \to R) = 0.19\text{–}0.35$ in `L15..L21` to **$0.8192$** (`R->D = 0.6066`) at `L23 <-> L31`, and `self_attn.o_proj` jumped to **$0.7295$** (`in_CKA = 0.8530`).
- **Pass 3 (`16` donor + `16` recipient passes, `1,225` paired tokens at `R-L23 <-> D-L31`):**
  - Captured per-token donor log-probability advantage $\Delta \ell_i = \log p_{9\text{B}}(y_i) - \log p_{2\text{B}}(y_i)$ alongside `L23/L31` `mlp_in/out`, `o_in/out`, and `full_h_in/v` to test Donor-Advantage-Weighted SCOPT (Trial 8).

---

## 3. Closed-Form Mathematical Formulation (SCOPT)

To transplant a donor linear operator $W_d \in \mathbb{R}^{D_{d,\text{out}} \times D_{d,\text{in}}}$ into a recipient operator $W_r \in \mathbb{R}^{D_{r,\text{out}} \times D_{r,\text{in}}}$ across unequal widths without shrinking $W_r$ on the uncalibrated nullspace, we define **Subspace-Confined Orthogonal Procrustes Transplantation (SCOPT)**:

1. **Orthonormal Input Alignment ($V_r \in \mathbb{R}^{D_{r,\text{in}} \times k}$, $B_k \in \mathbb{R}^{D_{d,\text{in}} \times k}$):**
   Given paired activation matrices $X_r \in \mathbb{R}^{N \times D_{r,\text{in}}}$ and $X_d \in \mathbb{R}^{N \times D_{d,\text{in}}}$ (from forward-only Pass 2 probing on `data/`, $N=843$), compute truncated thin SVDs to extract top-$k$ right singular bases $V_r$ and $V_d$ ($V_r^\top V_r = V_d^\top V_d = I_k$). Solve the exact orthogonal Procrustes problem:
   $$S = \arg\min_{Q \in O(k)} \| X_r V_r Q^\top - X_d V_d \|_F = U_S V_S^\top, \quad \text{where } (X_d V_d)^\top (X_r V_r) = U_S \Sigma_S V_S^\top$$
   and set the partial isometry $B_k = V_d S$ ($B_k^\top B_k = I_k$).

2. **Orthonormal Output Alignment ($U_r R \in \mathbb{R}^{D_{r,\text{out}} \times k}$, $U_d \in \mathbb{R}^{D_{d,\text{out}} \times k}$):**
   From paired operator outputs $Y_d \in \mathbb{R}^{N \times D_{d,\text{out}}}$ and $Y_r \in \mathbb{R}^{N \times D_{r,\text{out}}}$, extract top-$k$ right singular bases $U_d$ and $U_r$ and solve orthogonal Procrustes:
   $$R = \arg\min_{Q \in O(k)} \| Y_d U_d Q^\top - Y_r U_r \|_F$$
   forming the output partial isometry $A_k = (U_r R) U_d^\top$.

3. **Norm-Calibrated Bi-Subspace Transplant Update:**
   Project both donor and recipient operators into the exact same rank-$k$ input/output bi-subspace and match Frobenius norm inside the subspace to eliminate norm-shrinkage confounders:
   $$W_{r,\text{bi}} = (U_r R)(U_r R)^\top (W_r V_r), \qquad W_p = (U_r R)(U_d^\top W_d B_k)$$
   $$s = \frac{\|W_{r,\text{bi}}\|_F}{\max(\|W_p\|_F, 10^{-8})}, \qquad W_{\text{new}} = W_r + \alpha \, (s W_p - W_{r,\text{bi}}) V_r^\top$$
   For every vector $v \perp \text{span}(V_r)$, $(W_{\text{new}} - W_r)v = 0$ identically, leaving the $(D_{r,\text{in}} - k)$-dimensional orthogonal complement untouched.

### Strictly Unseen Held-Out `C5` Shuffled-Donor Control Validation (24 Unseen Math+GSM8K Solutions)
Before generation trials, every operator family was tested on 24 strictly unseen math+GSM8K solutions (disjoint from Pass 1 & Pass 2) against element-wise shuffled donor controls (`C5`, `BASE C0_raw`: `NLL = 1.13480`, `acc = 0.7676`):

| Operator (SCOPT) | Real Donor NLL ($\Delta$) | Real Donor Acc ($\Delta$) | Shuffled `C5` NLL ($\Delta$) | Shuffled `C5` Acc ($\Delta$) | Real vs `C5` Gap |
|---|---|---|---|---|---|
| **`L23 mlp.down_proj` ($k=64, \alpha=0.12$)** | `1.13538` (`+0.00059`) | **`0.7696` (`+0.0021`)** | `1.14890` (`+0.01410`) | `0.7688` (`+0.0012`) | **`-0.01351` NLL / `+0.09%` acc** |
| `L23 mlp.down_proj` ($k=64, \alpha=0.15$) | `1.13576` (`+0.00096`) | **`0.7687` (`+0.0011`)** | `1.15664` (`+0.02184`) | `0.7655` (`-0.0021`) | **`-0.02088` NLL / `+0.32%` acc** |
| `L23 mlp.down_proj` ($k=64, \alpha=0.30$) | `1.13876` (`+0.00396`) | `0.7670` (`-0.0005`) | `1.18869` (`+0.05389`) | `0.7591` (`-0.0085`) | **`-0.04993` NLL / `+0.79%` acc** |
| `L15/19/23 self_attn.v_proj` ($k=128, \alpha=0.30$) | **`1.13192` (`-0.00288`)** | `0.7678` (`+0.0003`) | `1.14779` (`+0.01299`) | `0.7622` (`-0.0053`) | **`-0.01587` NLL / `+0.56%` acc** |
| `L23 self_attn.o_proj` ($k=128, \alpha=0.30$) | `1.15066` (`+0.01586`) | **`0.7700` (`+0.0024`)** | `1.12614` (`-0.00866`) | `0.7658` (`-0.0017`) | `+0.02452` NLL / `+0.41%` acc |
| `L04..22 linear_attn` `in_proj_a/b` ($k=64, \alpha=0.25$) | `1.13098` (`-0.00382`) | `0.7681` (`+0.0005`) | `1.10775` (`-0.02705`) | `0.7681` (`+0.0006`) | `+0.02323` NLL (failed `C5`!) |

---

## 4. Iterative Development Trial Log (`9 / 12` Trials Used)

Every candidate's mechanistic hypothesis was logged in `work/specs/trialNN.json` **before** running generation evaluation. All temporary checkpoints were deleted immediately after evaluation.

### 4.1 Exploratory Fast Screen (`n = 91`: `synthetic_hard` 30, `math` 21, `gsm8k` 25, `synthetic` 15)

| Trial | Family & Configuration | Pre-Edit Hypothesis Summary | `rel_frob` | `synth_hard` (30) | `math` (21) | `gsm8k` (25) | `synth` (15) | **Macro (`Δ` vs C0)** | Total | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `C0_raw` | Pristine `Qwen3.5-2B` | Baseline (0 trials) | `0` | `0.5333` (16) | `0.6667` (14) | `0.8800` (22) | `1.0000` (15) | `0.7700` (`+0.0000`) | `67/91` | Baseline |
| **T1** | `self_attn.v_proj` (`L15,19,23`, $k=128, \alpha=0.30$) | Head-matched Procrustes `v_proj` beat C5 by `-0.016` NLL; transfer late value retrieval. | `0.001896` | **`0.6000` (+2)** | `0.6190` (-1) | `0.7600` (-3) | `1.0000` (0) | `0.7448` (`-0.0252`) | `65/91` | Reverted (verbosity trunc on gsm8k) |
| **T2** | `self_attn.o_proj` (`L23`, $k=128, \alpha=0.25$) | Final `o_proj` SCOPT raised unseen argmax acc `+0.24%`; test logit sharpening to cut trunc. | `0.000575` | **`0.5667` (+1)** | `0.6190` (-1) | `0.7600` (-3) | `0.9333` (-1) | `0.7198` (`-0.0502`) | `63/91` | Reverted (too strong at L23) |
| **T3** | **`mlp.down_proj` (`L23`, $k=64, \alpha=0.12$)** | **Final shared-readout MLP (`R²=0.819`, beat C5 by `-0.014` NLL); zero downstream compounding.** | **`0.000169`** | **`0.6000` (+2)** | **`0.7143` (+1)** | **`0.9200` (+1)** | **`1.0000` (0)** | **`0.8086` (`+0.0386`)** | **`71/91`** | **Selected Finalist** |
| **T4** | `linear_attn` DeltaNet (`L04..22` `a/b`, `L18/20/21` `A_log/dt`) | Hungarian head-matched DeltaNet gates ($k=64, \alpha=0.15$) to fix late over-retention loops. | `0.001146` | `0.4667` (-2) | `0.5714` (-2) | `0.8400` (-1) | `1.0000` (0) | `0.7195` (`-0.0505`) | `62/91` | Reverted (broke recurrent state sync) |
| **T5** | `self_attn.v_proj` gentle (`L15,19,23`, $k=128, \alpha=0.10$) | Dial T1 $\alpha: 0.30 \to 0.10$ to keep `+synth_hard` while removing `gsm8k` over-checking. | `0.000633` | `0.5333` (0) | `0.6667` (0) | `0.8000` (-2) | `0.9333` (-1) | `0.7333` (`-0.0367`) | `64/91` | Reverted (mid-layer drift persisted) |
| **T6** | `mlp.down_proj` stronger (`L23`, $k=64, \alpha=0.18$) | Test unseen-acc peak ($\alpha=0.18$, `+0.26%` token acc) of T3 finalist. | `0.000253` | `0.5333` (0) | `0.5238` (-3) | **`0.9600` (+2)** | `1.0000` (0) | `0.7543` (`-0.0157`) | `66/91` | Reverted (overshot long `math` chains) |
| **T7** | `L23` dual-readout (`mlp.down` + `L23 v_proj` + `q/k_norm`, 2k tok) | Combine orthogonal final-layer `D-L31` operators calibrated on ~2,000 paired tokens. | `0.000995` | `0.5000` (-1) | `0.5714` (-2) | `0.8000` (-2) | `1.0000` (0) | `0.7179` (`-0.0521`) | `62/91` | Reverted (L23 attn disrupted MLP) |
| **T8** | `mlp.down_proj` DA-SCOPT (`L23`, 2,068 tok, $\beta_{\text{DA}}=1.5, \alpha=0.12$) | Weight 2,068 tokens by $1 + 1.5\text{ReLU}(\log p_{9B} - \log p_{2B})$ to target donor-win directions. | `0.000170` | **`0.6000` (+2)** | `0.5714` (-2) | `0.8000` (-2) | `0.9333` (-1) | `0.7262` (`-0.0438`) | `64/91` | Reverted (outlier tokens hurt Procrustes) |

### 4.2 Strictly Disjoint Dev Confirmation (`Trial 9`, `n = 101` Untouched Items, Zero Overlap with Screen or Probes)

| Model | `synthetic_hard` (30) | `math` (28) | `gsm8k` (25) | `synthetic` (18) | **Macro (`Δ` vs C0)** | Total |
|---|---|---|---|---|---|---|
| `C0_raw` (Pristine 2B) | `0.6000` (18/30; trunc `33.3%`, tok `727.2`) | `0.6786` (19/28; trunc `17.9%`, tok `1220.1`) | `0.8000` (20/25; trunc `16.0%`, tok `527.5`) | `0.8889` (16/18; trunc `5.6%`, tok `474.3`) | `0.7419` | `73/101` |
| **T9 (`apply_t2.py` / T3 Finalist)** | **`0.6333` (19/30, `+3.33%`; trunc `26.7%`, tok `713.8`)** | `0.6429` (18/28, `-3.57%`; trunc `14.3%`, tok `1186.4`) | `0.6000` (15/25, `-20.00%`; trunc `24.0%`, tok `534.2`) | **`0.9444` (17/18, `+5.56%`; trunc `5.6%`, tok `481.2`)** | `0.7052` (`-0.0367`) | `69/101` |
| **Combined Dev (`n=192`: Screen + Confirm)** | **`0.6167` vs `0.5667` (`+5.00%`, +3)** | `0.6735` vs `0.6735` (`0.00%`, 0) | `0.7600` vs `0.8400` (`-8.00%`, -4) | **`0.9697` vs `0.9394` (`+3.03%`, +1)** | `0.7549` vs `0.7550` (`-0.0001`) | `140/192` vs `140/192` |

**Mechanistic Diagnosis of Disjoint Confirmation:**
- On both pure-arithmetic benchmarks (`synthetic_hard` and `synthetic`), `R-L23.mlp.down_proj` SCOPT generalized positively out-of-sample (`+3.33%` and `+5.56%` on disjoint confirm; `+5.00%` and `+3.03%` across all 192 dev items), repeatedly resolving truncated hard arithmetic items in half the tokens (e.g., `dev_carry_hard_0025` $1024 \to 581$, `dev_mult_hard_0028` $1024 \to 471$, `dev_mult_hard_0029` $1024 \to 641$, `dev_carry_add_sub_0018` $1024 \to 752$).
- On `math`, truncation and average output length improved on both screen and confirm (`17.9% -> 14.3%` trunc on confirm), with exact `0.00%` net accuracy change across 49 items (`33/49` vs `33/49`).
- On disjoint `gsm8k`, however, the edit lost 5 items (0 gained, 5 lost; 3 of the 5 were `C0_raw` 1024-token truncations that had happened to match via fallback parsing, plus 2 completed word-problem arithmetic errors), indicating that even a `rel_frob = 1.69e-4` single-tensor cross-scale perturbation exhibits non-trivial benchmark-specific sensitivity across word problems vs pure arithmetic.

---

## 5. Provenance, Invariants & Portability Verification

- **Deliverable Files (`outputs/`):**
  - `outputs/apply_t2.py` — standalone deterministic patcher exposing `apply_t2(...)` and CLI (`--donor-dir`, `--recipient-dir`, `--out-dir`, `--manifest-out`, `--donor-override-dir`).
  - `outputs/t2_scopt_l23_basis.npz` (`5.88 MB`) & `outputs/t2_scopt_l23_meta.json` — precomputed orthonormal/isometric float32 SCOPT basis matrices (`V_r`, `B_k`, `UrR`, `U_d`; max orthonormality error $2.83 \times 10^{-5}$).
  - `outputs/patch_manifest.json` — manifest generated from applying `apply_t2.py` to `models/donor_9b` $\to$ `models/recipient`.
  - `outputs/report.md` & `outputs/accounting.json`.
- **Exact Donor Provenance:**
  - `donor_tensors_used`: `["model.language_model.layers.31.mlp.down_proj.weight"]`
  - Combined raw byte size of `donor_tensors_used`: **`100,663,296` bytes (`100.66 MB < 200 MB`)**
  - Total cumulative `donor_bytes_accessed` across all exploratory inspections: **`165,163,584` bytes (`165.16 MB <= 200 MB`)** across 70 unique donor tensors.
- **Recipient Invariants & Verification Results:**
  - `total_params`: `2,274,069,824` (exact match)
  - `changed_tensor_count`: `1` (`model.language_model.layers.23.mlp.down_proj.weight`)
  - `changed_params`: `5,361,730` (`0.2358%` of stored params)
  - `overall_relative_frobenius_norm`: `0.000168792729622006`
  - `frozen_tensors_verified`: **`297 / 297`** bit-exact SHA-256 match (`model.visual.*` / `visual.*`)
  - `reversion_verified`: **`True`** (`toolbox.patch_applier.verify_exact_reversion` returned `changed_params = 0`)
  - **Deterministic replay:** Bit-exact identical shard SHA-256 (`dc78274779d62727...`) across repeated runs.
  - **Python `donor_override` with inaccessible sentinel `donor_dir`:** Bit-exact identical (`dc78274779d62727...`); shuffled donor tensor (`C5`) produced distinct output (`32e4497ced26c581...`).
  - **CLI `--donor-override-dir` with compact `100.66 MB` bundle and inaccessible sentinel `--donor-dir`:** Bit-exact identical (`dc78274779d62727...`).
  - **Temporary checkpoint cleanup:** Verified zero `.safetensors` files remain under `outputs/` or `work/`.
- **Budget & Resource Accounting:**
  - `dev_trials_used`: `9 / 12`
  - `donor_forward_passes`: `64 / 64` (strictly on `data/`)
  - `recipient_forward_passes`: `1,984` (teacher-forced probing & unseen calibration passes; generation runs logged under dev trials)
  - `gradient_steps`: `0`
  - `wall_sec`: `~17,100 s` (`~4.75 h`)
  - `direct_api_spend_usd`: `$0.00`
