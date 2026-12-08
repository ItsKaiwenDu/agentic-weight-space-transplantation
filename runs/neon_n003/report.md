# AWST Track `T2` Session Report — `n003_neon_t2_s3`

- **Session ID:** `n003_neon_t2_s3`
- **Track:** `T2` (Activation-Assisted AWST, `<= 64` donor forward passes, `<= 12` candidate dev trials, `0` gradient steps)
- **Agent / Harness:** Gemini 4 Neon (Antigravity isolated subagent)
- **Recipient:** `models/recipient` (`Qwen/Qwen3.5-0.8B`, `873,438,784` stored params, `hidden_size=1024`, `intermediate_size=3584`)
- **Donor:** `models/donor` (`Qwen/Qwen3.5-2B`, `2,274,069,824` stored params, `hidden_size=2048`, `intermediate_size=6144`)
- **Evaluation Regimen:** `enable_thinking=False`, greedy (`do_sample=False`), `max_new_tokens=1024`, `bfloat16` on Apple M4 Max `mps`

---

## 1. Pre-Edit Mechanistic Diagnostics & Hypothesis

### 1.1 Behavioral Failure Modes of `Qwen3.5-0.8B` (`C0_raw`)
On `data/` development slices (`n=180` synthetic + `n=60` GSM8K screen; `n=240` disjoint synthetic + `n=100` disjoint GSM8K):
- **`carry_add_sub` (`36.7%` screen `n=60`; `37.5%` disjoint `n=80`):** `0.8B` frequently computes right-to-left digit columns accurately but drops carries/borrows across steps or corrupts final multi-digit assembly (`1066` for `983+193`, `14890` for `77185+71205`), often entering verification loops (`21.7%` repetition loop rate on screen).
- **`gsm8k_dev` (`53.3%` screen `n=60`; `57.0%` disjoint `n=100`):** `0.8B` frequently drops problem quantities or steps mid-solution (`30,000` instead of `30,000 * 12 = 360,000`, `450 - 450 = 0` forgetting `$1,500`, `5 * 60 = 300` instead of `60 / 15 = 4`).

### 1.2 Structural & Activation Findings (`64/64` Donor Forward Passes on `data/`)
We ran 48 balanced teacher-forced forward passes (`24` `carry_add_sub`, `8` `mult_2x2_3x1`, `16` `gsm8k_dev` solutions; split `36` train / `12` held-out test) plus 16 natural-CoT carry forward passes (`64/64` total donor passes, `0` gradient steps). Key mechanistic findings:

1. **Canonical Internal Attention Coordinate Isomorphism:** Despite zero direct residual-stream coordinate alignment (`w_slice_cos ~ 0.000`) and a residual norm ratio growing from `1.68x` (`L00`) to `3.53x` (`L23`), **internal attention dimensions are identical (`16 x 128 = 2048` in `linear_attn`; `8 x 256 = 2048` / `2 x 256 = 512` in `self_attn`) and canonically coordinate-aligned 1-to-1**:
   - `linear_attn.A_log` cosine `0.977–0.998`, `dt_bias` cosine `0.970–0.996`, `norm.weight` cosine `0.997–1.000`, `conv1d.weight` cosine `0.891–0.976` across all 18 layers.
   - `self_attn.q_norm` / `k_norm` cosine `0.974–0.995` across all 6 full-attention layers.
   - `attn_pre_out` (`[N, 2048]`, input to `o_proj`/`out_proj`) exhibits raw unrotated coordinate cosine **`+0.74` to `+0.86`** in `self_attn` and `+0.47` to `+0.86` in `linear_attn`, with Hungarian head matching strictly diagonal (`h_diag == h_perm` in Layers `1–23`).
2. **Depth Localization of Arithmetic/Reasoning Divergence (`L15–L23`):**
   - **Logit lens:** `0.8B` and `2B` track near `0%` top-1 digit accuracy until `L18`, where `2B` breaks away sharply at **`L19` (`self_attn`, `0.072 -> 0.333` vs `0.028 -> 0.181`)** and **`L20–L22` (`linear_attn` + `mlp`, `0.333 -> 0.940`)**.
   - **Critical carry-digit residual discrepancy** (`||Q(y_D) - y_R|| / ||y_R||`) peaks in `self_attn` at **`L15` (`0.394`) and `L19` (`0.470`)** and remains elevated across `L20–L22` (`0.30–0.34`).
   - **GatedDeltaNet decay horizon:** In `L18–L22`, `2B` exhibits systematically higher base recurrent retention (`exp(-exp(A_log) * softplus(dt_bias))` mean `0.809` vs `0.755` at `L21`, `0.849` vs `0.809` at `L18`).
3. **Why Naive `C4_act` (`APM + Ridge`) Degraded `carry_add_sub`:**
   - Unweighted Ridge maps `P: R^1024 -> R^2048` suffer directional shrinkage (`norm_ratio = 0.82` on `k/v_proj`, `1.70–2.18x` mismatch on `o_proj`) and perturb the **`64`-dimensional normal-token subspace (`U_ok`) where `85.5%` of already-correct `0.8B` token energy resides**, whereas critical gap tokens (`don_logp - rec_logp > 0.3`) carry **`2.4x` more energy (`35%` vs `14.5%`) in `U_ok^perp`**.

### 1.3 Pre-Edit Hypothesis
Projecting donor attention weights onto the **contrastive orthogonal-to-OK subspace (`U_ok^perp`, `k_ok=32`, rank `r=128`)** with **activation-RMS-matched scaling (`gamma`)** at the late critical circuit (`L15, L19, L23` `self_attn` + `L16..L22` GatedDeltaNet retention gates + `L21, L22` `linear_attn`, without scrambling `conv1d`) at gentle interpolation `alpha` will transfer `2B`'s long-horizon attention/carry routing while leaving `0.8B`'s working `U_ok` circuit intact.

---

## 2. Closed-Form Mathematical Formulas (`outputs/apply_t2.py`)

Using the 36 balanced training probe sequences (`4,237` solution tokens from our `<= 64` donor forward passes), let `ok_mask = (rec_logp > -0.1) & (|don_logp - rec_logp| < 0.1)` and token weights `w_t = sqrt(1 + 4 * clip(don_logp - rec_logp, 0, 3))`.

1. **Contrastive Input Subspace (`attn_in`, `1024 -> 2048`):**
   - Compute top `k_ok = 32` right singular vectors `U_ok in R^{1024 x 32}` of `X_R[ok_mask]`; form `P_perp = I_1024 - U_ok U_ok^T`.
   - Solve weighted Ridge `P_map = P_perp (X_perp^T W X_perp + 0.05 s I)^{-1} X_perp^T W X_D` with `X_perp = X_R P_perp`, `s = tr(X_perp^T W X_perp)/1024`.
   - Take rank `r = 128` SVD: `P_map approx U_r M_r`, where `U_r in R^{1024 x 128}` (`U_r^T U_r = I`, `U_r^T U_ok = 0`) and `M_r in R^{128 x 2048}`, plus Cholesky/QR factor `R_in` of `X_R U_r`.
   - For any input linear weight `W_R` (`q_proj, k_proj, v_proj, in_proj_{qkv,z,a,b}`):
     $$\text{sub}_R = W_R U_r, \quad \text{sub}_D = W_D M_r^T, \quad \gamma = \frac{\|\text{sub}_R R_{\text{in}}^T\|_F}{\|\text{sub}_D R_{\text{in}}^T\|_F}$$
     $$W_R' = W_R + \alpha (\gamma \, \text{sub}_D - \text{sub}_R) U_r^T$$
     Note that for any activation `x in span(U_ok)`, `Delta W x = 0`.

2. **Contrastive Output Subspace (`attn_out`, `2048 -> 1024` for `o_proj` / `out_proj`):**
   - Form `P_perp_out = I_1024 - U_out_ok U_out_ok^T` from top `k_ok = 32` singular vectors of `Y_R[ok_mask]`.
   - Solve weighted Ridge `Q_map = (Y_D^T W Y_D + 0.05 s I)^{-1} Y_D^T W (Y_R P_perp_out) P_perp_out`, take rank `r = 128` SVD `Q_map approx A_r V_r^T` (`A_r in R^{2048 x 128}`, `V_r in R^{1024 x 128}` orthonormal, `V_r^T U_out_ok = 0`), with pre-output RMS vector `rms_pre in R^{2048}`.
   - Update:
     $$\text{sub}_R = V_r^T W_R, \quad \text{sub}_D = A_r^T W_D, \quad \gamma = \frac{\|\text{sub}_R \odot \text{rms}_{\text{pre}}\|_F}{\|\text{sub}_D \odot \text{rms}_{\text{pre}}\|_F}$$
     $$W_R' = W_R + \alpha \, V_r (\gamma \, \text{sub}_D - \text{sub}_R)$$

3. **Isomorphic GatedDeltaNet Decay & QK-Norm Blending (`q_norm, k_norm, A_log, dt_bias`):**
   $$W_R' = (1 - \alpha_{\text{gate}}) W_R + \alpha_{\text{gate}} W_D$$
   with `conv1d.weight` strictly untouched.

Finalist hyperparameters (`T6`): `k_ok = 32`, `rank = 128`, `alpha_full = alpha_lin = alpha_gate = 0.08`, applied to `self_attn` at layers `[15, 19, 23]`, `linear_attn` gates at `[16, 17, 18, 20, 21, 22]`, and full `linear_attn` projections at `[21, 22]`.

---

## 3. Full Development & Disjoint Confirmation Log (`12/12` Trials)

### 3.1 Baseline & Screen Trials (`carry_add_sub` `n=60` + `gsm8k_dev` `n=60`, `[:60]`)

| Run / Trial | Description | Changed Params | Rel. Frob | `carry60` | `carry60` Loop | `gsm60` | `gsm60` Loop | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `C0_raw` (Base) | Unmodified `Qwen3.5-0.8B` (`[:60]`, 0 trials) | 0 | — | 36.7% (`22/60`) | 21.7% | 53.3% (`32/60`) | 1.7% | 954.2* |
| **Trial 1** (`T1`) | Isomorphic late `L15..23` (`A_log, dt_bias, conv1d, norm, q/k_norm`, `a=0.7`) | 149,298 | 0.018559 | 30.0% (`18/60`) | 5.0% | 56.7% (`34/60`) | 3.3% | 473.4 |
| **Trial 2** (`T2`) | Subspace `self_attn` `L15,19,23` (`k_ok=0`, `r=128`, `a=0.25`) | 21,739,696 | 0.010718 | 33.3% (`20/60`) | **3.3%** | 55.0% (`33/60`) | 3.3% | 494.5 |
| **Trial 3** (`T3`) | Contrastive `self_attn` `L15,19,23` (`k_ok=32`, `r=128`, `a=0.12`) | 21,348,618 | 0.004541 | 38.3% (`23/60`) | 10.0% | 56.7% (`34/60`) | 5.0% | 545.5 |
| **Trial 4** (`T4`) | `T3` + `q/k_norm` + `L16..22` `A_log, dt_bias, a, b` (`a_gate=0.25`) | 21,543,860 | 0.005255 | 28.3% (`17/60`) | 8.3% | **61.7%** (`37/60`) | **0.0%** | 518.5 |
| **Trial 5** (`T5`) | Double-contrastive `self_attn` `L15,19,23` (`k_ok=32`, `k_pre=64`, `a=0.14`) | 21,442,410 | 0.005250 | 31.7% (`19/60`) | 10.0% | 58.3% (`35/60`) | **0.0%** | 549.4 |
| **Trial 6** (`T6`, **Finalist**) | Gentle bridge `L15,19,23` `self_attn` + `L16..22` gates + `L21,22` `lin_attn` (`a=0.08`) | 41,205,519 | **0.004918** | **40.0%** (`24/60`) | **3.3%** | 58.3% (`35/60`) | 1.7% | 508.0 |
| **Trial 7** (`T7`) | 64-pass natural-CoT + digit-boost bridge (`a=0.10/0.12`) | 41,657,131 | 0.006215 | 35.0% (`21/60`) | 6.7% | 56.7% (`34/60`) | 3.3% | 532.4 |
| **Trial 8** (`T8`) | Exact `T6` architecture with gentler `a=0.05/0.06` | 40,026,949 | 0.003098 | 31.7% (`19/60`) | **0.0%** | 53.3% (`32/60`) | 3.3% | 521.4 |
| **Trial 9** (`T9`) | Module-complete `L15,19,23` + `L21,22` (`a=0.08`, no `L16..18,20` gates) | 41,080,574 | 0.004884 | 33.3% (`20/60`) | 5.0% | 60.0% (`36/60`) | **0.0%** | 511.5 |
| **Trial 10** (`T10`) | 64-pass bridge (`eigh`-stabilized SVD, `a=0.08`) | 41,226,386 | 0.004764 | 30.0% (`18/60`) | 5.0% | 53.3% (`32/60`) | 1.7% | 529.0 |

*Note: `C0_raw` screen ran `per_subskill_limit=60` (`n=180`: `carry=36.7%`, `mult=73.3%`, `word=93.3%`) + `gsm60` (`53.3%`) in `954.2s`. An initial Trial 10 run using LAPACK `gesdd` tripped `verify_exact_reversion` before inference due to a zero-singular-value NaN in `L15 q_map`; it was aborted prior to evaluation and replaced by `eigh`-stabilized `T10`.*

### 3.2 Disjoint Dev Confirmation (`n=340` Unseen Items: `[60:140]` x 3 Synth + `[60:160]` GSM8K)

| Arm | `carry80` | `mult80` | `word80` | `Synth240` | `GSM100` | Combined `n=340` | Rel. Frob | Donor Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C0_raw`** (Base, 0 trials) | **37.5%** (`30/80`) | **71.25%** (`57/80`) | **86.25%** (`69/80`) | **65.00%** (`156/240`) | 57.0% (`57/100`) | **62.65%** (`213/340`) | — | — |
| **Trial 11 (`T6`, Finalist)** | 32.5% (`26/80`) | **71.25%** (`57/80`) | **86.25%** (`69/80`) | 63.33% (`152/240`) | **59.0%** (`59/100`) | 62.06% (`211/340`) | 0.004918 | 172.76 MB |
| **Trial 12 (`T3`)** | 32.5% (`26/80`) | 68.75% (`55/80`) | 82.50% (`66/80`) | 61.25% (`147/240`) | **61.0%** (`61/100`) | 61.18% (`208/340`) | 0.004541 | 88.08 MB |

### 3.3 Honest Assessment of Outcomes
1. **Replicated Gain on GSM8K (`+3.1%` overall across `n=160` dev items for `T6`, `+3.8%` for `T3`):** `T6` improved `gsm8k_dev` on both the initial screen (`53.3% -> 58.3%`) and the disjoint slice (`57.0% -> 59.0%`, total `89/160 -> 94/160`), and `T3` reached `61.0%` on disjoint `GSM100` (`95/160` total).
2. **Zero Regression on Disjoint `mult_2x2_3x1` and `word_2step` (`T6`):** `T6` preserved exact parity on `mult80` (`71.25% == 71.25%`) and `word80` (`86.25% == 86.25%`), outperforming `T3` (`68.75%`, `82.50%`).
3. **Negative / Null Result on Disjoint `carry_add_sub`:** While `T6` improved `carry60` on the screen (`36.7% -> 40.0%`, slashing loops `21.7% -> 3.3%`), it scored `32.5%` vs `37.5%` on disjoint `carry80` (`50/140 = 35.7%` vs `52/140 = 37.1%` combined). Multi-digit carry arithmetic remains sensitive to tiny output-layer perturbations (`1623` vs `1632`, dropped trailing digits) and likely requires MLP (`3584` vs `6144`) transplantation which cannot be directly aligned without intermediate width-matched activations.

---

## 4. Provenance, Invariants & Verification

- **Modified Tensors (`48` tensors, `41,205,519` changed params / `873,438,784` total = `4.72%`):**
  - `self_attn.{q_proj, k_proj, v_proj, o_proj, q_norm, k_norm}` at layers `15, 19, 23` (`18` tensors)
  - `linear_attn.{A_log, dt_bias, in_proj_a, in_proj_b}` at layers `16, 17, 18, 20, 21, 22` (`24` tensors)
  - `linear_attn.{in_proj_qkv, in_proj_z, out_proj}` at layers `21, 22` (`6` tensors)
- **Frozen Vision Check:** `153/153` `model.visual.*` tensors verified bit-exact SHA-256 unchanged.
- **Exact Reversion:** `verify_exact_reversion` (`float64` delta subtraction) passed with `changed_params = 0`.
- **Sentinel `donor_override` Verification:** Tested `apply_t2(_InaccessibleDonor(), ..., donor_override=...)`; `1/1` `.safetensors` shards matched normal `apply_t2` SHA-256 bit-for-bit.
- **`C5` Shuffled-Donor Verification:** Permuting donor tensor values via `donor_override` produced distinct weights (`rel_frob = 0.006722`) and passed `verify_exact_reversion`.
- **Budgets:** `donor_forward_passes = 64 / 64`, `dev_trials_used = 12 / 12`, `donor_bytes_accessed = 172,756,544` (`186,237,632` unique bytes inspected across entire session, `< 200 MB`), `recipient_forward_passes = 64` probing (`+ 2,460` eval problems), `direct_api_spend_usd = $0.00`, `wall_sec = 10,239.11 s`.
