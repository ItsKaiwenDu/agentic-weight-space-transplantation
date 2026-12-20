# AWST Stage 2A (`Qwen3.5-9B` -> `Qwen3.5-0.8B`) — Track `T2` Session Report (`n005_neon_9b_08b_t2`)

- **Session ID:** `n005_neon_9b_08b_t2`
- **Transfer Pair:** `Qwen/Qwen3.5-9B` (`models/donor_9b`, 32L, `d=4096`) -> `Qwen/Qwen3.5-0.8B` (`models/recipient`, 24L, `d=1024`)
- **Track:** `T2` (Activation-Assisted AWST; strictly training-free, `0` gradient steps)
- **Agent / Harness:** Gemini 4 Neon (Antigravity isolated subagent, Option 2A)
- **Device & Frozen Decoding:** Apple M4 Max `mps`, `bfloat16`, `enable_thinking=False`, greedy (`do_sample=False`), `max_new_tokens=1024` (`grader="numeric"`) for `gsm8k_dev`, `synthetic_dev`, `synthetic_hard_dev`; `max_new_tokens=2048` (`grader="symbolic"`) for `math_dev`.

---

## 1. Executive Summary

Using 48 forward passes (`32` primary + `16` deep sublayer/logit-lens probes) on strictly disjoint calibration prompts from `data/`, we mapped cross-scale functional correspondence between `Qwen3.5-9B` (`32L`, `d=4096`) and `Qwen3.5-0.8B` (`24L`, `d=1024`) across all hybrid `3:1` Gated DeltaNet and full-attention layers. Our mechanistic probes uncovered three prominent divergences:
1. **Late full-attention output-gate collapse at `R19` (`D27`):** `R19` has `7/8` heads pinched below `sigmoid(gate)=0.20` (mean `0.174` vs `D27`'s `0.369`, 2.1x lower), coinciding with a logit-lens decoding stall (`-0.853` NLL drop vs `-1.088` in `D27`) while exhibiting the strongest full-attention gate head correlation (`0.750`) and mutual value-subspace alignment (`V` held-out $R^2 = 0.635 / 0.643$, end-to-end projection $R^2 = 0.762$).
2. **Late Gated DeltaNet aggressive overwriting and faster decay (`R16..R22` vs `D21..D30`):** Recipient median write rate `beta` is `0.58–0.71` vs donor `0.39–0.44`, and `A_log` is `-1.30` vs donor `-1.95` (~1.9x faster decay).
3. **Final-layer alignment at `R23` (`D31`):** Highest value-projection alignment (`V` $R^2 = 0.947 / 0.863$) and highest MLP output alignment (`mlp_out` $R^2 = 0.639 / 0.654$), though directly coupled to tied `embed_tokens`/`lm_head`.

Across **12 iterative candidate trials** spanning `text_linear_attn`, `text_full_attn` (`v_proj` and `q_proj` gate half), `text_mlp` (Bures–Wasserstein covariance transport), multi-family compositions, and an explicit empirical `C5` shuffled-donor falsification check:
- Our finalist **`T08` (`outputs/apply_t2.py`)** — T2 activation-aligned joint transfer of `D27.self_attn.v_proj.weight` (`alpha_v=0.30`) and Orthogonal-Procrustes-aligned gate half of `D27.self_attn.q_proj.weight` (`alpha_g=0.20`) into `R19` (`75.50 MB` donor bytes, `2,609,858` changed params, `rel_frob=0.007681`, `153/153` frozen vision) — improved our 88-item fast screening slice from **`0.4739` -> `0.5521` macro pass@1 (`+7.82%`, `50/88` vs `43/88`)** with gains on all 4 datasets (`gsm8k +8.34%`, `synthetic +12.50%`, `synthetic_hard +4.17%`, `math +6.25%`).
- **Critical scientific caveats & transparent negative/mixed findings:**
  1. **Empirical `C5` Shuffled-Donor Control (`T09`):** Running the identical `T08` formula on element-shuffled `D27.v_proj` and `D27.q_proj` scored **`0.6094` (`54/88`)** on the 88-item fast screen—outperforming `T08` (`0.5521`). Activation diagnostics proved why: ridge projection shrinks `||W_t_shuf|| << ||W_r||`, so linear blending `(1-a)W_r + aW_t_shuf` acted as `(0.70v, 0.80g)` norm shrinkage, which unpinched `R19`'s negative gate logits (`-1.77 -> -1.41`, `sigmoid: 0.188 -> 0.227`) and calmed `||v||` (`20.87 -> 14.84`) even more strongly than `T08`. Conversely, on held-out calibration teacher-forced NLL/top-1, `T08_REAL` strongly beat `C5_SHUF` (`-0.041` to `-0.063` NLL, `+0.57%` top-1), whereas attempts to eliminate the `(1-a)` shrinkage confound via Frobenius-matched (`T10`, `0.4479`) or activation-covariance-matched (`T11`, `0.4896`) spherical normalization raised `rel_frob` to `0.0122` and degraded `synthetic_hard`.
  2. **Strictly Disjoint Dev Confirmation (`T12`, `n=120` unseen problems, 30/dataset):** On completely unseen dev items, `T08` matched pristine `C0_raw` overall (**`0.5083` vs `0.5084` macro, `61/120` vs `61/120` micro**), showing a **strong, consistent gain on `math` (`26.67% -> 40.00%`, `+13.33%`, `+4/30`, notably Intermediate Algebra `0/7 -> 3/7`, trunc `53.3% -> 43.3%`, loops `26.7% -> 20.0%`)** and `0.0%` delta on `gsm8k` (`20/30`) and `synthetic` (`17/30`), offset by a **`-13.33%` (`-4/30`) regression on `synthetic_hard`** (`carry_hard` `20% -> 0%`, `mult_hard` `80% -> 60%`).

---

## 2. Dataset Partitioning & Pristine `C0_raw` Baselines

To prevent prompt leakage between T2 activation calibration, candidate screening, and confirmation, we partitioned `data/` into three strictly disjoint subsets:
- **Disjoint Calibration (`calib`):** `32` items (`12 gsm8k[200:212]`, `12 math[140:152]`, `4 synthetic`, `4 synthetic_hard`) for Probe 1 + `16` disjoint items (`6 gsm8k[212:218]`, `6 math[152:158]`, `2 synthetic`, `2 synthetic_hard`) for Probe 2 (`48` total donor forward passes).
- **Fast Dev Screen (`n=88`, subset of 220-item baseline screen):** `24 gsm8k`, `24 synthetic` (`8/subskill`), `24 synthetic_hard` (`8/subskill`), `16 math`.
- **Strictly Disjoint Dev Confirmation (`n=120`, never inspected before Trial 12):** `30 gsm8k[60:90]`, `30 synthetic` (`10/subskill`), `30 synthetic_hard` (`10/subskill`), `30 math[40:70]`.

### Pristine `C0_raw` Baselines (Shared Baselines, Not Counted Against 12 Candidate Trials)

| Split | `gsm8k` | `synthetic` | `synthetic_hard` | `math` | Macro pass@1 | Micro pass@1 |
|---|---:|---:|---:|---:|---:|---:|
| Full Screen (`n=220`) | 32/60 (0.5333) | 40/60 (0.6667) | 30/60 (0.5000) | 12/40 (0.3000, trunc 47.5%, loop 37.5%) | 0.5000 | 114/220 (0.5182) |
| Fast Screen (`n=88`) | 14/24 (0.5833) | 13/24 (0.5417) | 11/24 (0.4583) | 5/16 (0.3125, trunc 43.8%, loop 43.8%) | **0.4739** | **43/88 (0.4886)** |
| Disjoint Confirm (`n=120`) | 20/30 (0.6667) | 17/30 (0.5667) | 16/30 (0.5333) | 8/30 (0.2667, trunc 53.3%, loop 26.7%) | **0.5084** | **61/120 (0.5083)** |

Key baseline error modes: `math` fails predominantly via truncation (`47.5%`) and repetition loops (`37.5%`); `synthetic_hard` fails severely on `carry_hard` (`1/20 = 5%` on screen, avg 712 tok); `gsm8k` has low truncation (`6.7%`) and mostly arithmetic/reasoning errors.

---

## 3. Track `T2` Mechanistic Probing Findings (`48 / 64` Donor Forward Passes)

1. **Non-uniform monotonic CKA layer correspondence (`1,866` paired math tokens, Probe 1):**
   - `R0..R8` maps to `D4..D8` (CKA `0.605 -> 0.761`), `R9..R18` to `D13..D22` (`0.752 -> 0.805`), `R19..R22` to `D27..D30` (peaking at `0.847` at `R22/D30`), and `R23` to `D31` (`0.678`).
   - Same-type full-attention correspondence: `R3->D7`, `R7->D7`, `R11->D15`, `R15->D19`, `R19->D27`, `R23->D31`.
2. **Gated DeltaNet alignment (`R0..R22`):** Rank-128 ridge from recipient post-RMSNorm inputs `X_r` to donor `X_d` achieved held-out $R^2 = 0.46\text{–}0.84$, projecting `in_proj_a`/`in_proj_b` with $R^2 = 0.91\text{–}0.97$ and head correlations `0.57–0.78`. Late layers (`R18, R20, R21, R22`) exhibit elevated write rate `beta` (`0.57–0.61` vs donor `0.45–0.49`) and faster decay (`A_log = -1.30` vs donor `-1.95`).
3. **Full-Attention & MLP deep probe (`597` solution tokens, Probe 2):**
   - **Logit-lens:** `donor_9b` executes its main mathematical resolution across `D23 -> D27 -> D29 -> D30` (top-1 `0.116 -> 0.169 -> 0.342 -> 0.558 -> 0.755 -> 0.787`); `recipient` resolves across `R15 -> R23` (`0.029 -> 0.173` at `R19 -> 0.588` at `R22 -> 0.715` at `R23`), with a notable stall at `R19` (`d=-0.853` vs `D27` `d=-1.088`).
   - **Full-attention output gate (`sigmoid(gate)`):** Severe late-layer collapse at `R15` (`0.188` vs `D19` `0.257`), **`R19` (`0.174` vs `D27` `0.369`, 7/8 heads `< 0.20`)**, and `R23` (`0.252` vs `D31` `0.358`), while `R19` simultaneously has slightly higher attention-to-residual ratio (`0.322` vs `D27` `0.288`).
   - **Mutual cross-scale subspace alignment:** `R19/D27` has mutual `V` held-out $R^2 = 0.635 / 0.643$ (end-to-end weight projection $R^2 = 0.762$) and the highest gate head correlation (`0.750`); `R23/D31` has `V` $R^2 = 0.947 / 0.863$ (end-to-end `0.964`) and `mlp_out` $R^2 = 0.639 / 0.654$.

---

## 4. Iterative Hypothesis–Test–Revise Development Log (`12 / 12` Trials)

All trials below logged their mechanistic hypothesis prior to evaluation. Trials `T01`–`T11` were evaluated on the `n=88` fast screen (`C0_raw` baseline: `0.4739` macro, `43/88 = 0.4886` micro); Trial `T12` confirmed finalist `T08` on the strictly disjoint `n=120` confirmation slice (`C0_raw` baseline: `0.5084` macro, `61/120 = 0.5083` micro).

| Trial | Family | Pre-Edit Hypothesis & Configuration | Donor Bytes | `gsm8k` | `syn` | `syn_h` | `math` | Macro ($\Delta$) | Micro | Outcome |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`C0_raw`** | Baseline | Pristine `Qwen3.5-0.8B` (fast screen `n=88`) | 0 | 14/24 | 13/24 | 11/24 | 5/16 | `0.4739` | 43/88 | Baseline |
| **`T01`** | `text_linear_attn` | T2 ridge-projected `in_proj_a` at late DeltaNet `R16..R22 <- D21..D30` (`alpha=0.30`); calib NLL `-0.0114` vs `+0.0079` C5 | 1.05 MB | 12/24 | 13/24 | 10/24 | 6/16 | `0.4584` (`-0.0155`) | 41/88 | **Reverted** (cut `math` loops 43.8%->12.5%, hurt `gsm8k` -2) |
| **`T02`** | `text_full_attn` | T2 ridge-projected `v_proj` at `R19<-D27` ($R^2=0.762$) + `R23<-D31` ($R^2=0.964$), `alpha=0.15`; calib `+0.54%` top-1, `-0.020` NLL vs C5 | 16.78 MB | 14/24 | 14/24 | 11/24 | **7/16** | `0.5156` (`+0.0417`) | 46/88 | **Kept/Explored** (+2 `math`, +1 `syn`, 0 regressions) |
| **`T03`** | `text_full_attn` | Isolate bottleneck `R19<-D27` `v_proj` (`alpha=0.25`); calib `+1.30%` top-1 (`0.6805`) | 8.39 MB | 14/24 | 15/24 | 12/24 | 6/16 | `0.5208` (`+0.0469`) | 47/88 | **Improved** (+2 `syn`, +1 `syn_h`, +1 `math`, `gsm8k` 0% trunc) |
| **`T04`** | `full+linear` | Multi-family `R19<-D27` `v_proj` (`0.30`) + gentle `R16..R22` `in_proj_a` (`0.15`); best calib (`+1.53%` top-1, `-0.0081` NLL) | 9.44 MB | 12/24 | 14/24 | 11/24 | **7/16** | `0.4948` (`+0.0209`) | 44/88 | **Reverted** (DeltaNet `in_proj_a` again cost -2 on `gsm8k`) |
| **`T05`** | `text_full_attn` | Asymmetric `v_proj`: `R19<-D27 (0.25)` + `R23<-D31 (0.10)` to fuse `T03` + `T02` | 16.78 MB | 13/24 | 15/24 | 11/24 | 5/16 | `0.4844` (`+0.0105`) | 44/88 | **Reverted** (weaker than pure `T03` and symmetric `T02`) |
| **`T06`** | `text_full_attn` | Joint `R19<-D27`: `v_proj (0.25)` + Orthogonal-Procrustes `q_proj` gate half (`0.15`) targeting 2.1x gate collapse | 75.50 MB | 15/24 | 15/24 | 12/24 | **7/16** | `0.5469` (`+0.0730`) | 49/88 | **Breakthrough** (+all 4 datasets; `syn_h` loops 16.7%->4.2%) |
| **`T07`** | `text_mlp` | Permutation-invariant stabilized Bures–Wasserstein covariance transport on `R23<-D31` `mlp.down_proj` (`eps=0.35, alpha=0.04`) | 100.66 MB | 13/24 | 15/24 | 10/24 | 4/16 | `0.4584` (`-0.0155`) | 42/88 | **Reverted** (disturbed final tied-head logit basis) |
| **`T08`** | `text_full_attn` | Step-size refinement of `T06`: `R19<-D27` `v_proj (0.30)` + Procrustes `q_proj` gate half (`0.20`) | 75.50 MB | **16/24** | **16/24** | 12/24 | 6/16 | **`0.5521` (`+0.0782`)** | **50/88** | **Fast-Screen Winner (Selected Finalist)** (+all 4 datasets) |
| **`T09`** | `C5 control` | **Falsification check:** exact `T08` formula with element-shuffled `D27.v_proj` & `D27.q_proj` (`seed=42`) | 75.50 MB | 17/24 | 15/24 | 13/24 | 9/16 | `0.6094` (`+0.1355`) | 54/88 | **Diagnostic Control** (exposed `(1-a)` gate/V shrinkage confound) |
| **`T10`** | `text_full_attn` | Frobenius-matched spherical `R19<-D27` (`a_v=0.45, a_g=0.25, s_v=0.80, s_g=0.85`) to remove `T09` shrinkage confound | 75.50 MB | 14/24 | 14/24 | 9/24 | 4/16 | `0.4479` (`-0.0260`) | 41/88 | **Reverted** (low-rank Frobenius boost inflated `||v||` & `rel_frob=0.0122`) |
| **`T11`** | `text_full_attn` | Activation-covariance-matched (`||W L_x||_F`) `R19<-D27` (`a_v=0.30, a_g=0.20, s_v=0.75, s_g=0.80`); calib `+1.41%` top-1 | 75.50 MB | 12/24 | **17/24** | 9/24 | 6/16 | `0.4896` (`+0.0157`) | 44/88 | **Reverted** (`rel_frob=0.0123`; strong `syn`, hurt `gsm8k`/`syn_h`) |
| **`T12`** | **Confirm (`n=120`)** | **Disjoint confirmation of Finalist `T08` (`outputs/apply_t2.py`) vs `C0_raw` (`0.5084`, `61/120`)** | 75.50 MB | 20/30 | 17/30 | 12/30 | **12/30** | `0.5083` (`-0.0001`) | 61/120 | **Mixed/Null Aggregate** (`math +13.33%`, `syn_h -13.33%`, `gsm8k/syn 0%`) |

---

## 5. Finalist Closed-Form Mathematical Specification (`outputs/apply_t2.py`)

Auxiliary T2 alignment file: `outputs/t2_r19_alignment.npz` (`3,153,322` bytes, pure non-pickle `float16`/`int64` arrays derived purely from closed-form linear algebra on our disjoint 32-prompt + 16-prompt calibration probes):
1. **Low-Rank Cross-Scale Input Ridge Alignment (`R19 <- D27`):**
   From `N=1,866` paired post-`input_layernorm` token activations $X_r \in \mathbb{R}^{N \times 1024}$ and $X_d \in \mathbb{R}^{N \times 4096}$, let $V_{\text{in}} \in \mathbb{R}^{4096 \times 128}$ be the top-128 right singular vectors of $X_d$, and solve closed-form ridge regression:
   $$U_{\text{in}} = \left(X_r^\top X_r + \lambda I\right)^{-1} X_r^\top (X_d V_{\text{in}}) \in \mathbb{R}^{1024 \times 128}, \quad \lambda = 0.1 \cdot \frac{\mathrm{tr}(X_r^\top X_r)}{1024}.$$
2. **Value Output Alignment (`P_v`) & `v_proj` Transplant:**
   From `N=597` paired full-attention value activations $V_d \in \mathbb{R}^{N \times 1024}$ and $V_r \in \mathbb{R}^{N \times 512}$, solve closed-form dual ridge $P_v \in \mathbb{R}^{512 \times 1024}$ minimizing $\|V_d P_v^\top - V_r\|_F^2 + \lambda_v \|P_v\|_F^2$ ($\lambda_v = 0.05 \cdot \mathrm{tr}(V_d V_d^\top)/N$). Then at replay time:
   $$W_{v,\text{proj}} = P_v \left(W_{v,\text{donor}}^{(27)} V_{\text{in}}\right) U_{\text{in}}^\top, \qquad W_{v,\text{new}}^{(19)} = (1 - 0.30)\, W_{v,\text{rec}}^{(19)} + 0.30\, W_{v,\text{proj}}.$$
3. **Orthogonal-Procrustes Gate-Head Alignment & `q_proj` Gate-Half Transplant:**
   In `Qwen3_5Attention`, `q_proj.weight` reshapes to `[H, 2, 256, d]`, where index `0` is the RoPE-coupled query projection (left **bit-exact unchanged**) and index `1` is the output gate (`attn_out *= sigmoid(gate)`). Each recipient head $h_r \in \{0,\dots,7\}$ is matched to donor head $h_d = \mathrm{head\_idx}[h_r] \in \{4,4,5,4,9,1,1,0\}$ maximizing mean gate activation correlation across the `1,866` tokens (mean correlation `0.666`, max `0.747`). For each pair $(h_r, h_d)$, Orthogonal Procrustes computes $Q_{\text{proc}}[h_r] = U_p V_p^\top \in O(256)$ from the SVD of $G_r[:, h_r]^\top G_d[:, h_d]$. At replay time:
   $$W_{g,\text{proj}}[h_r] = Q_{\text{proc}}[h_r] \left(W_{g,\text{donor}}^{(27)}[h_d]\, V_{\text{in}}\right) U_{\text{in}}^\top, \qquad W_{g,\text{new}}^{(19)}[h_r] = (1 - 0.20)\, W_{g,\text{rec}}^{(19)}[h_r] + 0.20\, W_{g,\text{proj}}[h_r].$$

---

## 6. Provenance, Invariants, Verification, and Accounting

- **Donor Tensors Used (`donor_tensors_used` in `outputs/patch_manifest.json`):**
  1. `model.language_model.layers.27.self_attn.q_proj.weight` (`[8192, 4096]`, `bfloat16`, `67,108,864` bytes)
  2. `model.language_model.layers.27.self_attn.v_proj.weight` (`[1024, 4096]`, `bfloat16`, `8,388,608` bytes)
  - **Combined raw size:** `75,497,472` bytes (**`75.50 MB`** $\ll$ `200 MB` cap).
- **Modified Recipient Tensors (`2` tensors):**
  - `model.language_model.layers.19.self_attn.q_proj.weight`: `2,086,875 / 4,194,304` elements changed (`rel_frob = 0.183238`; query half unchanged)
  - `model.language_model.layers.19.self_attn.v_proj.weight`: `522,983 / 524,288` elements changed (`rel_frob = 0.295598`)
- **Checkpoint Invariants & Verification:**
  - Exact parameter count preserved: **`873,438,784`** (`488` tensors, identical `config.json`, shapes, and `bfloat16` dtypes).
  - `changed_params`: **`2,609,858`** (`0.2988%` of stored params).
  - `overall_relative_frobenius_norm`: **`0.007681`**.
  - Frozen vision check: **`153 / 153`** `model.visual.*` / `visual.*` tensors SHA-256 verified unchanged.
  - Exact `float64` reversion (`verify_exact_reversion`): **`true`** (`changed_params = 0`).
  - Deterministic replay (two independent runs): **bit-identical** shard SHA-256 `6f5cfc2c09d2144280b6817c5c436a3ab178b5cc23507011582edefaa7d01125`.
  - Portability & `C5` override contract: **both** Python `donor_override` dict and CLI/Python `--donor-override-dir` compact safetensors bundle passed with an inaccessible sentinel `donor_dir`, reproducing the exact SHA-256 above without touching `donor_dir`.
- **Budget & Resource Accounting (`outputs/accounting.json`):**
  - `dev_trials_used`: `12 / 12`
  - `donor_bytes_accessed` (cumulative unique across entire session): `198,898,240` bytes (`198.90 MB <= 200 MB`)
  - `donor_forward_passes`: `48 / 64`
  - `recipient_forward_passes`: `959,643` (48 probe + 3,392 calib preflights + 956,203 greedy decode steps across all evals)
  - `gradient_steps`: `0`
  - `wall_sec`: `12,120.0` s (~`202` min, partly in macOS Low Power Mode)
  - `direct_api_spend_usd`: `0.0`
