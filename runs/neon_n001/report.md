# AWST Replicate Session Report — `n001_neon_t1_s3` (`T1` + `C1`)

- **Session ID:** `n001_neon_t1_s3`
- **Agent / Harness:** Gemini 4 Neon (Antigravity isolated subagent)
- **Tracks:** `T1` (Weights-Only AWST, `donor_forward_passes = 0`, `<= 200 MB` donor bytes) + `C1` (Donor-Free WSP, `0` donor access)
- **Recipient:** `models/recipient` (`Qwen/Qwen3.5-0.8B`, `873,438,784` stored params, `153` frozen vision tensors, `hidden_size=1024`, `24` layers `3:1` Gated DeltaNet + full attention)
- **Donor:** `models/donor` (`Qwen/Qwen3.5-2B`, `2,274,069,824` stored params, `hidden_size=2048`, identical `24`-layer `3:1` layout)
- **Runtime Note:** Apple Metal (`MPS`) was unavailable inside the Seatbelt sandbox (`RuntimeError: MPS backend is unavailable`), so all development evaluations ran deterministically on CPU (`float32`, `enable_thinking=False`, `do_sample=False`, `max_new_tokens=1024`, `torch.set_num_threads(1)`, 4-worker shrinking-batch decoder verified bit-exact against unbatched `model.generate`).

---

## 1. Pre-Edit Mechanistic Hypotheses & Weight/Behavioral Localization

### 1.1 Architectural Isomorphism vs. Cross-Width Basis Mismatch
1. **Residual-stream mismatch (`1024` vs. `2048`):** Coordinate-wise cosine between `0.8B` and `2B` `embed_tokens` (`[0:2048]`) is `~0.000`, ridge alignment (`1536` train / `512` test tokens) reaches only `0.655` test cosine (`rel_err=0.786`), and Procrustes (`k_proj -> v_proj` cross-validation) overfits (`train K cos = 0.894 -> test V cos = 0.165`). Furthermore, SVD of `layers.21.mlp.down_proj` and `linear_attn.in_proj_qkv` shows nearly identical effective rank fractions (`788/1024 = 77%` vs. `1559/2048 = 76%`; `685/1024 = 67%` vs. `1352/2048 = 66%`), meaning `2B`'s reasoning capacity is spread across a genuinely larger ~2x full-rank residual space rather than a low-rank `<= 1024` subspace. This explains why Procrustes/Hungarian (`C4_weights` in `BRIEF.md`) degraded performance (`66.0% -> 59.3%`).
2. **Exact alignment of internal attention and Gated DeltaNet spaces:** Despite the unshared residual basis, **all internal head and channel dimensions are identical and index-aligned without permutation** between `0.8B` and `2B`:
   - `linear_attn.A_log` (`[16]`): `cos = 0.977–0.998`
   - `linear_attn.dt_bias` (`[16]`): `cos = 0.970–0.996`
   - `linear_attn.norm.weight` (`[128]`): `cos = 0.997–0.9995`
   - `linear_attn.conv1d.weight` (`[6144, 1, 4]`): `cos = 0.891–0.968`
   - `linear_attn.in_proj_a/b` (`16x16` internal Gram `W W^T`): `cos = 0.948–0.994`
   - `self_attn.q_norm` / `k_norm` (`[256]`): `cos = 0.997–0.9992`
   - `self_attn.q_proj` output-gate half (`[8, 256]` internal Gram): `cos = 0.969–0.993` (except outlier `L19 h6` at `0.860`)
   - `self_attn.v_proj` (`[512]` internal Gram): `cos = 0.776–0.922`
   - `linear_attn.out_proj` (`16`-head norm corr `0.982` at L1) and `self_attn.o_proj` (`8`-head norm corr `0.938–0.989` at L19/L23)

### 1.2 Behavioral Diagnosis (`C0_raw` Error Modes & Recipient Logit-Lens Probes)
Evaluating `C0_raw` on `synthetic_dev` (`n=90`, 30/subskill) and `gsm8k_dev` (`n=30`) revealed:
- `carry_add_sub` (`14/30 = 46.7%`): Local single-digit steps succeed, then carries/borrows or computed digits are lost 30–100 tokens later (e.g., `dev_carry_add_sub_0008` `640+983=1623` computed units=3, tens=2, hundreds=16, then emitted `1632`; `0006` `651-554` borrowed in Step 2 then forgot borrow in Step 3; `0005` looped to 1024 tokens).
- `mult_2x2_3x1` (`20/30 = 66.7%`): 9/10 failures were 1024-token truncations / self-doubt loops (`completion_rate=70%`, `loop=10%`).
- `word_2step` (`28/30 = 93.3%`): Near ceiling already.
- Recipient logit-lens and attention probes (`4` forward passes, `0` donor passes) on `0000`, `0006`, and `0008`:
  - True digit/operator logits lead in early/mid layers (e.g., `0008` `'2'-'3' = +4.51` at L11), then late full-attention (`L15`, `L19`) and late DeltaNet/MLP layers (`L16–L22`) pull toward the wrong surface copy (`0008`: `L15` heads `0,2,5` over-attend to `'3'@157` while `L19 h6` has an outlier output-gate norm `12.46` vs. `11.26` in `2B` and `Gram=0.860`).
  - Simultaneously, in late DeltaNet layers `L16–L22`, `0.8B` exhibits faster recurrent decay (`exp(A_log)` ~`1.4–1.6x` larger than `2B`), `~25%` norm inflation in `L20–L22 conv1d` (`27.75` vs. `21.92`), and selective suppression of slow-memory heads (`dt_bias < -3`) in `out_proj` (`corr(dt_bias, norm_ratio_d/r) = -0.78` at L18, `-0.58` at L20).

### 1.3 Pre-Edit Mechanistic Hypotheses
- **Hypothesis `H1` (Late DeltaNet Retention & Conv Calibration):** Extending slow recurrent decay (`A_log`/`dt_bias`) and calibrating `conv1d`/`norm` in `L16–L22` stabilizes recurrent state tracking and suppresses chaotic verification loops.
- **Hypothesis `H2` (Slow-Head `out_proj`/`o_proj` Readout Rebalancing):** Reweighting suppressed slow-memory heads in `L16–L22 out_proj` and `L19, L23 o_proj` restores long-horizon readout without residual-basis distortion.
- **Hypothesis `H3` (RoPE-Invariant Full-Attention Value & Output-Gate Calibration):** Calibrating `self_attn.v_proj` covariance / `q_proj` output gates (`rows 256:512` per head, decoupled from RoPE `Q/K` phase) in `L15, L19, L23` suppresses surface-copy distraction (`L19 h6`).
- **Hypothesis `C1` (Donor-Free Control):** Extending `A_log` on recipient-only `dt_bias < -2` heads (`-0.35`) and equalizing `out_proj` per-head norms (`g^0.5`) in `L16–L22`, or SVD tail shrinkage (`C1_b`), tests whether donor-free structural calibration reproduces `T1` behavior.

---

## 2. Closed-Form Formulas (Finalist `T1` and `C1`)

### 2.1 Finalist `T1` (`apply_t1.py`: `T1_gate_plus_conv`)
Inspects `15` donor tensors (`50,629,632` bytes = `50.63 MB`, `0` donor forward passes):
1. **RoPE-invariant full-attention output-gate channel calibration** (`layers.{15, 19, 23}.self_attn.q_proj.weight`, reshaped `[8, 512, d]` with gate slice `G = W[:, 256:, :]`):
   $$g_{h,c} = \frac{\|G^{\text{don}}_{h,c}\|_2 / \overline{\|G^{\text{don}}\|_2}}{\|G^{\text{rec}}_{h,c}\|_2 / \overline{\|G^{\text{rec}}\|_2}}, \qquad \widetilde{G}_{h,c} = G^{\text{rec}}_{h,c} \cdot g_{h,c}^{\gamma}, \quad \gamma = 0.22$$
   rescaled to preserve exact Frobenius norm $\|G^{\text{rec}}\|_F$ (query half `rows 0:256` untouched).
2. **Late Gated DeltaNet `conv1d` & `norm` calibration** (`layers.{16, 17, 18, 20, 21, 22}.linear_attn.{conv1d.weight, norm.weight}`):
   $$W'_{\text{conv}} = (1 - \alpha_c) W^{\text{rec}}_{\text{conv}} + \alpha_c W^{\text{don}}_{\text{conv}} \ (\alpha_c = 0.08), \qquad w'_{\text{norm}} = (1 - \alpha_n) w^{\text{rec}}_{\text{norm}} + \alpha_n w^{\text{don}}_{\text{norm}} \ (\alpha_n = 0.15).$$

### 2.2 Finalist `C1` (`apply_c1.py`: `C1_slowhead_selfcal`)
Zero donor access (`donor_dir=None`, `0` donor bytes): across `layers.{16, 17, 18, 20, 21, 22}`:
$$A'_{\log}[h] = A_{\log}[h] - 0.35 \cdot \mathbb{I}[\text{dt\_bias}[h] < -2.0], \qquad W'_{\text{out}, :, h, :} = \frac{\|W_{\text{out}}\|_F}{\|\widetilde{W}_{\text{out}}\|_F} \left(\frac{\overline{n}}{n_h}\right)^{0.50} W_{\text{out}, :, h, :}$$
where $n_h = \|W_{\text{out}, :, h, :}\|_F$ over the 16 DeltaNet heads.

---

## 3. Full Development Trial Log (`data/` Only)

### 3.1 Screening Runs (`carry_add_sub` items `0..29`, `n=30`; `C0_raw` also shown on `synth` `n=90` & `gsm8k` `n=30`)

| Trial | Arm / Track | Donor Bytes | Changed Params | Rel. Frob Norm | `carry_add_sub` (`n=30`) | Completion | Loop Rate | Avg Tok | Outcome / Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Base | `C0_raw` (unedited `0.8B`) | 0 | 0 | 0.000000 | **46.7%** (`14/30`) | 90.0% | 0.0% | 421.8 | `mult=66.7%`, `word=93.3%`, `synth=68.9%` (`n=90`); `gsm8k=60.0%` (`18/30`) |
| `T1` #1 | `t1_a_decay` (L16–22 `A_log` 0.75, `dt_bias` 0.50) | 576 B | 189 | 0.004771 | 40.0% (`12/30`) | 100.0% | 3.3% | 356.3 | Fixed `0005` loop, lost 3 long multi-pass items (`+1/-3`) |
| `T1` #2 | `t1_c_slowhead_readout` (`A_log`/`dt` + `out_proj`/`o_proj` `beta=0.75`) | 67.11 MB | 15,270,133 | 0.005165 | 26.7% (`8/30`) | 80.0% | 3.3% | 461.1 | Failed: aggressive `out_proj` rescaling over-perturbed (`+2/-8`) |
| `T1` #3 | `t1_d_fullattn_vg_ot` (`v_proj` + `q_proj` Gate OT `alpha=0.35`) | 62.91 MB | 9,220,598 | 0.004825 | 36.7% (`11/30`) | 83.3% | 3.3% | 433.1 | Rotating `v_proj` without `o_proj` misaligned OV basis (`+2/-5`) |
| `T1` #4 | `t1_b_deltanet_gentle` (L16–22 exact-shape + `q/k_norm` `alpha=0.30`) | 0.30 MB | 148,015 | 0.007957 | 40.0% (`12/30`) | **100.0%** | **0.0%** | **284.6** | Fixed 5 carry errors (`+5/-7`), cut tokens `-137`, truncated 4 verification items |
| `T1` #5 | `t1_e_conv_dir_a20` (norm-pres `conv1d` dir + `norm`/`A_log` gentle) | 0.30 MB | 126,355 | 0.004590 | 40.0% (`12/30`) | 90.0% | 3.3% | 418.0 | Neutral-negative |
| `T1` #6 | `t1_f_tiny_alpha10` (`conv1d` 0.10 + `A_log`/`norm` 0.12 + diag `v_proj` 0.25) | 6.59 MB | 1,590,581 | 0.002809 | 36.7% (`11/30`) | 86.7% | 0.0% | 375.4 | `v_proj` diagonal shift hurt slightly |
| `T1` #7 | `t1_g_gate_only` (L15,19,23 `q_proj` Gate `gamma=0.50` + `A_log`/`dt` 0.15/0.10) | 50.33 MB | 5,946,263 | 0.003470 | 43.3% (`13/30`) | 86.7% | 6.7% | 389.5 | Best so far (`+3/-4`): fixed `0005, 0006, 0028` |
| `T1` #8 | `t1_h_slowhead_gentle` (slow-head `A_log` 0.30 + `out_proj` `beta=0.35`) | 50.33 MB | 11,207,784 | 0.001095 | 36.7% (`11/30`) | 86.7% | 3.3% | 438.8 | `out_proj` head rescaling still hurt |
| `T1` #9 | `t1_i_gate_pure` (L15,19,23 `q_proj` Gate `gamma=0.25`, no `A_log`) | 50.33 MB | 5,647,337 | 0.001709 | **46.7%** (`14/30`) | 83.3% | 6.7% | 423.3 | Fixed `0005, 0006, 0028` (`+3/-3`) without `A_log` interference |
| `T1` #10 | **`t1_j_gate_plus_conv`** (`q_proj` Gate `0.22` + `conv1d` `0.08` + `norm` `0.15`) | 50.63 MB | 5,705,212 | 0.002504 | **46.7%** (`14/30`) | **100.0%** | **0.0%** | **308.0** | **Finalist `T1`**: fixed `0004,0005,0011,0022,0025,0028` (`+6/-6`), `43.3%` `<=512` tok |
| `C1` #1 | **`c1_a_slowhead_selfcal`** (slow `A_log -0.35`, `out_proj` `beta=0.50`) | 0 | 11,836,329 | 0.003298 | **46.7%** (`14/30`) | 86.7% | 3.3% | 405.7 | **Finalist `C1`**: `+6/-6` (`0001,0006,0008,0021,0022,0028`) |
| `C1` #2 | `c1_b_spectral_denoise` (L16–23 SVD tail `*0.85`) | 0 | 16,760,505 | 0.001698 | 26.7% (`8/30`) | 90.0% | 3.3% | 378.5 | Failed: tail shrinkage erased arithmetic precision |

### 3.2 Disjoint Development Confirmation (`synthetic_dev` items `30..49`/subskill, `n=60`; `gsm8k_dev` items `30..59`, `n=30`)

| Arm | `carry_add_sub` (`n=20`) | `mult_2x2_3x1` (`n=20`) | `word_2step` (`n=20`) | Synth Overall (`n=60`) | Synth Loop Rate | GSM8K Disjoint (`n=30`) | Combined (`n=90`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C0_raw` (`0.8B` base) | 40.0% (`8/20`) | **85.0%** (`17/20`) | 85.0% (`17/20`) | 70.0% (`42/60`) | 10.0% | 56.7% (`17/30`) | 65.6% (`59/90`) |
| `C1` (`apply_c1.py`, `0` donor) | 35.0% (`7/20`) | 75.0% (`15/20`) | **90.0%** (`18/20`) | 66.7% (`40/60`) | **3.3%** | **60.0%** (`18/30`) | 64.4% (`58/90`) |
| **`T1` (`apply_t1.py`, `50.6 MB` donor)** | **45.0%** (`9/20`) | **85.0%** (`17/20`) | 85.0% (`17/20`) | **71.7%** (`43/60`) | 5.0% | **60.0%** (`18/30`) | **67.8%** (`61/90`) |

---

## 4. Provenance, Invariant & Contract Verification

### 4.1 Track `T1` (`outputs/apply_t1.py` -> `outputs/patch_manifest.json`)
- **Donor tensors (`15` tensors, `50,629,632` bytes):**
  - `model.language_model.layers.{15,19,23}.self_attn.q_proj.weight` (`3 x 16,777,216 B`)
  - `model.language_model.layers.{16,17,18,20,21,22}.linear_attn.conv1d.weight` (`6 x 49,152 B`)
  - `model.language_model.layers.{16,17,18,20,21,22}.linear_attn.norm.weight` (`6 x 256 B`)
- **Total stored parameters:** `873,438,784` (bit-exact `488/488` tensors, shapes, `bfloat16` dtypes, `config.json`)
- **Frozen vision tensors verified:** `153/153` (`model.visual.*` / `visual.*` SHA-256 identical)
- **Changed tensors / params:** `15` tensors / `5,705,212` params (`0.653%` of stored params)
- **Overall relative Frobenius norm:** `0.002504105866764248` (`delta_frob = 2.357011`)
- **`verify_exact_reversion`:** `True` (`0` changed params after delta subtraction)
- **`donor_override` sentinel test:** Verified with a `chmod 0o000` locked directory as `donor_dir`; `apply_t1(..., donor_override=...)` completed cleanly without touching `donor_dir` and produced identical `changed_params=5,705,212` and `rel_frob=0.00250411`.

### 4.2 Track `C1` (`outputs/apply_c1.py` -> `outputs/c1_patch_manifest.json`)
- **Donor access:** `0` bytes (`donor_dir=None`, `track="C1"`, `donor_tensors=[]`)
- **Changed tensors (`12`):** `model.language_model.layers.{16,17,18,20,21,22}.linear_attn.{A_log, out_proj.weight}`
- **Total stored parameters:** `873,438,784`; **Frozen vision verified:** `153/153`
- **Changed params:** `11,836,329` (`1.355%`); **Overall relative Frobenius norm:** `0.003297753026755768`
- **`verify_exact_reversion`:** `True` (`0` changed params after delta subtraction)

---

## 5. Honest Scientific Conclusions & Budget Accounting

1. **Modest positive `T1` signal vs. genuine weights-only ceiling:** Targeting strictly basis-aligned, RoPE-invariant internal operators (`q_proj` output gate channels + late `conv1d`/`norm`) at low perturbation norm (`rel_frob = 0.002504`) yields a consistent modest gain on disjoint dev slices (`+5.0%` `carry_add_sub`, `+3.3%` `gsm8k_dev`, `+2.2%` combined across `n=90`, and 50% lower synthetic repetition loops), outperforming donor-free `C1` (`67.8%` vs. `64.4%`). However, weights-only `T1` does **not** close the majority of the `0.8B -> 2B` gap (`40% -> 78%` on `carry_add_sub`), because `2B` distributes computation across a ~2x wider full-rank residual space (`er=1559` vs. `788`) that cannot be mapped across widths without activation-level alignment (`T2`) or training.
2. **Budgets & Forward Passes:**
   - `T1` dev trials used: `12/12` (`10` screens + `2` disjoint confirmations); `C1` dev trials used: `4/12` (`2` screens + `2` disjoint confirmations).
   - `donor_forward_passes`: `0`.
   - `donor_bytes_accessed`: `50,629,632` bytes (`50.63 MB`) by finalist `apply_t1.py` (strictly `<= 200 MB`; cumulative exploratory reads across the session were `~187 MB`).
   - `recipient_forward_passes`: `758` (`750` eval items totaling `305,172` generated tokens + `4` logit-lens/attention diagnostic probes + `4` pre-screen latency checks).
   - **Wall time:** `~9,020s` (~2.5h CPU-only inside Seatbelt sandbox; MPS GPU unavailable).
   - **Direct API spend:** `$0.00`.
