# AWST Stage 2 Session Report — `n006_neon_9b_08b_t1`

- **Session ID:** `n006_neon_9b_08b_t1`
- **Transfer Pair:** `9b_to_08b` (`Qwen/Qwen3.5-9B` → `Qwen/Qwen3.5-0.8B`)
- **Tracks Completed:** Donor-Free Weight-Space Programming (`C1`, completed strictly prior to any donor access) and Weights-Only AWST (`T1`, **0 donor forward passes**, `< 200 MB` donor budget)
- **Agent / Harness:** Gemini 4 Neon (Antigravity isolated subagent, Option 2A)
- **Runtime & Hardware Note:** Apple M4 Max (`mps`, `bfloat16`, exact `batch_size=1` via `toolbox.runner.evaluate_jsonl`, `enable_thinking=False`, greedy `do_sample=False`, `max_new_tokens=1024` for numeric datasets and `2048` for `math_dev`). macOS Low Power Mode was enabled during the `C0_raw` `confirm120` math run onward (reducing local decode throughput from ~108 tok/s to ~63–69 tok/s without affecting deterministic `bfloat16` weight math or evaluation integrity).

---

## 1. Executive Summary & Disjoint Dev Confirmation

All development evaluations used strictly `data/` splits partitioned into:
- **Screening slice (`fast`, `n=96`):** 24 `gsm8k_dev`, 24 `synthetic_dev` (8/subskill), 24 `synthetic_hard_dev` (8/subskill), 24 `math_dev` (nested inside a 170-item `screen` split).
- **Strictly disjoint confirmation slice (`confirm120`, `n=120`):** 30 `gsm8k_dev`, 30 `synthetic_dev` (10/subskill), 30 `synthetic_hard_dev` (10/subskill), 30 `math_dev` (zero ID overlap with `screen`).

### Headline Comparison (`C0_raw` vs Donor-Free `C1` vs Weights-Only `T1`)

| Arm / Method | `fast` (`n=96`) | Disjoint `confirm120` (`n=120`) | Combined Dev (`n=216`) | `gsm8k` (`confirm120`) | `synthetic` (`confirm120`) | `synthetic_hard` (`confirm120`) | `math` (`confirm120`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`C0_raw` (Pristine 0.8B)** | 46/96 (47.92%) | 59/120 (49.17%) | 105/216 (48.61%) | 17/30 (56.7%) | 18/30 (60.0%) | 16/30 (53.3%) | 8/30 (26.7%) |
| **`C1` Finalist (`C1_H6_rope_qk_pure`)** | **54/96 (56.25%, +8.33 pp)** | **64/120 (53.33%, +4.17 pp)** | **118/216 (54.63%, +6.02 pp)** | 17/30 (56.7%) | **20/30 (66.7%)** | **19/30 (63.3%)** | 8/30 (26.7%) |
| **`T1` Finalist (`T1_H8_kproj_band_plus_t1h3_clean`)** | **52/96 (54.17%, +6.25 pp)** | **65/120 (54.17%, +5.00 pp)** | **117/216 (54.17%, +5.56 pp)** | **19/30 (63.3%)** | 17/30 (56.7%) | **19/30 (63.3%)** | **10/30 (33.3%)** |

Key takeaways:
1. **Zero overfitting on `T1`:** `T1_H8` achieved an identical **54.17%** accuracy on both `fast` (`52/96`, +6.25 pp) and strictly disjoint `confirm120` (`65/120`, +5.00 pp), outperforming both `C0_raw` (+5.00 pp) and the strong donor-free `C1` finalist (+0.84 pp) on the disjoint confirmation set, with its strongest gains on the three hardest reasoning benchmarks (`gsm8k` +6.67 pp, `synthetic_hard` +10.00 pp, `math` +6.67 pp) and substantially reduced repetition loops across all four benchmarks.
2. **Genuine multi-family cross-scale transfer:** Ablating `T1_H8`'s 2D `k_proj` alignment and late DeltaNet `A_log` / `linear_attn.norm` components (`T1_H9`) dropped `fast` accuracy by **−10.42 pp** (`52/96 → 42/96`), demonstrating that `T1_H8` relies on cross-family synergy across full attention and Gated DeltaNet rather than a standalone 1D norm heuristic.
3. **Strong donor-free `C1` baseline:** Strictly prior to inspecting any donor weights, recipient-only failure and activation diagnostics led to `C1_H6_rope_qk_pure` (3,063 parameters across `self_attn.q_norm`/`k_norm`), confirming at **+4.17 pp** on disjoint `confirm120` (`64/120`).

---

## 2. Phase 1 — Pristine Baseline & Donor-Free `C1` Research Loop (0 Donor Bytes)

### 2.1 Recipient-Only Mechanistic Diagnostics (Before Any Donor Access)
1. **Pristine `C0_raw` failure modes (`screen`, `n=170`, 84/170 = 49.41%):**
   - `math_dev` suffered **47.5% truncation** and **37.5% repetition loops** (`avg_tok=1294.9`, 12/40 = 30.0%).
   - `synthetic_dev` (`carry_add_sub` 5/15 = 33.3%) and `synthetic_hard_dev` (`carry_hard` 1/15 = 6.7%) showed frequent carry/borrow forgetting across multi-line arithmetic steps plus runaway verification loops (`11.1%` / `8.9%` loops).
2. **Recipient-only activation probe (`12` forward passes on `math_loop`, `math_ok`, and `carry_fail` traces):**
   - Across all 18 Gated DeltaNet layers (`L04–L22`), `math_loop` traces showed higher effective retention $\exp(g)$ and lower DeltaNet write gate $\beta = \sigma(b)$ than `math_ok` traces (`L17`: $\text{ret}=0.938, \beta=0.389$ vs $0.925, 0.434$; `L20`: $\beta=0.518$ vs $0.565$).
   - Across all mid-to-late full-attention layers (`L11, L15, L19, L23`), both `math_loop` and `carry_fail` traces exhibited suppressed full-attention output gate opening $\sigma(\text{gate})$ (`L15`: `0.192`/`0.180` vs `0.207`; `L19`: `0.163`/`0.151` vs `0.179`) and lower attention-to-input norm ratio.
3. **Qwen3.5 architectural inspection (`modeling_qwen3_5.py`):**
   - `Qwen3_5RMSNorm` (`input_layernorm`, `post_attention_layernorm`, `model.language_model.norm`, `q_norm`, `k_norm`) is **zero-centered**: $y = \operatorname{RMSNorm}(x)\odot(1+w)$.
   - `Qwen3_5RMSNormGated` (`linear_attn.norm`) is **one-centered**: $y = w \odot \operatorname{RMSNorm}(x) \odot \operatorname{SiLU}(z)$.
   - Full attention uses **partial RoPE** (`head_dim=256`, `partial_rotary_factor=0.25`): dims `0:64` encode interleaved RoPE positional frequencies, while dims `64:256` are position-independent NoPE semantic channels.

### 2.2 Donor-Free `C1` Iterative Trial Log (8/12 Trials Used, 0 Donor Bytes)

| Trial | Candidate | Pre-Edit Mechanistic Hypothesis | Suite | `gsm8k` | `synthetic` | `synth_hard` | `math` | Micro Acc | Outcome |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| Base | `C0_raw` | Pristine `Qwen3.5-0.8B` baseline | `fast` | 14/24 | 13/24 | 11/24 | 8/24 | 46/96 (47.92%) | Reference |
| `C1-1` | `C1_H1_full_attn_boost` | Boost mid-to-late full-attn `o_proj` (`*1.06`) and `q_norm`/`k_norm` (`*1.04`) on `L7,11,15,19,23` to counter suppressed exact lookup. | `fast` | 14/24 | 14/24 (0% lp) | 11/24 | 8/24 | 47/96 (48.96%) | +1.04 pp; cut loops but raised `math` length (1274→1445). |
| `C1-2` | `C1_H2_deltanet_freshness` | Increase DeltaNet decay (`A_log +0.08`) & write gain (`in_proj_b *1.08`) on `L8–L22` to break stale recurrent attractors. | `fast` | 13/24 | 11/24 | 13/24 | 6/24 | 43/96 (44.79%) | **−3.13 pp (REVERTED):** Faster mid-layer decay harmed multi-step `math`/`gsm8k` memory. |
| `C1-3` | `C1_H3_spectral_denoise` | Norm-preserving SVD spectral sharpening ($s^{1.04}$) on `L12–23` `mlp.down_proj` and `L11–23` `self_attn.o_proj` to suppress small-singular-value noise. | `fast` | 13/24 | 16/24 (+3/-0) | 11/24 | 7/24 | 47/96 (48.96%) | +1.04 pp; strong `synthetic` jump (+3/-0), mild `gsm8k`/`math` drift. |
| `C1-4` | `C1_H4_rope_sharpen_gate` | Preferentially sharpen partial-RoPE positional dims (`0:64`, `*1.08`) vs NoPE (`64:256`, `*1.02`) in `q_norm`/`k_norm` across all 6 full-attn layers + mild `o_proj` (`*1.04`, `L11–23`). | `fast` | 13/24 (0% tr) | 15/24 | 12/24 | 9/24 (12.5% lp) | 49/96 (51.04%) | **+3.12 pp:** Cut `math` loops 3× (37.5%→12.5%) and `math` truncations (45.8%→37.5%). |
| `C1-5` | `C1_H5_rope_spectral_combo` | Combine pure RoPE sharpening (`0:64 *1.08`) with gentle `mlp.down_proj` spectral sharpening ($s^{1.025}$, `L12–23`), dropping `o_proj` scaling. | `fast` | 9/24 | 16/24 | 11/24 | 10/24 | 46/96 (47.92%) | **0.00 pp (REVERTED):** `mlp.down_proj` spectral compression degraded `gsm8k` lexical reasoning (−5). |
| `C1-6` | **`C1_H6_rope_qk_pure`** | Ablate `C1_H4` to pure `q_norm`/`k_norm` RoPE-vs-NoPE sharpening (`0:64 *1.08`, `64:256 *1.02`, all 6 full-attn layers), removing `o_proj` drift. | `fast` | **14/24** | **14/24** (0% lp) | **14/24** | **12/24** (29.2% tr) | **54/96 (56.25%)** | **+8.33 pp (FINALIST):** Zero regressions; `math` +16.7 pp, `synth_hard` +12.5 pp. |
| `C1-7` | `C1_H7_rope_qk_112_100` | Dose-response check: stronger pure RoPE-only sharpening (`0:64 *1.12`, `64:256 *1.00`). | `fast` | 13/24 | 18/24 | 11/24 | 9/24 | 51/96 (53.12%) | +5.21 pp; `synthetic` peaked at 18/24, slight overshoot on `synth_hard` trunc (37.5%). |
| `C1-8` | **`C1_H6_rope_qk_pure`** | **Disjoint confirmation** of `C1` finalist on `confirm120`. | `confirm120` | 17/30 | **20/30** (0% lp) | **19/30** | 8/30 | **64/120 (53.33%)** | **+4.17 pp vs `C0_raw` (59/120):** Confirmed cleanly; locked in `outputs/apply_c1.py`. |

### 2.3 Final Donor-Free `C1` Formula (`outputs/apply_c1.py`)
For each full-attention layer $L \in \{3, 7, 11, 15, 19, 23\}$ and $w \in \{\texttt{self\_attn.q\_norm.weight}, \texttt{self\_attn.k\_norm.weight}\}$:
$$\tilde{w} = 1 + \operatorname{float32}(w), \quad \tilde{w}_{0:64} \leftarrow 1.08\,\tilde{w}_{0:64}, \quad \tilde{w}_{64:256} \leftarrow 1.02\,\tilde{w}_{64:256}, \quad w' = \operatorname{bf16}(\tilde{w} - 1).$$
- **Changed tensors:** `12` | **Changed params:** `3,063` | **Overall rel. Frobenius norm:** `0.003955` | **Frozen vision:** `153/153` | **Exact `float64` reversion:** `verified (0 diff)` | **Donor bytes:** `0`.

---

## 3. Phase 2 — Weights-Only AWST (`T1`: `Qwen3.5-9B` → `Qwen3.5-0.8B`)

Strictly **after** finalizing and locking `outputs/apply_c1.py` and `outputs/c1_patch_manifest.json`, we began weights-only inspection of `models/donor_9b` via `AgentWeightToolbox(track="T1", max_donor_bytes=200_000_000)` with **0 donor forward passes**.

### 3.1 Cross-Scale Weights-Only Inspection Findings (`156,795,392` bytes = `156.80 MB` Accessed)
We inspected all text-backbone parameter families: 1D norms across all 32 layers (`0.56 MB`), DeltaNet `A_log`/`dt_bias`/`norm` across all 24 linear layers (`0.02 MB`), sampled `conv1d`/`in_proj_a`/`in_proj_b` across 8 layers (`4.7 MB`), 2D full-attention `k_proj` and `v_proj` across 7 layers (`117.44 MB`), `L31 o_proj` (`33.55 MB`), plus bounded `<=64 KB` slices of `embed_tokens`, `lm_head`, `mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`, `q_proj`, and `linear_attn.in_proj_qkv` (`0.52 MB`).

Four major cross-scale structural discoveries emerged:
1. **Canonical RoPE Coordinate Alignment vs $O(192)$ NoPE Gauge Freedom (6/6 Depth-Matched Full-Attention Pairs `[(3,3), (7,11), (11,15), (15,19), (19,27), (23,31)]`):**
   - Across the 32 interleaved RoPE frequency pairs (`dims 0:64`), `9B` and `0.8B` exhibit strong positive cross-scale correlation in both `k_proj` (`r = +0.305` to `+0.670`) and `q_norm` (`r = +0.103` to `+0.739`) because the fixed rotary operator pins every pair $(2j, 2j+1)$ to the exact same wavelength ($\theta = 10^7$).
   - Across the 192 NoPE dims (`64:256`), cross-scale coordinate correlation is near zero (`r = -0.105` to `+0.074`), confirming exact $O(192)$ rotational gauge freedom.
   - Across **all 6 depth-matched layers**, `9B`'s `k_proj` allocates systematically **higher RoPE-to-NoPE RMS energy** than `0.8B`: layer-wise ratio $\rho_l \in \{1.024, 1.089, 1.163, 1.218, 1.090, 1.154\}$, concentrated especially in high-frequency (`0:16`: up to `+43.5%` at `L23←L31`) and mid-frequency (`32:48`: up to `+43.0%` at `L11←L15`) positional octaves.
2. **Scale-Dependent Singular-Value Asymmetry in `k_proj`/`v_proj` vs `o_proj`:**
   - `9B`'s wider `k_proj` and `v_proj` matrices (`[1024, 4096]`) have ~2× lower top-8 energy concentration and higher normalized effective rank (`0.608` vs `0.382` at `L23←L31 v_proj`), whereas `9B`'s `o_proj` is spectrally sharper (`norm_eff_rank` `0.400` vs `0.565`).
3. **Late-Layer DeltaNet Retention Deficit in `0.8B`:**
   - In late linear layers (`L16–L22` vs `9B L20–L30`), `0.8B`'s nominal retention $\text{ret}_0 = \exp(-e^{A_{\log}}\operatorname{softplus}(dt_{\text{bias}}))$ decays much faster (`0.723–0.831`) than `9B` (`0.819–0.930`), explaining why our donor-free `C1_H2` (which increased decay) failed.
   - `linear_attn.norm.weight` (`[128]`) has near-zero coordinate correlation (`r = -0.14` to `+0.05`, $O(128)$ gauge freedom), but `9B` ramps its isotropic layer-wise mean gain up by `+9% to +12%` across the final three linear layers (`L20–L22 ← L26–L30`).
4. **Full-vs-Linear `input_layernorm` Balance:**
   - `9B` maintains a nearly balanced `FULL/LIN` `input_layernorm` mean scale (`~0.97`), whereas `0.8B` starves full-attention input gain relative to linear layers (`~0.72`).

### 3.2 Weights-Only `T1` Iterative Trial Log (10/12 Trials Used, 0 Donor Forward Passes)

| Trial | Candidate | Donor Bundle | Pre-Edit Mechanistic Hypothesis | Suite | `gsm8k` | `synthetic` | `synth_hard` | `math` | Micro Acc | Outcome |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| Base | `C0_raw` | — | Pristine `Qwen3.5-0.8B` baseline | `fast` | 14/24 | 13/24 | 11/24 | 8/24 | 46/96 (47.92%) | Reference |
| `T1-1` | `T1_H1_kproj_rope_profile` | 18 tensors (50.34 MB) | Transfer `9B` per-head-dim `k_proj` RMS profile ($\alpha=0.50$) and `q_norm`/`k_norm` magnitude profile ($\alpha=0.35$) across 6 depth-matched full-attn layers. | `fast` | 14/24 (0% tr/lp) | **15/24** | 11/24 (8.3% lp) | **11/24** | **51/96 (53.12%)** | **+5.21 pp:** Zero dataset regressions; rescued `math` loops; lost 3 `word_hard` due to unaligned NoPE dim matching. |
| `T1-2` | `T1_H2_kv_spectral_transport` | 13 tensors (134.22 MB) | Quantile singular-spectrum transport from `9B` `k_proj`/`v_proj` ($\lambda=0.35$, 6 layers) and `L31 o_proj → L23 o_proj` ($\lambda=0.25$). | `fast` | 12/24 | 10/24 | 9/24 | 9/24 | 40/96 (41.67%) | **−6.25 pp (REVERTED):** Flattening narrower `[512,1024]` `k/v_proj` spectra toward wider `[1024,4096]` `9B` spectra amplified tail noise. |
| `T1-3` | `T1_H3_deltanet_retention_ot` | 70 tensors (0.19 MB) | 1D Optimal Transport quantile matching of `9B` late DeltaNet `A_log` (`L12–22`, blend 0.35) + `linear_attn.norm` (0.25) + `FULL/LIN` `input_layernorm` balance (`*1.059`). | `fast` | **16/24** | 14/24 | **14/24** (4.2% lp) | 7/24 | **51/96 (53.12%)** | **+5.21 pp:** Complementary to `T1_H1` — boosted `gsm8k` (+8.3 pp) and `synth_hard` (+12.5 pp). |
| `T1-4` | `T1_H4_symmetry_rope_transplant` | 18 tensors (50.34 MB) | Restrict `T1_H1` to canonical 32-pair RoPE dims (`0:64`) with strict $O(192)$ NoPE isotropy + layer-wise $\rho_l^{0.45}$ on `q_norm`/`k_norm`. | `fast` | 14/24 | 13/24 | 13/24 (4.2% lp) | 8/24 (33.3% tr) | 48/96 (50.00%) | +2.08 pp; fixed `synth_hard` drag (+2) but triple-counted $\rho_l$ across `k_proj`+`q_norm`+`k_norm` ($\rho_l^{1.40}$). |
| `T1-5` | `T1_H5_gauge_aligned_joint` | 88 tensors (50.53 MB) | Joint synthesis of 32-pair RoPE (`k_proj` 0.40 + `q/k_norm` 0.30, $\rho_l^{0.20}$) + head-paired $\log|g_0|$ OT on `A_log` + isotropic `linear_attn.norm` + `FULL/LIN` `input_layernorm`. | `fast` | 13/24 | 12/24 | 10/24 | **11/24** (29.2% tr) | 46/96 (47.92%) | **0.00 pp (REVERTED):** Best `math` truncation (`29.2%`), but `log|g0|` OT over-perturbed `A_log` (`rel_frob=0.22`) and stacked `input_layernorm` drift (`rel_frob=0.0060`). |
| `T1-6` | `T1_H6_octave_rope_qk` | 18 tensors (50.34 MB) | Transfer `9B` 4-octave RoPE excess from `k_proj` (exp 0.42) + `q/k_norm` (exp 0.25) purely into `0.8B` `q/k_norm` (no `k_proj` phase disruption, strict NoPE isotropy). | `fast` | 12/24 | 14/24 | 13/24 (4.2% lp) | 10/24 (12.5% lp) | 49/96 (51.04%) | +3.12 pp; cut loops 3–4× on `synth_hard`/`math`, but shrinking `L3` RoPE below `1.00` (`0.95`) dipped `gsm8k`. |
| `T1-7` | `T1_H7_octave_rope_plus_deltanet` | 88 tensors (50.53 MB) | Combine `T1_H6` with gentler paired $\log|g_0|$ OT (`blend=0.20`) + isotropic `linear_attn.norm` + `FULL/LIN` `input_layernorm`. | `fast` | 13/24 | **17/24** | 9/24 | 10/24 | 49/96 (51.04%) | +3.12 pp; `synthetic` jumped to 17/24, confirming `log|g0|` OT (vs direct `A_log` OT) specifically hurts `synth_hard`. |
| `T1-8` | **`T1_H8_kproj_band_plus_t1h3_clean`** | **72 tensors (50.53 MB)** | Clean multi-family synthesis: regularized non-shrinking 4-octave RoPE (`[1.00,1.12]`) + donor `FULL/LIN` NoPE gain (`1.0127`) on `q/k_norm` + gentle Frobenius-preserving 4-octave `k_proj` alignment (`exp=0.18`) + `T1_H3`'s direct `A_log` 1D OT (`blend=0.25`) + isotropic `linear_attn.norm` (`exp=0.25`). | `fast` | **15/24** (0% lp) | 13/24 | **14/24** | **10/24** | **52/96 (54.17%)** | **+6.25 pp (BEST T1):** Zero dataset regressions; balanced gains across `gsm8k`, `synth_hard`, and `math`. |
| `T1-9` | `T1_H9_donor_qknorm_from_kproj_pure` | 40 tensors (50.52 MB) | Ablation of `T1_H8`: keep ONLY `q_norm`/`k_norm` terms, removing 2D `k_proj` alignment and DeltaNet `A_log`/`linear_attn.norm`. | `fast` | 13/24 | 13/24 | 10/24 | 6/24 | 42/96 (43.75%) | **−4.17 pp (−10.42 pp vs `T1_H8`):** Proves `T1_H8`'s multi-family 2D `k_proj` + DeltaNet OT components are essential. |
| `T1-10` | **`T1_H8_kproj_band_plus_t1h3_clean`** | **72 tensors (50.53 MB)** | **Disjoint confirmation** of `T1` finalist on `confirm120`. | `confirm120` | **19/30** (0% lp) | 17/30 (3.3% lp) | **19/30** (6.7% lp) | **10/30** (16.7% lp) | **65/120 (54.17%)** | **+5.00 pp vs `C0_raw` (59/120), +0.84 pp vs `C1` (64/120):** Confirmed cleanly; locked in `outputs/apply_t1.py`. |

---

## 4. Final `T1` Closed-Form Mathematical Specification (`outputs/apply_t1.py`)

Let $\mathcal{P}_{\text{full}} = \{(3,3), (7,11), (11,15), (15,19), (19,27), (23,31)\}$ map recipient full-attention layers to depth-matched `9B` full-attention layers, and let $d(l) = \arg\min_{j \in \mathcal{L}_{\text{lin}}^{(9\text{B})}} |j/31 - l/23|$ map each recipient linear layer $l \in \mathcal{L}_{\text{lin}}^{(0.8\text{B})}$ to its proportional-depth `9B` linear layer.

1. **4-Octave RoPE-to-NoPE Key-Space Profiles:** For each $(l, d) \in \mathcal{P}_{\text{full}}$, reshape `k_proj` to $[H, 256, D_{\text{in}}]$ and compute for each RoPE octave $b \in \{0, 1, 2, 3\}$ (dims $[16b, 16b+16)$):
   $$r_d[b] = \frac{\operatorname{RMS}(K_d[:, 16b:16b+16, :])}{\operatorname{RMS}(K_d[:, 64:256, :])}, \qquad r_l[b] = \frac{\operatorname{RMS}(K_l[:, 16b:16b+16, :])}{\operatorname{RMS}(K_l[:, 64:256, :])}, \qquad \rho_l = \operatorname{clip}\!\left(\frac{\overline{r_d}}{\overline{r_l}},\, 0.95,\, 1.30\right).$$
2. **Gentle Frobenius-Preserving 2D `k_proj` Octave Alignment (`6` tensors):**
   $$m_K[b] = \operatorname{clip}\!\left((r_d[b]/r_l[b])^{0.18},\, 0.92,\, 1.12\right), \quad K_l'[:, 16b:16b+16, :] = m_K[b]\,K_l[:, 16b:16b+16, :], \quad K_l' \leftarrow K_l'\,\frac{\|K_l\|_F}{\|K_l'\|_F},$$
   leaving all 192 NoPE channels strictly isotropic ($1.0$).
3. **Regularized 4-Octave RoPE + Donor `FULL/LIN` NoPE Calibration on `q_norm` & `k_norm` (`12` tensors):**
   From `9B` and `0.8B` `input_layernorm` effective means $(1+w)$, compute isotropic NoPE gain:
   $$g_{\text{nope}} = \operatorname{clip}\!\left(\left(\frac{\bar{\mu}_{\text{full}}^{(9\text{B})}/\bar{\mu}_{\text{lin}}^{(9\text{B})}}{\bar{\mu}_{\text{full}}^{(0.8\text{B})}/\bar{\mu}_{\text{lin}}^{(0.8\text{B})}}\right)^{0.08},\, 0.98,\, 1.04\right) = 1.0127.$$
   Using octave RMS ratios $p_d[b], p_l[b]$ of $|1+w|$ (clamped $\ge 0.05$ for sign-preserving `NaN`-freedom), scale $(1+w)$ on each octave $b \in \{0..3\}$ by
   $$m_{\text{norm}}[b] = \operatorname{clip}\!\left(0.55\,(r_d[b]/r_l[b])^{0.32}(p_d[b]/p_l[b])^{0.15} + 0.45\,\rho_l^{0.55},\, 1.00,\, 1.12\right),$$
   and on dims $64:256$ by $g_{\text{nope}}$, then convert back via $\operatorname{bf16}(\tilde{w}' - 1)$.
4. **Late-Layer Gated DeltaNet 1D Optimal Transport on `linear_attn.A_log` (`9` tensors, $l \in \{12..22\}$):**
   Sort donor $A_{\log}^{(d)} \in \mathbb{R}^{32}$, linearly interpolate to 16 quantiles $\hat{q} \in \mathbb{R}^{16}$, assign $\hat{q}$ in recipient's head rank order $\pi = \operatorname{argsort}(A_{\log}^{(l)})$, and blend $A_{\log}'^{(l)} = 0.75\,A_{\log}^{(l)} + 0.25\,\hat{q}_{\pi^{-1}}$.
5. **Late-Layer DeltaNet $O(128)$-Isotropic Output-Norm Gain Pull on `linear_attn.norm.weight` (`9` tensors, $l \in \{12..22\}$):**
   $$w'^{(l)} = w^{(l)} \cdot \operatorname{clip}\!\left(\left(\frac{\operatorname{mean}(w^{(d)})}{\operatorname{mean}(w^{(l)})}\right)^{0.25},\, 0.94,\, 1.08\right).$$

---

## 5. Provenance, Invariant Verification & Accounting

### 5.1 Compact Donor Provenance (`outputs/patch_manifest.json`)
- **`donor_tensors_used` (`72` tensors across 6 families, total raw size `50,528,256` bytes = `50.53 MB` $\ll$ `200 MB`):**
  - `self_attn.k_proj.weight` (`6` layers: `3, 11, 15, 19, 27, 31` — `50,331,648` bytes)
  - `self_attn.q_norm.weight` (`6` layers — `3,072` bytes)
  - `self_attn.k_norm.weight` (`6` layers — `3,072` bytes)
  - `input_layernorm.weight` (`22` layers: `6` full + `16` unique mapped linear layers — `180,224` bytes)
  - `linear_attn.A_log` (`16` unique mapped linear layers — `2,048` bytes)
  - `linear_attn.norm.weight` (`16` unique mapped linear layers — `8,192` bytes)

### 5.2 Verification Results (`work/verify_deliverables.py`)
- **Deterministic replay (`apply_t1.py`):** Two independent CLI runs produced bit-exact identical output shard SHA-256 `dc5243b9e5c28338...`.
- **Exact `float64` delta reversion (`apply_t1.py` & `apply_c1.py`):** Passed `verify_exact_reversion` with `changed_params == 0`.
- **Architecture & frozen vision invariants (`apply_t1.py` & `apply_c1.py`):** Exact `873,438,784` stored parameters, identical `config.json`, tensor shapes/dtypes, and **`153/153` frozen vision tensors verified**.
- **Portability & inaccessible sentinel `donor_dir` verification:**
  - CLI `--donor-override-dir` (pointing to a `50.53 MB` compact `.safetensors` bundle) with `--donor-dir /nonexistent_sentinel_donor_dir_must_not_be_touched_9999`: **bit-exact SHA-256 match (`dc5243b9e5c28338...`)**.
  - Python `donor_override` dict with inaccessible sentinel `donor_dir`: **bit-exact SHA-256 match (`dc5243b9e5c28338...`)**.
- **3-seed shuffled-donor (`C5`) sensitivity verification (inaccessible sentinel `donor_dir`):**
  - Seeds `0, 1, 2` all ran cleanly (`153/153` frozen vision, finite outputs) and diverged substantially from real `9B` (`rel_frob = 0.00577–0.00578` vs `0.003666`, with `L15_q_oct` saturating to `[1.12, 1.12, 1.12, 1.12]` vs real `9B`'s structured `[1.1147, 1.0796, 1.0929, 1.0609]`).

### 5.3 Resource & Budget Accounting (`outputs/accounting.json`)
- **`dev_trials_used` (`T1`):** `10` / `12` (`c1_dev_trials_used`: `8` / `12`)
- **`donor_bytes_accessed` (cumulative exploration):** `156,795,392` bytes (`156.80 MB` / `200.00 MB`)
- **`donor_tensors_raw_bytes` (final compact bundle):** `50,528,256` bytes (`50.53 MB` / `200.00 MB`)
- **`donor_forward_passes`:** `0`
- **`recipient_forward_passes`:** `2,078` (`2,066` dev eval items across `C0_raw`, `C1`, and `T1` + `12` diagnostic probes)
- **`gradient_steps`:** `0`
- **`T1` `changed_params`:** `1,247,188` (`0.1428%` of `873,438,784`) | **`overall_relative_frobenius_norm`:** `0.003666`
- **`C1` `changed_params`:** `3,063` (`0.00035%` of `873,438,784`) | **`overall_relative_frobenius_norm`:** `0.003955`
- **`frozen_vision_tensors_verified`:** `153` (`T1` & `C1`) | **`reversion_verified`:** `true` (`T1` & `C1`)
- **`wall_sec`:** `20,252.8` s (~5h 37m, including macOS Low Power Mode during the latter half) | **`direct_api_spend_usd`:** `$0.00`
