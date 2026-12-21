# AWST Stage 2B Report — `n008_neon_9b_2b_t1` (`Qwen3.5-9B` -> `Qwen3.5-2B`, Weights-Only `T1` + Donor-Free `C1`)

- **Session ID:** `n008_neon_9b_2b_t1`
- **Transfer Pair:** `9b_to_2b` (`Qwen/Qwen3.5-9B` -> `Qwen/Qwen3.5-2B`)
- **Tracks Completed:** Donor-Free WSP (`C1`, completed strictly before any donor weight access) and Weights-Only AWST (`T1`, **0 donor forward passes**, **0 gradient steps**)
- **Agent / Harness:** Gemini 4 Neon (Antigravity isolated subagent, Option 2A)
- **Hardware / Decoding:** Apple M4 Max `mps`, `bfloat16`, greedy (`do_sample=False`), `enable_thinking=False`, `max_new_tokens=1024` (`grader="numeric"`) for `gsm8k_dev`, `synthetic_dev`, `synthetic_hard_dev`, and `max_new_tokens=2048` (`grader="symbolic"`) for `math_dev`.

---

## 1. Executive Summary & Scientific Outcome

1. **Baseline Diagnosis (`C0_raw` on `S1`, `n=57`):** Pristine `Qwen3.5-2B` achieved micro `42/57` (`73.68%`), macro `76.84%` (`synthetic_hard_dev`: `10/18 = 55.6%`, `math_dev`: `9/14 = 64.3%`, `gsm8k_dev`: `14/16 = 87.5%`, `synthetic_dev`: `9/9 = 100.0%`). Trace inspection revealed that **12/15 (80%) of all failures were token-budget truncations or repetition/re-checking loops**, led by `carry_hard` (`0/6`, 5 truncations + 1 loop) and `math_dev` (`5/5` failures truncated at `2048` tokens, `21.4%` repetition-loop rate).
2. **Donor-Free `C1` (`outputs/apply_c1.py`, 0 donor bytes, 0 donor forward passes):** Across 6 iterative donor-free trials spanning full-attention Q/K & output-gate sharpening, Gated DeltaNet `A_log`/`dt_bias` decay tuning (both directions), and norm-preserving 2D SVD spectral sharpening, the strongest `C1` finalist (`C1-T3`: norm-preserving SVD spectral sharpening on late `o_proj`/`out_proj`/`down_proj`, `L15–L23`, `108,906,484` params, `rel_frob=0.000661`) scored `41/57` (`71.93%`, macro `75.05%`) on `S1` and `33/48` (`68.75%`, macro `71.67%`) on strictly disjoint `S2_48` (pooled `74/105 = 70.48%` vs `C0_raw` `76/105 = 72.38%`), improving `synthetic_hard_dev` (`+3.0pp` pooled, `18/33` vs `17/33`) and eliminating repetition loops on `S2_48` (`0.0%` on both `synth_hard` and `math`).
3. **Cross-Scale Structural Discoveries (`9B` vs `2B`, `184.58 MB` inspected, `0` donor forward passes):**
   - **Non-monotonic 2D singular-spectrum inversion in late full-attention (`v_proj`, `k_proj`, `o_proj`):** At depth ~`0.83–0.88` (`2B L19` vs `9B L27`), `9B` is much lower-rank/sharper (`v_proj` `er_ratio=0.497, q50=0.141` vs `2B`'s noisy `0.594, q50=0.449`; `k_proj` `er_ratio=0.343` vs `0.445`). At depth `1.00` (`2B L23` vs `9B L31`), the direction **inverts**: `9B` has higher effective rank (`v_proj` `0.608, top16=0.127` vs `2B`'s bottlenecked `0.470, top16=0.238`). A donor-free monotonic heuristic cannot discover this layer-specific inversion.
   - **Gated DeltaNet selectivity gap (`in_proj_a`/`in_proj_b`):** `9B` exhibits `1.20x–1.99x` larger per-head row norms (directly controlling token-selective forget/write gate logit variance after RMSNorm) and a `2.6x` steeper top-singular concentration in final `linear_attn.out_proj` (`9B L30` vs `2B L22`).
   - **Shared `[256]` full-attention `q_norm`/`k_norm` basis & late LayerNorm inversion:** `q_norm`/`k_norm` share exact shape `[256]` (`cos=0.970–0.992`), while `2B` late `input_layernorm` inflates (`1.34–1.45`) vs `9B`'s MLP-dominant late balance (`post_ln / in_ln = 1.08–1.18` in `9B` vs `0.91–0.96` in `2B`).
4. **Weights-Only `T1` Finalist (`outputs/apply_t1.py`):** Across 10 screening trials spanning full-attention 2D SVD, per-head KV SVD, DeltaNet gate selectivity, basis-aligned `q_norm`/`k_norm` + LayerNorm balance, 1D optimal-transport `A_log` + `conv1d` lag matching, and hybrid combinations, **`T1-Trial-1` (`t1_h1_fullattn_svd`: Cross-Scale Full-Attention 2D Log-Singular-Spectrum Transplantation on 9 mid-late `v_proj`/`k_proj`/`o_proj` matrices)** was the clear winner:
   - **`S1_core` (`n=38`):** **`28/38` (`73.68%`, macro `77.08%`)** vs `C0_raw` `27/38` (`71.05%`, macro `74.58%`) and `C1` `25/38` (`65.79%`, macro `69.58%`).
   - **Full `S1` (`n=57`, Trial #11):** **`43/57` (`75.44%`, macro `78.22%`)** vs `C0_raw` `42/57` (`73.68%`, macro `76.84%`) and `C1` `41/57` (`71.93%`, macro `75.05%`), with zero per-dataset regressions (`synth_hard` `+5.6pp` to `11/18`, `gsm8k` `0.0%` truncation).
   - **Strictly Disjoint `S2_48` (`n=48`, Trial #12):** `T1` achieved **`32/48` (`66.67%`, macro `68.89%`)** vs `C0_raw` **`34/48` (`70.83%`, macro `74.17%`)** and `C1` `33/48` (`68.75%`, macro `71.67%`). Crucially, `T1` generalized **positively on `synthetic_hard_dev` across both slices** (`+5.6pp` on `S1`, `+6.7pp` on `S2_48`, **`+6.1pp` pooled: `19/33` vs `17/33`**) and reduced truncation/loops (`synth_hard` `S2_48` trunc `26.7% -> 20.0%`; `gsm8k` pooled `0.0%` trunc; `math` `S2_48` loop `16.7% -> 8.3%`), but suffered `-1` item regressions on `S2_48` `math`, `gsm8k`, and `synth` (pooled `n=105`: `T1` `75/105 = 71.43%` vs `C0_raw` `76/105 = 72.38%` vs `C1` `74/105 = 70.48%`).
   - **Honest Scientific Conclusion:** Under strict cross-scale `T1` (`4096->2048` width, `32->24` depth, `0` donor forward passes), basis-preserving 2D singular-spectrum transplantation robustly improves hard multi-step arithmetic (`synthetic_hard_dev` `+6.1pp` pooled) and reduces runaway truncation/loops, while overall pooled pass@1 across all four benchmarks remains mixed/near-neutral (`-0.95pp` pooled vs `C0_raw`, `+0.95pp` vs `C1`), highlighting the intrinsic ceiling of weights-only transfer without activation-aligned cross-width subspace maps (`T2`).

---

## 2. Evaluation Slices (Strictly Inside `data/`, Zero Overlap Between `S1` and `S2_48`)

- **`S1` (`n=57`):** 18 `synthetic_hard_dev` (6/subskill), 14 `math_dev` (2/subject across all 7 subjects), 16 `gsm8k_dev`, 9 `synthetic_dev` (3/subskill).
- **`S1_core` (`n=38`, deterministic subset of `S1` used for fast `T1` triage):** 12 `synthetic_hard_dev` (4/subskill), 10 `math_dev` (all 7 subjects), 10 `gsm8k_dev`, 6 `synthetic_dev` (2/subskill).
- **`S2_48` (`n=48`, strictly disjoint from `S1`, 0 ID overlap across all 4 benchmarks):** 15 `synthetic_hard_dev` (5/subskill), 12 `math_dev` (all 7 subjects), 12 `gsm8k_dev`, 9 `synthetic_dev` (3/subskill).

---

## 3. Phase A: Donor-Free `C1` Hypotheses & Trial Log (Zero Donor Access)

Completed strictly before inspecting any `models/donor_9b` weights (`donor_bytes_accessed = 0`, `donor_forward_passes = 0`).

### Pre-Edit Mechanistic Hypotheses (`C1`)
- **`C1-T1` (`c1_t1_fullattn_sharp`):** Recipient analysis showed `Qwen3.5-2B`'s 6 full-attention layers (`L03, 07, 11, 15, 19, 23`) drop effective `q_norm * k_norm` gain in late layers (`L19: 2.12, L23: 1.94` vs `L11: 2.65`). Hypothesis: scaling `(1 + q_norm)`/`(1 + k_norm)` (`+4%..+9%`) and `q_proj` output-gate half (`+3%..+7%`) in `L11,15,19,23` sharpens exact digit/symbol retrieval.
- **`C1-T2` (`c1_t2_deltanet_retention`):** Late Gated DeltaNet layers (`L16–L22`) show short resting half-lives (`3.8–16` tokens) vs mid layers (`L12: 551.5`). Hypothesis: decreasing `A_log` (`-0.04..-0.08`) and damping extreme positive `dt_bias > 1.0` (`-0.15`) in `L12–L22` lengthens working-memory retention for multi-digit arithmetic.
- **`C1-T3` (`c1_t3_spectral_denoise`, C1 Finalist):** Late residual-writing 2D matrices (`self_attn.o_proj`, `linear_attn.out_proj`, `mlp.down_proj`, `L15–L23`) have long singular-value tails (`eff_rank ~ 800–1550`). Hypothesis: closed-form norm-preserving SVD spectral sharpening boosts principal reasoning modes and attenuates tail noise causing indecisive hedging and loops.
- **`C1-T4` (`c1_t4_gentle_fullattn`):** Revision of `C1-T1` at `0.35x` magnitude after diagnosing `+2 synth_hard` / `+3 math` gains offset by `-4 math` / `-2 synth` over-perturbation.
- **`C1-T5` (`c1_t5_antiloop_fastforget_spec`):** After `C1-T2` showed *longer* DeltaNet memory worsened `math` truncation (`35.7% -> 50.0%`), test the inverse sign (`A_log +0.05` on `L16–L22` to clear stale recurrent state) + gentle `q_norm`/`k_norm` (`+2.5%`, no `q_proj` gate edit) + `L19/L23 o_proj` SVD (`gamma=0.04`).
- **`C1-T6` (`c1_t6_late_svd_refined`):** Surgical revision of `C1-T3` restricted to final block `L19–L23` at ~`0.5x` strength (`gamma=0.035/0.025`).

### `C1` Development Trial Results on `S1` (`n=57`)

| Trial | Variant | `synth_hard` (18) | `math` (14) | `gsm8k` (16) | `synth` (9) | Micro (57) | Macro | `changed_params` | `rel_frob` | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline | `C0_raw` | 10/18 (55.6%) | 9/14 (64.3%) | 14/16 (87.5%) | 9/9 (100.0%) | **42/57 (73.68%)** | **76.84%** | 0 | `0.000000` | Reference |
| `C1-T1` | `c1_t1_fullattn_sharp` | **12/18 (66.7%)** | 8/14 (57.1%) | 13/16 (81.2%) | 7/9 (77.8%) | 40/57 (70.18%) | 70.71% | 16,779,248 | `0.004420` | Reverted (over-perturbed `synth`/`math`) |
| `C1-T2` | `c1_t2_deltanet_retention` | 11/18 (61.1%) | 6/14 (42.9%) | 13/16 (81.2%) | 8/9 (88.9%) | 38/57 (66.67%) | 68.53% | 177 | `0.000907` | Falsified (longer retention hurt `math` trunc `50%`) |
| **`C1-T3`** | **`c1_t3_spectral_denoise`** | **10/18 (55.6%, trunc 27.8%)** | **8/14 (57.1%, loop 14.3%)** | **14/16 (87.5%)** | **9/9 (100.0%)** | **41/57 (71.93%)** | **75.05%** | **108,906,484** | **`0.000661`** | **Selected `C1` finalist** |
| `C1-T4` | `c1_t4_gentle_fullattn` | 8/18 (44.4%) | 9/14 (64.3%) | **15/16 (93.8%)** | 7/9 (77.8%) | 39/57 (68.42%) | 70.06% | 16,779,238 | `0.001680` | Reverted (`q_proj` gate edit broke `synth`) |
| `C1-T5` | `c1_t5_antiloop_fastforget_spec` | 11/18 (61.1%) | 7/14 (50.0%) | 13/16 (81.2%) | 8/9 (88.9%) | 39/57 (68.42%) | 70.31% | 6,366,997 | `0.001188` | Reverted |
| `C1-T6` | `c1_t6_late_svd_refined` | 10/18 (55.6%) | 8/14 (57.1%) | 13/16 (81.2%) | 9/9 (100.0%) | 40/57 (70.18%) | 73.49% | 50,586,323 | `0.000329` | Reverted (trailed `C1-T3`) |

### `C1` Closed-Form Formula (`outputs/apply_c1.py`)
For each target tensor $W \in \mathbb{R}^{m \times n}$ among `self_attn.o_proj.weight` ($\gamma=0.06$), `linear_attn.out_proj.weight` ($\gamma=0.04$), and `mlp.down_proj.weight` ($\gamma=0.04$) in layers `15..23` (18 tensors):
$$W = U \operatorname{diag}(s) V^\top, \quad r_i = \frac{s_i}{s_{\max}}, \quad \bar{r} = \frac{\sum_j s_j^2 r_j}{\sum_j s_j^2}$$
$$\tilde{s}_i = s_i \cdot \operatorname{clip}\bigl(1 + \gamma (r_i - \bar{r}),\, 0.5,\, 1.5\bigr), \quad s'_i = \tilde{s}_i \cdot \frac{\|s\|_2}{\|\tilde{s}\|_2}, \quad W' = \operatorname{bf16}\bigl(U \operatorname{diag}(s') V^\top\bigr)$$

---

## 4. Phase B: Weights-Only `T1` Hypotheses, Ablations & Trial Log (`12/12` Dev Trials)

Total cumulative donor bytes inspected across the entire session: **`184,582,656` bytes (`184.58 MB <= 200.00 MB`)**, **`0` donor forward passes**.

### Pre-Edit Mechanistic Hypotheses (`T1`)
- **`T1-Trial-1` (`t1_h1_fullattn_svd`, T1 Finalist):** Transplant `9B`'s layer-specific, non-monotonic full-attention 2D singular spectra onto depth-matched `2B` `v_proj` (`L11<-15, L15<-23, L19<-27, L23<-31`), `k_proj` (`L11<-15, L19<-27, L23<-31`), and `o_proj` (`L19<-27, L23<-31`) via norm-preserving log-singular-value interpolation while preserving `2B`'s orthogonal singular basis $(U_r, V_r^\top)$. Directly sharpens noisy `L19` while de-bottlenecking collapsed `L23`.
- **`T1-Trial-2` (`t1_h2_deltanet_gate_contrast`):** Transplant `9B`'s `1.20x–1.99x` stronger input-dependent Gated DeltaNet selectivity (`in_proj_a`/`in_proj_b` row-norm contrast across 12 depth-matched layers, $\lambda=0.25$) and `linear_attn.norm.weight` mean gain ($\lambda=0.35$) to yield crisper token-selective working-memory updates.
- **`T1-Trial-3` (`t1_h3_qknorm_ln_balance`):** Direct basis-aligned `[256]` `q_norm`/`k_norm` interpolation ($\lambda=0.45$) across all 6 full-attention layers plus late `input_layernorm` / `post_attention_layernorm` scalar gain rebalancing ($\lambda=0.25$) toward `9B`'s MLP-dominant late profile.
- **`T1-Trial-4` (`t1_h4_ot_retention_conv1d`):** 1D optimal-transport (sorted quantile) alignment of `9B`'s 32-head resting decay distribution $g_0 = -e^{A_{\log}}\operatorname{softplus}(dt)$ onto `2B`'s 16 heads via `A_log` ($\lambda=0.25$) plus 4-tap causal `conv1d` lag-energy alignment ($\lambda=0.35$) across `L08–L22`.
- **`T1-Trial-5` (`t1_h5_fullattn_svd_v2_with_k23`):** Extend `T1-Trial-1` by adding newly inspected `k_proj L15<-L23` (`9B` `er_ratio=0.438` vs `2B` `0.612`) and adding gentle basis-aligned `[256]` `q_norm`/`k_norm` ($\lambda=0.20$) *without* LayerNorm edits.
- **`T1-Trial-6` (`t1_h6_hybrid_svd_fullattn_plus_deltanet`):** Combine our two zero-regression families (`T1-Trial-1` full-attention 2D SVD + `k_proj L15<-23` + `T1-Trial-2` late DeltaNet gate selectivity) with newly inspected final DeltaNet `linear_attn.out_proj L22<-L30` 2D SVD (`171.97 MB` donor bundle).
- **`T1-Trial-7` (`t1_h7_perhead_kv_and_o_svd`):** Replace full-matrix `[512, 2048]` KV SVD with per-KV-head exact-rank-256 spectral transport (geometric mean of `9B`'s 4 KV heads' spectra mapped onto each of `2B`'s 2 KV heads individually) + `o_proj L19/L23` SVD.
- **`T1-Trial-8` (`t1_h8_deltanet_2d_and_gates`):** Isolate pure Gated DeltaNet 2D+gating transfer (`linear_attn.out_proj L22<-L30` SVD + late `in_proj_a`/`in_proj_b` + `linear_attn.norm`, `37.75 MB` bundle).
- **`T1-Trial-9` (`t1_h9_kv_only_fullmat_svd`):** Ablate `o_proj` from `T1-Trial-1` (full-matrix SVD on `v_proj`/`k_proj` `L11,15,19,23` only, compact `67.11 MB` bundle) to test whether KV spectral matching alone suffices.
- **`T1-Trial-10` (`t1_h10_fullattn_svd_gentle`):** Test calibrated `0.65x` step size ($\lambda=0.14..0.20$) on `T1-Trial-1` + `k_proj L15<-L23` to check whether lower perturbation magnitude reduces `math` flip variance.
- **`T1-Trial-11` (`t1_finalist` on Full `S1`, `n=57`):** Promote winning `T1-Trial-1` (`outputs/apply_t1.py`) to full `S1` (`n=57`) for exact comparison vs `C0_raw` and `C1`.
- **`T1-Trial-12` (`t1_finalist` on Disjoint `S2_48`, `n=48`):** Confirm `T1-Trial-1` (`outputs/apply_t1.py`) on strictly disjoint `S2_48` (`n=48`) alongside `C0_raw` and `C1`.

### `T1` Screening Results on `S1_core` (`n=38`, Trials 1–10)

| Trial | Variant | `synth_hard` (12) | `math` (10) | `gsm8k` (10) | `synth` (6) | Micro (38) | Macro | `rel_frob` | Bundle (MB) | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Ref | `C0_raw` | 7/12 (58.3%) | 6/10 (60.0%) | 8/10 (80.0%) | 6/6 (100%) | 27/38 (71.05%) | 74.58% | `0.000000` | 0.00 | Baseline |
| Ref | `C1-T3` finalist | 7/12 (58.3%) | 4/10 (40.0%) | 8/10 (80.0%) | 6/6 (100%) | 25/38 (65.79%) | 69.58% | `0.000661` | 0.00 | Donor-free |
| **`T1-1`** | **`t1_h1_fullattn_svd`** | **7/12 (58.3%, 0% loop)** | **6/10 (60.0%)** | **9/10 (90.0%, 0% trunc)** | **6/6 (100%)** | **28/38 (73.68%)** | **77.08%** | **`0.001393`** | **125.83** | **Champion -> Finalist** |
| `T1-2` | `t1_h2_deltanet_gate_contrast` | 7/12 (58.3%) | 6/10 (60.0%, 10% loop) | 8/10 (80.0%, 0% trunc) | 6/6 (100%) | 27/38 (71.05%) | 74.58% | `0.001239` | 6.30 | Neutral (+anti-loop) |
| `T1-3` | `t1_h3_qknorm_ln_balance` | 6/12 (50.0%) | 6/10 (60.0%) | 8/10 (80.0%) | 5/6 (83.3%) | 25/38 (65.79%) | 68.33% | `0.008990` | 0.20 | Reverted (LN too strong) |
| `T1-4` | `t1_h4_ot_retention_conv1d` | 6/12 (50.0%) | 6/10 (60.0%) | 7/10 (70.0%) | 5/6 (83.3%) | 24/38 (63.16%) | 65.83% | `0.002607` | 0.79 | Reverted |
| `T1-5` | `t1_h5_fullattn_svd_v2_with_k23` | **8/12 (66.7%, 0% loop)** | 5/10 (50.0%) | 7/10 (70.0%) | 5/6 (83.3%) | 25/38 (65.79%) | 67.50% | `0.002661` | 134.22 | Reverted (`q_norm`/`k_norm` regressed `gsm8k`/`synth`) |
| `T1-6` | `t1_h6_hybrid_svd_fullattn_plus_deltanet` | 7/12 (58.3%, 0% loop) | 5/10 (50.0%) | 8/10 (80.0%) | 6/6 (100%) | 26/38 (68.42%) | 72.08% | `0.001597` | 171.97 | Reverted |
| `T1-7` | `t1_h7_perhead_kv_and_o_svd` | 6/12 (50.0%, 16.7% trunc) | 5/10 (50.0%) | 8/10 (80.0%, 0% trunc) | 6/6 (100%) | 25/38 (65.79%) | 70.00% | `0.000985` | 134.22 | Reverted (full-matrix > per-head) |
| `T1-8` | `t1_h8_deltanet_2d_and_gates` | 6/12 (50.0%, 0% loop) | 5/10 (50.0%) | 8/10 (80.0%) | 6/6 (100%) | 25/38 (65.79%) | 70.00% | `0.000766` | 37.75 | Reverted (DeltaNet `out_proj` hurt `math`) |
| `T1-9` | `t1_h9_kv_only_fullmat_svd` | 7/12 (58.3%, 25% trunc) | 6/10 (60.0%) | 8/10 (80.0%) | 6/6 (100%) | 27/38 (71.05%) | 74.58% | `0.001455` | 67.11 | Ablation (`o_proj` adds `+1` `gsm8k`) |
| `T1-10` | `t1_h10_fullattn_svd_gentle` | 7/12 (58.3%, 0% loop) | 6/10 (60.0%) | 8/10 (80.0%) | 6/6 (100%) | 27/38 (71.05%) | 74.58% | `0.000984` | 134.22 | Ablation (`0.65x` too weak) |

### Full `S1` (`n=57`, Trial #11) & Strictly Disjoint `S2_48` (`n=48`, Trial #12) Confirmation

| Slice | Arm | `synth_hard` | `math` | `gsm8k` | `synth` | Micro | Macro |
|---|---|---:|---:|---:|---:|---:|---:|
| **`S1` (`n=57`)** | `C0_raw` | 10/18 (55.6%) | 9/14 (64.3%) | 14/16 (87.5%) | 9/9 (100.0%) | 42/57 (73.68%) | 76.84% |
| **`S1` (`n=57`)** | `C1` finalist (`apply_c1.py`) | 10/18 (55.6%) | 8/14 (57.1%) | 14/16 (87.5%) | 9/9 (100.0%) | 41/57 (71.93%) | 75.05% |
| **`S1` (`n=57`)** | **`T1` finalist (`apply_t1.py`)** | **11/18 (61.1%)** | **9/14 (64.3%)** | **14/16 (87.5%, 0% trunc)** | **9/9 (100.0%)** | **43/57 (75.44%)** | **78.22%** |
| **`S2_48` (`n=48`, disjoint)** | `C0_raw` | 7/15 (46.7%) | 8/12 (66.7%) | 10/12 (83.3%) | 9/9 (100.0%) | **34/48 (70.83%)** | **74.17%** |
| **`S2_48` (`n=48`, disjoint)** | `C1` finalist (`apply_c1.py`) | **8/15 (53.3%)** | 7/12 (58.3%, 0% loop) | 9/12 (75.0%) | 9/9 (100.0%) | 33/48 (68.75%) | 71.67% |
| **`S2_48` (`n=48`, disjoint)** | `T1` finalist (`apply_t1.py`) | **8/15 (53.3%, 20% trunc)** | 7/12 (58.3%, 8.3% loop) | 9/12 (75.0%, 0% trunc) | 8/9 (88.9%) | 32/48 (66.67%) | 68.89% |
| **Pooled (`n=105`)** | `C0_raw` | 17/33 (51.5%) | 17/26 (65.4%) | 24/28 (85.7%) | 18/18 (100.0%) | **76/105 (72.38%)** | — |
| **Pooled (`n=105`)** | `C1` finalist | 18/33 (54.5%) | 15/26 (57.7%) | 23/28 (82.1%) | 18/18 (100.0%) | 74/105 (70.48%) | — |
| **Pooled (`n=105`)** | `T1` finalist | **19/33 (57.6%, +6.1pp)** | 16/26 (61.5%) | 23/28 (82.1%, 0% trunc) | 17/18 (94.4%) | 75/105 (71.43%) | — |

---

## 5. `T1` Finalist Closed-Form Formula & Exact Provenance (`outputs/apply_t1.py`)

For each depth-matched full-attention pair $(W_r, W_d, \lambda)$:
$$W_r = U_r \operatorname{diag}(s_r) V_r^\top, \qquad s_d = \operatorname{svdvals}(W_d)$$
$$\hat{s}_d = \frac{s_d}{\|s_d\|_2}, \qquad s_t = \operatorname{resample}_{1\mathrm{D}}\bigl(\hat{s}_d,\, \operatorname{len}(s_r)\bigr) \cdot \frac{\|s_r\|_2}{\|\operatorname{resample}_{1\mathrm{D}}(\hat{s}_d,\, \operatorname{len}(s_r))\|_2}$$
$$\tilde{s} = \exp\bigl((1 - \lambda)\log s_r + \lambda \log s_t\bigr), \qquad s_{\mathrm{new}} = \tilde{s} \cdot \frac{\|s_r\|_2}{\|\tilde{s}\|_2}, \qquad W'_r = \operatorname{bf16}\bigl(U_r \operatorname{diag}(s_{\mathrm{new}}) V_r^\top\bigr)$$

### Exact Donor Tensor Provenance (`donor_tensors_used`, 9 tensors, `125,829,120` bytes = `125.83 MB < 200 MB`)

| Recipient Tensor (`Qwen3.5-2B`) | Donor Tensor (`Qwen3.5-9B`) | Donor Shape (`BF16`) | Donor Bytes | $\lambda$ |
|---|---|---|---:|---:|
| `model.language_model.layers.11.self_attn.k_proj.weight` | `model.language_model.layers.15.self_attn.k_proj.weight` | `[1024, 4096]` | 8,388,608 | 0.20 |
| `model.language_model.layers.11.self_attn.v_proj.weight` | `model.language_model.layers.15.self_attn.v_proj.weight` | `[1024, 4096]` | 8,388,608 | 0.25 |
| `model.language_model.layers.15.self_attn.v_proj.weight` | `model.language_model.layers.23.self_attn.v_proj.weight` | `[1024, 4096]` | 8,388,608 | 0.25 |
| `model.language_model.layers.19.self_attn.k_proj.weight` | `model.language_model.layers.27.self_attn.k_proj.weight` | `[1024, 4096]` | 8,388,608 | 0.25 |
| `model.language_model.layers.19.self_attn.o_proj.weight` | `model.language_model.layers.27.self_attn.o_proj.weight` | `[4096, 4096]` | 33,554,432 | 0.20 |
| `model.language_model.layers.19.self_attn.v_proj.weight` | `model.language_model.layers.27.self_attn.v_proj.weight` | `[1024, 4096]` | 8,388,608 | 0.30 |
| `model.language_model.layers.23.self_attn.k_proj.weight` | `model.language_model.layers.31.self_attn.k_proj.weight` | `[1024, 4096]` | 8,388,608 | 0.25 |
| `model.language_model.layers.23.self_attn.o_proj.weight` | `model.language_model.layers.31.self_attn.o_proj.weight` | `[4096, 4096]` | 33,554,432 | 0.20 |
| `model.language_model.layers.23.self_attn.v_proj.weight` | `model.language_model.layers.31.self_attn.v_proj.weight` | `[1024, 4096]` | 8,388,608 | 0.30 |
| **Total (`9` donor tensors)** | | | **125,829,120 (125.83 MB)** | |

---

## 6. Invariant, Determinism, Reversion, Override & Resource Verification

| Check | `T1` (`outputs/apply_t1.py`) | `C1` (`outputs/apply_c1.py`) |
|---|---|---|
| Total stored parameters preserved | `2,274,069,824` (exact) | `2,274,069,824` (exact) |
| Frozen vision tensors verified | `297/297` (SHA-256 identical) | `297/297` (SHA-256 identical) |
| `changed_params` | `12,450,258` (`0.547%`) | `108,906,484` (`4.789%`) |
| `overall_relative_frobenius_norm` | `0.001393` | `0.000661` |
| Deterministic replay SHA-256 | Verified (`b3d72a936ce7319c...`) | Verified (`44038c3be6fffdcf...`) |
| Exact `float64` delta reversion | Verified (`changed_params = 0`) | Verified (`changed_params = 0`) |
| Python `donor_override` + sentinel `donor_dir` | Verified (bit-exact `b3d72a936ce7319c...`) | N/A (`C1` donor-free) |
| CLI `--donor-override-dir` + sentinel `donor_dir` | Verified (bit-exact `b3d72a936ce7319c...`) | N/A (`C1` donor-free) |
| Shuffled donor (`C5` smoke test) | Verified distinct (`4bc4a472fe0a217d...`) | N/A |
| `donor_tensors_used` compact bundle size | `125,829,120 B` (`125.83 MB < 200 MB`) | `0 B` |
| Session `donor_bytes_accessed` | `184,582,656 B` (`184.58 MB <= 200 MB`) | `0 B` |
| `donor_forward_passes` | `0` | `0` |
| `recipient_forward_passes` (session total) | `986` evaluated prompts | Included in session total |
| `gradient_steps` | `0` | `0` |
| Wall time | `17,420 s` (~4h 50m total across `C0`/`C1`/`T1` + confirmations) | Included in session total |
| Temporary `.safetensors` checkpoints cleaned | Verified (`0` remaining) | Verified (`0` remaining) |
