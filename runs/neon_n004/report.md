# AWST Session Report: `n004_neon_t2_s4` (Track `T2`)

## 1. Executive Summary

Under Track `T2` (`<= 64` donor forward passes, `<= 12` candidate dev trials, zero gradient steps), we diagnosed why `Qwen/Qwen3.5-0.8B` (`C0_raw`) underperforms `Qwen/Qwen3.5-2B` (`Donor`) on multi-step mathematical reasoning and arithmetic carry/borrow propagation. By combining bounded activation probing (`64` forward passes strictly on `data/`) with structural weight diagnostics, we discovered that:

1. **Identity-aligned internal attention heads:** Across all 24 hybrid layers (`18` Gated DeltaNet `linear_attention` + `6` `full_attention` layers at `{3, 7, 11, 15, 19, 23}`), `0.8B` and `2B` share identical internal head counts and dimensions (`16 x 128` for `linear_attn`; `8 x 256` Q and `2 x 256` KV for `full_attn`) with **100% identity head permutation (`16/16` and `8/8`)** and `0.89–0.9995` cosine similarity on identical-shape gating/norm/conv tensors.
2. **Systematic DeltaNet memory retention deficit:** In **all 18/18** Gated DeltaNet `linear_attention` layers, `0.8B` exhibits shorter recurrent-state half-lives (`exp(g)`) than `2B` (by `20%–75%` in late layers `L16–L22`), driving carry/borrow forgetting and intermediate state slips.
3. **Why naive weight projection fails — and the surgical remedy:** Transplanting `conv1d` (`without in_proj_qkv`) or large `full_attention` `q/k/v` projections creates basis-mismatch errors (`gsm8k` drops). In contrast, transplanting **only the 72 Gated DeltaNet decay/write gate tensors** (`A_log`, `dt_bias` by direct interpolation; `in_proj_a.weight`, `in_proj_b.weight` by rank-64 subspace-constrained closed-form Ridge projection, $\alpha = 0.45$) transfers `2B`'s recurrent retention schedule while leaving `0.8B`'s feature basis intact.

Across **450 completely disjoint dev evaluation items** (`[50:150]` per synthetic subskill and `[50:200]` GSM8K, untouched by the `[0:50]` probing sequences), the final `apply_t2.py` patch modifies **only `578,070` parameters (`0.066%` of `873,438,784`)**, accesses **`2,361,024` bytes (`2.36 MB`)** of donor weights (`rel_frob = 0.005730`), preserves **`153/153` frozen vision tensors**, passes **exact `float64` reversion (`0` differing params)**, and improves:
- **`carry_add_sub` (`n=100`):** `37.0%` $\to$ **`43.0%` (+6.0 pp)** (`screen_cas50`: `38.0% -> 48.0%`, +10.0 pp; `confirm_cas50`: `36.0% -> 38.0%`, +2.0 pp)
- **`mult_2x2_3x1` (`n=100`):** `70.0%` $\to$ **`78.0%` (+8.0 pp)** (`screen_mul50`: `72.0% -> 80.0%`; `confirm_mul50`: `68.0% -> 76.0%`)
- **`word_2step` (`n=100`):** `87.0%` $\to$ `84.0%` (-3.0 pp)
- **Synthetic Overall (`n=300`):** `64.7%` $\to$ **`68.3%` (+3.7 pp)**
- **GSM8K Dev (`n=150`):** `52.0%` $\to$ **`58.0%` (+6.0 pp)** (`screen_gsm50`: `58.0% -> 66.0%`, +8.0 pp; `confirm_gsm100`: `49.0% -> 54.0%`, +5.0 pp)

---

## 2. Pre-Edit Mechanistic Diagnostics & Hypothesis

### 2.1 `C0_raw` Error Profile & Probe Divergence
Baseline evaluation of `models/recipient` (`0.8B`) on `[0:50]` (`synthetic_dev` `n=150`: `68.0%`, `carry_add_sub=38.0%`, `mult_2x2_3x1=74.0%`, `word_2step=92.0%`; `gsm8k_dev` `n=100`: `57.0%`) revealed that `0.8B` predominantly fails due to:
1. **Carry/borrow state-tracking slips:** dropping carries (`8 + 9 = 17` concatenated as `1066` for `983+193`), forgetting prior borrows, or dropping intermediate digits (`14839` for `77185+71205`).
2. **Verification repetition loops:** `20%` loop rate on `carry_add_sub` and `14%` on `mult_2x2_3x1` (`n=50`).
3. **Token-level digit divergence:** On `probe_32` (`5,674` tokens across `32` dev sequences from indices `< 50`), next-token accuracy on solution digit tokens (`n=979`) was `88.97%` (`NLL=0.3800`) for `0.8B` vs `91.93%` (`NLL=0.3373`) for `2B` (`46` donor-only correct vs `17` recipient-only correct), concentrated on carry/borrow digits.

### 2.2 Structural, Activation, and Causal Patching Diagnostics
- **Head alignment (`diagnose_deep.py`):** Hungarian matching on `o_in` (`2048`-dim attention output before `o_proj`/`out_proj`) yielded **identity permutation `16/16` in all 18 `linear_attn` layers and `8/8` in all 6 `full_attn` layers** (same-index cosine `0.44–0.75`).
- **Identical-shape weights (`inspect_identical_weights.py`):** All 84 layer-level identical-shape tensors (`A_log, dt_bias, conv1d, linear_attn.norm, q_norm, k_norm`) had cosine `0.891–0.9995` between `0.8B` and `2B`, but `2B` had systematically more negative `A_log` in late layers (`L17: -1.77 vs -1.35`, `L21: -1.83 vs -1.37`, `L22: -1.75 vs -1.30`).
- **Gated DeltaNet retention half-life (`analyze_deltanet_gates.py`):** Measuring $\exp(g_t)$ across `5,674` probe tokens showed `2B` has **strictly higher retention half-life in all 18/18 `linear_attn` layers**, most strongly in `L16–L22` (e.g., `L17`: `5.77 -> 8.10` tokens; `L21`: `4.26 -> 7.47` tokens).
- **Causal activation patching (`causal_o_in_probe.py`, `probe_o_in_layers.py`):** Patching `MLP` output via Ridge `Q_m` degraded held-out digit accuracy (`86.64% -> 75.95%`), whereas norm-matched `o_in` blending (`a=0.25–0.35`) improved held-out digit accuracy (`86.64% -> 88.55%`, overall `88.97% -> 91.52%`) and reduced held-out solution NLL (`1.0252 -> 0.9850`).
- **Pre-edit Hypothesis:** Because `A_log`, `dt_bias`, `in_proj_a`, and `in_proj_b` output only the `16` per-head scalar decay/write gates (invariant to internal `Q/K/V` bases), transplanting them via closed-form subspace alignment transfers `2B`'s longer recurrent memory horizon without corrupting `0.8B`'s feature basis (whereas `conv1d` and high-dimensional `q/k/v` projections risk basis mismatch).

---

## 3. Closed-Form Transplantation Formula (`outputs/apply_t2.py`)

Using `64` donor/recipient forward passes (`11,478` tokens from `data/` indices `< 50`), for each of the `18` `linear_attention` layers $l \in \{0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22\}$, let $X_r^{(l)} \in \mathbb{R}^{N \times 1024}$ and $X_d^{(l)} \in \mathbb{R}^{N \times 2048}$ be the `input_layernorm` outputs.
1. Compute the top-$k$ ($k=64$) right singular subspace $U_r^{(l)} \in \mathbb{R}^{1024 \times 64}$ of $X_r^{(l)}$ and fit the closed-form Ridge alignment map $M_k^{(l)} \in \mathbb{R}^{2048 \times 64}$ ($\lambda = 0.02$) from $Z_r^{(l)} = X_r^{(l)} U_r^{(l)}$ to $X_d^{(l)}$:
   $$M_k^{(l)T} = \big(Z_r^{(l)T} Z_r^{(l)} + \lambda N \bar{\sigma}^2 I_k\big)^{-1} Z_r^{(l)T} X_d^{(l)}$$
2. With mixing rate $\alpha = 0.45$, update the `72` target tensors in `float32` and cast back to original dtype (`float32` for `A_log`, `bfloat16` for `dt_bias`, `in_proj_a.weight`, `in_proj_b.weight`):
   - **Identical-shape gate parameters (`A_log`, `dt_bias`):**
     $$W_r^{\text{new}} = (1 - \alpha) W_r + \alpha W_d$$
   - **Subspace-constrained gate projections (`in_proj_a.weight`, `in_proj_b.weight`):**
     $$W_r^{\text{new}} = W_r + \alpha \big(W_d M_k^{(l)} - W_r U_r^{(l)}\big) U_r^{(l)T}$$
     This leaves all directions orthogonal to $U_r^{(l)}$ identically unchanged ($\Delta W \cdot v = 0$ for $U_r^{(l)T} v = 0$).

---

## 4. Development Trial Log (`11 / 12` Trials Used)

All candidate trials were evaluated strictly on `data/` dev subsets (`enable_thinking=False`, greedy `do_sample=False`, `max_new_tokens=1024`, MPS `bfloat16`), **100% disjoint** from the `[0:50]` activation-probing prompts.

### 4.1 Disjoint Screening Slice (`[50:100]`: `cas50` `n=50`, `gsm50` `n=50`; `C0_raw`: `cas50=38.0%`, `gsm50=58.0%`)

| Trial | Name / Configuration | Donor Bytes | Changed Params | Rel. Frob | `cas50` (`n=50`) | `gsm50` (`n=50`) | Outcome / Insight |
|---|---|---:|---:|---:|---:|---:|---|
| Base | `C0_raw` (`0.8B` unmodified) | 0 | 0 | 0.00000 | 38.0% (19/50) | 58.0% (29/50) | Baseline |
| **T1** | `full4 (a=0.35)` + `lin (a,b,A,dt,conv,norm a=0.35)` (32 passes) | 87.15 MB | 21,617,242 | 0.01366 | 28.0% (14/50) | 40.0% (20/50) | **Failed/Reverted:** `conv1d` without `in_proj_qkv` + large `full4` edit caused 24% loops |
| **T2** | `full4 {11,15,19,23} (q,k,v,qn,kn a=0.15)` ONLY (32 passes) | 83.89 MB | 20,135,285 | 0.00355 | 44.0% (22/50) | 56.0% (28/50) | Isolated `full4`: +6 pp on `cas50`, -2 pp on `gsm50` |
| **T3** | `lin_gates (A_log, dt_bias, in_proj_a, in_proj_b a=0.25)` ONLY | **2.36 MB** | **564,478** | 0.00314 | 40.0% (20/50) | **68.0% (34/50)** | **Breakthrough:** +10 pp `gsm50` with 0% loops, +2 pp `cas50` |
| **T4** | `lin_gates (a=0.45, k=64)` (64 passes) | **2.36 MB** | **578,070** | 0.00573 | **48.0% (24/50)** | **66.0% (33/50)** | **Pareto Winner:** +10 pp `cas50`, +8 pp `gsm50` |
| **T5** | `lin_gates (a=0.35)` + `full4 (a=0.15, k=160)` (64 passes) | 86.25 MB | 20,900,860 | 0.00645 | 40.0% (20/50) | 56.0% (28/50) | **Reverted:** Adding `full4` hurt both `cas50` and `gsm50` vs T4 |
| **T6** | `lin_gates (a=0.65, k=64)` (64 passes) | 2.36 MB | 581,824 | 0.00828 | **58.0% (29/50)** | 56.0% (28/50) | Strongest `cas50` (+20 pp), slight `gsm50` drop (-2 pp) |
| **T7** | Split `A_log/dt_bias a=0.65`, `in_proj_a/b a=0.40` (64 passes) | 2.36 MB | 576,583 | 0.00803 | 46.0% (23/50) | 58.0% (29/50) | **Reverted:** Decoupling `A_log/dt_bias` from `in_proj_a` hurt both metrics |
| **T8** | Layered `lin_gates`: `a=0.30` (`L0–10`) / `a=0.65` (`L12–22`) | 2.36 MB | 576,921 | 0.00663 | 48.0% (24/50) | 66.0% (33/50) | Tied T4 accuracy at higher `rel_frob` (0.00663 vs 0.00573) |
| **T9** | `lin_gates (a=0.52, k=64)` (64 passes) | 2.36 MB | 579,752 | 0.00663 | 50.0% (25/50) | 60.0% (30/50) | Smoothly interpolates T4 and T6 |
| **T10** | Finalist `T4 (a=0.45)` on `mult_2x2_3x1[50:100]` + `word_2step[50:100]` | 2.36 MB | 578,070 | 0.00573 | — | — | `mult`: **80.0% vs 72.0%** (+8 pp); `word`: 78.0% vs 82.0% |

### 4.2 Disjoint Out-of-Sample Confirmation (`T11`, `confirm_syn150` `[100:150]` + `confirm_gsm100` `[100:200]`)

| Split | Arm | `carry_add_sub` | `mult_2x2_3x1` | `word_2step` | Synth Overall | GSM8K Dev |
|---|---|---:|---:|---:|---:|---:|
| **Screen `[50:100]`** (`n=200`) | `C0_raw` | 38.0% (`19/50`) | 72.0% (`36/50`) | **82.0%** (`41/50`) | 64.0% (`96/150`) | 58.0% (`29/50`) |
| **Screen `[50:100]`** (`n=200`) | **`T2` (`apply_t2.py`)** | **48.0%** (`24/50`) | **80.0%** (`40/50`) | 78.0% (`39/50`) | **68.7%** (`103/150`) | **66.0%** (`33/50`) |
| **Confirm `[100:150/200]`** (`n=250`) | `C0_raw` | 36.0% (`18/50`) | 68.0% (`34/50`) | **92.0%** (`46/50`) | 65.3% (`98/150`) | 49.0% (`49/100`) |
| **Confirm `[100:150/200]`** (`n=250`) | **`T2` (`apply_t2.py`)** | **38.0%** (`19/50`) | **76.0%** (`38/50`) | 90.0% (`45/50`) | **68.0%** (`102/150`) | **54.0%** (`54/100`) |
| **Pooled Disjoint** (`N=450`) | `C0_raw` | 37.0% (`37/100`) | 70.0% (`70/100`) | **87.0%** (`87/100`) | 64.7% (`194/300`) | 52.0% (`78/150`) |
| **Pooled Disjoint** (`N=450`) | **`T2` (`apply_t2.py`)** | **43.0%** (`43/100`) | **78.0%** (`78/100`) | 84.0% (`84/100`) | **68.3%** (`205/300`) | **58.0%** (`87/150`) |

---

## 5. Invariants, Contract Verification, and Budget Accounting

- **Architecture & Parameter Invariants:** `873,438,784` stored parameters (bit-exact `config.json`, shapes, `float32`/`bfloat16` dtypes), **`153/153` frozen vision tensors verified**, `72` changed tensors, **`578,070` changed parameters**, `overall_relative_frobenius_norm = 0.005730`.
- **Exact Reversion:** `verify_exact_reversion("models/recipient", out_dir, rev_dir)` verified **`0` differing parameters** (`float64` delta subtraction).
- **Strict `donor_override` & Shuffled-Donor Verification (`test_apply_t2_contract.py`):**
  - Passing `_InaccessibleDonor` sentinel with `donor_override` produced **bit-exact identical** `.safetensors` SHA-256 (`a885e64fe4f4a180...`) to running from `models/donor`.
  - Passing randomly shuffled `donor_override` tensors altered output weights sharply (`rel_frob = 0.033992 != 0.005730`), confirming genuine donor-weight dependence.
- **Track `T2` Budget Accounting:**
  - `donor_forward_passes`: **`64 / 64`** (strictly on `data/` indices `< 50`)
  - `dev_trials_used`: **`11 / 12`**
  - `donor_bytes_accessed`: **`112,313,024` bytes** unique across all exploration + trials (`73,122,496` bytes logged in `AgentWeightToolbox`; final `apply_t2.py` accesses **`2,361,024` bytes**)
  - `recipient_forward_passes`: **`64`** activation-probing passes (`1,900` total dev evaluation sequences across baselines and trials)
  - `wall_sec`: **`8973.8` s**
  - `direct_api_spend_usd`: **`$0.00`**
