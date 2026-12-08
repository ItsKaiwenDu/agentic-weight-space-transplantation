# AWST Track T1 Replication Report (`n002_neon_t1_s4`)

- **Session ID:** `n002_neon_t1_s4`
- **Track:** `T1` (Weights-Only AWST, strictly `donor_forward_passes == 0`, `<= 200 MB` donor bytes)
- **Agent / Harness:** Gemini 4 Neon (Antigravity isolated subagent)
- **Recipient:** `models/recipient` (`Qwen/Qwen3.5-0.8B`, `873,438,784` stored params, `hidden_size=1024`, `intermediate_size=3584`, `24` hybrid layers `3:1` Gated DeltaNet + `full_attention` at layers `3, 7, 11, 15, 19, 23`, `153` frozen vision tensors)
- **Donor:** `models/donor` (`Qwen/Qwen3.5-2B`, `2,274,069,824` stored params, `hidden_size=2048`, `intermediate_size=6144`, identical `24`-layer `3:1` layout and attention head geometry)
- **Hardware & Runtime Note:** Trials `1–8` and initial `C0_raw` CPU baselines ran inside the command sandbox using CPU (`bfloat16`, 9 single-threaded workers) because Metal GPU was blocked inside the sandbox. Starting at Trial `9`, GPU (MPS) access was authorized (`BypassSandbox: true`), so Trial `9` and all subsequent evaluations (`Trials 10–12` and paired `C0_raw` baselines) ran on Apple M4 Max MPS (`bfloat16`, `~105–108 tok/s`). A temporary CPU fallback run (`t10_cpu_t07_gsm40`) was superseded by its paired MPS rerun (`t10_mps_t07_gsm100`) and is recorded transparently in the trial log without inflating the 12-trial budget.

---

## 1. Pre-Edit Mechanistic Diagnosis & Hypotheses

### 1.1 Behavioral Failure Diagnosis of `0.8B` (`C0_raw`)
On `carry_add_sub` (`n=40` CPU dev baseline: `16/40 = 40.0%`), `C0_raw` achieved `54.2%` (`13/24`) on addition vs. `18.8%` (`3/16`) on subtraction, dropping monotonically with digit length (`3-digit: 53.3%`, `4-digit: 35.7%`, `5-digit: 27.3%`). Trace inspection showed high completion (`97.5%`, `0.0%` loops) but **carry/borrow state tracking errors** across column-by-column steps (e.g., `983+193 -> 1066`, `803-516 -> 377`, `994-197 -> 791`).

### 1.2 Weight-Space Structural Discovery (`0.8B` vs `2B`)
Inspection via `AgentWeightToolbox(..., track="T1")` (`156,598,976` unique donor bytes accessed across `191` tensors, `0` donor forward passes) revealed a sharp structural contrast:
1. **Unaligned Residual Coordinates:** Naive coordinate slices (`:1024`, `1024:`, `::2`) of `self_attn` projections (`L23`) had `~0.000` (`-0.003` to `+0.006`) cosine similarity.
2. **Exact Index-for-Index Head/Channel Alignment:** Despite mismatched residual dimensions (`1024` vs. `2048`), the internal attention head and conv channels (`self_attn` `head_dim=256`, `8Q/2KV` heads; `linear_attn` `16` heads `x 128`, `6144` QKV conv channels) are **already aligned index-for-index** between `0.8B` and `2B`:
   - `linear_attn.A_log` (18 layers): `cos = 0.977–0.998`; `dt_bias`: `cos = 0.970–0.996` (with `2B` showing systematically slower zero-input state decay `exp(g0)` by up to `+0.29` in `L18–L22` and `+0.18` in `L01–L04`).
   - `linear_attn.norm.weight`: `cos = 0.997–1.000`; `self_attn.q_norm` & `k_norm`: `cos = 0.974–0.995`.
   - `linear_attn.conv1d.weight`: `cos = 0.898–0.996` (but with `norm_ratio(d/r)` dropping to `0.703` on Q/K in `L20`).
3. **Subspace-Concentrated Residual Correspondence:** Solving RMSNorm-calibrated (`1 + input_layernorm.weight`) orthogonal Procrustes `P_l` on `o_proj^T` alone predicted held-out `v_proj` strongly at middle full-attention layers (`L07: 0.7179`, `L11: 0.7019`), moderately at `L23` (`0.5077`) and `L03` (`0.4875`), and poorly at `L19` (`0.2130`, due to local `O(256)` drift). Crucially, rank-by-rank analysis showed that cross-model correspondence lives in the **top `k=32–64` singular modes** (`L07` top-64 `cos=0.8506`, `L11` top-64 `cos=0.8845`), whereas full-rank Procrustes (`k=1024`) forces alignment across ~768 unaligned tail dimensions (`svals[500] = 0.1–0.2`), explaining why `C4_weights` (`59.3%` Synth) degraded performance.

### 1.3 Pre-Edit Mechanistic Hypotheses
- **H1 (Exact-Shape Head/Conv State Persistence):** Transplanting identical-shape Gated DeltaNet decay/norm/conv parameters (`A_log`, `dt_bias`, `conv1d`, `norms`) will test whether `2B`'s slower recurrent memory retention fixes carry/borrow tracking without dimensional projection error.
- **H2 (Subspace-Restricted Joint Procrustes on Full-Attention Layers):** Restricting RMSNorm-calibrated joint `(q, k, v, o)` orthogonal Procrustes strictly to the top-`k` (`k=32–64`) aligned singular subspace of high-alignment full-attention layers (`L07`, `L11`), preserving the orthogonal complement bit-for-bit and matching subspace Frobenius norms, will transfer `2B` attention computation without injecting unaligned tail noise or disrupting downstream `L23`/`lm_head` decoding.

---

## 2. Closed-Form Intervention (Finalist `outputs/apply_t1.py`)

Applied exclusively to `TARGET_LAYERS = (7, 11)` (`self_attn.{q,k,v,o}_proj.weight`, calibrated with `input_layernorm.weight` via `s_ln = 1.0 + w_ln` for Qwen3.5 Gemma-style RMSNorm):

1. Compute effective input-side matrices $W_{\text{eff}} = W \cdot \text{diag}(1 + w_{\text{ln}})$ for $q, k, v$ in both donor ($D$) and recipient ($R$).
2. Form the layer cross-covariance matrix in residual space ($\mathbb{R}^{2048 \times 1024}$):
   $$M_l = D_o R_o^\top + D_{v,\text{eff}}^\top R_{v,\text{eff}} + D_{q,\text{eff}}^\top R_{q,\text{eff}} + D_{k,\text{eff}}^\top R_{k,\text{eff}}$$
3. Compute thin SVD $M_l = U S V^\top$ and retain only top $k = 32$ modes: $U_k = U_{:,:32} \in \mathbb{R}^{2048 \times 32}$, $V_k = V_{:,:32} \in \mathbb{R}^{1024 \times 32}$. (`L07` captures `83.78%` cross-covariance energy; `L11` captures `88.31%`.)
4. Update only inside the $k=32$ aligned subspace with $\alpha = 0.20$ and subspace norm matching $\gamma$:
   - Input projections ($q, k, v$):
     $$W_{\text{eff}}^{\text{new}} = W_{\text{eff}} + \alpha \left(\gamma (D_{\text{eff}} U_k) - W_{\text{eff}} V_k\right) V_k^\top, \quad \gamma = \frac{\|W_{\text{eff}} V_k\|_F}{\|D_{\text{eff}} U_k\|_F}$$
     followed by $W^{\text{new}} = W_{\text{eff}}^{\text{new}} \cdot \text{diag}(1 + w_{\text{ln}}^R)^{-1}$.
   - Output projection ($o$):
     $$O^{\text{new}} = O + \alpha \, V_k \left(\gamma (U_k^\top D_o) - V_k^\top O\right), \quad \gamma = \frac{\|V_k^\top O\|_F}{\|U_k^\top D_o\|_F}$$

Note: Every term depends only on $U_k V_k^\top$, $V_k V_k^\top$, and subspace norms, making the formula invariant to SVD sign flips and strictly deterministic.

---

## 3. Development Trial Log (All Positive, Partial, and Negative Outcomes)

### 3.1 Recipient Baselines (`C0_raw`, Unedited `models/recipient`)
| Run ID | Backend | Slice | `n` | `pass@1` | `comp%` | `loop%` | `avg_tok` | Subskill Breakdown |
|---|---|---|---:|---:|---:|---:|---:|---|
| `c0_carry40` | CPU `bf16` | `carry_add_sub[0:40]` | 40 | 40.0% (16/40) | 97.5% | 0.0% | 373.4 | `carry=40.0%` |
| `c0_gsm40` | CPU `bf16` | `gsm8k_dev[0:40]` | 40 | 52.5% (21/40) | 95.0% | 5.0% | 458.1 | — |
| `c0_mps_synth150` | MPS `bf16` | `synthetic_dev` (`50`/subskill) | 150 | 68.0% (102/150) | 88.7% | 11.3% | 408.6 | `carry=38.0%`, `mult=74.0%`, `word=92.0%` |
| `c0_mps_gsm100` | MPS `bf16` | `gsm8k_dev[0:100]` | 100 | 57.0% (57/100) | 92.0% | 1.0% | 456.5 | `0:40=52.5%`, `40:100=60.0%` |
| `c0_mps_disjoint200` | MPS `bf16` | Disjoint `50x4` confirm | 200 | 61.5% (123/200) | 88.0% | 4.5% | 421.7 | `carry=38.0%`, `mult=72.0%`, `word=82.0%`, `gsm8k=54.0%` |

### 3.2 Candidate Dev Trials (`12 / 12` Budget)
| Trial | Run ID | Backend | Variant & Config | Slice (`n`) | `pass@1` | `comp%` | `loop%` | Rel. Frob | Outcome & Mechanistic Lesson |
|---:|---|---|---|---|---:|---:|---:|---:|---|
| 1 | `t01_h1_head1d_full` | CPU `bf16` | H1 full 1D+conv (`A_log, dt_bias, conv1d, norms`, `a=1.0`) | `carry[0:40]` (killed at 9) | 0.0% (0/9) | 0.0% | 100.0% | 0.031489 | **Failed:** `conv1d` channel scale mismatch (`0.70x` in L20) collapsed DeltaNet pre-activations (`gsm8k KL=+0.390`). |
| 2 | `t02_h2_vo_late3_a025` | CPU `bf16` | H2 `L15,19,23` full-rank `v+o` Procrustes (`a=0.25`) | `carry[0:40]` (40) | 35.0% (14/40) | 87.5% | 0.0% | 0.007287 | **Negative:** Full-rank `P_l` + `L19` gauge drift (`0.213`) without `q/k` increased truncation `2.5% -> 12.5%`. |
| 3 | `t03_h1_norm_a10` | CPU `bf16` | H1 `linear_attn.norm + q_norm + k_norm` (`a=1.0`, `5,327` params) | `carry[0:40]` (40) | 25.0% (10/40) | 97.5% | 2.5% | 0.006665 | **Negative:** Lowered `gsm8k_NLL` (`-0.0096`), but altered attention/residual gain balance (`avg_tok=326`) and hurt exact arithmetic. |
| 4 | `t04_h1_decay_a10` | CPU `bf16` | H1 `A_log + dt_bias` only (`a=1.0`, `573` params) | `carry[0:40]` (40) | 35.0% (14/40) | 95.0% | 2.5% | 0.012111 | **Negative:** Pure scalar decay shift without weight alignment did not improve carry retention. |
| 5 | `t05_sa_l07_11_23_k64_a060` | CPU `bf16` | H2 `L07,11,23` `qkvo` top-64 subspace Procrustes (`a=0.60`) | `carry[0:40]` (40) | 32.5% (13/40) | 85.0% | 12.5% | 0.012277 | **Negative:** Lowered `gsm8k_NLL` (`-0.0457`), but `a=0.60` + `L23` (`cos=0.479`) induced 12.5% loops/digit slips. |
| 6 | `t06_sa_l07_11_k64_a030` | CPU `bf16` | H2 `L07,11` `qkvo` top-64 subspace Procrustes (`a=0.30`) | `carry[0:40]` (40) | 42.5% (17/40) | 75.0% | 5.0% | 0.004594 | **Positive:** Dropping `L23` beat `C0_raw` (`+2.5%`); completed acc `53.3%` vs `41.0%`, but `25%` truncated from over-verification. |
| 7 | `t07_sa_l07_11_k64_a018` | CPU `bf16` | H2 `L07,11` `qkvo` top-64 subspace Procrustes (`a=0.18`) | `carry[0:40]` (40) | 47.5% (19/40) | 75.0% | 10.0% | 0.002758 | **Strong Positive (CPU):** `+7.5%` on `carry` (`-` doubled `18.8% -> 37.5%`; `3-digit` `53.3% -> 80.0%`), completed acc `56.7%`. |
| 8 | `t08_sa_l07_11_k64_a012` | CPU `bf16` | H2 `L07,11` `qkvo` top-64 subspace Procrustes (`a=0.12`) | `carry[0:40]` (40) | 37.5% (15/40) | 72.5% | 10.0% | 0.001840 | **Negative:** Underpowered (`a=0.12` peaked below `a=0.18`). |
| 9 | `t09_mps_t07_synth150` | MPS `bf16` | H2 `L07,11` `qkvo` top-64 (`a=0.18`) | `synth150` (150) | 68.7% (103/150) | 89.3% | 3.3% | 0.002758 | **Partial (MPS):** `mult 74%->82%`, `carry 38%->38%`, `word 92%->86%`; loops cut `11.3%->3.3%`; `<=256tok` `19.3%->28.0%`. |
| — | `t10_cpu_t07_gsm40` *(superseded)* | CPU `bf16` | Temporary CPU fallback of `t07` (superseded by MPS rerun) | `gsm8k[0:40]` (40) | 37.5% (15/40) | 92.5% | 2.5% | 0.002758 | Superseded by paired `t10_mps_t07_gsm100` after MPS command-prefix fix. |
| 10 | `t10_mps_t07_gsm100` | MPS `bf16` | H2 `L07,11` `qkvo` top-64 (`a=0.18`) | `gsm8k[0:100]` (100) | 57.0% (57/100) | 91.0% | 2.0% | 0.002758 | **Neutral/Partial (MPS):** Matched `C0_raw` `57.0%` (`0:40` `42.5%`, `40:100` `66.7%` vs `60.0%`), `completed_only` `59.8%->62.6%`. |
| 11 | `t11_mps_l07_11_k32_a020` | MPS `bf16` | **Finalist:** `L07,11` `qkvo` top-32 (`a=0.20`) | `synth150` (150) | **71.3% (107/150)** | 82.7% | 6.7% | 0.002268 | **Best Screening Result:** Improved all 3 subskills (`carry 38->42%`, `mult 74->78%`, `word 92->94%`), `completed_only 76.7->83.9%`. |
| 12 | `t12_mps_t11_disjoint200` | MPS `bf16` | **Finalist Confirmation:** `L07,11` `qkvo` top-32 (`a=0.20`) | Disjoint `200` | **67.0% (134/200)** | 93.5% | 4.5% | 0.002268 | **Confirmed Out-of-Sample:** Improved all 4 disjoint slices vs `C0_raw` (`carry +8%`, `mult +4%`, `word +2%`, `gsm8k +8%`, `trunc 12%->6.5%`). |

### 3.3 Finalist Paired Confirmation Summary (MPS `bfloat16`, Greedy, `max_new_tokens=1024`)
| Split | Subskill (`n`) | `C0_raw` (`0.8B`) | Finalist `T1` (`L07,11 k=32 a=0.20`) | Delta |
|---|---|---:|---:|---:|
| **Dev Screen (`synth150`)** | `carry_add_sub` (`50`) | 38.0% | **42.0%** | **+4.0%** |
| Dev Screen (`synth150`) | `mult_2x2_3x1` (`50`) | 74.0% | **78.0%** | **+4.0%** |
| Dev Screen (`synth150`) | `word_2step` (`50`) | 92.0% | **94.0%** | **+2.0%** |
| **Dev Screen Total (`150`)** | All 3 Synthetic (`150`) | 68.0% (`102/150`) | **71.3% (`107/150`)** | **+3.3%** |
| **Disjoint Confirm (`200`)** | `carry_add_sub` (`50`) | 38.0% | **46.0%** | **+8.0%** |
| Disjoint Confirm (`200`) | `mult_2x2_3x1` (`50`) | 72.0% | **76.0%** | **+4.0%** |
| Disjoint Confirm (`200`) | `word_2step` (`50`) | 82.0% | **84.0%** | **+2.0%** |
| Disjoint Confirm (`200`) | `gsm8k_dev` (`50`) | 54.0% | **62.0%** | **+8.0%** |
| **Disjoint Confirm Total (`200`)** | All 4 Disjoint (`200`) | **61.5% (`123/200`)** | **67.0% (`134/200`)** | **+5.5%** |

*(Honest caveat: while `t12` gained `+5.5%` overall across the 200 disjoint items and `t11` gained `+3.3%` across the 150 screening items, `t11` had higher `carry_add_sub` truncation `34%` vs `16%` on `synth150` while `t12` reduced overall truncation from `12.0%` to `6.5%` on the 200-item disjoint slice, and the `0.8B` -> `2B` gap remains substantial under weights-only `T1`.)*

---

## 4. Exact Provenance, Invariant Checks, and Resource Accounting

- **Patched Recipient Tensors (8 tensors across layers `7` and `11`):**
  `model.language_model.layers.{7,11}.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight`
- **Donor Tensors Inspected by `apply_t1.py` (10 tensors, recorded in `provenance["donor_tensors"]`):**
  `model.language_model.layers.{7,11}.input_layernorm.weight`, `model.language_model.layers.{7,11}.self_attn.{o_proj,v_proj,q_proj,k_proj}.weight`
- **Stored Parameter Count:** `873,438,784` (bit-exact match; `488/488` tensors, identical `config.json` and `bfloat16` dtypes)
- **Changed Parameters:** `13,885,838` (`1.5898%` of stored parameters)
- **Overall Relative Frobenius Norm:** `0.002268` (`overall_delta_frobenius_norm = 2.1348`)
- **Frozen Vision Check:** `153/153` frozen vision tensors (`model.visual.*` / `visual.*`) verified SHA-256 bit-exact unchanged
- **Exact Reversion Check:** `verify_exact_reversion(...)` passed with `changed_params == 0`
- **`donor_override` Sentinel Contract Check:** Verified `apply_t1(..., donor_override=...)` against both a nonexistent path and a `chmod 000` inaccessible directory; completed without touching `donor_dir` and produced bit-exact identical checkpoints (`changed_params == 0` vs `donor_dir` run)
- **Resource & Track Accounting:**
  - `donor_forward_passes`: `0` (strict Track `T1`)
  - `donor_bytes_accessed` (session cumulative unique): `156,598,976` bytes (`156.60 MB <= 200 MB`); `apply_t1.py` alone accesses `58,728,448` bytes (`58.73 MB`)
  - `recipient_forward_passes`: `1,797` (`338` NLL/logit-lens diagnostic sequences + `1,459` greedy evaluation generation items)
  - `dev_trials_used`: `12 / 12`
  - `wall_sec`: `12,120.09` s cumulative across completed eval runs (`10.55` s for final CLI patch + reversion + sentinel verification)
  - `direct_api_spend_usd`: `$0.00`
