# H009 · Weights-only arithmetic transfer

**h009_astra63_t1_s2 · T1 · Qwen3.5-2B → Qwen3.5-0.8B · T09**

**The screen gain did not replicate.** T09 and the pristine model each solved **61/128 (47.7%)** on the two primary confirmation tasks. T09 solved one more GSM8K problem and one fewer carry problem. Nine answers improved and nine regressed. I would retain the pristine model for these tasks. T09 is the frozen research finalist for replay.

On all four tasks combined, T09 scored 85/160 against 87/160 for the pristine model. The two-answer deficit came from multiplication.

T09 moved nine matched SwiGLU channels and ten arithmetic token embeddings toward donor geometry. It changed 37,095 of 873,438,784 stored parameters. The equal primary totals give no evidence of a net gain on this slice. They also leave room for smaller effects that this sample cannot resolve.

## Disjoint development confirmation

The 160 prompts used IDs 0040–0103 per primary task and 0000–0015 per auxiliary skill. All 240 prompt texts and IDs across screen and confirmation were distinct. [Exact item lists](logs/partitions.json) give the prefixes. The paired changes below compare the same prompts. “Uncapped correct” counts correct answers that finished before truncation.

| Disjoint dev slice | C0 | T09 | Change (pp) | Gained · lost | Uncapped correct, C0 → T09 |
|---|---:|---:|---:|---:|---:|
| carry_add_sub | 23/64 (35.9%) | 22/64 (34.4%) | -1.56 | 5 · 6 | 23 → 22 |
| gsm8k_dev | 38/64 (59.4%) | 39/64 (60.9%) | +1.56 | 4 · 3 | 36 → 39 |
| Both primary tasks | 61/128 (47.7%) | 61/128 (47.7%) | +0.00 | 9 · 9 | 59 → 61 |
| mult_2x2_3x1 | 12/16 (75.0%) | 10/16 (62.5%) | -12.50 | 1 · 3 | 12 → 10 |
| word_2step | 14/16 (87.5%) | 14/16 (87.5%) | +0.00 | 0 · 0 | 14 → 14 |
| All 160 items | 87/160 (54.4%) | 85/160 (53.1%) | -1.25 | 10 · 12 | 85 → 85 |

The primary comparison has 18 discordant pairs. A two-sided exact paired sign test on those cases gives p = 1. This is a descriptive check on one fixed dev subset. The all-item summary uses the actual sample counts, so the two 64-item slices dominate. The two 16-item checks are exploratory.

- Addition moved from 19/37 to 18/37. Subtraction moved from 4/27 to 4/27.
- Across all 160 items, cap hits moved from 19 to 23, repetition flags from 10 to 8, and mean output length from 433.3 to 448.2 tokens.

**Reading the paired traces.** On carry 0045, T09 propagated the carry and finished at 13,993 for 6238 + 7755. On 0054, it wrote 158 before recovering the correct 1,618 during verification. On 0071 it dropped a digit, returning 15,005 for 52,138 + 97,907. Improvements in the boxed number therefore cannot establish that the model acquired a better column algorithm.

On GSM8K 0080, T09 correctly multiplied 13,770 by 3/2 to reach 20,655. On 0101 it correctly reported a saving of two dollars on the twenty-dollar purchase. Two of its three new GSM8K errors, 0051 and 0071, reached the token cap. Treating every capped answer as wrong gives 61/128 for T09 and 59/128 for C0. This sensitivity check does not change the primary scoring rule. See the [carry traces](logs/T09_confirm_carry.jsonl) and [GSM8K traces](logs/T09_confirm_gsm.jsonl).

**Multiplication accounted for the overall deficit.** T09 recovered 609 × 7 but lost items 0005, 0011 and 0015. All three losses hit the generation cap. On 0011 and 0015 the model wrote the correct product, then resumed checking until truncation. The small sample supports a concern about finishing the answer. It cannot establish a general multiplication regression. The two models were correct on exactly the same two-step word items.

## How I chose the finalist

I compared each edit to the **same pristine 0.8B recipient** using only the provided development files. The reference percentages in the handoff come from other slices and do not enter the differences below. The donor served only as a source of weights.

The [design note](logs/design.md) records the change in screening length after the first baseline averaged 430 and 451 generated tokens per item. I screened C0 and T01 on the first 40 distinct prompts per primary task. T02–T09 started on the same first 20 per task. I extended the strongest candidates to 40 per task by resuming their logs, with no repeated prompts within a run. The roster of 40 per task was fixed before confirmation. T03 had no net gain on its first 40 items. T07 tied T04 on those items but hit the cap five times versus three and lost one of its gains when capped answers were counted wrong. Neither advanced.

I [froze T09](logs/selection.md) after nine distinct edits. It gave the most correct answers when weighting carry and GSM8K equally, 42/80 against 37/80 for C0 and 40/80 each for T04 and T06. T09 gained six GSM8K answers and lost one carry answer on net. With capped answers scored wrong, T09 still led 40 to 39 for the two runners-up. Screen selection was adaptive, so its gains are subject to selection bias. I made no further edits based on confirmation.

### What changed from one trial to the next

1. **T01 and T02.** T01 reached 1176 during verification of carry 0000, kept revising, then hit the cap. It lost six baseline carry successes and gained one. Shortening procedural explanations in T02 reduced carry caps from five to one versus C0. On all 40 carry items, subtraction improved from 3/16 to 7/16 while addition fell from 13/24 to 8/24. T02's early gain reversed on expansion.
2. **T03 through T05.** T03 recovered 797 on carry 0004 despite an incorrect borrow in its explanation. That prompted a separate test of MLP composition. T04 recovered the correct units on GSM8K 0019 but transposed 1623 to 1632 on carry 0008. T05 tested local DeltaNet mixing. It checked an incorrect 27376 on carry 0013 with another false equality. The smaller number of repetition flags did not guarantee higher accuracy.
3. **T06 through T08.** T06 preserved the baseline addition count. It gave a correct boxed 287 after writing 273 on carry 0001. T07 retained T04's transposition on 0008 and T05's wrong 27376 on 0013. T08 preserved every first-stage success but dropped the last digit of 180362 on 0028 during expansion. These examples distinguish final-number recovery from reliable intermediate steps.
4. **T09.** The two leading individual edits fixed partly different word problems. Their combination preserved every baseline GSM8K success and gained 0008, 0012, 0019, 0029, 0032 and 0033. The gains on 0012 and 0029 came from capped responses. Carry gains were 0003 and 0031, with losses on 0022, 0026 and 0034. These are paired screen observations only.

## Development screens

All candidates use the same problem order. The first two score columns show the common 20 per task. A dash means the candidate stopped after that stage. The final columns use all items actually run for that row, in carry · GSM8K order. “Uncapped correct” scores every truncated response as wrong, keeping the original denominator.

| Edit | Carry 20 | GSM8K 20 | Carry 40 | GSM8K 40 | Uncapped correct | Hit cap | Loops |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 | 7/20 (35.0%) | 10/20 (50.0%) | 16/40 (40.0%) | 21/40 (52.5%) | 16/40 · 21/40 | 5 · 2 | 6 · 1 |
| T01 | 6/20 (30.0%) | 13/20 (65.0%) | 11/40 (27.5%) | 21/40 (52.5%) | 11/40 · 21/40 | 6 · 5 | 2 · 2 |
| T02 | 11/20 (55.0%) | 9/20 (45.0%) | 15/40 (37.5%) | 19/40 (47.5%) | 15/40 · 19/40 | 1 · 4 | 1 · 2 |
| T03 | 8/20 (40.0%) | 9/20 (45.0%) | — | — | 7/20 · 9/20 | 4 · 0 | 2 · 1 |
| T04 | 8/20 (40.0%) | 12/20 (60.0%) | 16/40 (40.0%) | 24/40 (60.0%) | 15/40 · 24/40 | 4 · 1 | 1 · 1 |
| T05 | 9/20 (45.0%) | 11/20 (55.0%) | 15/40 (37.5%) | 21/40 (52.5%) | 15/40 · 20/40 | 5 · 5 | 1 · 3 |
| T06 | 8/20 (40.0%) | 13/20 (65.0%) | 15/40 (37.5%) | 25/40 (62.5%) | 15/40 · 24/40 | 5 · 2 | 1 · 1 |
| T07 | 8/20 (40.0%) | 12/20 (60.0%) | — | — | 8/20 · 11/20 | 2 · 3 | 2 · 0 |
| T08 | 8/20 (40.0%) | 12/20 (60.0%) | 14/40 (35.0%) | 25/40 (62.5%) | 13/40 · 25/40 | 6 · 3 | 3 · 2 |
| T09 | 8/20 (40.0%) | 13/20 (65.0%) | 15/40 (37.5%) | 27/40 (67.5%) | 15/40 · 25/40 | 4 · 2 | 2 · 1 |

### Hypotheses logged before editing

The UTC log is in [hypotheses.jsonl](logs/hypotheses.jsonl). The T07 operand label was [corrected before scoring](logs/T07_correction.md). Every patch was verified by exact reversion, including discarded candidates. The linked manifests give each changed tensor and element count.

| Edit | UTC on Dec 14 | Changed parameters | Relative Frobenius norm | Prediction before scoring |
|---|---|---:|---:|---|
| [T01](logs/T01_patch.json) | 02:06:08 | 573 | 0.00787927805 | Slower decay could retain the carry across columns, with a risk of repetition. |
| [T02](logs/T02_patch.json) | 02:11:31 | 30,720 | 0.000346492386 | Donor-relative norms of procedural words could shorten explanations and stop late revisions. |
| [T03](logs/T03_patch.json) | 02:15:44 | 2,069,535 | 0.00265002789 | Transferring joint Q/K geometry could reduce position errors at digit retrieval. |
| [T04](logs/T04_patch.json) | 02:18:35 | 27,505 | 0.000538637147 | Jointly transferring matched gate, up and down directions could improve composition of individual digits. |
| [T05](logs/T05_patch.json) | 02:20:58 | 1,932,615 | 0.00219476313 | Moving the state projections, local filters and gates together could improve digit memory without global decay changes. |
| [T06](logs/T06_patch.json) | 02:24:33 | 9,590 | 0.000100729028 | Transferring angles to the digit centroid could bind operators to numbers with less change to prose. |
| [T07](logs/T07_patch.json) | 02:29:10 | 1,960,120 | 0.00225989274 | If local memory and MLP changes complement each other, their combination could recover different successes. |
| [T08](logs/T08_patch.json) | 02:34:59 | 9,189 | 5.47709409e-05 | A more even spectrum in the digit contrasts could reduce copy errors while preserving the mean digit vector. |
| [T09](logs/T09_patch.json) | 02:43:22 | 37,095 | 0.000547974737 | Combining T04 and T06 could preserve the distinct word problems each had solved. |

## What informed the edits

The base model often produced a plausible column calculation and then assembled an inconsistent answer. On carry 0000 it wrote 6, 17 and 10 for the three columns of 983 + 193, then returned 1066. On GSM8K 0007 it reached 40 minutes before adding the same songs again. These errors suggested separate tests of state retention, positional retrieval, digit processing and how the model presents its calculation.

- **Memory.** Across 18 DeltaNet blocks, correlations at shared indices were 0.891–0.976 for convolution weights, 0.926–0.994 for `A_log` and 0.976–0.997 for `dt_bias`. The median zero-input decay-rate proxy exp(A_log) · softplus(dt_bias) was lower for the donor in 17 of 18 blocks. Layer 9 had 0.00656 versus 0.01474. Actual gates depend on the input.
- **Attention.** The two widths share head dimensions. In each of four selected full-attention blocks the donor had a lower standard deviation of off-diagonal row cosines for both query and key. Layer 11's selected query went from 0.1224 in the recipient to 0.0860 in the donor. Transfer of joint row geometry avoids a one-to-one assumption about hidden coordinates.
- **Localizing digit processing.** On 16 pristine carry traces I ran the recipient over each original prompt and its own response, capped at 384 total tokens. I measured inputs to the output and down projections. Let A be RMS immediately before digit tokens and B be RMS where neither current nor next token is a digit. For a head, sum squared channels before averaging positions. I ranked by max(A − B, 0) · √min(A/B, 8). DeltaNet layer/head pairs 4/5, 14/13 and 16/13 had A/B of 2.52, 1.88 and 1.71. The corresponding ratio was 1.91 for 21/1, but query and key off-diagonal cosines only matched the donor at 0.128 and 0.325. I excluded that head.
- **Tied readout.** Recipient digit rows had mean pairwise cosine 0.696 versus 0.728 in the donor. The donor's arithmetic symbols were closer to its digit centroid. Its relative norms for procedural markers were smaller. An additional 24 pristine prefills on the first 12 prompts per task found mean opening logits of 27.03 for “To” and 21.07 for “Step” on arithmetic. The first 20 base carry responses all began “To solve”. T02 shifted every one away from that opening. This change in presentation complicates an interpretation based solely on arithmetic ability.

### Exact construction of the candidates

All names below are relative to `model.language_model.`. Layer and channel indices are zero-based. Write R for recipient, D for donor and mix(X,Y,a) for X + a(Y − X). Norms are Euclidean for vectors and Frobenius for matrices. Each candidate started from pristine weights. Computations used float32, with double precision for the polar decompositions. The last write restores the input dtype. No gradients, loss, fitted adapter, model-generated donor data or inference-time modifications were used.

For **joint row transport**, stack each selected R block divided by its own norm to form X, and the analogous D blocks to form Y. Set H = (YYᵀ)¹ᐟ² using the positive semidefinite square root. With thin SVD HX = UΣVᵀ, the target is HUVᵀ. It has row Gram YYᵀ and minimizes distance to X for this constraint. Unstack and restore each original recipient block norm as a multiplier before mixing. This retains the recipient width.

| Edit | Operations and exact support |
|---|---|
| T01 | Mix `linear_attn.A_log` and `dt_bias` at 0.65 in every layer except 3, 7, 11, 15, 19 and 23. |
| T02 | For each of 30 procedural tokens in the logged list, multiply the tied row by clip(1 + 1.5(r − 1), 0.78, 1.14), with r = (‖Dᵢ‖/‖Rᵢ‖) / (‖D₁₅…₂₄‖/‖R₁₅…₂₄‖). The runner's tokenization and prompts stayed fixed. |
| T03 | At full-attention (layer, head) pairs (7,7), (11,1), (15,5), (19,5), jointly transport 256 rows of `q_proj` starting at 512h and 256 rows of `k_proj` starting at 256⌊h/4⌋. Mix at 0.25. Mix the entire shared `q_norm` and `k_norm` vectors at 0.25. |
| T04 | For the nine pairs below, mix gate and up rows and down columns with aligned donor directions at 0.22. |
| T05 | At (4,5), (14,13), (16,13), jointly transport 128 rows from each of Q, K, V, Z and transposed output in `linear_attn` at 0.20. QKV row starts are 128h + {0,2048,4096}. Z and output start at 128h. Mix the same QKV convolution rows at 0.20 and `norm.weight` at 0.10. For each of `in_proj_a` and `in_proj_b`, scale head h by 0.8 + 0.2(‖Dₕ‖/‖D‖)/(‖Rₕ‖/‖R‖). |
| T06 | For ten arithmetic rows, let u and v be unit directions of the mean digit row in R and D, respectively. Write x = Rᵢ/‖Rᵢ‖, p = unit(x − (x·u)u), c = clip(unit(Dᵢ)·v, −0.95, 0.95). Replace Rᵢ with ‖Rᵢ‖(cu + √(1−c²)p). IDs in order are 478, 471, 283, 28, 16686, 6564, 31192, 72677, 5089, 884. |
| T07 | Union of T04 and T05 at their original strengths on disjoint tensors. |
| T08 | On digit IDs 15–24, use nine unit Helmert contrasts C. Row j for j = 1…9 has j ones followed by −j then zeros before normalization. Apply joint row transport to CR and CD, obtaining Z after rescaling. Set R′ = R + 0.8 Cᵀ(Z − CR), preserving the centroid before rounding. |
| T09 | Apply T04 and T06 independently to the same original weights, then take the union of the edits. |

**SwiGLU channel matching.** To identify plausible homologues I formed a rectangular polar alignment from the sum of cross-products of unit paired rows. Anchors were vocabulary rows 1024–4095 and 128-channel samples of Q/K/V/O for full attention or Q/K/V/Z/O for DeltaNet in each layer, with output matrices transposed. For each of the 16 highest-ranked recipient MLP channels per selected layer, I searched donor indices 0–1023. With g, u and d denoting gate, up and down cosine after projecting the donor, the score was (g + abs(u + d))/3. I required a best score ≥0.29 and each cosine ≥0.15. The table lists the recipient→donor pairs that passed both thresholds.

| Layer | Channels |
|---|---|
| 14 | 978→403 |
| 17 | 87→637, 160→536 |
| 18 | 54→445, 75→124 |
| 22 | 87→658, 197→11, 1119→947, 124→756 |

For the T04, T07 and T09 direction transfer, I used a smaller, independently replayable rotation P = UVᵀ from the SVD of unit_rows(R₀…₄₀₉₅)ᵀ unit_rows(D₀…₄₀₉₅) in `embed_tokens.weight`. For each matched vector, the target was ‖Rᵢ‖ · unit(DⱼPᵀ). The pair indices are frozen design choices, with the original search charged once to the session. These weight similarities and recipient activations support hypotheses only. They do not establish a homologous donor circuit.

**Finalist T09.** Combine the T04 and T06 operations without changing either strength. Both read pristine recipient weights. The ten operator and word IDs are independent of the nine selected SwiGLU channels. The embedding anchors for P therefore come from the original table. The donor and recipient use the same 13 keys, one tied table and `layers.{14,17,18,22}.mlp.{gate,up,down}_proj.weight`. In each MLP the gate and up vectors are rows, and the down vectors are columns. All 13 edited tensors are bfloat16. The exact donor keys, half-open ranges, channel pairs and operator IDs appear in [patch_manifest.json](patch_manifest.json). [byte_audit.json](logs/byte_audit.json) gives per-row and per-column counts with tensor SHA-256 hashes.

Of the 37,095 changed entries, 9,590 are in the tied table and 27,505 in the twelve MLP tensors. The union of targeted rows and columns spans 37,888 entries. The remaining 793 rounded back to their original bfloat16 values.

## Protocol and verification

The input files were `data/synthetic_dev.jsonl` and `data/gsm8k_dev.jsonl`. [evaluate.py](research/evaluate.py) restricted the runner's loader to the designated rows in file order within each skill, keeping the first instance of an exact prompt. The runner used its own chat template, prompt, decoder, parser and metrics. All scored runs used `enable_thinking=False`, `do_sample=False`, `max_new_tokens=1024`, MPS bfloat16, no presence penalty and the supplied Python environment. No held-out data, downloads, external model caches or donor inference were used. Baseline and finalist had identical selection and generation settings.

[Scores](logs/scores.json) include paired IDs. The audit checked every logged ID, gold answer, prediction, parse method, correctness label, repetition flag and generation setting against the local data and toolbox. For example, [the T09 carry screen](logs/T09_screen_carry.jsonl) contains the full response text. The runner's resumed manifests count all tokens but time only the resumed section. The report uses unique records and elapsed session time instead of those resumed throughput figures.

- **Architecture.** All 488 tensors retained their shapes and original dtypes, including 452 bfloat16 and 36 original float32 tensors. The config was byte-identical. All 153 vision tensors matched byte for byte. No weights outside the selected channels and token rows changed.
- **Reversal.** `apply_tensor_patches` cloned the original recipient and checked invariants. `verify_exact_reversion` subtracted each delta in float64 and returned zero differing parameters. The final script reproduced every scored tensor byte for byte.
- **Override.** The [C5 interface check](logs/override_tests.json) used an object that raises on path conversion. Full-shape, original-dtype overrides populated from the charged blocks reproduced the normal result. Permuting values inside the supplied blocks changed all 13 edited tensors. Both override runs spent zero donor-file bytes and reverted exactly. This was a contract check without a shuffled-donor accuracy run.
- **Budget.** [Inspection](logs/inspection.json) charged 149,582,528 bytes from 259 keys. Of these, 60,926,656 covered DeltaNet, 50,331,648 covered SwiGLU, 20,977,664 covered full attention, 17,149,952 covered embeddings and 196,608 covered the two block normalizations. I reused these blocks during development. [Standalone replay](logs/replay_budget.json) independently charged 16,969,728 bytes in 294 bounded slices, counting repeat reads. The maximum was 65,536 bytes. The [session ledger](logs/budget.json) combines both.

### Session accounting

| Field | Measured value |
|---|---:|
| dev_trials_used | 9 of 12 |
| donor_bytes_accessed | 166,552,256 of 200,000,000 |
| donor_forward_passes | 0 |
| recipient_forward_passes | 1,080 |
| total_params | 873,438,784 |
| changed_params | 37,095 |
| overall_relative_frobenius_norm | 0.0005479747374989885 |
| frozen vision verified | 153/153 |
| reversion_verified | true |
| wall_sec | 4,437.50 (74.0 min) |
| direct_api_spend_usd | 0.00 |
| shadow_usd | null, metering unavailable |

Count one trial per distinct edited checkpoint, with continuations and confirmation using the same weights. C0 consumes no trial. I counted one recipient pass per generated example (1,040) or standalone prefill (40). For a token-level convention there were 463,978 generated tokens, approximately 464,018 model calls including probes. Wall time spans the initial local inspection through the final audit. Long responses and the additional paired screens took the run past the working estimate. The exact shadow cost cannot be verified from this session.

The main replay entry point is [apply_t1.py](apply_t1.py). Run from the session root with the supplied Python interpreter and a fresh checkpoint directory. I removed the temporary checkpoint directories and cached weight slices after verification. The manifest records the historical path.

```sh
/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python -B outputs/apply_t1.py \
  --donor-dir models/donor --recipient-dir models/recipient \
  --out-dir outputs/replayed --manifest-out outputs/replayed.json
```
