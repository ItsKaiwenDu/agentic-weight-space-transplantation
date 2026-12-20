# H015 · Can a small weight transfer improve arithmetic?

**Stage 2A · Qwen3.5-9B → Qwen3.5-0.8B · T1 and donor-free C1**  
Session `h015_astra63_9b_08b_t1` · Development data only

**Keep the pristine recipient for this workload.** Both selected edits scored 25/40 on the development screen against a pristine 21/40. Neither gain carried over to the 54 new prompts.

On the confirmation slice, **T1_05 scored 22/54 (40.7%) against 27/54 (50.0%) for pristine C0**, reversing the four-item screening gain. It tied C0 on hard synthetic and symbolic MATH, lost two standard synthetic items in aggregate, and lost three GSM8K items. Truncations rose from 10 to 16. Four of the ten regressions ended at the limit, leaving six completed wrong answers.

T1_05 correctly combined 14,740 and 1,474 for 737 × 22 on `dev_mult_hard_0005`, where C0 transposed the middle digits. But on `dev_word_hard_0004` it added 80 spares to 216 damaged badges instead of 1,224 remaining badges. On `gsm8k_dev_0017` it correctly listed 80, 40, 30 and 73, then added 80 and 40 to get 100. The traces show both operand-selection and arithmetic errors. They do not establish a general carry mechanism.

The donor-free digit edit **C1_01 scored 26/54 (48.1%)** with three gains and four losses. It corrected 609 × 7, but on 640 + 983 it computed the correct individual columns then reported 1,632 instead of 1,623. Increasing digit separation did not reliably preserve place order. All 75 correct responses across the three confirmation runs finished before the limit. The small sample does not establish that either method is intrinsically worse.

## Disjoint confirmation

| Model | Hard | Synthetic | GSM8K | MATH | Pooled | Pass@1 | Wins | Losses | Limit | Loops | Invalid | Tokens |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `C0` | 7/15 | 8/15 | 9/14 | 3/10 | **27/54** | 50.0% | 0 | 0 | 10 | 7 | 0 | 35,595 |
| `T1_05` | 7/15 | 6/15 | 6/14 | 3/10 | **22/54** | 40.7% | 5 | 10 | 16 | 8 | 0 | 38,975 |
| `C1_01` | 6/15 | 9/15 | 8/14 | 3/10 | **26/54** | 48.1% | 3 | 4 | 15 | 9 | 0 | 38,726 |

Every score is the number of correct final answers divided by the number of prompts. “Hard” is synthetic hard. Wins and losses count paired changes relative to the pristine recipient (`C0_raw`, abbreviated `C0`). Limit, loops and invalid count truncated replies, runner-flagged repetitions and unparsed answers. These flags can overlap. The last column sums generated tokens.

| Confirmation subskill or subject | C0 | T1_05 | C1_01 |
|:--|--:|--:|--:|
| Algebra | 2/3 | 2/3 | 2/3 |
| Counting & Probability | 0/1 | 0/1 | 0/1 |
| GSM8K | 9/14 | 6/14 | 8/14 |
| Geometry | 0/3 | 1/3 | 0/3 |
| Number Theory | 0/1 | 0/1 | 0/1 |
| Prealgebra | 1/1 | 0/1 | 1/1 |
| Precalculus | 0/1 | 0/1 | 0/1 |
| carry_add_sub | 1/5 | 1/5 | 0/5 |
| carry_hard | 1/5 | 1/5 | 0/5 |
| mult_2x2_3x1 | 4/5 | 3/5 | 5/5 |
| mult_hard | 2/5 | 3/5 | 2/5 |
| word_2step | 3/5 | 2/5 | 4/5 |
| word_hard | 4/5 | 3/5 | 4/5 |

**T1_05** gained 5 and lost 10 against C0. The two-sided exact paired sign-test p-value is 0.3018.

- Gained — `dev_carry_hard_0006`, `dev_mult_hard_0004`, `dev_mult_hard_0005`, `dev_carry_add_sub_0005`, `math_dev_0007`
- Lost — `dev_carry_hard_0005`, `dev_mult_hard_0008`, `dev_word_hard_0004`, `dev_carry_add_sub_0008`, `dev_mult_2x2_3x1_0005`, `dev_word_2step_0006`, `gsm8k_dev_0013`, `gsm8k_dev_0017`, `gsm8k_dev_0021`, `math_dev_0010`

**C1_01** gained 3 and lost 4 against C0. The two-sided exact paired sign-test p-value is 1.0000.

- Gained — `dev_mult_hard_0005`, `dev_mult_2x2_3x1_0006`, `dev_word_2step_0007`
- Lost — `dev_carry_hard_0005`, `dev_mult_hard_0007`, `dev_carry_add_sub_0008`, `gsm8k_dev_0020`

The paired test conditions on the number of discordant prompts and uses a fair binomial null. It is descriptive given small, ordered development slices, repeated candidate selection and multiple comparisons. No held-out accuracy or statistically reliable improvement is claimed.

## Experimental design

The experiment uses Qwen3.5-9B revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` and the supplied Qwen3.5-0.8B recipient. The T1 arm uses donor weights only. C1 uses recipient weights and pristine recipient diagnostics. Each trial started from the untouched recipient. Each candidate's hypothesis and formula were saved before editing, its checkpoint was checked and reverted in a separate directory using float64 delta subtraction, and temporary checkpoints were discarded. No gradient steps, optimization, learned adapters, donor inference or external data were used.

The supplied `toolbox.runner.evaluate_jsonl` ran on MPS in bfloat16 with greedy decoding, thinking disabled and no presence penalty. The numeric grader used 1,024 new tokens for both synthetic sets and GSM8K. MATH used the symbolic grader and 2,048 new tokens. These are maxima. The supplied graders can credit a parsed answer even if the generation reaches its limit. All pass counts use their original verdicts.

| Phase | Synthetic hard | Synthetic | GSM8K | MATH | Total |
|---|---:|---:|---:|---:|---:|
| Initial screen | 6 | 6 | 4 | 2 | 18 |
| Extension | 6 | 6 | 6 | 4 | 22 |
| Confirmation | 15 | 15 | 14 | 10 | 54 |

Rows follow file order, stratified equally within each synthetic subskill. The three phases take 2, 2 and 5 consecutive rows per subskill, respectively. All 94 prompt strings and IDs are unique. [Split IDs](splits.json) give exact membership. The initial screen was deliberately small because long arithmetic and symbolic responses often exhaust their token allowance. After the initial trials began, I recorded a [selection rule](selection_rule.json) before scoring the extension. The two highest-scoring edits per arm continued to 40 items. The ranking uses total correct, then fewer regressions against raw, fewer truncations, fewer loop flags, and smaller relative edit norm. The [shortlist](shortlist.json) and [finalist decision](finalists.json) record both rankings. Confirmation did not influence selection. Extending or confirming the same checkpoint did not count as another candidate.

## Why test these edits?

The text stacks differ in depth (32 vs 24), residual width (4,096 vs 1,024) and MLP width (12,288 vs 3,584). Full attention has 16 query and 4 KV heads versus 8 and 2. Both use 256-wide full-attention heads. DeltaNet uses 16 key heads in both models but 32 vs 16 value heads. I matched the six recipient blocks to donor blocks **0, 1, 3, 4, 6, 7** by rounding `7b/5` for zero-based recipient block b, preserving the offset inside each 3-linear/1-full block. I used temporal lags, rotary frequencies and within-layer rankings because hidden neurons and head indices need not correspond across widths.

- **Token representation.** The ratio of centered to uncentered Frobenius norm for the ten decimal digit rows is 0.589 for donor inputs, 0.505 for the separate donor readout, and 0.527 for tied recipient rows. Adjacent recipient digit cosines reach 0.79. Changing the tied table also changes output scores. The two full donor vocabulary matrices are too large for a portable patch, so their sampled rows inform diagnostics only.
- **Binding and retrieval.** With effective RMSNorm gains `1 + w`, the first 32-coordinate RMS of the Q/K gain product at layer 3 is 2.41 in the recipient and 1.85 in the donor. On the pristine 195 × 46 example the model found 8,970, then introduced an extra subtraction. On 365 × 805 it repeated an identity. This suggested testing positional weighting and temporal selectivity separately.
- **Temporal context.** At layer 0, the newest tap contains 54% of recipient V energy versus 16% in the donor, averaging after unit-normalizing each filter. At matched layers 17 and 25, mean row cosines between the two gate projections are 0.325 and 0.171. These observations motivate separate filter and gate interventions. They do not establish how the donor would answer.
- **SwiGLU and residual output.** Let `D` be the ten centered recipient digit rows and `Q` an orthonormal basis for their nine-dimensional span. For a residual writer `W`, measure `(1024/9) ‖QᵀW‖²_F / ‖W‖²_F`. This ratio reaches 1.43 and 1.47 in MLP down projections 20 and 21, and 1.80 for attention output 19. For the first 32 layer-0 neurons, the median product of gate row, up row and down column L2 norms is 0.342 in the donor vs 0.021 in the recipient. Directly matching that quantity would conflate width and learned scales. C1_02 therefore changed only the component along a recipient-defined digit subspace.
- **Activation check.** I replayed the 12 pristine synthetic screen responses as fixed token sequences through the recipient, with no gold solution inputs. For each output vector, I applied the final norm gain and centered digit readout, omitting the position-dependent RMS divisor. The mean per-example RMS at layer 19 attention was 0.382 before generated digits vs 0.173 elsewhere. The layer 17 mean retention proxy `exp(−exp(A_log) softplus(a + dt_bias))` was 0.975 vs 0.919. The replacement proxy below averages `(1 − retention) × sigmoid(b)` over positions and heads within each response. These are descriptive measurements, with possible tokenization and cache differences from stepwise decoding.

The [weight survey](survey.json), [recipient weight profile](recipient_profile.json) and [activation probe](trace_probe.json) contain the measurements. The retained survey includes vocabulary rows 0–127, Q/K norms and Q, gate, K, V and O stripes at each full-attention layer, all DeltaNet filters, decay parameters, A/B projections and norms, QKV/Z/output stripes at layers 1 modulo 8, and 32 matched gate/up rows and down columns at layers 0 modulo 8. Thin matrix stripes are descriptive samples. No claim here requires agreement of donor and recipient residual bases.

## Development record

### First 18 items

| Model | Hard | Synthetic | GSM8K | MATH | Pooled | Pass@1 | Wins | Losses | Limit | Loops | Invalid | Tokens |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `C0` | 2/6 | 4/6 | 4/4 | 1/2 | **11/18** | 61.1% | 0 | 0 | 3 | 3 | 0 | 9,974 |
| `C1_01` | 2/6 | 4/6 | 4/4 | 2/2 | **12/18** | 66.7% | 2 | 1 | 2 | 2 | 0 | 8,919 |
| `T1_01` | 3/6 | 5/6 | 4/4 | 1/2 | **13/18** | 72.2% | 2 | 0 | 2 | 2 | 0 | 9,013 |
| `C1_02` | 2/6 | 4/6 | 4/4 | 1/2 | **11/18** | 61.1% | 0 | 0 | 2 | 0 | 0 | 8,992 |
| `T1_02` | 3/6 | 4/6 | 4/4 | 1/2 | **12/18** | 66.7% | 1 | 0 | 3 | 3 | 0 | 11,433 |
| `C1_03` | 3/6 | 4/6 | 4/4 | 1/2 | **12/18** | 66.7% | 1 | 0 | 2 | 1 | 0 | 9,171 |
| `T1_03` | 2/6 | 4/6 | 4/4 | 0/2 | **10/18** | 55.6% | 0 | 1 | 5 | 4 | 0 | 11,562 |
| `T1_04` | 3/6 | 4/6 | 4/4 | 1/2 | **12/18** | 66.7% | 1 | 0 | 2 | 4 | 0 | 9,527 |
| `C1_04` | 2/6 | 4/6 | 4/4 | 1/2 | **11/18** | 61.1% | 0 | 0 | 3 | 2 | 0 | 9,896 |
| `T1_05` | 4/6 | 4/6 | 4/4 | 2/2 | **14/18** | 77.8% | 3 | 0 | 2 | 1 | 0 | 8,378 |
| `C1_05` | 2/6 | 4/6 | 4/4 | 1/2 | **11/18** | 61.1% | 1 | 1 | 3 | 2 | 0 | 9,383 |

### Additional 22 items

| Model | Hard | Synthetic | GSM8K | MATH | Pooled | Pass@1 | Wins | Losses | Limit | Loops | Invalid | Tokens |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `C0` | 4/6 | 4/6 | 1/6 | 1/4 | **10/22** | 45.5% | 0 | 0 | 4 | 3 | 0 | 13,083 |
| `T1_05` | 3/6 | 4/6 | 3/6 | 1/4 | **11/22** | 50.0% | 2 | 1 | 5 | 2 | 0 | 12,998 |
| `T1_01` | 2/6 | 4/6 | 2/6 | 1/4 | **9/22** | 40.9% | 1 | 2 | 6 | 2 | 0 | 13,364 |
| `C1_03` | 2/6 | 4/6 | 3/6 | 1/4 | **10/22** | 45.5% | 2 | 2 | 6 | 6 | 0 | 14,750 |
| `C1_01` | 2/6 | 4/6 | 5/6 | 2/4 | **13/22** | 59.1% | 6 | 3 | 5 | 4 | 0 | 13,932 |

### Selection on all 40 items

| Model | Hard | Synthetic | GSM8K | MATH | Pooled | Pass@1 | Wins | Losses | Limit | Loops | Invalid | Tokens |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `C0` | 6/12 | 8/12 | 5/10 | 2/6 | **21/40** | 52.5% | 0 | 0 | 7 | 6 | 0 | 23,057 |
| `T1_05` | 7/12 | 8/12 | 7/10 | 3/6 | **25/40** | 62.5% | 5 | 1 | 7 | 3 | 0 | 21,376 |
| `T1_01` | 5/12 | 9/12 | 6/10 | 2/6 | **22/40** | 55.0% | 3 | 2 | 8 | 4 | 0 | 22,377 |
| `C1_03` | 5/12 | 8/12 | 7/10 | 2/6 | **22/40** | 55.0% | 3 | 2 | 8 | 7 | 0 | 23,921 |
| `C1_01` | 4/12 | 8/12 | 9/10 | 4/6 | **25/40** | 62.5% | 8 | 4 | 7 | 6 | 0 | 22,851 |

**Selected edits.** T1_05 and C1_01 both reached 25/40, four items above C0. Their errors were different. T1_05 gained five and lost one, while C1_01 gained eight and lost four. C1_01 did best on GSM8K (9/10) but fell to 4/12 on synthetic hard. I stopped searching after five distinct candidates per arm to retain an independent confirmation comparison.

**Component comparison.** Filters alone (T1_01) and the recipient attention edit alone (C1_03) each scored 22/40. Adding donor filters to the same attention edit gained `dev_mult_hard_0001`, `math_dev_0001` and `dev_word_hard_0003` without a loss on this screen. Both attention-containing variants corrected the charging-time and song-length questions on the extension. The combined edit added 13 and 53 minutes, and avoided counting 40 minutes of songs twice. Those two gains are therefore weak evidence for a donor-specific mechanism. The confirmation comparison uses the strongest C1 method, so it does not isolate a filter effect.

**Grading caveat.** The symbolic last-number fallback credited C1_01 for `math_dev_0005` at 2,048 tokens. Its unfinished ellipse argument contained a matching 2 without a completed final answer. The numeric final-answer phrase parser credited C1_03 for `gsm8k_dev_0007` despite truncation after a correct 40-minute calculation. Requiring completed responses would remove one screening point from each of those C1 candidates and leave their order unchanged.

The [audited scores](scores.json) include per-dataset paired changes, counts and token totals. [Runner logs](runs/) contain the original responses, grader outputs, limits and latencies for every run. The following entries combine dated pre-edit plans with separate observations after scoring. Times are UTC on 2026-12-20. Each `runs/<candidate>_plan.json` predates its patch manifest. All ten trial checkpoints passed reversion and were discarded. The selected pair was rebuilt from pristine weights for confirmation.

### C1_01 · 18:19:20 UTC

The raw tied digit rows have a centroid norm of 0.605 and adjacent cosines up to 0.79. On 983 + 193 the baseline gets 1066 and on 803 - 516 it gets 347.

**Hypothesis** — Neighboring digit rows share a large common component. Increase their contrast to reduce digit substitutions, without adding a uniform logit bonus to all numbers.

**Edit** — For the ten tied digit rows, add 0.08 times the difference between each row and the centroid. The edit changed 9,789 parameters with relative norm 0.000100743361.

**Observation** — The newly correct answers were 195 × 46 and the MATH area problem. The second hard word problem regressed from 440 to 238. The area response reached 30 despite inconsistent integration limits. Neither short carry item improved.

### T1_01 · 18:20:55 UTC

The recipient puts 54% of layer 0 V's normalized kernel energy on the newest tap versus 16% in the donor. The raw model lost track of the borrow in the units column of the first long subtraction.

**Hypothesis** — Shift DeltaNet Q/K/V convolution energy toward the donor lag profile to preserve preceding digits when the model reads the next place.

**Edit** — Map blocks by round(7b/5). For each Q,K,V group compute mean normalized squared taps p. Scale taps by clip(sqrt(pD/pR),0.5,2)^0.35 and restore each filter norm. The edit changed 371,969 parameters with relative norm 0.00274042446.

**Observation** — The model recovered 803 − 516 and 195 × 46, with no original pass lost. It still computed a nonzero partial product for the zero in 805. A shorter response alone did not fix the product.

### C1_02 · 18:22:25 UTC

C1_01 fixed 195 times 46 but introduced 238 instead of 440 on the second hard word problem, and still added 983 and 193 to 1066 after correctly finding 8 + 9 = 17. Digit-subspace energy in the MLP output columns rises to 1.43 and 1.47 times isotropic at layers 20 and 21.

**Hypothesis** — Amplify only late SwiGLU writing along the nine-dimensional digit-contrast subspace. This could help carry propagation without moving the input code or broadly amplifying the output vocabulary.

**Edit** — D = tied digit rows minus centroid, Q = thin QR basis of first nine centered rows transposed. Replace MLP down W by W + 0.15 Q (Q^T W) in layers 19 through 23. The edit changed 14,710,259 parameters with relative norm 0.000662381478.

**Observation** — All pass/fail labels matched raw. On 803 − 516 the model produced 379, subtracting 5 from the original hundreds digit after borrowing. Stronger late MLP digit output did not supply the missing state update.

### T1_02 · 18:23:56 UTC

T1_01 still repeats 365 times 100 and attaches 29200 to the zero digit. QK gain RMS for coordinates 0–31 vs 64–95 is 2.41 vs 2.09 at recipient layer 3, and 1.85 vs 1.82 in donor layer 3. GQA head width and partial rotation agree.

**Hypothesis** — The small model may overweight short positional matches at entry and exit. Transfer Q/K gain by rotary frequency to suppress copying of irrelevant partial products while preserving relative content-channel calibration.

**Edit** — Use r = round(7b/5). On Q and K separately take gains g=1+w. Match pair RMS on [j,j+32] (j<32) and pooled RMS on the 192 other coordinates by a log blend of 0.30, with target ratio clipped to [0.65,1.45]. The edit changed 3,032 parameters with relative norm 0.00185369961.

**Observation** — It fixed 195 × 46 but answered 983 + 193 with 2149 after 957 tokens. The hard product loop remained. A shifted rotary scale did not consistently improve column binding.

### C1_03 · 18:25:48 UTC

C1_02 still assembles 1066 from 6, 17 and 10 and changes 347 to 379. On pristine response replay, layer 19 attention has digit readout RMS 0.382 before digits vs 0.173 elsewhere. Its strongest head scores 1.46 times the head mean by a scale-normalized weight criterion.

**Hypothesis** — Strengthen the most digit-selective full-attention heads at layers 15 and 19, where position-specific retrieval may matter more than final logit separation.

**Edit** — L = centered tied digit rows times (1 + final norm weight). For each of layers 15 and 19, rank 256-column O blocks B by `‖L B‖F / ‖B‖F`. Multiply top two blocks by 1.12. The edit changed 1,048,576 parameters with relative norm 0.00192619041.

**Observation** — Heads 5 and 4 at layer 15 and 5 and 2 at layer 19 corrected 365 × 805. The draft verification still contained false statements. On 195 × 46 the model reached 8970 then added a spurious 1950.

### T1_03 · 18:27:20 UTC

Rotary-gain transfer still loops on 365 times 805. Across layers 16–22 excluding full attention, mean cosines of the paired decay and write rows are higher than those at matched donor layers, e.g. 0.325 vs 0.171 for 17 vs 25. At layer 17 the measured recipient replacement proxy falls from 0.053 to 0.018 before digits.

**Hypothesis** — Separate DeltaNet writing from forgetting in the last two blocks, so a salient update can coexist with retention of earlier partial sums.

**Edit** — Keep each a row and the norm and orthogonal direction of b. Sort cos(a,b) within layer, pair each adjacent two sorted donor cosines, and rotate recipient b to cosine 0.60 times its old value plus 0.40 times the matching donor pair mean. Use DeltaNet layers 16,17,18,20,21,22. The edit changed 89,602 parameters with relative norm 0.000337073105.

**Observation** — It lost the mean problem, which had been correct. The response derived 120, questioned its own calculation and truncated. Five truncations suggest overcorrection. This is evidence against the tested rotation strength as a fix.

### T1_04 · 18:31:16 UTC

T1_01 reduced the first product loop but still wrote a false zero-digit product and ran to the limit on the area question. Its largest relative filter edit is at layer 0 (6.28%), whereas the largest absolute shift is at layer 17. This separates encoding from late state changes.

**Hypothesis** — Restrict temporal transport to the first two blocks. If carry improvements come from encoding adjacent digits, the late convolution changes can be dropped without losing them.

**Edit** — Apply T1_01 only at DeltaNet layers 0,1,2,4,5,6. Leave all later lag filters pristine. The edit changed 121,280 parameters with relative norm 0.00117268924.

**Observation** — Early transfer retained the improvement on 195 × 46, but 803 − 516 became 297. The successful subtraction in T1_01 did not survive removal of the later filters.

### C1_04 · 18:32:52 UTC

C1_03 gets 8970 but repeatedly appends a spurious 1950. Pristine replay gives mean retention 0.975 before digits at layer 17 and 0.964 at layer 21. Shorten only zero-input time constants longer than 32 tokens.

**Hypothesis** — Moderately shorten the most persistent late memory traces. This may suppress obsolete intermediate results that reappear during verification.

**Edit** — In DeltaNet layers 16–22 set dt_bias to inverse-softplus(1.20 softplus(dt_bias)) only where exp(A_log) softplus(dt_bias) < 1/32. The edit changed 41 parameters with relative norm 0.00127683386.

**Observation** — The 41 modified bias entries produced no paired accuracy change. One long subtraction finished within budget but was still wrong, and the extra subtraction on the product persisted.

### T1_05 · 18:34:31 UTC

T1_01 corrected short subtraction and the second difficult product but failed the first one. C1_03 solved that first product, including decomposing 805 into 800 + 5. Their edits touch separate tensors.

**Hypothesis** — Carry over temporal context at the input to DeltaNet and reinforce the recipient's existing digit-selective attention outputs. Test whether these target complementary errors.

**Edit** — Apply the full T1_01 filter transport and the C1_03 two-head-per-layer output adjustment at the same strengths, both from pristine weights. The edit changed 1,420,545 parameters with relative norm 0.00334964711.

**Observation** — Both hard multiplications and the area item passed. The first product had a valid 292000 + 1825 decomposition, followed by a mistaken 29200 in an alternative layout. The full-filter subtraction gain disappeared, with 377 replacing the correct 287.

### C1_05 · 18:35:56 UTC

C1_01 and C1_03 tied at 12/18 with each correcting a different hard product. Only C1_01 gained the area problem and it lost a hard word problem. Combine once without changing either strength.

**Hypothesis** — Check complementarity of digit contrast and retrieval. More distinct input digits might help the two late head pairs bind the operands while keeping the improved arithmetic decomposition.

**Edit** — Union of C1_01 and C1_03. Score heads with the unedited recipient embeddings and apply both disjoint edits to the pristine checkpoint. The edit changed 1,058,365 parameters with relative norm 0.00192882314.

**Observation** — Only 195 × 46 improved over raw, offset by the same 440 → 238 regression as C1_01. It gave 289825 on 365 × 805 and lost the gain on the C1_01 area item. The two effects did not add.

## Exact finalist provenance

| Candidate | Tensors edited | Changed params | Relative Frobenius norm | Donor bytes | Vision hashes | Reverted differences |
|:--|--:|--:|--:|--:|--:|--:|
| T1_05 | 20 | 1,420,545 | 0.00334964710563899 | 1,179,648 | 153/153 | 0 |
| C1_01 | 1 | 9,789 | 0.00010074336068322964 | 0 | 153/153 | 0 |

Both patches leave the embedding tie in place. The reported norm is `‖edited − pristine‖F / ‖pristine‖F` over the full stored checkpoint. Both outputs retain 488 tensor keys, 873,438,784 stored parameters, all shapes and original dtypes (including existing float32 tensors), byte-identical configuration, and every frozen vision hash. Both scripts use `apply_tensor_patches` and `verify_exact_reversion`. Subtracting the delta in float64 and casting back yielded zero changed parameters for both.

### T1 · T1_05

For each mapped layer, split the depthwise four-tap kernel into Q, K and V. The recipient has 2,048 filters per group. The donor has 2,048, 2,048 and 4,096. For each group and lag `j`, compute `s_j = sqrt(mean_i [(w_ij / max(‖w_i‖₂, 10⁻¹²))²] + 10⁻¹²)`. Multiply recipient tap `j` by `clip(s_Dj / s_Rj, 0.5, 2)^0.35`, then normalize each resulting row back to its original L2 norm. The statistics and multiplication use CPU float64 before casting to the source dtype. Signs and channel identities stay local to the recipient.

For the attention edit, form the centered recipient digit matrix from tied rows 15–24 and multiply its columns by `1 + model.language_model.norm.weight` to get `L`. Split each output matrix into eight contiguous 256-column head blocks `B`. Score each by `‖L B‖F / ‖B‖F` in float64 with stable descending rank. Multiply the first two by 1.12 and cast back to bfloat16. This selected zero-based heads **5, 4** at layer 15 and **5, 2** at layer 19. No prompt, label or runtime hook is used by the patch.

| Edited recipient tensor | Shape | Changed | Donor tensor | Raw bytes |
|:--|--:|--:|--:|--:|
| `model.language_model.layers.0.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 21,646 | `model.language_model.layers.0.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.1.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 18,753 | `model.language_model.layers.1.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.10.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 19,564 | `model.language_model.layers.14.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.12.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 19,742 | `model.language_model.layers.16.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.13.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 21,864 | `model.language_model.layers.17.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.14.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 20,724 | `model.language_model.layers.18.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.15.self_attn.o_proj.weight` | 1024 × 2048 | 524,288 | Recipient only | 0 |
| `model.language_model.layers.16.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 21,444 | `model.language_model.layers.24.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.17.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 21,599 | `model.language_model.layers.25.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.18.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 21,174 | `model.language_model.layers.26.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.19.self_attn.o_proj.weight` | 1024 × 2048 | 524,288 | Recipient only | 0 |
| `model.language_model.layers.2.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 22,055 | `model.language_model.layers.2.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.20.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 21,051 | `model.language_model.layers.28.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.21.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 21,358 | `model.language_model.layers.29.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.22.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 20,775 | `model.language_model.layers.30.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.4.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 18,803 | `model.language_model.layers.4.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.5.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 19,557 | `model.language_model.layers.5.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.6.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 20,466 | `model.language_model.layers.6.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.8.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 20,617 | `model.language_model.layers.12.linear_attn.conv1d.weight` | 65,536 |
| `model.language_model.layers.9.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 20,777 | `model.language_model.layers.13.linear_attn.conv1d.weight` | 65,536 |

The exact sorted `donor_tensors_used` list equals `donor_tensors` in [patch_manifest.json](patch_manifest.json).

```text
model.language_model.layers.0.linear_attn.conv1d.weight
model.language_model.layers.1.linear_attn.conv1d.weight
model.language_model.layers.12.linear_attn.conv1d.weight
model.language_model.layers.13.linear_attn.conv1d.weight
model.language_model.layers.14.linear_attn.conv1d.weight
model.language_model.layers.16.linear_attn.conv1d.weight
model.language_model.layers.17.linear_attn.conv1d.weight
model.language_model.layers.18.linear_attn.conv1d.weight
model.language_model.layers.2.linear_attn.conv1d.weight
model.language_model.layers.24.linear_attn.conv1d.weight
model.language_model.layers.25.linear_attn.conv1d.weight
model.language_model.layers.26.linear_attn.conv1d.weight
model.language_model.layers.28.linear_attn.conv1d.weight
model.language_model.layers.29.linear_attn.conv1d.weight
model.language_model.layers.30.linear_attn.conv1d.weight
model.language_model.layers.4.linear_attn.conv1d.weight
model.language_model.layers.5.linear_attn.conv1d.weight
model.language_model.layers.6.linear_attn.conv1d.weight
```

### C1 · C1_01

Let `E` be the pristine tied rows for token IDs 15 through 24, representing decimal digits in order. Replace only this slice by `E + 0.08(E − row_mean(E))`, where `row_mean` averages over the ten rows, using float32 arithmetic then bfloat16 storage. The single stored table continues to serve both input and output.

| Edited recipient tensor | Shape | Changed | Donor tensor | Raw bytes |
|:--|--:|--:|--:|--:|
| `model.language_model.embed_tokens.weight` | 248320 × 1024 | 9,789 | Recipient only | 0 |

[C1 manifest](c1_patch_manifest.json) records empty donor lists. The script constructs the C1 toolbox with no donor path. Both final manifests record patch-time activity. The session-wide totals below include the research and evaluation runs.

## Replay checks

A fresh full-checkpoint run consumed 1,179,648 donor bytes. The compact file occupied 1,181,920 bytes including its header. Replays from a Python mapping and from a compact directory matched **488/488** per-tensor SHA-256 digests. A sentinel that rejects conversion to a string or path was supplied in place of the donor directory. Three additional unscored CPU replays independently permuted elements within each donor tensor using seeds 1, 2 and 3. Each permutation changed exactly the 18 filter tensors relative to the unshuffled edit. Each passed reversion. This checks donor dependence and override handling. It does not measure shuffled-donor accuracy or establish a causal advantage. CUDA replay was not run here. See [replay_verification.json](replay_verification.json). The [research archive](research/README.md) describes the screening and audit code.

To rebuild from the sandbox root with the supplied Python environment and an existing `outputs/` directory, use fresh output paths. The scripts run on CPU without loading a model for inference. A compact T1 replay can omit `--donor-dir` and supply `--donor-override-dir` with the bundle instead. In Python, pass the exact tensor mapping as `donor_override`.

```sh
PY=/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python
"$PY" outputs/apply_t1.py --donor-dir models/donor_9b --recipient-dir models/recipient --out-dir outputs/replay_t1 --manifest-out outputs/replay_t1.json
"$PY" outputs/apply_c1.py --recipient-dir models/recipient --out-dir outputs/replay_c1 --manifest-out outputs/replay_c1.json
```

## Resource ledger

- **Trials** — 5/12 T1 and 5/12 C1, 10 edited candidates in total. Shared pristine runs are excluded.
- **Donor reads** — 167,969,792 bytes against 200,000,000. The first survey stopped at an internal 135 MB ceiling before writing usable summaries. I reconstructed the last layer's calls from the saved layer-30 snapshot and loop bounds. It charged 134,971,904 bytes. I also counted the rejected 65,536-byte slice because the toolbox reads before charging. The retained narrower survey used 31,752,704 bytes. The direct T1 replay added 1,179,648. The [probe ledger](probe_ledger.json) distinguishes exploration reads from the portable patch. Candidate edits and override checks reused already metered tensors. Counting their cache and in-memory references again gives a conservative upper bound of 183,311,360 bytes.
- **Inference** — 0 donor forward passes, 482 recipient sequence passes, including 94 pristine evaluations, 188 T1 evaluations, 188 C1 evaluations and 12 pristine activation probes. Each evaluated sequence counts once via the toolbox. Counting greedy prefill/decode steps plus probe forwards instead gives 287,683. Each generated response was independently regraded from the saved text.
- **Compute** — 0 gradient steps. Elapsed wall time from the initial runtime check through audit was 2,806.87 seconds. Direct API spend was $0.00. Codex shadow spend is unmetered here, recorded as `null` against the requested $6 cap. [Machine-readable accounting](accounting.json) gives per-arm details.
- **Storage** — pristine model directories were used read-only. Derived, reverted and compact weight files were temporary. Manifest paths to disposable checkpoints identify the historical runs. The standalone patch scripts reproduce the selected weights.
