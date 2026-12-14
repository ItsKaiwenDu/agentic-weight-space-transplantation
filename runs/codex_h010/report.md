# T2 arithmetic transplant · h010_astra63_t2_s1

**T05 improved GSM8K on the reserved development prompts but did not improve arithmetic overall.** T05 scored 41/64 on GSM8K against 36/64 for the pristine recipient, a gain of 7.81 percentage points. Five answers improved and none regressed. On carry and subtraction it scored 26/80 against 29/80, down 3.75 points. The two extra multiplication answers and unchanged word score left synthetic accuracy at 66/128 versus 67/128. This is a mixed development result. It does not establish a reliable general reasoning improvement.

T05 transfers the donor's responses to differences among the ten digit embeddings into the recipient's attention value projections at layers 7, 11 and 23. It changed 1,484,730 stored elements with an overall relative Frobenius norm of 0.0008598824. The tested replay matched the screened tensor values byte for byte. All 153 frozen vision tensors and the original config passed verification.

The only selection data were the development screens. The checkpoint was frozen before the 192 new prompts were evaluated on both arms. The five discordant GSM8K pairs give a two-sided exact p-value of 0.0625. The sample is small and the observed gain needs independent replication. I retained T05 for replay and did not use the confirmation results to tune or replace it.

## Disjoint development confirmation

| Development subset | Pristine C0 | T05 | Change (pp) | Gains / losses | Paired p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Carry and subtraction | 29/80 (36.25%) | 26/80 (32.50%) | -3.75 | 6 / 9 | 0.6072 |
| GSM8K | 36/64 (56.25%) | 41/64 (64.06%) | +7.81 | 5 / 0 | 0.0625 |
| Multiplication | 15/24 (62.50%) | 17/24 (70.83%) | +8.33 | 3 / 1 | 0.6250 |
| Two-step word problems | 23/24 (95.83%) | 23/24 (95.83%) | +0.00 | 0 / 0 | 1.0000 |
| Synthetic, all three groups | 67/128 (52.34%) | 66/128 (51.56%) | -0.78 | 9 / 10 | 1.0000 |

The paired p-values are descriptive two-sided exact binomial tests on discordant pairs under equal gain and loss probability. No multiple-comparison correction was applied. The synthetic aggregate overlaps its component rows. The development sample cannot substitute for held-out evaluation.

| C0 → T05 | Cutoffs | Completed and correct | Correct via box | Loop flags |
| --- | ---: | ---: | ---: | ---: |
| Carry | 9 → 12 | 29 → 26 | 29 → 26 | 7 → 8 |
| GSM8K | 6 → 4 | 34 → 41 | 34 → 41 | 0 → 0 |
| Multiplication | 6 → 7 | 15 → 16 | 15 → 16 | 3 → 3 |
| Two-step word | 0 → 0 | 23 → 23 | 23 → 23 | 0 → 0 |
| All 192 | 21 → 23 | 101 → 106 | 101 → 106 | 10 → 11 |

The next breakdown is exploratory. Each cell compares the same prompts within an operation and operand length.

| Arithmetic, exploratory | C0 | T05 | Gains | Losses |
| --- | ---: | ---: | ---: | ---: |
| 3-digit addition | 15/20 | 14/20 | 1 | 2 |
| 4-digit addition | 4/12 | 5/12 | 1 | 0 |
| 5-digit addition | 5/14 | 4/14 | 1 | 2 |
| 3-digit subtraction | 4/10 | 0/10 | 0 | 4 |
| 4-digit subtraction | 1/11 | 2/11 | 2 | 1 |
| 5-digit subtraction | 0/13 | 1/13 | 1 | 0 |

### What changed in the answers

All 29 correct arithmetic answers for C0 and all 26 for T05 were complete and boxed. Six items improved and nine regressed. T05 lost all four of C0's three-digit subtraction successes and gained none on the ten examples in that cell. The pilot had suggested the opposite direction on just five such items. The small denominators and changing sign make a stable subtraction effect doubtful.

The generated traces separate the correctness of the boxed answer from that of the written steps.

* On `dev_carry_add_sub_0088` (914 − 465), T05 gave the correct units, tens and hundreds results of 9, 4 and 4, then combined them into 499. C0 returned 449.
* On `dev_carry_add_sub_0071` (52138 + 97907), T05 explicitly wrote 4 in the tens column but omitted it from the box, giving 15005. C0 returned 150045.
* On `dev_carry_add_sub_0054` (851 + 767), C0 reached the cutoff in a loop. T05 was scored correct because it boxed 1618, even though its earlier combination gave 158. A correct readout can coexist with an invalid derivation.

These examples are consistent with sensitivity to how the model assembles digits from prior text. They do not establish a transferred algorithm for carrying or borrowing. Attention proxies were measured during prompt processing. They provide no direct measurement of attention while the model writes its answer.

On `gsm8k_dev_0033`, C0 correctly computed the second day's distance as 21 miles and presented that as the two-day total. T05 kept the 12 miles from day one distinct and added them to get 33. This gain involves tracking which quantity the question asks for. On multiplication `dev_mult_2x2_3x1_0012`, both arms reached the cap. The last number in T05's text was the correct product, 1095. Accordingly the official multiplication gain is two items and the completed-correct gain is one.

Supporting logs and research scripts are in [evidence](evidence/). The [paired comparison file](evidence/paired_results.json) lists every changed outcome by ID, including the pilot, extension and full screen where applicable.

## Design and controls

I used only the two development JSONL files and the local 0.8B and 2B checkpoints. A prompt counted once per model and run. Each of 64 donor calls was a single prompt prefill without an answer, a completion or a training target. I measured the recipient on the same prompts. No gradients, optimization, distillation, external data, task-time adapters or architecture changes were used.

All scored generations came from `toolbox.runner.evaluate_jsonl` using the supplied chat template, thinking disabled, greedy decoding, 1,024 new tokens maximum, MPS and bfloat16. The only runner customization was an in-memory selection of ordered rows from the original file before generation. Each example was decoded individually. Some independent runs shared the GPU. Hypotheses could incorporate already completed examples from a run while the other examples were still generating. No checkpoint was changed during its evaluation. All scored accuracies use the supplied parser, which can count an unboxed number at the cutoff as correct. Completed-correct counts treat every cutoff as a miss. Repetition flags come from the supplied detector.

The table uses zero-based row numbers within each subskill and within GSM8K. Ranges are inclusive. I verified that IDs and prompt text do not overlap across probe, screen and confirmation sets. The 64 probes, 88 screen prompts and 192 confirmation prompts are disjoint. All comparisons are against pristine C0 on identical prompts. Reference numbers from the brief are on different samples and play no role in the differences.

| Slice | Carry and subtraction | GSM8K | Multiplication | Two-step word | Total |
|---|---:|---:|---:|---:|---:|
| Prompt probes | 260–299 | 488–499 | 292–299 | 296–299 | 64 |
| Pilot | 0–23 | 0–15 | — | — | 40 |
| Screen extension | 24–39 | 16–31 | 0–7 | 0–7 | 48 |
| Confirmation | 40–119 | 32–95 | 8–31 | 8–31 | 192 |

The pilot and extension constitute one screen of the same checkpoint. I logged each hypothesis before applying its patch. C0 was free, and I reserved a separate trial for confirmation. Pilot improvements on both main tasks favored extension. I allowed informative tradeoffs, including a tied arithmetic score for the first mechanism. The screen selection statistic is the sum of the two percentage-point changes, giving both main tasks equal weight. The scores used to make this choice are exploratory. The untouched confirmation slice estimates how well the choice generalizes within development data.

## What the measurements showed

All layers use zero-based indices. For each prompt I compared digit positions (token IDs 15–24) with other tokens and the last position. I averaged within each prompt first. Hooks recorded the residual before and after each branch, normalized Q/K and gated head outputs, recurrent projection signals, and inputs to the MLP down projection. The paired per-prompt measurements are in `recipient.activations.jsonl` and `donor.activations.jsonl`. Only the separate probe set informed these statistics.

* **Embeddings.** Mean off-diagonal cosine of the ten digit rows was 0.696 in the recipient and 0.728 in the donor. The centered fraction of their Frobenius norm was 0.527 and 0.498. In a separate check, nearest matching of 1,024 recipient hidden coordinates by correlations across 256 embedding rows selected just 528 distinct donor coordinates. Directly pairing residual coordinates would be unreliable.
* **Full attention.** I reconstructed a causal attention proxy from the normalized Q/K outputs with the first 64 dimensions rotated, head dimension 256, scale 1/16 and grouped keys. At digit queries, mean attention to digits at layers 7 and 11 was 0.630 and 0.521 in the recipient, 0.668 and 0.544 in the donor. At layer 23 heads 2 and 6 assigned about 99% to digit positions in both models. This includes the current position. It suggests a shared digit pathway but does not establish which generated digit is copied. Effective Q/K norm parameters and samples of Q, K, V and output projections were checked across all six full-attention layers.
* **DeltaNet.** I used retention `exp(−exp(A_log) softplus(a + dt_bias))` and write strength `sigmoid(b)`. Layer 21 digit retention averaged 0.966 and 0.985. The mean share of energy in the current value tap was 0.724 and 0.604. Late convolution correlations exceeded 0.89. I also examined QKV, Z, and output projection samples, A/B gate weights and the gated RMS norms. The layer 21 head 3 retention difference between digits and other tokens was +0.45 in the recipient and +0.27 in the donor. This motivated testing context-dependent gate responses separately from the shared filters.
* **SwiGLU.** Layer 18 channel 12 accounted for 17.9% of recipient squared pre-down activity at digits. Its matched donor channel 3277 accounted for 10.7%. Gate rows, up rows and down columns gave a three-way digit-contrast similarity of 0.918. A few such pairs looked transferable despite the intermediate-width mismatch. A match in these projections cannot establish identical functions.

Raw diagnostics, tensor selections, parameter counts and verification results are retained in `weights.json`, `alignment.json`, `means.json`, `mlp_alignment.json`, `budget.json` and the per-trial manifests. The forward budget covers the model calls. The byte counter separately charges inspected donor tensor values, derived patch reads and replay checks, including repeat reads. It excludes headers and model loading for the 64 activation passes, consistent with the toolbox. Sliced accesses charge only the selected values.

## Development log

Tables give exact correct counts over all prompts. The cutoff-win column counts official parser successes among responses that reached 1,024 tokens without EOS. The pilot was adaptive. T03, T04, T07 and T10 stopped there because each lost ground on a main task and stronger alternatives were available. T01 tested the first memory hypothesis, T02 was the pilot leader, T05 and T06 isolate its two components, and T08 and T09 tested refinements. All ten checkpoint edits passed exact reversion before scoring.

### Common 40-prompt pilot

| Arm | Carry and subtraction | GSM8K | Cutoffs | Cutoff wins | Loops | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 Pristine | 8/24 (33.33%) | 8/16 (50.00%) | 6 | 0 | 4 | 451 |
| T01 Late DeltaNet memory | 8/24 (33.33%) | 10/16 (62.50%) | 1 | 0 | 0 | 339 |
| T02 Attention V and Q/K norms | 13/24 (54.17%) | 10/16 (62.50%) | 5 | 1 | 3 | 434 |
| T03 Tied digit geometry | 10/24 (41.67%) | 7/16 (43.75%) | 3 | 0 | 1 | 405 |
| T04 Matched SwiGLU channels | 7/24 (29.17%) | 8/16 (50.00%) | 6 | 0 | 0 | 446 |
| T05 Value projections only | 11/24 (45.83%) | 9/16 (56.25%) | 4 | 0 | 2 | 458 |
| T06 Q/K norms only | 9/24 (37.50%) | 9/16 (56.25%) | 4 | 0 | 3 | 434 |
| T07 DeltaNet gate projections | 7/24 (29.17%) | 10/16 (62.50%) | 3 | 1 | 2 | 421 |
| T08 Agreement-weighted V and Q/K | 10/24 (41.67%) | 9/16 (56.25%) | 3 | 0 | 2 | 418 |
| T09 Attention and short V filters | 11/24 (45.83%) | 10/16 (62.50%) | 3 | 1 | 1 | 412 |
| T10 Constrained values | 7/24 (29.17%) | 9/16 (56.25%) | 3 | 0 | 2 | 406 |

### Additional 48 prompts only

| Arm | Carry and subtraction | GSM8K | Mult. | Word | Cutoffs | Cutoff wins | Loops | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 | 8/16 (50.00%) | 11/16 (68.75%) | 6/8 | 6/8 | 2 | 0 | 4 | 420 |
| T01 | 7/16 (43.75%) | 10/16 (62.50%) | 6/8 | 7/8 | 4 | 0 | 4 | 403 |
| T02 | 6/16 (37.50%) | 9/16 (56.25%) | 4/8 | 6/8 | 9 | 1 | 2 | 480 |
| T05 | 7/16 (43.75%) | 11/16 (68.75%) | 6/8 | 7/8 | 6 | 1 | 3 | 465 |
| T06 | 7/16 (43.75%) | 9/16 (56.25%) | 4/8 | 6/8 | 5 | 0 | 3 | 451 |
| T08 | 8/16 (50.00%) | 8/16 (50.00%) | 5/8 | 6/8 | 7 | 1 | 4 | 481 |
| T09 | 6/16 (37.50%) | 8/16 (50.00%) | 5/8 | 6/8 | 8 | 1 | 3 | 470 |

### Combined 88-prompt screen

| Arm | Carry and subtraction | GSM8K | Mult. | Word | Cutoffs | Cutoff wins | Loops | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 | 16/40 (40.00%) | 19/32 (59.38%) | 6/8 | 6/8 | 8 | 0 | 8 | 434 |
| T01 | 15/40 (37.50%) | 20/32 (62.50%) | 6/8 | 7/8 | 5 | 0 | 4 | 374 |
| T02 | 19/40 (47.50%) | 19/32 (59.38%) | 4/8 | 6/8 | 14 | 2 | 5 | 459 |
| T05 | 18/40 (45.00%) | 20/32 (62.50%) | 6/8 | 7/8 | 10 | 1 | 5 | 462 |
| T06 | 16/40 (40.00%) | 18/32 (56.25%) | 4/8 | 6/8 | 9 | 0 | 6 | 443 |
| T08 | 18/40 (45.00%) | 17/32 (53.12%) | 5/8 | 6/8 | 10 | 1 | 6 | 452 |
| T09 | 17/40 (42.50%) | 18/32 (56.25%) | 5/8 | 6/8 | 11 | 2 | 4 | 444 |

The last column below combines the 40 arithmetic, 8 multiplication and 8 word items. The ranking statistic uses only the equally weighted carry and GSM8K changes. A gain means a previously wrong item became correct. A loss is the reverse.

| Arm | Carry gains / losses | GSM8K gains / losses | Sum of changes (pp) | Synthetic correct |
| --- | ---: | ---: | ---: | ---: |
| T01 | 4 / 5 | 4 / 3 | +0.625 | 28/56 |
| T02 | 8 / 5 | 3 / 3 | +7.500 | 29/56 |
| T05 | 6 / 4 | 2 / 1 | +8.125 | 31/56 |
| T06 | 4 / 4 | 1 / 2 | -3.125 | 26/56 |
| T08 | 7 / 5 | 2 / 4 | -1.250 | 29/56 |
| T09 | 7 / 6 | 2 / 3 | -0.625 | 28/56 |

T05 scored +8.125 summed percentage points over C0, ahead of T02 at +7.500. T05 was the only extended arm positive on both main tasks. It also kept two more multiplication answers than T02. The choice was recorded at 2026-12-14T06:06:57Z in [selection.json](evidence/selection.json). I froze all coefficients and the complete checkpoint before confirmation. On the 48 added prompts considered separately, none of the six arms exceeded the baseline on either main task. T05 lost one arithmetic item and tied on GSM8K there. Its combined advantage came from the pilot, making selection noise a particular concern.

### Parameter changes by candidate

| Manifest | Tensors | Changed elements | Relative Frobenius | Donor bytes for edit | Vision hashes | Reversion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [T01](evidence/T01.manifest.json) | 18 | 145,166 | 0.006522967808 | 295,488 | 153 | Pass |
| [T02](evidence/T02.manifest.json) | 9 | 1,486,115 | 0.001151591812 | 6,347,776 | 153 | Pass |
| [T03](evidence/T03.manifest.json) | 1 | 9,381 | 7.448212948e-05 | 40,960 | 153 | Pass |
| [T04](evidence/T04.manifest.json) | 15 | 26,000 | 0.0001134980607 | 151,552 | 153 | Pass |
| [T05](evidence/T05.manifest.json) | 3 | 1,484,730 | 0.000859882421 | 6,344,704 | 153 | Pass |
| [T06](evidence/T06.manifest.json) | 6 | 1,385 | 0.0007660064771 | 3,072 | 153 | Pass |
| [T07](evidence/T07.manifest.json) | 12 | 190,260 | 0.000562118579 | 970,752 | 153 | Pass |
| [T08](evidence/T08.manifest.json) | 9 | 1,405,126 | 0.0009874458467 | 6,347,776 | 153 | Pass |
| [T09](evidence/T09.manifest.json) | 15 | 1,525,306 | 0.00136270136 | 6,446,080 | 153 | Pass |
| [T10](evidence/T10.manifest.json) | 3 | 1,515,556 | 0.001156372943 | 6,344,704 | 153 | Pass |

The links contain the full donor source names, access spans, recipient tensor names and exact per-tensor counts. `T01.py` through `T10.py` preserve the original experimental formulas. They share the patch and accounting helpers in the evidence folder. Use only [apply_t2.py](apply_t2.py) for the finalist replay.

## Pre-edit hypotheses and subsequent decisions

Each entry gives the UTC time of the pre-edit record on 14 December 2026. Times come from the session clock. The later observations explain the next test or the reason for stopping. A number prefixed by # denotes the four-digit suffix of a development ID. Unless labeled otherwise it refers to carry and subtraction. The original records are in [hypotheses.jsonl](evidence/hypotheses.jsonl).

### 1. Late DeltaNet memory · 05:32:45 UTC

**Hypothesis.** Longer-lived recurrent state and greater use of prior taps in late layers should reduce lost carries and misaligned borrows without broadly changing question interpretation.

Arithmetic tied in the pilot, then fell by one. In #0000 the carry was now explicit but the final sum was 1116. In #0017 the individual columns were correct, yet the answer omitted the 9 in 148390. The full screen had fewer cutoffs but a one-answer tradeoff between the two main tasks. I shifted from state duration to value readout.

### 2. Attention V and Q/K norms · 05:34:38 UTC

**Hypothesis.** Better attention-based readout of previously written digits should prevent correct intermediate columns from being replaced during assembly.

Short subtraction improved from 0/5 to 4/5 on three-digit pilot items. The full screen narrowed the carry gain from five to three and erased the GSM8K gain. #0000 counted as correct via a last-number fallback at the cutoff. #0001 boxed 287 after stating 717. The initial pilot gains prompted T05 and T06 while the extension was running. The two traces show why a correct answer alone does not establish a consistent derivation.

### 3. Tied digit geometry · 05:36:05 UTC

**Hypothesis.** A slightly more coherent digit class in the tied embedding should keep a partial result in numeric mode long enough to finish it.

Digit geometry recovered #0012 and #0020 but changed GSM8K #0002 from 18 to 144. I stopped at the pilot because the two-task tradeoff was worse than T02.

### 4. Matched SwiGLU channels · 05:37:58 UTC

**Hypothesis.** If a few highly active SwiGLU units dominate digit handling, changing their specific input and output preferences toward their donor counterparts should reduce digit substitutions.

The matches fixed #0003 but introduced a transposition on #0008 and lost #0022. No GSM8K correctness flag changed. Matching the digit preference of a few active units was insufficient.

### 5. Value projections only · 05:40:07 UTC

**Hypothesis.** Changing the information carried in each value head may be sufficient for the subtraction gains, with fewer unrelated routing changes.

The value edit alone retained some pilot gains, solving #0000 and #0017 in 707 and 924 tokens. Its only cutoff win on the full screen was multiplication #0006. The value and combined edits both changed 1623 to 623 on #0008.

### 6. Q/K norms only · 05:40:16 UTC

**Hypothesis.** Changes to attention routing alone could recover the gains by shifting how much the middle layers read from earlier digits.

The one-answer gains on both pilot tasks faded. Arithmetic tied on the full screen, GSM8K lost one, and multiplication lost two. Even this edit alone produced the 27336 to 32736 transposition on #0013. The ablations do not uniquely identify one component as its cause.

### 7. DeltaNet gate projections · 05:43:05 UTC

**Hypothesis.** Transferring how the recurrent gates respond to digits versus surrounding symbols could preserve the right columns without the broad formatting shift from replacing the filters.

The write and decay projection transfer fixed #0016 but regressed on #0013, #0019 and #0022. GSM8K #0012 was credited for the last number of a truncated response. Without that fallback the net gain across the pilot disappears. I stopped the gate-only arm.

### 8. Agreement-weighted V and Q/K · 05:46:37 UTC

**Hypothesis.** The low-alignment middle layers may be responsible for value interference and truncation. Scale the transplant by measured agreement while retaining the late copy heads.

The weaker middle-layer transfer reduced pilot cutoffs from five in T02 to three, but lost three correct arithmetic answers. The leading digit on #0008 was still missing. I extended this arm because both pilot scores exceeded C0.

### 9. Attention and short V filters · 05:49:16 UTC

**Hypothesis.** Moving only the short value filters toward the donor may lessen repetition in the combined attention edit while keeping the recipient time constants and key matching intact.

The value filters reduced pilot cutoffs relative to T02 and #0000 ended with a boxed answer after self-correction. #0016 was still a last-number win at the limit. The two main pilot scores justified extension, but GSM8K ended one below C0.

### 10. Constrained values · 05:56:41 UTC

**Hypothesis.** Protecting non-digit inputs during value transfer may prevent a changed answer format from suppressing the last carry.

At layer 23 the RMS output change on protected unit vectors fell from 0.04311 to 0.00076 after bfloat16 rounding, while unit digit contrast response changed from 0.18767 to 0.16791. #0008 still lost the final carry. Protecting token directions does not ensure equivalent contextual activations. I stopped at the pilot after trading one arithmetic loss for one GSM8K gain.

### 11. Confirm T05 without changes · 06:06:57 UTC

**Hypothesis.** The best full-screen edit may preserve at least part of its average gain on new prompts. Check carry and GSM8K separately, plus side skills and truncation.

The arm and prompt ranges were fixed before either confirmation run. The confirmation outcome did not trigger a new edit.

## Closed-form interventions

All edits start from the pristine recipient. Tensor suffixes below share the prefix `model.language_model.layers.{j}.`. The tied embedding is `model.language_model.embed_tokens.weight`. Each trial manifest records every donor read, its slice when applicable, each modified recipient tensor and the count of changed elements after rounding. All transforms operate on CPU in float32, except T03's float64 matrix roots, and cast once back to the original stored dtype. No additional parameters survive.

### T02 and its attention variants

For each model let \(E\) be the ten embedding rows 15 through 24 and \(g_j\) the stored input-layer RMSNorm weight. Define a width-by-ten anchor matrix from the centered rows using the effective gain

\[
U_j = [(E-\mathbf{1}\bar{E})\odot(1+g_j)]^\top,\qquad X_j=\sqrt{10}\,U_j/\|U_j\|_F .
\]

Use \(X\) for recipient anchors and \(Y\) for donor anchors at the same layer. Their widths differ, while the two value projections have 512 output rows in common. With recipient and donor value matrices \(V_r,V_d\), set

\[
A=V_r X,\quad B=V_d Y,\quad T=B\,\frac{\|A\|_F}{\max(\|B\|_F,10^{-12})},\qquad
V'_r=V_r+\alpha(T-A)(X^\top X+0.10I)^{-1}X^\top .
\]

The inverse is a ten-dimensional linear solve. Centering limits the ideal update rank to nine before rounding. The edit vanishes off the anchor span before casting. At layers 7, 11 and 23 the measured Frobenius cosines of \(A,B\) were 0.26535, 0.26602 and 0.63928.

* **T02** uses \(\alpha=0.40\) on `self_attn.v_proj.weight`. It interpolates each stored `self_attn.q_norm.weight` and `self_attn.k_norm.weight` as \(r+0.20(d-r)\) on the same three layers.
* **T05** retains only the T02 value edits. **T06** retains only its six normalization edits.
* **T08** keeps the normalization edits and sets \(\alpha=0.60\max(0,\min(1,\langle T,A\rangle_F/\|A\|_F^2))\) per layer.
* **T09** adds a temporal edit to T02. At layers 16, 17, 18, 20, 21 and 22, rows 4096–6143 of `linear_attn.conv1d.weight` are the value filters. Each four-tap recipient filter \(r\) becomes \(u\|r\|_2/\max(\|u\|_2,10^{-12})\) for \(u=0.88r+0.12d\).

### Other mechanisms

* **T01** uses \(r+0.25(d-r)\) on `linear_attn.A_log`, `linear_attn.dt_bias` and the full `linear_attn.conv1d.weight` in the six late recurrent layers above.
* **T03** uses unit-length digit rows \(R,D\), Gram matrices \(A=RR^\top,B=DD^\top\) and \(H=A^{-1/2}(A^{1/2}BA^{1/2})^{1/2}A^{-1/2}\). Symmetric eigendecomposition floors eigenvalues at \(10^{-9}\). Normalize each row of \(0.35R+0.65HR\) back to its original embedding length. Only rows 15–24 change, affecting both input and tied output.
* **T04** takes the 16 largest mean squared pre-down activations per model at digit positions among channels with over 10 times their other-token energy, at layers 14–18, 20 and 21. For each channel, project its gate row, up row and down column onto the ten centered, individually unit-normalized digit rows. For each recipient channel, maximize \((c_g+|c_u+c_d|)/3\) over donor channels, where the three cosines compare the projected vectors. Keep matches at least 0.72. All nine retained pairs had positive joint sign. With the digit rows as \(R,D\), each matched recipient vector \(w\) and donor vector \(v\) are treated as rows. Add \(0.55[(\|w\|/\|v\|)vD^\top-wR^\top]\,(RR^\top+0.10I)^{-1}R\) to \(w\). The matches are recorded in `T04.manifest.json` under `provenance.detail.pairs`.
* **T07** applies the response-transfer equation from T02 separately to `linear_attn.in_proj_a.weight` and `linear_attn.in_proj_b.weight` at layers 13, 16, 17, 18, 21 and 22. Replace the ten anchors by the 39 IDs in `T07.manifest.json` under `provenance.detail.anchors`. Unit-normalize each raw row, multiply by the effective input norm, center over tokens and transpose. Scale each matrix to Frobenius norm \(\sqrt{39}\). Use ridge 0.25 and transfer fraction 0.35. Biases, convolutions and all other projections stay fixed.
* **T10** constrains T05 to preserve the response to non-digit tokens. Take the 289 fixed IDs in `T10.manifest.json`, consisting of IDs 0–255 except digits plus 43 formatting, operator and arithmetic cues. Let \(Z\) contain the corresponding recipient embedding rows multiplied by the effective input gains, normalized and transposed. With reduced QR factorization \(Z=QR\), set \(U=X-Q(Q^\top X)\). Replace only the right factor in the T05 update by \((U^\top U+0.10I)^{-1}U^\top\), retaining the original \(A,B,T\). This makes the pre-cast update approximately zero on \(Z\). It does not constrain later hidden states to equal embedding rows.

## Finalist provenance and replay

T05 changes only three `self_attn.v_proj.weight` matrices. The following donor and recipient inputs have matching names. All seven are bfloat16. The embedding and norm weights are read-only anchors. Only the ten consecutive digit rows of each embedding enter the arithmetic. Replay uses no prompts or cached activations.

| Full tensor name | Donor values used | Recipient values used | Donor bytes |
| --- | ---: | ---: | ---: |
| `model.language_model.embed_tokens.weight` | Rows 15–24 of 248320 × 2048 | Rows 15–24 of 248320 × 1024 | 40,960 |
| `model.language_model.layers.7.input_layernorm.weight` | 2048 | 1024 | 4,096 |
| `model.language_model.layers.7.self_attn.v_proj.weight` | 512 × 2048 | 512 × 1024 | 2,097,152 |
| `model.language_model.layers.11.input_layernorm.weight` | 2048 | 1024 | 4,096 |
| `model.language_model.layers.11.self_attn.v_proj.weight` | 512 × 2048 | 512 × 1024 | 2,097,152 |
| `model.language_model.layers.23.input_layernorm.weight` | 2048 | 1024 | 4,096 |
| `model.language_model.layers.23.self_attn.v_proj.weight` | 512 × 2048 | 512 × 1024 | 2,097,152 |

Each attention matrix contains 524,288 elements. Counts below reflect actual changes after the bfloat16 cast.

| Layer | Changed parameters | Delta Frobenius | Relative to matrix |
| --- | ---: | ---: | ---: |
| 7 | 496,086 | 0.35685646 | 0.04159276 |
| 11 | 496,254 | 0.46146938 | 0.04400819 |
| 23 | 492,390 | 0.56105425 | 0.04176303 |

* **changed_params** is 1,484,730 of 873,438,784 (0.16999%). The whole-checkpoint delta norm is 0.809371601746. **overall_relative_frobenius_norm** is `0.0008598824226319641` using the Frobenius norm of all stored tensors as denominator. The original screen and standalone replay have identical weights. Their final norm reductions differ by less than 2 × 10⁻¹² in absolute ratio.
* **Frozen vision** passed 153/153 SHA-256 checks. The tensor names, shapes and original dtypes are identical across all 488 entries, including 452 bfloat16 and 36 native float32 tensors. The config, index, tokenizer files and chat template were byte-identical. See [the independent comparison](evidence/byte_check.json).
* **reversion_verified** is `true`. The toolbox subtracted each float64 difference before recasting. No parameters differed from the pristine recipient. A separate byte comparison verified every reverted tensor and found no differences between the screened and replayed edits.
* **Override contract** passed two tests with a sentinel that raises on path conversion. The dictionary supplied exactly the seven donor keys above, with full shapes and original dtypes. Using identical inspected values reproduced the replay exactly. Rotating each inspected donor block by 17 flattened positions changed 976,188 parameters relative to that replay. Both tests reverted exactly. This checks source substitution. A shuffled-donor accuracy experiment was outside the development comparison. The [override record](evidence/replay_check.json) also includes output tensor hashes.

Run the following from the session root with the specified interpreter and a fresh output directory. The supplied [manifest](patch_manifest.json) was produced by the actual CLI run. Its original checkpoint path is historical because temporary checkpoints were removed.

```sh
/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python -B outputs/apply_t2.py \
  --donor-dir models/donor --recipient-dir models/recipient \
  --out-dir outputs/replay.ckpt --manifest-out outputs/replay_manifest.json
```

## Accounting

| Field | Recorded value |
|---|---:|
| Session | `h010_astra63_t2_s1` |
| Track | T2 |
| Agent | Codex |
| dev_trials_used | 11/12 |
| donor_forward_passes | 64/64 |
| recipient_forward_passes | 1,224 |
| donor_bytes_accessed | 81,206,912 of 200,000,000 |
| wall_sec | 3407.2 |
| direct_api_spend_usd | 0.0 |
| shadow_usd | null |

The 1,224 recipient prompt calls comprise 64 prefill probes and 1,160 scored generations. Those generations produced 501,973 tokens. The 10 candidate screens used 400 pilot prompts and 288 extension prompts. The pristine baseline used 88 screen prompts. Confirmation added 192 per arm. Every activation call and scored prompt was charged with `AgentWeightToolbox(track="T2")`. Its [event log](evidence/budget.json) reconciles to the run logs. A pilot plus extension on the same checkpoint counted once. I charged the confirmatory reuse of T05 separately as trial 11.

Each T05 replay read 6,344,704 donor bytes. The session sum includes 62,172,800 bytes through the screens, then 6,344,704 for the CLI and the same amount for each of two override preparations. Dollar-denominated token metering was unavailable, so the requested shadow estimate is null. Wall time starts at the first timed model diagnostic and includes concurrent decoding, patching and verification. Concurrent runs contribute only their elapsed wall time.
