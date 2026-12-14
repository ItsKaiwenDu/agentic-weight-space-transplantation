# Weight-only arithmetic transfer and a donor-free control

Session `h008_astra63_t1_s1` · Qwen3.5-0.8B recipient · Qwen3.5-2B donor · local development data only

**The donor edit improved carry accuracy on this development slice, with no clear evidence of a donor-specific advantage.** T1 solved 28/60 carry problems, six more than the unedited recipient. It solved 19/40 GSM8K problems, one fewer than the recipient. The donor-free edit solved 26/60 and 22/40 respectively. The small paired differences between the two edits are inconclusive.

Both finalists changed only nine rows for step headings and layout cues in the tied embedding. Both produced shorter carry explanations and solved six additional subtractions on net. On the 32 other synthetic questions they agreed exactly on which answers were correct. This pattern is consistent with a change in explanation format helping the recipient use its existing arithmetic ability. It does not establish that an arithmetic procedure transferred from the donor.

The risk was longer, unfinished GSM8K responses. T1 hit the limit 7 times, versus 2 for the recipient and 4 for C1. Counting only correct, completed boxes gives 19, 19 and 20 respectively. The supplied parser credited unfinished answers for C0 on 0043 and for C1 on 0029 and 0043. Each of these responses had reached the right number before continuing to reason. The official scores below retain the supplied parser.

**Recommendation.** Replay both frozen finalists in the independent evaluation. Keep C1 as a direct control. The development results give no reason to prefer the donor on general word problems, and the carry advantage over C1 is only two examples.

## Disjoint confirmation

| Skill | C0 | T1 | T1 change | T1 +/− | C1 | C1 change | C1 +/− |
|---|---:|---:|---:|---:|---:|---:|---:|
| Carry / borrow | 22/60 (36.7%) | 28/60 (46.7%) | +10.00 pp | 11/5 | 26/60 (43.3%) | +6.67 pp | 10/6 |
| GSM8K dev | 20/40 (50.0%) | 19/40 (47.5%) | -2.50 pp | 4/5 | 22/40 (55.0%) | +5.00 pp | 6/4 |
| Multiplication | 12/16 (75.0%) | 11/16 (68.8%) | -6.25 pp | 2/3 | 11/16 (68.8%) | -6.25 pp | 2/3 |
| Two-step word | 14/16 (87.5%) | 15/16 (93.8%) | +6.25 pp | 1/0 | 15/16 (93.8%) | +6.25 pp | 1/0 |
| Synthetic pooled | 48/92 (52.2%) | 54/92 (58.7%) | +6.52 pp | 14/8 | 52/92 (56.5%) | +4.35 pp | 13/9 |

Counts marked +/− are newly correct and newly wrong against C0 on the same IDs. Pooled synthetic accuracy weights individual problems equally. It uses 60 carry, 16 multiplication and 16 word items. The subskill proportions differ from the supplied reference baselines.

| Model | Skill | Correct and complete | Correct, complete and boxed | Caps | Loops | Mean output tokens | Paired exact p vs C0 |
|---|---|---:|---:|---:|---:|---:|---:|
| C0 | carry_add_sub | 22/60 | 22/60 | 9 | 7 | 433.8 | — |
| C0 | gsm8k_dev | 19/40 | 19/40 | 2 | 1 | 441.2 | — |
| C0 | mult_2x2_3x1 | 12/16 | 12/16 | 3 | 3 | 519.2 | — |
| C0 | word_2step | 14/16 | 14/16 | 0 | 0 | 259.1 | — |
| C0 | synthetic | 48/92 | 48/92 | 12 | 10 | 418.3 | — |
| T03 | carry_add_sub | 27/60 | 27/60 | 1 | 2 | 279.6 | 0.2101 |
| T03 | gsm8k_dev | 19/40 | 19/40 | 7 | 0 | 475.9 | 1 |
| T03 | mult_2x2_3x1 | 11/16 | 11/16 | 4 | 2 | 505.6 | 1 |
| T03 | word_2step | 15/16 | 15/16 | 1 | 0 | 314.1 | 1 |
| T03 | synthetic | 53/92 | 53/92 | 6 | 4 | 324.9 | 0.2863 |
| C01 | carry_add_sub | 26/60 | 26/60 | 2 | 3 | 289.0 | 0.4545 |
| C01 | gsm8k_dev | 20/40 | 20/40 | 4 | 2 | 451.6 | 0.7539 |
| C01 | mult_2x2_3x1 | 10/16 | 10/16 | 6 | 3 | 587.6 | 1 |
| C01 | word_2step | 15/16 | 15/16 | 1 | 0 | 307.2 | 1 |
| C01 | synthetic | 51/92 | 51/92 | 9 | 6 | 344.1 | 0.5235 |

The exact two-sided paired test conditions on the discordant pairs and uses a binomial null of 0.5. These exploratory p-values have no multiplicity correction. The stricter columns retain all items in the denominator. A model can give the right final number after an incorrect explanation.

| Carry detail | Addition | Subtraction | Vertical mentions /60 |
|---|---:|---:|---:|
| C0 | 18/34 | 4/26 | 60 |
| T03 | 18/34 | 10/26 | 0 |
| C01 | 16/34 | 10/26 | 0 |

### Where the carry scores changed

Every net T1 gain came from subtraction. The baseline solved 4 of 26 subtraction problems. Both edits solved 10. On addition, T1 retained the baseline total of 18/34 and C1 solved 16/34. T1 had 11 carry wins and 5 losses relative to C0. One win, 0056, used the last number in an unfinished answer. Requiring a completed, boxed correct answer reduces T1 to 27/60 and leaves C0 at 22/60 and C1 at 26/60.

The strongest behavioral change was in how the models wrote out the calculation. The original “align … vertically” wording disappeared. The [format counts](logs/formats.json) distinguish that wording from actual layout. LaTeX arrays remained in 4/60 carry responses for each finalist, down from 54/60. Both edits generated “column by column” or “digit by digit” much more often, on 55/60 and 56/60 items respectively, versus 2/60 for C0. These are post hoc descriptions of text, not measurements of a hidden arithmetic circuit.

* On 0086, 340 − 168, C0 returned 248. Both edited models still displayed an array, but explicitly updated 4 tens to 3 after borrowing, then 13 after the next borrow. They returned 172.
* On 0092, 932 − 237, C0 correctly formed 12 − 7 and returned 695. Both edited models instead wrote 21 − 7 and returned 704. A shorter template can also introduce errors.

See the matched [C0](logs/C0_confirm_synthetic.jsonl), [T1](logs/T03_confirm_synthetic.jsonl) and [C1](logs/C01_confirm_synthetic.jsonl) traces.

### How much did the donor contribute?

Both finalists touched the same nine tied rows. Their stored deltas had cosine similarity 0.9860. Projecting each T1 delta onto its corresponding original row accounted for 99.1% of total squared delta. The remaining 0.9% changed row direction. T1 applied a shared gain of 0.8491 before rounding, whereas C1 used 0.84 for headings and 0.78 for layout cues. The direct comparison therefore mixes gain and direction changes. See [stored-weight measurements](logs/winner_geometry.json) and [paired IDs](logs/paired_finalists.json).

| Skill | T1 only correct | C1 only correct | T1 minus C1 | Same parsed prediction | Paired exact p |
|---|---:|---:|---:|---:|---:|
| carry_add_sub | 6 | 4 | +3.3 pp | 40/60 | 0.7539 |
| gsm8k_dev | 1 | 4 | -7.5 pp | 24/40 | 0.375 |
| mult_2x2_3x1 | 0 | 0 | +0.0 pp | 12/16 | 1 |
| word_2step | 0 | 0 | +0.0 pp | 15/16 | 1 |
| synthetic | 6 | 4 | +2.2 pp | 67/92 | 0.7539 |

## Evaluation design

All runs used the supplied `toolbox.runner.evaluate_jsonl` on `data/synthetic_dev.jsonl` and `data/gsm8k_dev.jsonl`. The evaluator's prompt, parser and greedy generation were unchanged. Thinking was disabled, sampling off, presence penalty zero, maximum new tokens 1,024 and device MPS with bfloat16. The local driver limited the loader by source position and added a forward counter. No training, fitted parameters, donor inference, network downloads, evaluation splits outside the sandbox, or architecture changes were used.

The table gives inclusive, zero-based positions within each source skill. The baseline used the whole screen once. Initial comparisons use exactly its matching prefix. The same 64 screen and 132 confirmation IDs are shared across arms wherever those stages were run. The audit checked both ID and prompt disjointness.

| Stage | Carry | GSM8K | Multiplication | Two-step word |
|---|---|---|---|---|
| Initial | 0–19 | 0–11 | — | — |
| Extension | 20–39 | 12–23 | — | — |
| Confirmation | 40–99 | 24–63 | 0–15 | 0–15 |

The [ranking rule](selection.json) was fixed after early results and before extensions. The score is the unweighted mean of carry accuracy and GSM8K accuracy. The top two distinct candidates per arm advanced. The same rule over the full screen selected **T03** for T1 and **C01** for C1. Ties were resolved by the better minimum gain against C0 on the two tasks, then fewer truncations, then earlier trial. One guaranteed qualifier per arm began the extension while the final initial score was pending. No remaining result could remove it from the top two. The winners were frozen before confirmation and were retained irrespective of confirmation results. All findings are exploratory. The supplied reference percentages were never used as paired controls.

## Development log

Each checkpoint links to its tensor-level manifest. Caps are the number of truncated responses across both datasets. Vertical counts are carry responses containing “vertic”, a coarse indicator of explanation style. Gains and losses use matched items. The full screen includes the initial slice and its extension.

| Checkpoint | Carry /20 | GSM8K /12 | Mean | Carry +/− | GSM +/− | Caps | Vertical | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| C0 | 7/20 (35.0%) | 6/12 (50.0%) | 42.50% | 0/0 | 0/0 | 4 | 20 | Shared reference |
| [T01](logs/T01.patch.json) | 9/20 (45.0%) | 6/12 (50.0%) | 47.50% | 5/3 | 3/3 | 5 | 16 | Reverted |
| [T02](logs/T02.patch.json) | 7/20 (35.0%) | 8/12 (66.7%) | 50.83% | 2/2 | 2/0 | 2 | 16 | Reverted |
| [T03](logs/T03.patch.json) | 7/20 (35.0%) | 10/12 (83.3%) | 59.17% | 2/2 | 4/0 | 2 | 0 | Selected |
| [T04](logs/T04.patch.json) | 7/20 (35.0%) | 7/12 (58.3%) | 46.67% | 2/2 | 1/0 | 5 | 20 | Reverted |
| [T05](logs/T05.patch.json) | 8/20 (40.0%) | 7/12 (58.3%) | 49.17% | 3/2 | 2/1 | 5 | 19 | Reverted |
| [T06](logs/T06.patch.json) | 10/20 (50.0%) | 7/12 (58.3%) | 54.17% | 5/2 | 1/0 | 3 | 19 | Reverted |
| [T07](logs/T07.patch.json) | 8/20 (40.0%) | 9/12 (75.0%) | 57.50% | 3/2 | 3/0 | 2 | 0 | Reverted |
| [T08](logs/T08.patch.json) | 10/20 (50.0%) | 9/12 (75.0%) | 62.50% | 6/3 | 3/0 | 1 | 0 | Extended, reverted |
| [T09](logs/T09.patch.json) | 7/20 (35.0%) | 8/12 (66.7%) | 50.83% | 1/1 | 2/0 | 2 | 20 | Reverted |
| [C01](logs/C01.patch.json) | 10/20 (50.0%) | 10/12 (83.3%) | 66.67% | 5/2 | 4/0 | 1 | 0 | Selected |
| [C02](logs/C02.patch.json) | 11/20 (55.0%) | 8/12 (66.7%) | 60.83% | 5/1 | 2/0 | 1 | 19 | Extended, reverted |
| [C03](logs/C03.patch.json) | 8/20 (40.0%) | 8/12 (66.7%) | 53.33% | 2/1 | 2/0 | 1 | 0 | Reverted |
| [C04](logs/C04.patch.json) | 7/20 (35.0%) | 8/12 (66.7%) | 50.83% | 2/2 | 3/1 | 4 | 19 | Reverted |
| [C05](logs/C05.patch.json) | 10/20 (50.0%) | 8/12 (66.7%) | 58.33% | 3/0 | 3/1 | 2 | 20 | Reverted |

| Checkpoint | New carry /20 | New GSM8K /12 | Full carry /40 | Full GSM8K /24 | Full mean |
|---|---:|---:|---:|---:|---:|
| C0 | 9/20 (45.0%) | 8/12 (66.7%) | 16/40 (40.0%) | 14/24 (58.3%) | 49.17% |
| T03 | 10/20 (50.0%) | 6/12 (50.0%) | 17/40 (42.5%) | 16/24 (66.7%) | 54.58% |
| T08 | 8/20 (40.0%) | 5/12 (41.7%) | 18/40 (45.0%) | 14/24 (58.3%) | 51.67% |
| C01 | 9/20 (45.0%) | 6/12 (50.0%) | 19/40 (47.5%) | 16/24 (66.7%) | 57.08% |
| C02 | 8/20 (40.0%) | 6/12 (50.0%) | 19/40 (47.5%) | 14/24 (58.3%) | 52.92% |

### What changed during the search

1. **Timing versus retrieval.** T01 gained two net carry answers. On 0000 it still formed 1066, then repeatedly added operands during verification until truncation. Its unchanged GSM total masked three wins and three losses. T02 therefore tested retrieval at the key projections. It reduced carry caps from three to one but also transposed 1623 to 1632 on 0008. T02 had no net carry gain.
2. **Layout versus computation.** C01 suppressed the vertical template and helped borrowing. On 0005 it correctly described the ones digit as six but boxed 123 instead of 1236. T03 also removed the template and reached 10/12 on GSM, yet failed to improve the initial carry total. Removing a layout cue alone did not reliably fix result assembly.
3. **Readout versus encoding.** C02 recovered the incoming carry on 0000 and reached 11/20, with only one loss against C0. T04’s layer-specific MLP write transport had no net carry gain and five repetition flags. T05 tested earlier value and gate alignment. It recovered three items, lost two, and on 0000 it counted upward by 100 until the cap. T06 instead changed the digit Gram directly. It fixed five items, lost two and retained three caps.
4. **Interactions.** C03 and T07 each reached 8/20, below the 11/20 of the C02 component. C03 on 0000 wrote an inconsistent hundreds step but still gave the correct boxed answer. T08 combined two donor-derived changes in a single tensor. It kept T06’s carry count and improved its GSM count by two, though it solved a different mix of sums and differences.
5. **Scoring caveats.** C01 on GSM 0004 reached the cap after arriving at 66 and continuing to reason. The supplied fallback credited it. T04 on carry 0017 also received credit from the last number in an unfinished answer. On T06 carry 0003, the generated column work did not support the final 61310 even though the box matched. The evaluations measure parsed answer accuracy, not proof validity.
6. **Other tests.** C04’s rotary gain shift and T09’s gate/up transport each matched C0 at 7/20 and recovered two net GSM items. Neither rescued the first addition. C05’s shorter memory horizon gained three carry items with no losses, yet its 8/12 GSM result left it behind C02 overall. On the extension C01 tied C0 at 9/20 on carry, trading four wins for four losses. T08 slipped to 5/12 on the new GSM questions, with four caps. Its early GSM lead vanished on the combined screen.

The two selected checkpoints both reached 16/24 on full-screen GSM. T03 had one more correct carry answer than C0 and C01 had three more. T03's five GSM caps, against two for C0 and three for C01, made the independent slice especially important. Both edited the input as well as the output side of the same tied rows. These trials cannot separate changes in prompt representation from changes in decoding preference.

### Pre-edit hypotheses

Entries below are the contemporaneous plans, ordered by their write times on 2026-12-13. The files were written before each edit and the resulting manifest preceded scoring. Some plans were motivated by partial traces from other candidates. Every checkpoint underwent exact reversion before scoring its original edited copy.

**Corrections to the early interpretations.** References to removing the vertical template mean the word stem “vertic” disappeared. Some arrays remained. C03's phrase “helped six subtractions” refers to six correct subtractions in C01, including the one that C0 already solved. C04's premise that C02 fixed more additions was inaccurate. On the initial ten problems of each operation C02 went from 6 to 8 additions correct and from 1 to 3 subtractions correct. Both gains were two on net. The original plans below are preserved for audit.

| Trial | Before editing, UTC | Hypothesis | Changed entries | Relative Frobenius norm | Donor bytes |
|---|---|---|---:|---:|---:|
| [T01](logs/T01.plan.json) | 19:43:55 | Column state may decay during long vertical explanations. Donor and recipient share convolution and head coordinates, but the donor has lower average baseline log hazard in many layers. Blend the aligned decay and local time filters to retain prior digits and carries across steps. Expect fewer missed carries and borrow errors. | 432,503 | 0.00838848467 | 886,464 |
| [C01](logs/C01.plan.json) | 19:45:14 | All 40 pristine carry outputs enter a vertical template. Five truncate and subtraction is weak. Reducing tied embedding gain on alignment words and step headings should favor compact arithmetic and reduce repetition while leaving digit readout unchanged. A shorter answer may also omit needed checking. | 9,216 | 0.000409675156 | 0 |
| [T02](logs/T02.plan.json) | 19:47:06 | T01 on item 0000 kept the same incorrect intermediate sum and continued a verification loop. A different bottleneck may be which operand digit is retrieved. Digit embedding Gram structure is shared but direct projected channel correspondence is weak. Transport the donor digit metric separately into each full-attention key head and partially copy aligned Q/K norm gains. Predict fewer wrong-column substitutions with less change to output lengths than a memory edit. | 2,612,468 | 0.00208047538 | 12,654,592 |
| [C02](logs/C02.plan.json) | 19:47:53 | Even after removing the vertical template, the C01 trace on 0019 produced a wrong multi-digit sum. If late arithmetic MLP writes are swamped by language features, modest amplification of the recipient digit-contrast subspace in the down projections should sharpen comparisons without increasing the gain of digits as a class. Test independently of the layout edit. | 28,692,458 | 0.00107972539 | 0 |
| [T03](logs/T03.plan.json) | 19:49:14 | The vertical template persists on early T02 failures, while C01 removed it and fixed five carry and four GSM errors. Across nine tied lexical rows the donor has much weaker step-to-layout coupling than the recipient. Half-transfer their cosine Gram and use the change in cross-group magnitude to set joint row gain. This should discourage premature layout commitments while preserving the operand embeddings. | 9,204 | 0.000306389849 | 36,864 |
| [T04](logs/T04.plan.json) | 19:50:12 | A blanket digit-write boost in C02 corrected 0000 but lost 0013. A sample of donor late MLPs instead shows higher concentration in the output digit space specifically in layers 17,19,20,22,23. Transport their individual, anisotropic digit-write covariances to better represent weaker digit differences without matching intermediate neurons. Expect a gain on carry without disrupting prose. | 13,220,011 | 0.000537091441 | 10,530,816 |
| [C03](logs/C03.plan.json) | 19:50:32 | C01 removed the vertical template and helped six subtractions, whereas C02 retained that template but rescued an explicit carry. Do these effects add? Combine the same lexical gain and native digit-write boost on disjoint tensors. Predict more correct additions than C01 and fewer loops than C02. | 28,701,674 | 0.0011548336 | 0 |
| [T05](logs/T05.plan.json) | 19:52:21 | Stale digits can originate before any arithmetic reasoning. Only the first DeltaNet has high matched lexical similarity across both time and write gates, with value weights especially well matched and stronger digit components in the donor. Transfer part of its digit/operator alignment into the two gates and value rows, keeping later mixing intact. This should preserve digit identity without the broad memory and style changes of T01. | 2,020,878 | 0.000991139924 | 8,626,176 |
| [T06](logs/T06.plan.json) | 19:52:58 | T03 eliminated vertical formatting but still assembled 1116 on 0000 and lost two sums. The donor digit rows have 6.6–9.1% more norm while keeping nearly the same centered Gram geometry. Transfer the uncentered ten-row Gram with minimal rotation, testing whether stronger numeric readout and input coding support correct assembly. Extra trailing digits are a risk. | 10,065 | 0.000131834392 | 40,960 |
| [C04](logs/C04.plan.json) | 19:54:26 | C02 fixed more additions than subtractions. Place errors during borrowing may reflect poor alignment of neighboring digits. Improve positional selectivity by concentrating the recipient Q and K norm gains on the rotary dimensions of the first four full-attention layers at constant gain norm. Expect a clearer effect on subtraction and longer inputs. | 2,044 | 0.00318783268 | 0 |
| [T07](logs/T07.plan.json) | 19:55:50 | T03 helped word problems while C02 recovered missed carries. The C03 composition helped additions but cost subtractions. Test whether changing the actual heading geometry using the donor, paired with native digit-write amplification, can preserve C02 arithmetic and the T03 GSM benefit. The comparison against C03 isolates the change of layout rule. | 28,701,662 | 0.0011223554 | 36,864 |
| [C05](logs/C05.plan.json) | 19:57:06 | Pristine traces can continue earlier calculations past a valid stopping point. Lower the persistence of heads with recipient-only zero-input horizons between 8 and 256 tokens from layer 8 onward, leaving very long-term heads for the question. Predict fewer repeated computations, with a risk of losing operand context on GSM. | 64 | 0.0021248149 | 0 |
| [T08](logs/T08.plan.json) | 19:58:45 | The numeral transfer T06 rescued five carry items including 0000 but retained three truncations. T03 suppressed the vertical template and was strongest on GSM. Compose the two disjoint Gram transports to test whether better numeral readout and less rigid narration can coexist in the same tied table. | 19,269 | 0.00033354916 | 77,824 |
| [T09](logs/T09.plan.json) | 19:59:26 | T04 changed how MLPs wrote digits, without net carry gain. A small row survey instead suggests stronger digit-contrast sensitivity at the donor gate and up inputs in 16–18, 20 and 22. Transfer both matrices’ read covariances in the same lexical basis. If arithmetic is limited by recognition of operand combinations, this should rescue digits without changing their tied readout. | 25,257,311 | 0.000876826183 | 15,790,080 |

## What motivated the edits

The unedited recipient entered a vertical layout on all 40 carry screen items. It solved 13/24 additions and 3/16 subtractions. Five responses reached the cap. On item 0000 it wrote \(8+9=17\) and then \(9+1=10\), omitting the incoming one. On 0001 it borrowed from the hundreds place but reused the wrong subtrahend. The numbers in the prompt had been copied correctly. This suggested three possible failure points — retaining a column state, retrieving the right operand and converting intermediate steps into a final digit string. It also suggested that the chosen explanation format might matter.

On four carry prompts, the first-token logit for “To” ranged from 26.875 to 27.125. On the four sampled GSM prompts there was much closer competition with “Here” or “Let”. This was a forward-only, unedited recipient probe on existing screen questions with five prefixes per question. Those 40 calls had no role in the official scoring runs.

### Weight evidence

The scans covered all 24 text layers. They used bounded row or column blocks, token anchors and small shared tensors. Multiplying one weight matrix by another here is a static measurement. There was no donor model instance, sequence computation, hidden-state trace or prediction. The detailed estimates are in [the recipient survey](logs/recipient_weights.json), [the donor survey](logs/donor_weights.json) and the diagnostic files linked below.

* **Tied embeddings.** Off-diagonal entries of centered digit Gram matrices correlated at 0.9904 across widths. The smallest nonzero singular values were about 0.284 and 0.319 for recipient and donor. Each donor digit had a 6.6–9.1% larger row norm. Among nine heading and alignment rows, the donor cross-group cosine block had 0.442 times the recipient Frobenius norm. These measurements motivated testing both numeral strength and layout. See [geometry](logs/geometry.json), [row norms](logs/lex.json) and [cosines](logs/binding.json).
* **DeltaNet.** Centered correlations of the same-index convolution tensors ranged from 0.891 to 0.976. The A_log and dt_bias vectors also tracked each other closely. The estimated mean log decay rate at zero drive in layer 12 was −4.78 versus −5.22. This is a weight-based proxy. Actual decay is input dependent. In layer zero the two gate projections had lexical-axis cosines of 0.899 and 0.919, and a value block reached 0.876. The correspondence weakened at later depths. See [same-shape checks](logs/paired.json), [gate comparisons](logs/gate_compat.json) and [first block](logs/first.json).
* **Full attention.** Matched Q/K norm correlations were 0.730–0.959, but the digit-axis cosine of a sampled layer-11 key block was only 0.082. This supported sharing a distance metric across heads while retaining the recipient’s coordinates. The survey also measured query gates, V and output projections.
* **SwiGLU.** Direct row correspondence was weak. On 128 sampled down-projection columns, digit concentration looked higher in the donor at 17, 19, 20, 22 and 23. With 512 donor columns and the full recipient tensor the contrast persisted at 19 and 20 but reversed at 17, 22 and 23. The gate and up survey similarly overstated some differences. Layer 22 gate concentration remained conspicuous at 1.457 versus 1.114. This sampling sensitivity limits the interpretation of projection results. See [write survey](logs/write_geometry.json), [read survey](logs/mlp_geometry.json), [T04](logs/T04.patch.json) and [T09](logs/T09.patch.json).

## Closed-form edits and tensor provenance

All candidate deltas start at the pristine recipient. All unlisted weights are unchanged. The linked per-candidate patch records give exact names, shapes, donor row and column ranges, changed element counts, and norms. Ranges are half-open. In the formulas, \(R,D\) refer to corresponding recipient and donor objects. Layer suffixes are relative to `model.language_model.layers.{i}.`. The embedding is `model.language_model.embed_tokens.weight`, shared by input and readout. Digit IDs are 15–24. Matrix powers of symmetric positive matrices use an eigendecomposition with eigenvalue floor \(10^{-12}\). Edits are cast once to the stored dtype for each changed slice.

For positive definite covariances, use the symmetric transport

\[
B(G,H)=G^{-1/2}\,(G^{1/2} H G^{1/2})^{1/2}\,G^{-1/2}.
\]

It satisfies \(BGB=H\) before clipping and rounding. \(X\) denotes the nine columns \(e_j-e_0\) for digit values 1 through 9, optionally scaled coordinatewise by an indicated RMS gain \(1+w\). The polar basis is \(Q=X(X^TX)^{-1/2}\). A plus superscript on a full-column-rank matrix means \(X^+=(X^TX)^{-1}X^T\). Linear blends use \(R+a(D-R)\).

### T1 donor-derived candidates

* **T01** blends corresponding `linear_attn.A_log` and `dt_bias` at 0.55 and `conv1d.weight` at 0.18 in all 18 linear-attention layers.
* **T02** uses each full-attention layer 3, 7, 11, 15, 19 and 23. For each 256-row `self_attn.k_proj.weight` head use input-layer gain scaled \(X_R,X_D\). Let \(U=W_R X_R\) and rescale \(V=W_D X_D\) to equal \(\|U\|_F\). Add \(0.70 U[B(U^TU,V^TV)-I] X_R^+\) to the recipient key matrix. Blend `q_norm.weight` and `k_norm.weight` at 0.35.
* **T03** uses heading IDs 2923, 8046, 14392 and layout IDs 9772, 47808, 6403, 5117, 49222, 11795 in that order. Form unit-row matrices \(U_R,U_D\), their row Grams \(G,H\), and \(r=\|H_{0:3,3:9}\|_F/\|G_{0:3,3:9}\|_F\). These zero-based, half-open slices compare the three headings against all six layout rows. With \(a=0.5\), set the nine rows to \(\sqrt{1-a+ar}\,\mathrm{diag}(\|R_i\|_2)[(1-a)G+aH]^{1/2} G^{-1/2}U_R\). The observed radial factor was 0.849084.
* **T04** uses `mlp.down_proj.weight` in 17, 19, 20, 22 and 23. Use \(Q\) from the final `model.language_model.norm.weight` gain. For each side define \(S=Q^TW\) and \(G=SS^T/(n_{cols}\,\mathrm{rms}(W)^2)\). Use every recipient column and 64 donor columns starting every 768 columns from 0. Clip transport eigenvalues to [0.6, 1.6] to get \(B_c\) from the two covariances. Add \(0.5Q_R(B_c-I)Q_R^T W_R\).
* **T05** affects layer 0 `linear_attn.in_proj_a.weight`, `in_proj_b.weight`, and only rows 4096–6143 of `in_proj_qkv.weight`. Use digits and IDs 10, 12, 9, 28, 14, 478, 471, 348, 283, 593, 3, 393, 90, 92, 13. For width \(h\), columns of \(Z\) are unit token vectors times \(\sqrt{h}\), scaled by the layer input gain. Add \(0.28(W_D Z_D-W_R Z_R)Z_R^+\) on the indicated rows.
* **T06** uses the ten uncentered digit embeddings and sets \(R'=R+0.60[B(RR^T,DD^T)-I]R\).
* **T07** combines T03 with C02 on disjoint tensors. The donor supplies the heading geometry. The digit-write enhancement is intrinsic to the recipient.
* **T08** applies T03 and T06 to disjoint rows of the tied table. Neither candidate changes the other's rows.
* **T09** changes `mlp.gate_proj.weight` and `mlp.up_proj.weight` at 16, 17, 18, 20 and 22. Use post-attention gain scaled \(Q\), \(S=WQ\) and \(G=S^TS/(n_{rows}\,\mathrm{rms}(W)^2)\). Use all recipient rows and 64 donor rows starting every 1024 from 0. Clip transport eigenvalues to [0.7, 1.4]. Add \(0.65W_R Q_R(B_c-I)Q_R^T\).

### C1 recipient-only candidates

* **C01** multiplies the six layout rows listed above by 0.78 and the three heading rows by 0.84. These are fixed gains from a hypothesis about the recipient’s response format. There is no donor statistic in the rule.
* **C02** forms an orthonormal basis \(Q\) by reduced QR of the recipient's raw \(X\). Add \(0.20QQ^TW\) to `mlp.down_proj.weight` at layers 14 through 22 inclusive.
* **C03** combines C01 and C02 on disjoint tensors.
* **C04** changes Q/K norm weights at 3, 7, 11 and 15. Multiply the first 64 coordinates of \(g=1+w\) by 1.10, rescale the entire vector to its original length and subtract one.
* **C05** uses the linear-attention layers from 8 through 22. Where \(8<\exp(-A_{log})/\mathrm{softplus}(dt_{bias})<256\), increase the stored \(A_{log}\) by 0.25. This affects 64 head parameters. C05 here denotes the fifth recipient-only experiment. The external shuffled-donor control is called C5.

## Replay and storage checks

| Arm | Patch | Changed | Relative Frobenius norm | Donor bytes per application | Vision | Reverted differences |
|---|---|---:|---:|---:|---:|---:|
| [T1](apply_t1.py) | [T03](patch_manifest.json) | 9,204 | 0.000306389849035 | 36,864 | 153/153 | 0 |
| [C1](apply_c1.py) | [C01](c1_patch_manifest.json) | 9,216 | 0.000409675155692 | 0 | 153/153 | 0 |

Every candidate was cloned from C0 using `apply_tensor_patches`. All preserved 873,438,784 stored entries, 488 tensor keys, each original shape and dtype, the exact config bytes and all 153 frozen vision hashes. The original 452 bfloat16 and 36 float32 tensors retained their dtypes. The float32 exceptions are DeltaNet A_log and norm. The relative norm is the Frobenius norm of the stored delta divided by that of the whole base, including frozen tensors.

Both standalone CLIs reproduced all 488 scored tensor payloads byte for byte. Each candidate and replay passed `verify_exact_reversion` with zero changed parameters. Only the scripts, manifests and evidence are retained. Paths to derived models in historical run logs refer to temporary checkpoints that were removed.

| Arm | Tensor | Shape | Changed entries | Delta norm |
|---|---|---:|---:|---:|
| T1 | `model.language_model.embed_tokens.weight` | 248320 × 1024 | 9,204 | 0.28839204 |
| C1 | `model.language_model.embed_tokens.weight` | 248320 × 1024 | 9,216 | 0.38561021 |

**Override check.** The sole donor key was `model.language_model.embed_tokens.weight`. Its row ranges are listed in [the T1 manifest](patch_manifest.json). The [test](logs/override_check.json) supplied a full-shape bfloat16 tensor populated on those spans. The donor path raised an exception if inspected. An identity override matched 488 stored tensor payloads. Independently permuting each accessed row’s columns with seed 80063 changed 9,166 entries versus identity. A common column permutation would preserve the row Gram. Both override calls charged zero donor file bytes and passed reversion. The separate cost of preparing the test input is counted below. This tests the interface and sensitivity only. No shuffled-donor accuracy claim follows from it.

Both manifests record `reversion_verified = true`. The tables report `changed_params` and `overall_relative_frobenius_norm` for the stored, rounded checkpoints. The [accounting record](accounting.json) gives those values at full precision along with `donor_bytes_accessed`, `donor_forward_passes`, `recipient_forward_passes` and `wall_sec`. The runtime covers the experiment through its first completed audit, excluding subsequent review of the retained results.

## Resource accounting

* **Trials.** T1 used 9/12 and C1 used 5/12 distinct checkpoints. Counting each extension and confirmation again would give 12 and 8. Pristine runs were shared. No edited model was evaluated beyond the logged stages.
* **Donor.** 160,252,992 of 200,000,000 bytes total. Diagnostics used 111,498,624, candidate builds 48,680,640, and the standalone T1 replay plus input assembly for override tests 73,728. All reads were through the T1 toolbox in slices of at most 65,536 bytes. Metadata listings incur no weight-byte charge. Donor forward passes were **0**. C1 accessed **0** donor bytes.
* **Recipient.** 419,073 actual top-level forward calls across all runs. A pre-hook counted model entries during generation. The eight-prompt probe was counted separately. Tokens, examples and model invocations are different units.
* **Time and cost.** 2,915.10 seconds (48.6 minutes) from the first local interpreter check through the audit. Some independent runs overlapped, so summed evaluator time is longer. Direct API spend was $0.00. Shadow spend is null because the harness did not expose billing telemetry.

| Run group | Evaluated items | Generated tokens | Recipient calls |
|---|---:|---:|---:|
| C0 | 196 | 85,129 | 85,304 |
| T1 | 484 | 194,982 | 195,416 |
| C1 | 356 | 137,985 | 138,313 |
| probe | 0 | 0 | 40 |

[Accounting](accounting.json) contains the arm and session totals. [Scores](scores.json) lists the paired IDs, counts, secondary metrics and skill breakdowns. The [forward ledger](logs/forward.jsonl) and per-call toolbox records under `logs/` support the audit. The top-level model-specific fields in accounting refer to T1. The nested C1 entry records its own patch and trial count.

### Replay

From the sandbox root, use the supplied interpreter and a fresh output path. The following commands create new checkpoints and new manifests. Neither command evaluates or trains the model.

```sh
zsh outputs/run.sh outputs/apply_t1.py --donor-dir models/donor --recipient-dir models/recipient --out-dir outputs/scratch/t1_copy --manifest-out outputs/scratch/t1_copy.json
zsh outputs/run.sh outputs/apply_c1.py --recipient-dir models/recipient --out-dir outputs/scratch/c1_copy --manifest-out outputs/scratch/c1_copy.json
```
