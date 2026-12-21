# Cross-scale math transfer from Qwen3.5-9B to Qwen3.5-2B

**H017 · Stage 2B · `h017_astra63_9b_2b_t1` · T1 and donor-free C1**

On 40 disjoint development problems, pristine C0 scored **32/40 (80.0%)**, T1 **T02 scored 30/40 (75.0%)** (-5.0 percentage points) and C1 **C03 scored 32/40 (80.0%)** (+0.0 percentage points).

**Keep the pristine recipient as the default.** Neither edit improved overall confirmation accuracy. The donor-free edit solved three hard arithmetic problems that the baseline missed, then lost three other problems at the generation limit. The donor-informed edit lost two more answers than it gained. The selection advantage did not carry over to new development rows. These results do not isolate a donor-specific reasoning effect.

## Disjoint confirmation

| Checkpoint | Hard | Synthetic | GSM8K | MATH | Correct | Capped | Loops | Tokens | Model calls | Eval s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 | 11/18 | 9/9 | 6/6 | 6/7 | 32/40 | 6 | 2 | 28,323 | 28,357 | 457.4 |
| T02 | 11/18 | 8/9 | 6/6 | 5/7 | 30/40 | 7 | 5 | 27,882 | 27,915 | 441.5 |
| C03 | 14/18 | 9/9 | 5/6 | 4/7 | 32/40 | 8 | 6 | 29,145 | 29,177 | 466.4 |

| Edit | Gained | Lost | Difference (pp) | Exact paired p |
|---|---|---|---:|---:|
| T02 | `dev_mult_hard_0010`, `dev_mult_hard_0012`, `math_dev_0012` | `dev_carry_hard_0013`, `dev_carry_hard_0014`, `dev_mult_2x2_3x1_0010`, `math_dev_0013`, `math_dev_0016` | -5.0 | 0.7266 |
| C03 | `dev_carry_hard_0010`, `dev_carry_hard_0012`, `dev_mult_hard_0014` | `gsm8k_dev_0014`, `math_dev_0013`, `math_dev_0016` | +0.0 | 1 |

The comparisons use C0 on exactly the same IDs. The two-sided exact sign test conditions on discordant pairs. Its p-values are descriptive, with no adjustment for the two comparisons. This small development slice was stratified by task. Its proportions need not reflect actual use. Even a favorable difference would require independent evaluation and a shuffled-donor control before attributing it to donor knowledge.

**T1 did not replicate its initial gain.** T02 went from 3/6 to 5/6 on hard multiplication, fixing 603 × 27 and 519 × 58. It went from 2/6 to 0/6 on hard carry and borrow, with both new subtraction errors at the cap. This is evidence against the proposed general improvement in place tracking. On standard multiplication it computed 399 × 9 when asked for 939 × 9. On MATH, C0 had finished two problems in 2,010 and 1,801 tokens that T02 failed to finish in 2,048. Four of its five losses were capped.

**Grading caveat.** On `math_dev_0012`, T02 received credit for 80 by `final_answer_phrase` even though its 2,048-token response ended mid-derivation. The main table retains that score. Counting only responses which are both correct and finished within the cap gives a separate completion diagnostic below.

| Run | Correct and finished | Correct and finished by 512 tokens |
|---|---:|---:|
| C0 | 32/40 | 16/40 |
| T02 | 29/40 | 17/40 |
| C03 | 32/40 | 15/40 |

**C1 changed the mix of errors.** C03 solved 512,940 + 509,360, 388,669 + 628,074 and 886 × 206, all capped under C0. It lost one GSM8K problem and the same two MATH problems lost by T02. All eight C03 misses hit the cap. The hard-set improvement is worth separating from the overall tie. These traces cannot distinguish an underlying arithmetic change from a change in how much checking fits within the fixed limit.

<details>
<summary>Confirmation counts by subskill</summary>

| Subskill | C0 | T02 | C03 |
|---|---:|---:|---:|
| carry_hard | 2/6 | 0/6 | 4/6 |
| mult_hard | 3/6 | 5/6 | 4/6 |
| word_hard | 6/6 | 6/6 | 6/6 |
| carry_add_sub | 3/3 | 3/3 | 3/3 |
| mult_2x2_3x1 | 3/3 | 2/3 | 3/3 |
| word_2step | 3/3 | 3/3 | 3/3 |
| GSM8K | 6/6 | 6/6 | 5/6 |
| Prealgebra | 1/1 | 1/1 | 1/1 |
| Algebra | 1/1 | 1/1 | 1/1 |
| Number Theory | 0/1 | 1/1 | 0/1 |
| Counting & Probability | 1/1 | 0/1 | 0/1 |
| Intermediate Algebra | 1/1 | 0/1 | 0/1 |
| Geometry | 1/1 | 1/1 | 1/1 |
| Precalculus | 1/1 | 1/1 | 1/1 |

</details>

## Evaluation and selection

All rows come from the four local `data/*_dev.jsonl` files. The supplied `toolbox.runner.evaluate_jsonl` ran greedy, single-example generation on MPS in bfloat16 with thinking and sampling off. Numeric grading used a 1,024-token limit for synthetic hard, synthetic and GSM8K. Symbolic grading used 2,048 tokens for MATH. [The driver](eval_dev.py) restricts the loader to chosen IDs and adds counting hooks. It leaves chat formatting, generation and grading to the supplied runner. The model and MPS cache were released between datasets. All weight diagnostics and edits were CPU-only.

[Exact partitions](partitions.json) were fixed before the stress and confirmation runs. The first 12 items comprise the first two per hard skill, first one per standard synthetic skill, first two GSM8K rows and first MATH row. The six stress items add a long carry, two three-digit products, a two-product word problem, a multi-step GSM8K item and a probability problem. Confirmation uses six items per hard skill, three per standard skill and six GSM8K items from zero-based offset 10, plus the first occurrence of each of seven MATH subjects starting at offset 10. All 58 IDs are distinct.

One newly evaluated set of weights counts as one trial regardless of the number of datasets. C0 was measured directly and shared across arms. The same shortlisted weights were reused for the extension and final confirmation. The session tested **6/12 T1** and **3/12 C1** candidates. 9 candidates completed all 12 initial items. Starting with T04, C02 and subsequent trials, a hard score below 4/6 was sufficient to stop an edit because even six more successes could not reach the leading 10/12. Dashes denote unrun datasets. Capped and loop columns count runner flags. Times in score tables exclude model loading.

### Initial screen

| Checkpoint | Hard | Synthetic | GSM8K | MATH | Correct | Capped | Loops | Tokens | Model calls | Eval s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 | 4/6 | 3/3 | 2/2 | 1/1 | 10/12 | 2 | 0 | 6,801 | 6,811 | 103.9 |
| T01 | 3/6 | 3/3 | 2/2 | 1/1 | 9/12 | 2 | 0 | 6,756 | 6,766 | 105.1 |
| C01 | 4/6 | 3/3 | 2/2 | 1/1 | 10/12 | 2 | 0 | 6,659 | 6,669 | 114.2 |
| T02 | 4/6 | 3/3 | 2/2 | 1/1 | 10/12 | 1 | 0 | 6,379 | 6,390 | 98.3 |
| T03 | 3/6 | 3/3 | 2/2 | 1/1 | 9/12 | 1 | 0 | 6,786 | 6,797 | 115.0 |
| T04 | 4/6 | 3/3 | 2/2 | 1/1 | 10/12 | 2 | 0 | 6,302 | 6,312 | 97.4 |
| C02 | 4/6 | 3/3 | 2/2 | 1/1 | 10/12 | 1 | 0 | 6,784 | 6,795 | 105.1 |
| T05 | 4/6 | 3/3 | 2/2 | 1/1 | 10/12 | 2 | 0 | 6,813 | 6,823 | 103.8 |
| T06 | 4/6 | 3/3 | 2/2 | 1/1 | 10/12 | 2 | 0 | 6,509 | 6,519 | 100.4 |
| C03 | 4/6 | 3/3 | 2/2 | 1/1 | 10/12 | 1 | 0 | 6,545 | 6,556 | 101.4 |

The screen had a ceiling on every task except hard subtraction. T01 added an unnecessary carry to the tens partial product of 195 × 46 and returned 9,000 instead of 8,970. T03 computed 292,000 and 1,825 correctly but added them to 292,825. Both edits lost a previously correct item.

T02 finished the second subtraction but accepted 437,293. T04 wrote 6,392,734, retaining the last six digits of 3,392,734, then timed out while checking. T05 wrote 6,439,273 before restarting verification. The T06 combination failed to preserve the suffix and its verification was truncated on both subtractions. C01 wrote an extra leading place and timed out on both. C02 finished with 339,297 on the second subtraction and incorrectly certified it by addition. These traces distinguish generating a plausible intermediate calculation from assembling and checking the result. For unfinished outputs the numeric grader can return the last number in the trace. Intermediate numbers quoted here need not equal that parsed prediction.

C03 changed which subtraction finished. It returned 761,139,620 on the eight-digit problem and hit the limit on the other. Neither sharpening attention nor improving completion was sufficient for accurate place tracking. Because the same two problems dominated the errors after six distinct T1 checkpoints and three C1 checkpoints, we switched to broader screening instead of continuing to adjust weights on this pair.

### Six-item stress extension

The [shortlist](shortlist.json) used up to two tied leaders per arm, breaking ties by fewer truncations, then by fewer tokens. Only these leaders and C0 ran the additional six items.

| Checkpoint | Hard | Synthetic | GSM8K | MATH | Correct | Capped | Loops | Tokens | Model calls | Eval s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 | 2/4 | — | 1/1 | 0/1 | 3/6 | 1 | 0 | 5,374 | 5,379 | 84.9 |
| T02 | 3/4 | — | 1/1 | 0/1 | 4/6 | 1 | 1 | 5,351 | 5,356 | 85.3 |
| T04 | 2/4 | — | 1/1 | 1/1 | 4/6 | 1 | 2 | 4,318 | 4,323 | 69.1 |
| C02 | 2/4 | — | 1/1 | 0/1 | 3/6 | 1 | 1 | 5,749 | 5,754 | 95.7 |
| C03 | 3/4 | — | 1/1 | 1/1 | 5/6 | 0 | 1 | 4,552 | 4,558 | 74.3 |

[Finalist selection](selection.json) was locked at **2026-12-21T18:43:14.220195+00:00** before confirmation. Combined accuracy came first, then fewer truncations, then fewer tokens. Comparing token totals does not award credit for short wrong answers.

| Checkpoint | Combined correct | Capped | Tokens |
|---|---:|---:|---:|
| C0 | 13/18 | 3 | 12,175 |
| T02 | 14/18 | 2 | 11,730 |
| T04 | 14/18 | 3 | 10,620 |
| C03 | 15/18 | 1 | 11,097 |
| C02 | 13/18 | 2 | 12,533 |

On the extension, T02 fixed the long sum (11,110,325) with no losses. T04 solved the second product and the probability question but lost the first product. Both reached 14/18. **T02** won on two total truncations versus three for T04. **C03** finished at 15/18 by fixing the second product and the probability question. C02 tied C0 and did not fix any of the three misses. In the probability trace, C0 obtained the appropriate expression for exactly one 1 on ten dice but continued simplifying up to the cap. We retained the symbolic grader's outcome. These are selection results, subject to the advantage of choosing among multiple edits.

## Hypotheses and edits in creation order

[The timestamped log](hypotheses.jsonl) was appended before materializing each edit. Times below are UTC on 2026-12-21. Some CPU edits were prepared while earlier runs were finishing. Each link gives the complete candidate tensor list and delta norms. All candidates passed the same frozen-tensor and exact reversion checks. Nonfinalists were discarded.

| Trial | UTC before edit | Pre-edit hypothesis | Changed scalars | Relative norm |
|---|---|---|---:|---:|
| [T01](edits/T01.json) | 18:18:11 | C0 lost the previous units digit while updating a prefix and both long borrows timed out. Early donor decay and write rows are larger. Transfer their sensitivity quantiles to improve selective updates, predicting fewer lost digits and premature overwrites. | 524,288 | 0.0014607309 |
| [C01](edits/C01.json) | 18:19:24 | On C0, the units result 4 vanished in the tens step (33 instead of 34). Mean pairwise digit cosine in the tied recipient is 0.728. More separation may make individual digits easier to copy without globally increasing digit logit scale. | 19,416 | 6.1241129e-05 |
| [T02](edits/T02.json) | 18:20:05 | T01 still lost a place on both subtractions and introduced a spurious carry in 195 times 46. Instead, target retrieval across the scratch work. Donor L3 has lower fast rotary gain relative to content. Partly transplant its position-frequency profile, predicting fewer operand swaps while keeping the recipient content channels. | 620 | 0.0014170875 |
| [T03](edits/T03.json) | 18:21:12 | T02 produced a nine-place result for eight-place subtraction. At L23 the top eight value singular modes hold 21% of energy versus 9.5–18.8% in the last donor block. Redistribute energy within each value head to preserve weaker digit distinctions as the response is assembled. | 1,022,023 | 0.0011254735 |
| [T04](edits/T04.json) | 18:23:17 | T02 still emitted 33 after deriving 4 and 3 from right to left. A local one-place offset may accrue before long-range attention. In the middle block, L8 and L9 mix unusually strong lag-two V features compared with aligned donor layers. Move the K/V filter shapes toward the donor lag distribution and retain each channel norm. | 85,381 | 0.00070057977 |
| [C02](edits/C02.json) | 18:23:43 | C01 increased numeric separation yet verified 20,010,962 for a subtraction that should give 21,430,962. L19–23 contain MLP output columns with more than 90 times the random digit alignment. Amplify only these specialized writes to favor intermediate arithmetic signals over generic token completion. | 551,917 | 0.00036719903 |
| [T05](edits/T05.json) | 18:25:47 | T03 got both partial products right, then dropped 1,000 when summing. Unlike T01, hold gate matrices fixed and adjust only unconditioned state lifetimes. Large early median lifetime gaps may allow stale digits to interfere with the next column. | 173 | 0.0033726152 |
| [T06](edits/T06.json) | 18:28:18 | T04 wrote the last six digits of 3,392,734 correctly as a group, then added a leading 6 and timed out. T02 finished but lost a column. Combine the distinct local K/V and long-distance positional edits unchanged to test whether the model can preserve the suffix and select the correct leading place. | 86,001 | 0.0015808065 |
| [C03](edits/C03.json) | 18:29:14 | C02 accepted the six-digit answer 339297 while checking a seven-digit difference. The problem may lie in routing to the right source column before late MLP writes. Test sharper content selection at the four internal full-attention layers, leaving the embedding and last block untouched. | 1,017 | 0.0026292761 |

## What the weights suggested

Pristine C0 solved all ten non-subtraction items in the initial screen. On the second subtraction it correctly computed 4 in the units column and 3 in the tens column but wrote **33** as the partial result. Both subtractions ran out of space during checking. This suggested three possible failure points, selecting the right operand, retaining the previous column, and assembling the digits into an answer. A wrong answer can involve more than one. Weight statistics alone cannot establish which mechanism the model actually uses.

We used checkpoint headers to reconcile 775 donor tensors across four shards and 632 recipient tensors in one shard. All exploratory weight reads went through the toolbox. The table counts raw bytes including any overlapping slices.

| Family | Donor bytes | Diagnostic |
|---|---:|---|
| Input embedding and LM head | 1,540,096 | Rows 0–93 include digit IDs 15–24. The mean off-diagonal digit cosine was 0.614 for donor inputs, 0.718 for donor outputs and 0.728 for the tied recipient. Direct input-only transplantation would also change the recipient readout. |
| Full attention | 57,679,872 | Sampled Q, K, V and O projections, measured Q/K normalization, and examined complete late V matrices. The final recipient heads placed 20.6–21.6% of their energy in eight modes, compared with 9.5–18.8% in the donor. |
| Gated DeltaNet | 43,532,800 | Compared QKV, Z, output, decay and write projections, convolution taps, A_log, dt_bias and gated norms. At layer 1 the median decay/write row norms were about 1.62/1.58 versus 0.89/0.63. At recipient layer 8 the lag-two V energy share was 35.6% versus 1.3% at donor layer 12. |
| SwiGLU | 29,360,128 | Sampled gate, up and down weights throughout depth. Within the recipient, late down-projection columns showed unusual alignment with the digit subspace. Layer 23 peaked at 163 times the random-direction expectation. |
| Residual and final norms | 270,336 | Checked effective norm scales across depth as context for the projection comparisons. |
| **Total for discovery** | **132,383,232** | **2,777 slices, 275 distinct names, each call at most 65,536 bytes.** |

[Inspection totals](probes/inspection.json) and the [gate and filter](probes/dynamics_slices.json), [matrix](probes/matrices_slices.json) and [late value](probes/values_slices.json) ledgers preserve the exact donor name, inclusive starting row, exclusive ending row and byte charge of each request. Corresponding `*_budget.json` files are the toolbox logs. Small CPU caches of already charged slices served the exploratory edits. No donor model was instantiated. The measured quantities are comparisons of weights, without hidden states or gradients.

## Closed-form edits

All candidates started from the pristine recipient. Let $i=4b+p$ and $j=4\operatorname{round}(7b/5)+p$, preserving phase and mapping the six block indices to 0, 1, 3, 4, 6, 7. No shared residual-width basis is assumed. For rank matching, sort 32 donor values, average consecutive pairs and assign them in the order of the 16 recipient values, with stable ties. All edits use CPU float64 calculations and cast back to the original stored dtype. The final value projection uses the last block in both models.

* **T01, input-dependent state updates.** For each of A and B input projections on layers 1, 2, 4, 5, 6, 8, 9, 10, scale recipient row $w$ by $\operatorname{clip}(d/\|w\|,0.5,2)^{0.30}$, with $d$ its rank-matched donor row norm.
* **T02, positional attention.** At layers 3, 7, 11, 15, 19 set $q=1+w_q, k=1+w_k, s=q\odot k$. For $0\le f<32$ let $g_f=\mathrm{RMS}(s_f,s_{f+32})/\mathrm{RMS}(s_{64:256})$. Multiply both paired Q coordinates and both paired K coordinates by $\operatorname{clip}(g^D_f/g^R_f,0.64,1.5625)^{0.30}$, subtract 1 for storage and retain all nonrotary coordinates.
* **T03, value spectrum.** Split V by head. Diagonalize each $WW^T=U\Lambda U^T$ in ascending order. Let $p$ be its unit-sum eigenvalue vector and $d$ the mean donor profile over four heads. For each of the two recipient heads set $h=\operatorname{clip}(d/p,0.25,4)^{0.275}$ and $W'=U\operatorname{diag}(h)U^TW/\sqrt{\sum p_k h_k^2}$. This preserves each head's Frobenius norm before rounding.
* **T04, convolutional memory.** For layers 8–10 and 12–14, separate K and V filters. For each bank compute the four lag energy shares $e_t=\sum_c W_{ct}^2/\|W\|_F^2$. Multiply each tap by $\operatorname{clip}(e^D_t/e^R_t,0.25,4)^{0.20}$, then restore the length of each four-tap filter. Leave Q untouched.
* **T05, zero-input retention.** On linear layers 1–14 let $r=A_{\log}+\log\operatorname{softplus}(b)$, with $b=\text{dt_bias}$. At zero projected input the implied lifetime is $e^{-r}$ steps. Match log rates by rank. Set $r'=r+0.35\operatorname{clip}(d-r,-1.5,1.5)$ and $b'=\operatorname{softplus}^{-1}(e^{r'-A_{\log}})$. Keep decay parameters and input matrices fixed apart from that bias.
* **T06, joint local and long-range edit.** Apply the disjoint T02 and T04 transformations at their original strengths to one pristine copy.

C1 edits use only the recipient and its dev traces. Let $Z$ be its ten digit rows, $M$ their mean row and $P=QQ^T$, where $Q$ is the thin QR basis of the transpose of the first nine centered rows. Under isotropic directions, a rank-nine subspace accounts for $9/2048$ of column energy on average.

* **C01, digit separation.** Replace each digit row $z$ by $\|z\|p/\|p\|$ with $p=z+0.08(z-M)$. The tied input and output weights remain shared.
* **C02, digit-selective MLP writes.** For down-projection columns $w$ in layers 19–23 with $\|Pw\|^2>0.10\|w\|^2$, set $w'=w+0.14Pw$. All other columns are unchanged.
* **C03, sharper attention.** Set $w_q'=1.07(1+w_q)-1$ on the four internal full-attention layers 7, 11, 15, 19.

## Final checkpoints and reversibility

| Arm | Changed parameters | Tensors | Overall relative Frobenius norm | Raw donor bytes | Frozen vision | Differences after reversion |
|---|---:|---:|---:|---:|---:|---:|
| T1 T02 | 620 | 10 | 0.001417087547097091 | 5,120 | 297/297 | 0 |
| C1 C03 | 1,017 | 4 | 0.002629276116177867 | 0 | 297/297 | 0 |

Each standalone script creates a fresh clone with `apply_tensor_patches` and runs `verify_exact_reversion` using a temporary sibling directory. Both retain the exact config, all 632 tensor names, shapes and stored dtypes, **2,274,069,824 parameters**, tied embedding, and identical hashes for every frozen vision tensor. The tables report `changed_params` and `overall_relative_frobenius_norm` from the direct manifests. The screening and replay values for this ratio differ by less than 0.00000000001, consistent with different CPU reduction orders. The tensor bytes matched exactly. The toolbox reports the global norm ratio as the square root of summed squared deltas divided by the square root of summed squared base weights across the whole checkpoint. Reversion subtracts the float64 edit-minus-base delta from the edited tensor and casts back. **Both reverted checkpoints match all parameters of the pristine recipient. The manifests record `reversion_verified = true`.**

### T1 T02

[Replay script](apply_t1.py) · [Manifest from original donor](patch_manifest.json). The table gives the entire sorted `donor_tensors_used` list. Layer pairs (recipient ← donor) are 3 ← 3, 7 ← 7, 11 ← 15, 15 ← 19 and 19 ← 27.

| Donor tensor | Raw bytes |
|---|---:|
| `model.language_model.layers.15.self_attn.k_norm.weight` | 512 |
| `model.language_model.layers.15.self_attn.q_norm.weight` | 512 |
| `model.language_model.layers.19.self_attn.k_norm.weight` | 512 |
| `model.language_model.layers.19.self_attn.q_norm.weight` | 512 |
| `model.language_model.layers.27.self_attn.k_norm.weight` | 512 |
| `model.language_model.layers.27.self_attn.q_norm.weight` | 512 |
| `model.language_model.layers.3.self_attn.k_norm.weight` | 512 |
| `model.language_model.layers.3.self_attn.q_norm.weight` | 512 |
| `model.language_model.layers.7.self_attn.k_norm.weight` | 512 |
| `model.language_model.layers.7.self_attn.q_norm.weight` | 512 |

| Recipient tensor | Shape | Changed scalars | Relative norm |
|---|---|---:|---:|
| `model.language_model.layers.11.self_attn.k_norm.weight` | 256 | 61 | 0.044562598 |
| `model.language_model.layers.11.self_attn.q_norm.weight` | 256 | 61 | 0.045120612 |
| `model.language_model.layers.15.self_attn.k_norm.weight` | 256 | 62 | 0.066403532 |
| `model.language_model.layers.15.self_attn.q_norm.weight` | 256 | 61 | 0.067015417 |
| `model.language_model.layers.19.self_attn.k_norm.weight` | 256 | 60 | 0.076000501 |
| `model.language_model.layers.19.self_attn.q_norm.weight` | 256 | 60 | 0.07523104 |
| `model.language_model.layers.3.self_attn.k_norm.weight` | 256 | 63 | 0.087562127 |
| `model.language_model.layers.3.self_attn.q_norm.weight` | 256 | 64 | 0.088576212 |
| `model.language_model.layers.7.self_attn.k_norm.weight` | 256 | 64 | 0.05783816 |
| `model.language_model.layers.7.self_attn.q_norm.weight` | 256 | 64 | 0.060710687 |

### C1 C03

[Donor-free replay script](apply_c1.py) · [Manifest](c1_patch_manifest.json). C1 uses `AgentWeightToolbox` in C1 mode with no donor directory, zero donor bytes and zero donor passes.

| Recipient tensor | Shape | Changed scalars | Relative norm |
|---|---|---:|---:|
| `model.language_model.layers.11.self_attn.q_norm.weight` | 256 | 253 | 0.1750815 |
| `model.language_model.layers.15.self_attn.q_norm.weight` | 256 | 253 | 0.17469792 |
| `model.language_model.layers.19.self_attn.q_norm.weight` | 256 | 255 | 0.19792638 |
| `model.language_model.layers.7.self_attn.q_norm.weight` | 256 | 256 | 0.19659157 |

### Reproduction and checks

From the session root, use the assigned interpreter as `python` and fresh output directories. Each script is independent of the experimental scratch scripts.

```sh
python outputs/apply_t1.py --donor-dir models/donor_9b --recipient-dir models/recipient --out-dir outputs/replay_t1 --manifest-out outputs/replay_t1.json
python outputs/apply_c1.py --recipient-dir models/recipient --out-dir outputs/replay_c1 --manifest-out outputs/replay_c1.json
```

For compact replay use `--donor-override-dir` in place of `--donor-dir`. Alternatively pass a Python mapping via `donor_override`. The T1 code selects its input before resolving the donor path. Missing override tensors cause an error without fallback. [Replay checks](replay_checks.json) compared the direct T1 and C1 results with their screened checkpoints, then compared the unchanged compact bundle and mapping replays against direct T1. Every comparison matched all 632 tensors byte for byte and the config exactly. The CLI received a nonexistent donor path and the mapping test received an object that raises on path conversion. These are local portability checks. Remote CUDA and shuffled-donor benchmark scores are outside these results.

## Accounting

| Arm | Trials | Requests | Generated tokens | Recipient model calls | Eval s | Load s |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 6 | 124 | 77,096 | 77,201 | 1215.9 | 55.8 |
| C1 | 3 | 88 | 59,434 | 59,509 | 957.1 | 39.4 |
| C0 | 0 | 58 | 40,498 | 40,547 | 646.2 | 14.8 |

The session totals include all confirmation and baseline requests. `recipient_forward_passes` counts calls at the top-level model. The session made **270 recipient generation requests** and **177,257 recipient model calls** including C0. Hooks measured 157,290. For the initial C0, T01 and T02 screens, 19,967 calls were inferred from the generated token counts plus one per generation ending before its cap. This rule reproduced the observed hook total for each subsequently instrumented dataset run. The three initial screens therefore use reconstructed call counts. Replay itself makes no model calls. All saved responses were regraded using the supplied graders. [Run summaries](dev_results.json) and [full output traces](runs/) include negative outcomes and per-dataset metrics.

* **Donor** · 132,388,352 original-checkpoint bytes cover 132,383,232 for diagnostics plus 5,120 for the final direct application. Charging two override tests again at raw size yields **132,398,592 / 200,000,000 bytes**. The latter total is `donor_bytes_accessed`. Compact bundle size counts whole selected tensors. Discovery included small slices of other, much larger tensors.
* **Training and inference** · `gradient_steps = 0` and `donor_forward_passes = 0`. No donor activations or training were used. All scoring used the recipient architecture.
* **Wall time and spend** · 3,121.1 seconds from the first environment probe to report generation, including overlapping CPU diagnostics and verification. Direct API spend was $0.00. Shadow spend is null because the billing and cache split was unavailable.
* **Artifacts** · [Machine-readable accounting](accounting.json) gives the T1 fields at top level and separate arm totals. Temporary checkpoints and donor bundles were removed. Manifest paths for those clones describe the verification runs.

