# Can a donor MLP change the arithmetic method chosen by a 2B model?

**AWST Stage 2B · T2 · Qwen3.5-9B → Qwen3.5-2B**  
`h016_astra63_9b_2b_t2` · Codex · 21 December 2026 UTC

**T10 solved 31/42 (73.8%) on disjoint confirmation, compared with 32/42 (76.2%) for C0_raw.** The one-item screening gain (15/19 versus 14/19) did not carry over. On confirmation the patch gained two products but lost two additions and one GSM8K answer, a net change of -2.38 percentage points. I recommend keeping the pristine model for general use. T10 remains the research finalist selected before confirmation.

The patch reduced capped generations from 8 to 7, with 28,408 versus 28,273 generated tokens. Repetition flags rose from 2 to 3. I regraded all 241 saved responses with the supplied graders and reproduced all 36 run summaries.

The intervention rescales four rows of the recipient's tied vocabulary matrix using relationships among 24 columns in the donor's last MLP. I chose the strategy words and the directions of the changes from the failure traces. The donor determines their magnitudes. [Replay script](apply_t2.py) · [Patch manifest](patch_manifest.json) · [Accounting](accounting.json)

## Disjoint confirmation

| Confirmation | C0_raw | T10 | Δ pp | Wins / losses | Timeouts | Generated tokens |
| --- | --- | --- | --- | --- | --- | --- |
| Synthetic hard | 15/24 | 16/24 | +4.17 | 2 / 1 | 7 → 6 | 16,961 → 16,883 |
| ↳ Carry and borrow | 1/8 | 0/8 | -12.50 | 0 / 1 | 5 → 6 | 7,593 → 7,248 |
| ↳ Multiplication | 6/8 | 8/8 | +25.00 | 2 / 0 | 2 → 0 | 5,884 → 5,650 |
| ↳ Word problems | 8/8 | 8/8 | +0.00 | 0 / 0 | 0 → 0 | 3,484 → 3,985 |
| Synthetic | 6/6 | 5/6 | -16.67 | 0 / 1 | 0 → 0 | 2,686 → 2,581 |
| GSM8K | 6/6 | 5/6 | -16.67 | 0 / 1 | 0 → 0 | 3,256 → 3,081 |
| MATH | 5/6 | 5/6 | +0.00 | 0 / 0 | 1 → 1 | 5,505 → 5,728 |
| **All** | 32/42 | 31/42 | -2.38 | 2 / 3 | 8 → 7 | 28,408 → 28,273 |

The hard subskills break down the first row and count once in the total. Wins and losses are paired changes versus the same pristine prompts. The overall paired two-sided exact sign test gives p = 1 on 5 discordant pairs. This is descriptive evidence from a small contiguous slice of development data. It cannot support a general performance claim.

| Changed correctness | T10 result | C0 prediction (tokens) | T10 prediction (tokens) |
| --- | --- | --- | --- |
| `dev_carry_hard_0023` | Loss | `17518125` (527) | `1758125` (580) |
| `dev_mult_hard_0025` | Win | `2` (1024 limit) | `296757` (758) |
| `dev_mult_hard_0027` | Win | `6` (1024 limit) | `274944` (993) |
| `dev_carry_add_sub_0021` | Loss | `137574` (634) | `237574` (470) |
| `gsm8k_dev_0024` | Loss | `15` (914) | `445` (675) |

### Where the scores changed

**The clearest behavioral shift was in multiplication.** Both gains on hard products came from questions where C0_raw reached the token cap. T10 expanded 379 × 783 as 379 × (700 + 80 + 3) and boxed 296,757 in 758 tokens. It expanded 358 × 768 as 358 × (700 + 60 + 8) and boxed 274,944 after 993 tokens. On the eight hard products, the token ` break` occurred within the first 80 decoded tokens of 2/8 baseline responses and 6/8 edited responses. The token ` standard` dropped from 6/8 to 0/8. These post-hoc counts on retokenized responses measure wording. The arrays in [behavior.json](behavior.json) follow token order 1387, 5129, 5774, 2923.

**The carry failure is also informative.** On 9,985,386 + 7,532,739, T10 correctly computed the column digits in order from the right as 5, 2, 1, 8, 1, 5, 7, 1. It then omitted the ten-thousands digit and boxed 1,758,125. C0_raw assembled 17,518,125 correctly. Neither model reliably maintained place value across a long explanation. T10's carry score was 0/8, even though it used ` step` early on just two of these eight prompts versus eight for the baseline. A change in strategy vocabulary did not repair this output error.

On the ordinary synthetic addition 46,729 + 90,845, T10 counted a nonexistent hundred-thousands digit in the second operand as well as the final carry. It produced 237,574 instead of 137,574. This error happened during the calculation.

On GSM8K item 0024 the model treated the group's 575 acorns as a per-squirrel count. The baseline computed a group deficit of 75, then divided by five to obtain 15. T10 instead boxed 445. The two gains on hard products were offset by two losses on addition, with an additional loss on GSM8K.

The shuffled control changes both the column mapping and the size of the edit, so it cannot isolate the value of donor geometry at a matched perturbation size. No held-out scores were measured.

## Development design and score interpretation

All items came from the four local development files. I passed selected rows to `toolbox.runner.evaluate_jsonl` through a row-loader wrapper. Prompt formatting, greedy generation, decoding and grading used the supplied runner. I set `enable_thinking=False`, `do_sample=False`, MPS, bfloat16, and zero presence penalty. The three numeric datasets used 1,024 new tokens. MATH used 2,048 and the symbolic grader. A correct parse counts even if the answer is truncated. A timeout in these tables means reaching the generation cap without ending on EOS. The runner's repetition flag is a separate heuristic.

I used short, contiguous screening slices because single-item generations frequently consumed the entire token allowance. This concentrated the screen on a difficult borrowing pattern, with little room for improvement on the other subjects. I compared each candidate only with pristine generations on the same prompts. The counts below describe only the screened rows.

* **Core.** The first three items per `synthetic_hard_dev` subskill gave nine questions for every edit. The same prompts were reused, making these exploratory scores sensitive to selection.
* **Extended screen.** Add the fourth hard item per subskill, the first item per `synthetic_dev` subskill, and the first two each of GSM8K and MATH. I expanded T07, T08 and T10 to 19 questions. I stopped T09 at nine because it tied T07 on correctness and timeouts, used more tokens and produced a malformed word. I compared finalists on all 19 items. At 01:27:59 UTC I recorded selection by correct count, then fewer truncations, then fewer generated tokens. T10 tied T07 on correct answers and won the first tiebreak. Its 12,617 tokens exceeded T07's 12,270.
* **Confirmation.** Before selection, I reserved offsets 20–27 per hard subskill, 20–21 per ordinary synthetic subskill and 20–25 each in GSM8K and MATH, all zero-based and inclusive. I checked that no prompt text repeated across the 19 screening, 64 probing and 42 confirmation items. I decoded these 42 once each with C0_raw and the rebuilt T10. No subsequent candidate was selected using these outcomes.
* **Control.** T12 consumed the twelfth trial, after selection. Its nine prompts are the same core prompts. Each of the 12 distinct edits counted once, including the shuffled control. Replaying the selected weights on reserved data did not introduce a new candidate. Pristine runs cost zero trials.

## Development trial log

H denotes synthetic hard, S denotes ordinary synthetic, G denotes GSM8K and M denotes MATH. Core H is a subset of H total. A dash means unmeasured. The last three columns refer to all items tested in that row. For the pristine nine-item comparison there were four timeouts, zero loops and 6,473 generated tokens.

| Trial | Changed values | Core H | H total | S | G | M | All tested | Trunc. | Loop | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0_raw | 0 | 5/9 | 7/12 | 3/3 | 2/2 | 2/2 | 14/19 | 5 | 1 | 12,241 |
| T01 | 1,023 | 5/9 | 5/9 | — | — | — | 5/9 | 3 | 0 | 6,079 |
| T02 | 21,786 | 4/9 | 4/9 | — | — | — | 4/9 | 4 | 0 | 6,377 |
| T03 | 18,305 | 5/9 | 5/9 | — | — | — | 5/9 | 4 | 0 | 6,975 |
| T04 | 20,228 | 5/9 | 5/9 | — | — | — | 5/9 | 3 | 0 | 6,435 |
| T05 | 11,272,637 | 5/9 | 5/9 | — | — | — | 5/9 | 4 | 1 | 6,518 |
| T06 | 18,432 | 5/9 | 5/9 | — | — | — | 5/9 | 3 | 1 | 6,212 |
| T07 | 26,624 | 6/9 | 8/12 | 3/3 | 2/2 | 2/2 | 15/19 | 4 | 1 | 12,270 |
| T08 | 32,768 | 6/9 | 8/12 | 3/3 | 1/2 | 2/2 | 14/19 | 4 | 1 | 12,491 |
| T09 | 26,617 | 6/9 | 6/9 | — | — | — | 6/9 | 3 | 0 | 6,251 |
| T10 | 8,192 | 6/9 | 8/12 | 3/3 | 2/2 | 2/2 | 15/19 | 2 | 1 | 12,617 |
| T11 | 8,192 | 5/9 | 5/9 | — | — | — | 5/9 | 4 | 1 | 6,663 |
| T12 | 6,144 | 5/9 | 5/9 | — | — | — | 5/9 | 4 | 0 | 6,473 |

Across the nine common questions, T10 took 6,277 tokens with one truncation. T12 used 6,473 with four truncations. Permuting the donor columns changed the four scale factors to 0.99366, 0.98069, 0.97889 and 1.00179 in table order. This control changes the size of the perturbation as well as the mapping. It does not isolate mathematical knowledge from the effect of manually choosing strategy words.

## Hypotheses and revisions

Times are UTC on 21 December 2026. I recorded each hypothesis in `trials/Txx.json` before creating the checkpoint. These are condensed accounts of the prediction and the outcome. Each screen used an independently patched pristine checkpoint. I verified and discarded trial checkpoints, including the selected one, then rebuilt the finalist with the standalone script.

| Trial | Logged | Pre-edit prediction | Observation and decision |
|---|---|---|---|
| T01 | 00:58:59 | Borrowing may benefit from less self-focused early attention. | One fewer timeout, but the first subtraction boxed 76,103,902 instead of 21,430,962. A column check still omitted a zero. Reverted. |
| T02 | 01:01:07 | More previous-token weight in the first convolution may preserve neighboring places. | A new 195 × 46 error gave 9,000. Two differences appeared correctly in the working before more checks. Reverted. |
| T03 | 01:03:13 | Reduce coupling of forgetting and writing so long-memory heads retain new operands. | The static digit-row estimate for mean beta rose from 0.456 to 0.480, yet the second subtraction still boxed 437,293. Used more tokens. Reverted. |
| T04 | 01:05:27 | Stronger separation of late digit evidence may stabilize multi-digit answers. | The second subtraction changed to 339,237, still short of 3,392,734. A correct expanded product was again discarded. Reverted. |
| T05 | 01:07:33 | Dampen dominant final-MLP modes to reduce repeated checks. | Four timeouts and one flagged loop. The second subtraction ended in another retry. Reverted. |
| T06 | 01:09:41 | Reduce the relative weight of headings and restarts to preserve completed calculations. | A correct multiplication shortened from 628 to 498 tokens, but new per-digit headings appeared and the first subtraction looped. Reverted. |
| T07 | 01:11:52 | Encourage splitting numbers before column arithmetic can introduce place errors. | The model expanded 455 × 81 and boxed 36,855 in 694 tokens. The first full-screen improvement. All four long subtractions still timed out. Superseded. |
| T08 | 01:15:52 | Shift modal verbs to favor a flexible solution plan. | Fewer hard timeouts, but the tank problem in GSM8K reconsidered a correct 24-gallon calculation until truncation. Reverted. |
| T09 | 01:19:55 | Redirect contexts predicting subtraction toward decomposition while leaving modal verbs alone. | Same hard wins and timeouts as T07, 241 extra tokens, and a bare “decom” in a sentence. Dropped at the primary screen. |
| T10 | 01:22:05 | Four whole words may preserve the decomposition gain with fewer restarts. | Best full-screen tiebreak. The 455 × 81 response recovered after an erroneous long-division detour, finally boxing 36,855 at 997 tokens. Two completed subtractions were still wrong. Selected. |
| T11 | 01:26:03 | Slightly favor equation notation to shorten derivations. | Gained 455 × 81 but lost 195 × 46 after contradictory checks. Reverted. |
| T12 | 01:28:24 | Permuting the donor columns should weaken the agreement and remove the product gain. | Eight decoded texts were identical to baseline. The ninth, 455 × 81, changed text but still timed out. Control only. |

## What the probes showed

I logged one no-cache prefill per model on each of 64 matched, formatted prompts with no answer text. The probes covered 30 hard synthetic items, 12 ordinary synthetic items, 11 GSM8K items and 11 MATH items, starting at offset 100 within each synthetic subskill or each real dataset. All 64 first-token argmaxes in both models were “To”. This does not establish what solution the donor would have generated. I released each model and emptied the MPS cache between runs.

The table describes the 30 hard probes, comprising 299 digit positions. I averaged over digit tokens and heads within each prompt, then over prompts. Attention probabilities are estimates reconstructed in float32 from normalized Q and K activations using the text rotary positions, the causal mask, four queries per KV head and the scale 1/16. Gate statistics use the measured projections and checkpoint decay parameters.

| Prompt statistic | 9B | 2B |
|---|---:|---:|
| Layer 0 retention, mean exp(−exp(A_log) softplus(a + dt_bias)) | 0.897 | 0.819 |
| Layer 0 write gate, mean sigmoid(b) | 0.631 | 0.463 |
| Layer 3 attention to the current digit | 0.126 | 0.232 |
| Layer 7 attention to the current digit | 0.254 | 0.432 |
| Layer 7 attention to earlier digits | 0.255 | 0.254 |
| Layer 7 attention entropy, nats | 2.228 | 1.603 |
| Final MLP output norm divided by its incoming residual norm | 0.750 | 0.967 |

The self-attention difference at layer 7 did not correspond to more attention to previous digits in the donor. That weakens the explanation that excess self-attention alone causes the recipient to lose a place. The last MLP measurements suggested examining the relative strength of writing math and prose tokens. These are prompt diagnostics, so they cannot establish the cause of a particular decoding error.

I sampled both directions of the donor vocabulary interface, all full-attention blocks, all DeltaNet blocks, and all SwiGLU blocks. Mean pairwise cosine between different digits was 0.614 in the donor input embedding, 0.718 in its separate output head and 0.728 in the recipient tied table. A direct transplant of either vocabulary matrix would exceed the portable tensor cap. I used the digit rows as diagnostic coordinates. Other samples included Q, K, V, output and gate projections, Q/K norms, the four convolution taps, decay, write, normalization and residual gains, plus aligned triples of MLP gate rows, up rows and down columns. The scan sampled 24 units per MLP. I treated sample statistics as estimates. Header inventories agreed with 775 donor tensors in four shards and 632 recipient tensors in one shard. The donor revision in the brief is `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.

## How the edits were constructed

All layer and row indices start at zero. Each candidate starts from the pristine recipient. Every update was computed without gradients, learned adapters, optimization or a loss. Floating-point changes were cast back to each original storage dtype. The following specifications accompany the dated hypotheses and observed outcomes in the trial log.

* **T01, rotary pair gains.** Match D3 to R3 and D7 to R7. For each Q and K RMSNorm use the effective gain vector u = 1 + w. Compute b(u) as RMS over each pair (i, i + 32) in the first 64 entries and as a single RMS over the unrotated 192. Set w′ = u · clip(b(v)/b(u), 0.70, 1.30)^0.70 − 1, with donor gain v.
* **T02, convolution.** For each layer-0 Q, K and V block, take the vector of per-tap RMS over channels and divide it by its L2 norm. Multiply recipient taps by the donor-to-recipient profile ratio clipped to [0.5, 2] and raised to 0.65. Restore each four-tap filter's original norm. Lag one held about 66.6% of donor V energy versus 41% in the recipient.
* **T03, gate geometry.** At layer 0 call heads with exp(A_log) softplus(dt_bias) < 0.02 long-memory heads. Let a and b be normalized decay and write projection rows and c = a·b. For long-memory recipient heads above the donor long-memory median m, set t = 0.4c + 0.6m. Replace the direction of the write row by t a + √(1−t²) normalize(b−ca) at its original length.
* **T04, digit columns.** Use the strongest absolute, signed match to each centered digit readout. Normalize each matrix of ten oriented down columns by the median column length over the whole layer. With their Gram matrices G_R and G_D, right-multiply the original oriented recipient columns by 0.25 I + 0.75 G_R^(−1/2) G_D^(1/2), then restore signs. Apply the symmetric matrix powers by eigendecomposition with an eigenvalue floor of 10⁻⁹.
* **T05, spectrum.** Divide D31's sampled output rows into four 1024 × 3072 column blocks matching the 1:3 aspect ratio of R23. Divide each spectrum by its own RMS singular value. Move the leading 32 R23 magnitudes 80% toward the mean relative donor spectrum in the recipient singular basis, using the original recipient RMS for scale. The largest normalized singular value was 2.923 in R23 and 1.948–2.052 across donor blocks.
* **T06, restart cues.** Match nine prose and heading tokens to donor output columns. Multiply each tied recipient row by clip(n_j / median(n_digit), 0.55, 1.25)^0.4 for sampled donor down-column lengths n. The tokens were Wait, Let, Now, Here, Check, Alternatively, Step and the two spacing variants of the double asterisk.

### Transferring a donor measurement to the tied embedding

The last six trials used a common neuron-matching procedure. I chose a vocabulary of strategy terms from the development traces and their mathematical alternatives. I tokenized each with the local tokenizer and kept the first token ID, giving 89 distinct IDs. The choice of which strategies to favor and the signed coefficients below were my hypotheses. The magnitudes depend on the actual donor weights. There was no search over answers, numerical target digits, or grader tokens.

For an exploratory readout direction, I centered each donor output-head row within that vocabulary, multiplied it elementwise by the effective final RMSNorm gain, and restricted it to the same 1,024 sampled residual coordinates as the down projection. The sample includes rows 8i and 8i+1 for 0 ≤ i < 512. I ranked the 12,288 down columns by absolute cosine to each direction and retained the six strongest indices and their signs. The diagnostic run used the separate donor LM head and final gain to choose those indices. Replay keeps only these indices and signs as design constants. It reads no donor vocabulary weights or activations.

For token t, let u₁,…,u₆ be the six sampled D31 columns, each multiplied by its saved sign and normalized to unit length. The update uses the mean of the 15 pairwise cosines.

> aₜ = (1/15) Σᵢ<ⱼ uᵢᵀuⱼ  
> gₜ = 1 + clip(cₜ aₜ, −b, b)  
> E′[t] = BF16(gₜ E[t])

A larger agreement produces a larger shift of the designated sign. The same row participates in prompt encoding and vocabulary readout. A strategy token can occur outside arithmetic, so the effects need testing on word problems too. The method transfers a measured pattern of alignment. It does not establish that the 9B model uses the hypothesized solution method on these items.

* **T07.** With b = 0.17, c = +1.5 for ` distrib`, ` break`, ` breaking`, ` split`, ` decom`, and −1.5 for ` standard`, ` traditional`, ` perform`, ` align`, `Align`, ` Align`, ` column`, ` vertically`. Leading spaces are significant.
* **T08.** Extend T07 with ` can` at +0.18, ` will` at −0.18, and ` step` at −0.9.
* **T09.** Return to T07 and add 1.4 aₜ (I − vvᵀ/(vᵀv)) s before rounding the ` decom` row v, where s is the sum of the pristine ` perform` and ` subtract` rows.
* **T10.** Use the four rows below with b = 0.23. This was the selected edit.
* **T11.** Keep T07's ` break` and ` standard` weights. Add ` =` at +0.42 and ` (` at +0.07 with b = 0.17.
* **T12.** Apply the T10 rule after one CPU permutation of the 12,288 donor columns with PyTorch seed 16. This preserves each column's contents and breaks the correspondence with the stored indices. It is a dev control after selection. Independent three-seed C5 evaluation remains separate.

### Exact T10 correspondence

A negative index denotes a sign flip of the column at its absolute index. The manifest stores the full-precision gains.

| Token and ID | Signed zero-based D31 columns | c | Mean cosine | Gain |
| --- | --- | --- | --- | --- |
| ` break` (1387) | 3998, -10225, -4151, 8674, -7468, -10794 | 1.5 | 0.06040082 | 1.09060122 |
| ` standard` (5129) | -46, -2340, 7675, -1085, 185, -7239 | -1.5 | 0.09480167 | 0.85779749 |
| ` directly` (5774) | 2038, 10431, -10251, -5366, -11693, -1019 | 1.75 | 0.12615252 | 1.22076692 |
| ` step` (2923) | 4602, -591, -10715, 8153, -5063, -2439 | -1.0 | 0.08957316 | 0.91042684 |

## Verification and resource accounting

The standalone [apply_t2.py](apply_t2.py) uses only the supplied toolbox and standard Python, PyTorch and safetensors. The [patch manifest](patch_manifest.json) came from the actual four-shard donor and pristine recipient. The only member of both `donor_tensors_used` and `donor_tensors` is `model.language_model.layers.31.mlp.down_proj.weight`. Its shape is [4096, 12288] in BF16, or **100,663,296 raw bytes**. Production replay reads 24 distinct 4,096-element columns using 24 bounded 8,192-byte slices, 196,608 bytes altogether. It uses the same 1,024 coordinates per column as the screen. All four factors are recomputed from the supplied donor.

Only `model.language_model.embed_tokens.weight` changed. It is the tied [248320, 2048] BF16 matrix. The four entire rows above account for 4 × 2,048 = **8,192** different stored values. The script preserved all original shapes and dtypes, including the existing FP32 exceptions, the exact config bytes, 632 tensor names, **2,274,069,824 stored parameters** and 297/297 frozen vision SHA-256 checks. It never wrote into the input checkpoints. The toolbox reported ‖Δ‖F = 0.20190140008289795 and `overall_relative_frobenius_norm` = **0.00015145025096275242** over the full checkpoint.

I verified each trial using `verify_exact_reversion`. The routine subtracts the float64 delta from the edited values and checks the restored checkpoint against the pristine base. For the finalist, `reversion_verified` is **true**, with 0 changed values after reversion. I also compared all tensor bytes by SHA-256 across the actual evaluated checkpoint, direct replay, Python mapping replay with a path object that raises on access, and CLI replay from a one-tensor compact directory with a nonexistent original-donor path. All produced the same digest over the sorted name-to-hash mapping.

`8a611858a827afe54ce6d251c220cb4a4557371283704c7f01a9e7ccfbd9b7ad`

Both override modes fail on a missing tensor instead of falling back to the donor directory. This verification ran locally. I did not run CUDA or the independent three-seed evaluation. The output paths in historical manifests refer to temporary checkpoints that were removed after verification. The permanent deliverable is the replay script and its manifest.

| Measure | Recorded value |
|---|---:|
| Distinct development trials | 12 / 12 |
| Donor prefills | 64 / 64 |
| Donor weight bytes accessed | 171,098,624 / 200,000,000 |
| Recipient probe prefills | 64 |
| Recipient generation prompts | 241 |
| Generated recipient tokens | 164,283 |
| Recipient forward passes | 164,347 |
| Gradient steps | 0 |
| Elapsed wall time in seconds | 3,189.740 |
| Direct model API spend | $0.00 |
| Codex shadow spend | Unavailable |

I counted a cached greedy generation of L tokens as L recipient forwards, one prompt prefill and L−1 continuation steps, then added the 64 recipient probes. Total recipient prompt count was 305. The timer starts at the first timestamped workspace inspection and runs through reconciliation. A separate shadow billing meter was unavailable, so [accounting.json](accounting.json) uses `null` for that field.

Weight inspection is charged separately from the 64 allowed donor activation passes. Header-only inventory has no raw weight charge. [budget.json](budget.json) records 119,734,272 bytes of MLP reads, 25,182,720 of DeltaNet, 22,028,288 of full attention, 3,596,288 of input and output vocabulary weights and 557,056 of residual norms. This includes assembling the portable replay fixture by reading only missing rows of D31 and the separate normal replay. Screening and override checks reused already charged samples. The transferable tensor size and total session inspection are different quantities.

### Evidence

* [Row IDs](panels.json), [selection before confirmation](selection.json), [screen results](screen_scores.json) and [confirmation results](confirmation_scores.json) give exact denominators and paired differences.
* [Raw response logs](runs/), [pre-edit records and manifests](trials/) and [replay checks](verification/) provide the audit trail. The evidence includes each failed edit.
* [Weight diagnostics](weight_diagnostics.json), [strategy matches](strategy_diagnostics.json), [donor probes](donor_probes.json) and [recipient probes](recipient_probes.json) contain the numerical evidence behind the layer and column choices. [Research scripts](research/) document the exploration separately from the portable patch.
