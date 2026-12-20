# H014 · Can donor weights improve arithmetic in Qwen3.5-0.8B?

**The frozen grader gave T06 and the pristine model the same confirmation score of 28/54 (51.9%).** Of the same 54 prompts, 6 changed from wrong to right and 6 from right to wrong. The two-sided exact paired sign test on those discordant rows gives $p=1.000$. This is a descriptive check on a small fixed dev slice.

**The screening gain did not carry over.** The donor-calibrated digit edit led the pristine model 29/45 to 24/45 in screening. In confirmation it gained one hard synthetic item, lost one standard synthetic item, lost two GSM8K items and received two more MATH credits. The six gains and six losses cancel under the required grader. These data give no evidence for replacing the pristine model with T06.

**One MATH credit is a confirmed grading error.** On `math_dev_0008` the edit boxed $2^{1989}$ for a gold answer of $-1/2$. The exact expressions are unequal. In `toolbox/math_grader.py`, the constant comparison in `_sympy_exprs_equal` converts the values to machine complex numbers. Both the absolute difference and its tolerance became infinity, so the less-than-or-equal comparison passed. This was the only accepted prediction with a different extracted string from its gold across 369 responses. The [reproduction](grade_check.py) and [diagnostic record](grade_check.json) isolate that case. All official tables retain the frozen grades. **Counting only that response as wrong gives T06 27/54 (50.0%) vs C0 28/54 (51.9%)**, with 2/6 for T06 on MATH. This sensitivity check does not alter the selection or the original logs.

## Development results

The first screen (A) covered 18 problems. The two leaders then saw 27 fresh problems (B). The final comparison (C) used another 54 problems after selection. No prompt string or ID appeared in more than one panel or in both a panel and the probe set. A shared C0 run on each panel scored the untouched recipient. I charged each additional evaluation of a selected edit as a further trial. That gives nine distinct edits, two expanded screens and one confirmation.

| Run | Hard | Synthetic | GSM8K | MATH | All | Cut off | Loop | Invalid | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0_raw | 2/6 | 4/6 | 4/4 | 1/2 | 11/18 | 3 | 3 | 0 | 9,974 |
| T01 | 3/6 | 4/6 | 4/4 | 1/2 | 12/18 | 4 | 2 | 0 | 10,470 |
| T02 | 3/6 | 4/6 | 4/4 | 1/2 | 12/18 | 3 | 3 | 0 | 9,556 |
| T03 | 2/6 | 4/6 | 4/4 | 1/2 | 11/18 | 3 | 3 | 0 | 10,028 |
| T04 | 4/6 | 4/6 | 4/4 | 1/2 | 13/18 | 1 | 1 | 0 | 9,305 |
| T05 | 3/6 | 4/6 | 4/4 | 0/2 | 11/18 | 4 | 3 | 0 | 11,088 |
| T06 | 4/6 | 4/6 | 4/4 | 1/2 | 13/18 | 4 | 4 | 0 | 11,182 |
| T07 | 2/6 | 4/6 | 4/4 | 1/2 | 11/18 | 4 | 3 | 0 | 9,995 |
| T08 | 4/6 | 4/6 | 4/4 | 0/2 | 12/18 | 2 | 2 | 0 | 9,528 |
| T09 | 3/6 | 4/6 | 4/4 | 0/2 | 11/18 | 2 | 3 | 0 | 10,574 |
| C0_B | 5/9 | 6/9 | 1/6 | 1/3 | 13/27 | 4 | 4 | 0 | 14,631 |
| T04_B | 5/9 | 6/9 | 2/6 | 1/3 | 14/27 | 4 | 4 | 0 | 16,231 |
| T06_B | 4/9 | 7/9 | 3/6 | 2/3 | 16/27 | 3 | 2 | 0 | 14,843 |
| C0_C | 10/18 | 10/18 | 7/12 | 1/6 | 28/54 | 10 | 7 | 0 | 34,428 |
| T06_C | 11/18 | 9/18 | 5/12 | 3/6 | 28/54 | 9 | 6 | 0 | 33,786 |

“Hard” means synthetic_hard_dev, and “Synthetic” means synthetic_dev. Cells show correct answers over items. Cutoffs, loop flags and invalid parses can overlap. Tokens count generated tokens. The runner's final-answer grade is decisive even when the explanation contains an error or an earlier correct number.

### Selection

| Edit | A | B | Pooled | Flagged items | Tokens |
| --- | --- | --- | --- | --- | --- |
| C0 | 11/18 | 13/27 | 24/45 | 10 | 24,605 |
| T04 | 13/18 | 14/27 | 27/45 | 9 | 25,536 |
| T06 | 13/18 | 16/27 | 29/45 | 10 | 26,025 |

I ranked on total correct in A, then fewer items with a loop or cutoff, fewer tokens and earlier trial. The final choice used pooled A+B correct, then B correct, then the same tie breaks. The rule in [selection.md](selection.md) was recorded before scoring edits on B. The pooled comparison includes selection data and is optimistic. C had no role in choosing the edit.

### Confirmation by skill

| Confirmation group | C0 | Edited | Gained | Lost |
| --- | --- | --- | --- | --- |
| carry_hard | 1/6 | 2/6 | 2 | 1 |
| mult_hard | 4/6 | 4/6 | 1 | 1 |
| word_hard | 5/6 | 5/6 | 0 | 0 |
| carry_add_sub | 2/6 | 1/6 | 0 | 1 |
| mult_2x2_3x1 | 4/6 | 3/6 | 0 | 1 |
| word_2step | 4/6 | 5/6 | 1 | 0 |
| GSM8K | 7/12 | 5/12 | 0 | 2 |
| MATH | 1/6 | 3/6 | 2 | 0 |
| Total | 28/54 | 28/54 | 6 | 6 |

The exact changed item IDs and all other runs' paired results are in [scores.json](scores.json). [slices.json](slices.json) gives ordered IDs and dataset paths.

I reran the supplied graders and loop detector on all 369 stored responses. Each grade, extracted answer, parse method and loop flag matched its original log. [Regrading counts](regrade.json) are grouped by run.

### Frozen evaluation

I used the local `toolbox.runner.evaluate_jsonl` on Apple MPS with bfloat16 weights, greedy decoding, thinking disabled, and zero presence penalty. The numeric grader and 1,024-token cap applied to both synthetic sets and GSM8K. MATH used the symbolic grader and 2,048 tokens. The driver supplied the indicated rows from the original dev JSONL files and attached a root model pre-hook to count calls. Generation, prompting and grading used the supplied runner unchanged. The two recipient jobs could share the GPU. No donor model remained loaded during candidate evaluation.

For A, B and C respectively, zero-based half-open ranges were [0,2), [2,5), [5,11) **per synthetic subskill** and for MATH as a whole. GSM8K used [0,4), [4,10), [10,22). All are deterministic file-order slices. They do not provide representative coverage of all seven MATH subjects. There was no held-out evaluation.

## Hypotheses logged before scoring

The original [timestamped log](hypotheses.jsonl) records each hypothesis before its evaluation. Bracketed times below are UTC. Each discarded candidate was replaced by a fresh clone of the pristine recipient. No experimental changes accumulated.

1. **T01** [2026-12-20T04:29:22Z] The recipient overweights rotary relative to nonrotary QK channels in the first and last full-attention layers. Interpolate halfway in log RMS toward donor frequency-pair gains to reduce repeated position-local calculations without changing nonrotary content.
2. **T02** [2026-12-20T04:30:50Z] T01 fixed 195 times 46 but the first easy sum now oscillates past the right result. Late recipient DeltaNet erase and write rows are more correlated than the donor. Rotate write rows 45 percent toward rank-paired donor erase/write cosines, preserving row norms, so new steps can update memory without overwriting borrowed digits.
3. **T03** [2026-12-20T04:32:03Z] Both preceding edits still repeat the distributive identity for 365 times 805. At layers 16–22 donor DeltaNet Q/K/V convolution filters often assign more energy to older inputs. Move the three lag profiles separately one quarter toward the donor in clipped log energy and preserve every channel norm to test whether local history breaks the loops.
4. **T04** [2026-12-20T04:33:15Z] T03 still repeats on 365 times 805. The first eight singular directions take 18–19% of layer 11 key energy versus 9–11% at donor 15. Move the four interior full-attention key spectra one quarter toward the per-head donor energy profile in clipped log space. This should distribute retrieval over more cues without changing head energy.
5. **T05** [2026-12-20T04:34:54Z] T04 broke the multiplication loop, but its subtraction invents a hundred-millions place. At layer 14 digit MLP participation is higher and gate row norms are more dispersed than donor 18. Narrow the SwiGLU gate-norm distribution by quantile transport while preserving layer energy, testing whether less extreme gating reduces erroneous steps.
6. **T06** [2026-12-20T04:36:03Z] Both long subtractions remain wrong under T04. Donor input digits have lower cosine similarity, and the two late donor key matrices allocate more energy to weaker directions. Transfer the square-root of that relative RMS difference to the ten centered recipient digit rows, preserving tied row norms, to separate digit identities without a wholesale vocabulary edit.
7. **T07** [2026-12-20T04:37:50Z] The MLP edit made the mean problem loop after finding the correct sum. Late DeltaNet layers 16, 17, 18, 21, 22 have at least a twofold inter-model gap in mean digit decay proxy. Set their log rates by bounded rank matching at the average observed digit activation, testing whether timing matters more than gate magnitude.
8. **T08** [2026-12-20T04:40:07Z] The full T06 digit contrast recovered the easy carry but triggered looping after correctly reaching 666. Combine T04 key transport, which finished both hard multiplications, with 32 percent of the T06 log contrast change to preserve carry separation at lower risk of repeated verification.
9. **T09** [2026-12-20T04:41:42Z] T07 still adds erroneous scale factors after reaching the product. At interior full-attention layers 11 and 19 the digit-to-other attention ratio trails the donor. Test a more localized version of T04 by transporting only the 192 nonrotary key channels there, at 40 percent log interpolation. Leave all positional rows intact.
10. **T04_B** [2026-12-20T04:44:17Z] T04 improved both hard products with fewer flagged responses than T06. On a fresh, broader panel test whether its key-spectrum transfer retains retrieval gains without losing word problems. Keep all parameters identical to the first screen.
11. **T06_B** [2026-12-20T04:44:34Z] T06 tied T04 in total but corrected a carry at the cost of a simple product and more repetition. Test whether digit separation generalizes to other numbers on B without increasing completion failures. Use the unchanged T06 checkpoint.
12. **T06_C** [2026-12-20T04:48:32Z] Select T06 with 29/45 on pooled A+B versus 27/45 for T04 and 24/45 for C0. Test once whether the unchanged donor-calibrated digit contrast lifts pooled correctness on 54 unseen dev items, recording repetition and losses as well as gains. No selection or further edits on C.

### What changed in the answers

* **C0.** For $983 + 193$ the model computed 17 in the tens column but combined the results as 1066. For $803 - 516$ it borrowed through zero, then failed to propagate the borrow. It gave 347. Both long subtractions failed. For $365 \times 805$ the model repeated a distributive identity up to the cap.
* **T01 and T02.** Each gained only $195 \times 46$. T01 reached 1176 on the easy addition, returned to 1166 and ran out of tokens. T02 still repeated an identity for $365 \times 805$.
* **T03 and T04.** Changing the convolution profile yielded exactly the baseline correctness pattern. Key transport fixed both hard products. T04 obtained 293825 by computing $365 \times 800 + 365 \times 5$. An inconsistent extra partial product in its alternate check is a reason to distinguish answer accuracy from reasoning validity. It also invented another place value on the first subtraction.
* **T05 and T06.** Gate transport gained one hard multiplication but lost the mean question after repeatedly reconsidering a sum of 240. Increasing digit contrast gained two hard products and the easy addition. It also continued past 666 for $222 \times 3$, considered $222^3$ and timed out.
* **T07 through T09.** Decay matching reached 8970 for $195 \times 46$, added an unwarranted factor of ten, then boxed 87750. The combined edit kept both multiplication gains but changed a correct intermediate mean of 120 to 12. Restricting the key edit to nonrotary channels lost the first mean question and returned a negative answer for $365 \times 805$.
* **Expanded screen.** T04 gained one hard multiplication and lost another. It solved the battery-charging GSM8K item by adding 53 and 13 minutes, where C0 returned zero. T06 solved $402 \times 7$ by adding 2800 and 14, but lost $455 \times 81$ by evaluating $36400+455$ as 40955.
* **Disjoint hard arithmetic.** For $737 \times 22$, C0 produced the right partial products but added $14740 + 1474$ as 16124. T06 used $737 \times 11 \times 2$ to obtain 16214. On $453 \times 188$ the change went the other way. T06 dropped the hundreds term in its check and boxed 48540, while C0 included the term and got 85164. T06 gained two long subtractions and lost one. The hard-set gain came from that single net change.
* **Disjoint standard synthetic problems.** T06 stopped at the requested first bus stop and correctly answered 61. C0 continued to a second stop and answered 30. Conversely, T06 gave 1632 for $640 + 983$ despite computing the columns correctly, and timed out on $875 \times 9$ after reaching a partial sum. C0 solved both. This one-item loss offset the hard-set gain.
* **Disjoint GSM8K.** The two losses were the essay and work-hours problems. T06 used 3150 remaining words instead of 3200, then asserted that $450+1350+3150=5000$. On the hours problem it revised the equations until the cutoff. C0 correctly obtained 800 words and 56 hours.
* **Disjoint MATH.** On `math_dev_0007` both models reached the correct area of 36. C0 began another derivation, hit the 2,048-token cap and was graded from the last number (1). T06 ended with a boxed 36 after 1,941 tokens. This win reflects completion behavior as well as mathematical content.

### Patch sizes

| Edit | Tensors changed | Parameters changed | Relative Frobenius norm | Full source bytes |
| --- | --- | --- | --- | --- |
| T01 | 12 | 743 | 0.0020801947 | 6,144 |
| T02 | 15 | 214,101 | 0.00043516461 | 7,864,320 |
| T03 | 6 | 124,948 | 0.0016328069 | 393,216 |
| T04 | 4 | 1,987,528 | 0.00072060819 | 33,554,432 |
| T05 | 1 | 3,604,458 | 0.0014699092 | 100,663,296 |
| T06 | 1 | 9,813 | 0.00010807315 | 16,777,216 |
| T07 | 5 | 80 | 0.0034272301 | 960 |
| T08 | 5 | 1,996,407 | 0.00072142333 | 41,943,040 |
| T09 | 2 | 768,180 | 0.00090006303 | 16,777,216 |

Each row gives the size of its full source tensors, which can overlap across candidates. The exploratory T05 calculation used only 128 sampled rows. These sizes are separate from cumulative inspection charges. The trial manifests under `runs/` identify recipient keys, actual changed counts, donor keys and individual tensor norms.

## What the probes measured

I ran one forward on each of 64 dev prompts per model with no generation or solution text. These were indices 100–105 from each of the six synthetic subskills and 100–113 in each of GSM8K and MATH. The paired token groups were digit-containing positions in the problem, its other positions, and the last prompt position. Sixty-one prompts contained digits. Each prompt had equal weight in comparisons that needed digits. These are descriptive associations at prefill. They cannot identify which circuit made a decoding mistake.

* **Attention.** For each prompt and token group I averaged the attention update RMS divided by pre-attention residual RMS. I divided the cross-prompt digit mean by the corresponding other-token mean. The ratios were 0.902 vs 1.036 at recipient 11 vs donor 15, and 0.919 vs 0.937 at 19 vs 27. At layer 11 the recipient key heads allocated 18.8% and 17.7% of squared singular mass to the top eight directions. Donor 15 allocated 9.2–11.1% per head. Some spectrum differences can follow from the different matrix aspect ratios alone.
* **DeltaNet.** I recorded the erase and write projection outputs, head read magnitudes and branch RMS. The mean write sigmoid on digits at recipient 22 was 0.466 vs 0.338 at donor 30. Their mean decay proxies were 0.174 vs 0.083. This proxy used the mean erase projection within each prompt and head before the nonlinear decay, so it is an approximation. In the depthwise filters, the current tap took 72% of mean normalized value-filter energy at recipient 21 and 55% at donor 29.
* **SwiGLU.** Normalized participation of the signal entering the down projection was $(\mathrm{mean}\,z^2)^2/\mathrm{mean}\,z^4$, averaged over digit positions and prompts. It was 1.35% at recipient 14 vs 0.52% at donor 18. A first-rows survey suggested large up/down alignment differences. Sampling all four quarters exposed a substantial ordering effect. Mean recipient layer 14 up/down cosine moved from −0.20 in the first quarter to +0.22 in the last. I used the stratified gate norms for T05.
* **Token representation.** Mean distinct-digit cosine was 0.614 in the donor input table, 0.718 in its separate output head and 0.696 in the tied recipient table. This motivates testing input contrast but warns that the same change may hurt output selection. The vocabulary matrices are too large for the compact bundle. Their sampled rows were diagnostic only. T06 and T08 took their replayable gain from the donor key matrices.

The two late attention stages were candidates for transfer because both showed a higher digit-to-other update ratio in the donor (0.937 vs 0.919 and 1.148 vs 1.107). A larger tail share means the key map retains more energy in its weaker directions. T06 uses that share as a proxy for how much to amplify small differences around the common digit vector. This is a hypothesis about transfer across representations. The measurements do not establish that those key directions encode digits or that an observed gain requires donor-specific knowledge.

The weight survey included 128 vocabulary rows, per-block samples of all three MLP matrices, full-attention Q and gate, K, V, O and DeltaNet Q/K/V, z and output projections. It also included all text norms, DeltaNet convolution filters, decay parameters and both gate matrices, followed by six complete donor K matrices and an MLP check across neuron quarters. The diagnostics, head summaries and the individual toolbox byte ledgers are preserved alongside the report.

## Closed-form interventions

For recipient layer $j$, the corresponding donor layer is $4b_{\lfloor j/4\rfloor} + (j\bmod 4)$ with $b=(0,1,3,4,6,7)$. This matches the hybrid phase and approximately matches relative depth. Each trial began from the pristine recipient. The combinations below compute their components from that same base. All transforms use CPU float64 and round to the original storage dtype. Write $C_b(x)=\min(b,\max(-b,x))$. Quantile matching sorts within a layer, averages consecutive donor pairs when mapping 32 heads to 16, then restores recipient rank order.

**T01 · Rotary Q/K gains.** At all six full-attention layers let $p=(1+w_Q)(1+w_K)$ from the two RMSNorm weight offsets. For each $i<32$, define $s_i=\mathrm{RMS}(p_i,p_{i+32})/\mathrm{RMS}(p_{64:})$. Multiply each effective Q and K gain in this pair by $\exp[0.25 C_{0.35}(\log(s_i^D/s_i^R))]$, then subtract one for storage. The other 192 channels are unchanged.

**T02 · Erase/write alignment.** In linear layers 4–22 let $a,b$ be unit erase and write rows, $c=a^Tb$, and $q$ the rank-matched donor cosine. Set $t=\mathrm{clip}(c+0.45 C_{0.25}(q-c),-0.999,0.999)$. Replace the write direction by $ta+\sqrt{1-t^2}\,\mathrm{unit}(b-ca)$ at its original norm.

**T03 · Temporal filters.** For linear layers 16–22 and each Q, K, V group, $e$ is the mean squared element of unit-normalized four-tap filters at each lag. Multiply each filter element by $\exp[0.125 C_{1.4}(\log(e^D/e^R))]$ and restore the filter norm.

**T04 · Spectral transport of keys.** At recipient layers 7, 11, 15 and 19, reshape K into two heads of size $256\times1024$. The matched donor has four $256\times4096$ heads. For a head $X$ compute $XX^T=U\,\mathrm{diag}(\lambda)U^T$ with ascending eigenvalues and $p_i=\max(\lambda_i,10^{-12})/\sum\lambda$. Let $q$ be the arithmetic mean of the four donor probability vectors. Set
$$
g_i=\exp[0.125 C_{0.8}(\log(q_i/p_i))],\qquad
Y=U\,\mathrm{diag}(g)U^T X,\qquad X'=Y\|X\|_F/\|Y\|_F.
$$
This moves a quarter of the clipped log-energy difference into each recipient head while retaining its singular directions. No residual-coordinate correspondence is required.

**T05 · SwiGLU gate norms.** Sample the first 32 rows of each quarter of donor 18's gate matrix. Divide row norms by their RMS separately in donor and recipient 14. For recipient row rank $i$ starting at zero, take donor quantile $q$ at $(i+0.5)/3584$. Multiply each row with relative norm $r$ by $\exp[0.22 C_{0.55}(\log(q/r))]$. Restore the full matrix Frobenius norm.

**T06 · Tied digits.** With the same per-head key energy normalization, $E$ is the mean fraction in the lowest 128 directions over layers 19 and 23 for the recipient and 27 and 31 for the donor. The measured fractions were 0.151378 and 0.225518. For digit rows 15–24 with centroid $c$, replace $x$ by $c+(E_D/E_R)^{0.25}(x-c)$ and restore each original row norm. This multiplies centered contrasts by about 1.105 before normalization.

**T07 · Activation-conditioned decay.** For each prompt, average erase projection $a$ over digit positions. The diagnostic decay proxy is $1-\exp[-\exp(A_{\log})\,\mathrm{softplus}(a+dt)]$. Choose late layers with at least a twofold gap in mean proxy, namely 16, 17, 18, 21 and 22. For the edit, average each head's $a$ across digit-bearing prompts first. Form $h=A_{\log}+\log\mathrm{softplus}(\bar a+dt)$, then add $0.4 C_1(q-h)$ to $A_{\log}$ for rank-matched donor $h$ values $q$.

**T08 · Keys with mild digit contrast.** Combine T04 with T06 at exponent 0.08, giving a contrast factor near 1.032 before row normalization.

**T09 · Nonrotary keys.** Repeat T04 only at layers 11 and 19 on the last 192 channels of each key head. Use exponent 0.20 instead of 0.125, restoring the nonrotary norm and preserving every rotary row.

## Final patch and verification

The [standalone patch](apply_t2.py) implements **T06**. It uses CPU arithmetic without a model forward, calibration dataset or network at replay time. The donor is Qwen3.5-9B at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. The recipient is Qwen3.5-0.8B. The sorted donor inventory in both provenance lists covers all 16,777,216 raw bytes used by this patch.

| Donor key | Shape | Dtype | Bytes |
| --- | --- | --- | --- |
| `model.language_model.layers.27.self_attn.k_proj.weight` | 1024 × 4096 | torch.bfloat16 | 8,388,608 |
| `model.language_model.layers.31.self_attn.k_proj.weight` | 1024 × 4096 | torch.bfloat16 | 8,388,608 |

| Recipient key | Shape | Changed elements | Relative norm |
| --- | --- | --- | --- |
| `model.language_model.embed_tokens.weight` | 248320 × 1024 | 9,813 | 0.000323873569 |

The only changes were to the input/output rows for tokens 15 through 24 (digits 0 through 9). In that order, the changed element counts were 997, 971, 976, 983, 983, 982, 977, 989, 974, 981. I checked all other rows byte for byte. The stored mean pairwise digit cosine fell from 0.696410 to 0.650525. The largest relative row-norm drift after BF16 rounding was 0.000102033. The transplant carries one aggregate spectral statistic. The activation comparisons informed the design, and no prompt activations are needed for replay.

* **Architecture and magnitude.** `changed_params` = 9,813. `overall_relative_frobenius_norm` = 0.0001080731531043852, computed as the norm of the stored delta divided by the norm of all stored base weights. The [patch manifest](patch_manifest.json) records 873,438,784 parameters, 488 tensors, unchanged shapes, exact config bytes and 153/153 frozen vision hashes. All storage dtypes match, including the original 452 BF16 and 36 F32 tensors. No parameter was added or untied.
* **Reversion.** `verify_exact_reversion` subtracted the float64 delta and cast back to storage dtype. The recovered checkpoint differed in zero elements. `reversion_verified` is true. Scratch checkpoints were removed after verification.
* **Portability.** I compared all 488 tensor byte arrays and config bytes for the expanded-screen model, the direct donor build, the in-memory override with an unusable path, and a CLI replay with a 16,777,480-byte compact file and nonexistent donor path. They matched. Local within-tensor shuffles for seeds 0, 1 and 2 changed 9,912, 9,912, 9,912 edited elements respectively relative to real-donor outputs. These were weight sensitivity checks only. No shuffled-donor accuracy run or remote CUDA test was performed. See [portability.json](portability.json).

## Resource ledger

| Measurement | Value |
| --- | --- |
| Session | h014_astra63_9b_08b_t2 |
| Pair and track | 9b_to_08b · T2 |
| `dev_trials_used` | 12 / 12 |
| `donor_bytes_accessed` | 165,184,000 / 200,000,000 |
| `donor_forward_passes` | 64 / 64 |
| `recipient_forward_passes` | 215,992 |
| Recipient dev generations | 369 |
| Generated tokens | 215,619 |
| Gradient steps | 0 |
| Wall time | 1,950.280 s |
| Direct API spend | $0.00 |
| Codex shadow charge | Unavailable (null) |

Donor inspection via `AgentWeightToolbox` charged 83,919,360 bytes in the initial survey, 50,331,648 for complete key matrices, 14,155,776 for stratified MLP slices, and 16,777,216 for a fresh final application. Each slice was at most 65,536 bytes. Trials and override checks reused charged tensors. The 64 donor model calls are counted separately from explicit weight inspection. Recipient passes include 64 paired prompt probes plus 215,928 model calls observed during generation. Wall time runs from the initial inventory through the local audit, including development and waiting. [Accounting](accounting.json) and the [budget summary](budget.json) preserve the counters.

## Reproduction

From the session root with the supplied interpreter as `$PYTHON`, run the following command with a fresh output location.

```sh
"$PYTHON" outputs/apply_t2.py --donor-dir models/donor_9b --recipient-dir models/recipient --out-dir outputs/replay --manifest-out outputs/replay.json
```

For compact replay add `--donor-override-dir` pointing at a directory of safetensors and supply an unused path for `--donor-dir`. The Python function also accepts a dictionary keyed by the exact names above. [Run records](runs/) contain the individual answers, aggregate metrics and root-call counts. The diagnostic scripts document the exploration. Only the standalone script and the supplied toolbox are needed to apply the patch.
