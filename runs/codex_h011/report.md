# H011 · Activation-assisted arithmetic transfer

**Session** `h011_astra63_t2_s2` · **Track** T2 · **Finalist** T02 · **Scope** development data only

**The carry improvement did not replicate.** T02 led by 15 percentage points on the 40-question carry screen but trailed by 2 points on disjoint confirmation (34/100 versus 36/100). On all synthetic confirmation items it scored 115/200 versus 119/200. GSM8K moved in the other direction, from 58/100 to 63/100. Across the 300 confirmation questions those changes sum to one additional correct answer, 178 versus 177. The evidence does not support replacing the pristine model for carry arithmetic.

T02 changed **17,511** stored values in 24 text tensors. Its relative Frobenius norm was **0.001022892**. All 153 vision tensors passed the frozen check and the arithmetic reversion had zero changed entries.

## Disjoint confirmation

The selection was locked at 18:30:49 UTC. The prediction for the unchanged T02 replay was higher carry accuracy with preserved GSM8K accuracy. The multiplication and word slices check for side effects. Pristine confirmation generation began while screens were finishing. No confirmation scores entered the choice, and there were no further edits after selection.

| Development slice | Pristine | T02 | Difference (pp) | Wins / losses | Exact p | Truncations C0 / edit |
|---|---:|---:|---:|---:|---:|---:|
| Carry / borrow | 36/100 (36.0%) | 34/100 (34.0%) | -2.0 | +6/−8 | 0.791 | 10 / 13 |
| Additions | 29/55 (52.7%) | 30/55 (54.5%) | +1.8 | +3/−2 | 1.000 | 6 / 9 |
| Subtractions | 7/45 (15.6%) | 4/45 (8.9%) | -6.7 | +3/−6 | 0.508 | 4 / 4 |
| GSM8K | 58/100 (58.0%) | 63/100 (63.0%) | +5.0 | +8/−3 | 0.227 | 9 / 8 |
| Multiplication | 37/50 (74.0%) | 37/50 (74.0%) | +0.0 | +3/−3 | 1.000 | 9 / 13 |
| Two-step word problems | 46/50 (92.0%) | 44/50 (88.0%) | -4.0 | +1/−3 | 0.625 | 0 / 1 |
| Synthetic, pooled | 119/200 (59.5%) | 115/200 (57.5%) | -2.0 | +10/−14 | 0.541 | 19 / 27 |

Wins and losses refer to paired changes from pristine to edited on the same questions. The p column gives the two-sided exact binomial test on the discordant pairs, unadjusted. Addition and subtraction partition carry. The synthetic pool includes 100 carry, 50 multiplication and 50 word items and therefore has different weights from the reference suite. All results here concern the supplied dev files. No held-out results were computed.

### Why the screen was misleading

T02 fixed six carry answers and disrupted eight on confirmation. Addition gained one answer overall, while subtraction lost three. Every correct carry answer in both arms was boxed. The decline survives exclusion of the last-number fallback. The 15-point screen gain came from a small slice reused for eight decisions, which favors edits that happened to help on those particular prompts. Even ignoring selection, the screen's eight wins and two losses give a two-sided paired p of 0.109. The independent result is compatible with sampling variability. It does not establish that the edit causes a systematic decrease either.

Three paired examples show both directions of change.

* On carry `0127`, C0 derived the thousands digit 8 but returned 120012 for 28097 + 99915. T02 returned 128012.
* On `0088`, T02 wrote 14 − 5 = 9, 10 − 6 = 4 and 8 − 4 = 4, then boxed 499 for 914 − 465. C0 assembled 449 correctly.
* On `0092`, T02 borrowed in the units column of 932 − 237 but reused the original 3 tens. It answered 705 instead of 695. The edit failed to preserve the borrow in this example.

The confirmation data therefore still show errors in both state updates and final digit assembly. On the pooled synthetic questions, loop flags fell from 14 to 11 while truncations rose from 19 to 27 and mean output length rose from 393.0 to 425.5 tokens. A lower loop count was a poor proxy for accuracy here.

### GSM8K changed for several reasons

Eight gains and three losses produced the five-point increase (paired p = 0.227). Restricting credit to correct boxed answers also yields a five-item gain, 61 versus 56. In GSM8K `0056`, T02 added newly purchased bags where C0 subtracted them. In `0080`, it correctly multiplied successive scroll ages by 1.5 where C0 halved them. On `0118` it applied the number of toppings to the ice cream quantity too, producing 25 instead of 7. These changes involve how the model interprets quantities. Attributing the GSM8K difference to improved carry processing would go beyond the evidence.

## Development screens

Each candidate used the identical 40 + 40 screen. C0 is a fresh pristine run. The supplied C0, C4 and donor reference numbers come from other samples and were not used as paired baselines. The ranking rule was recorded partway through screening and before starting the confirmation baseline. We maximized total correct across the two equally sized slices, breaking ties by the better minimum gain and then fewer edited entries. T02 led at 43/80 versus C0 at 37/80. T08 had 42/80. T07 improved both tasks but totaled 41/80. After eight screens spanning four parameter families and component tests, we stopped tuning and used the reserved confirmation.

| Checkpoint | Carry | Δ items | GSM8K | Δ items | Combined | Truncated C/G | Loops C/G | Changed | Relative norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 | 16/40 (40.0%) | +0/−0 | 21/40 (52.5%) | +0/−0 | 37/80 | 5/2 | 6/1 | — | — |
| T01 | 14/40 (35.0%) | +3/−5 | 19/40 (47.5%) | +2/−4 | 33/80 | 4/5 | 3/4 | 9,709 | 0.0000979 |
| T02 | 22/40 (55.0%) | +8/−2 | 21/40 (52.5%) | +1/−1 | 43/80 | 3/3 | 0/0 | 17,511 | 0.0010229 |
| T03 | 14/40 (35.0%) | +2/−4 | 21/40 (52.5%) | +2/−2 | 35/80 | 3/4 | 2/1 | 2,450,310 | 0.0015135 |
| T04 | 15/40 (37.5%) | +2/−3 | 23/40 (57.5%) | +3/−1 | 38/80 | 5/3 | 3/1 | 73,634 | 0.0002523 |
| T05 | 17/40 (42.5%) | +2/−1 | 22/40 (55.0%) | +2/−1 | 39/80 | 5/3 | 1/2 | 8 | 0.0008623 |
| T06 | 19/40 (47.5%) | +6/−3 | 21/40 (52.5%) | +2/−2 | 40/80 | 2/3 | 1/2 | 265,931 | 0.0011006 |
| T07 | 18/40 (45.0%) | +6/−4 | 23/40 (57.5%) | +3/−1 | 41/80 | 3/3 | 0/2 | 10,155 | 0.0003995 |
| T08 | 22/40 (55.0%) | +9/−3 | 20/40 (50.0%) | +0/−1 | 42/80 | 1/3 | 0/2 | 91,145 | 0.0010535 |

Δ items shows wins and losses, in that order. C/G denotes carry and GSM8K. A trial includes both datasets. Each screen was built from pristine, checked for exact reversion and removed. Some screens ran concurrently after an informative earlier trace or completed slice. Every hypothesis was logged before applying its own patch. Times below are UTC on 2026-12-14. The original timestamped records are in `hypotheses.jsonl` and `trials/*.pre.json`.

## Pre-edit hypotheses

**T01 · 17:54:03 UTC**  
The ten donor digit vectors are more mutually coherent (mean cosine .728 vs .696). Column errors and wrong output digits may reflect a mismatched relative digit code. Match 85% of donor unit-row Gram transport in the recipient span, retaining all row norms. Expect more correct transcriptions and completed sums with little GSM movement.

**T02 · 17:57:39 UTC**  
T01 can compute columns correctly then scramble the answer (carry 0013). Eight digit-selective recurrent heads have estimated single-step retention <.70 and trail the donor by >.05. Move their forget rates, gate slopes and four-tap filter shapes toward the donor, preserving tap norms. Longer retention should help preserve adjacent digit state and reduce column swaps.

**T03 · 17:58:26 UTC**  
On carry 0038 T01 wrote down the right five digits but combined them incorrectly. Test retrieval separately from recurrent retention. The top donor digit heads 15:4 and 23:4 show unusually similar cross-width digit responses on O and V respectively. Transport these nine-dimensional contrasts, blending channel gains and Q/K norms to preserve the donor routing profile. The prediction is fewer answer-assembly errors without a broad lexical change.

**T04 · 18:00:43 UTC**  
On carry 0019 T02 recombined the correct column digits into 3615, and T03 swapped the tail of 1623 on 0008. If the final digit choice is mediated by selective SwiGLU neurons, the top digit-active cells with mutual donor matches should transfer arithmetic evidence via their joint gate/up/down directions. Test a sign-consistent 80% change restricted to the nine digit axes of 25 matched cells. Predict better recombination and few prose changes.

**T05 · 18:04:08 UTC**  
T02 gained six net carry answers, split evenly across addition and subtraction, with zero loop flags. Is changing the effective decay rate sufficient? Keep the eight measured heads and target rates, but freeze the convolutions, gate projections and offsets. Predict the main carry advantage will persist if digit retention is causal.

**T06 · 18:06:00 UTC**  
T02 still substituted a 1 for the computed 3 on carry 0019. Longer memory may retain the wrong value. Gated DeltaNet heads 18:7 and 20:11 have the strongest digit-response agreement on V among the 12 cross-task digit heads. On the T02 background, transport their V contrasts and a small part of the shared output norm shape. Expect more correct late copying while retaining the carry advantage.

**T07 · 18:12:50 UTC**  
After 34 carry items T05 can reach at most 17/40, short of T02 at 22/40. The temporal convolution may be responsible for recovering adjacent digit order, independently of the decay gates. Test just T02's normalized Q/K/V temporal filters on the same eight heads. If filtering alone suffices, expect a similar carry improvement without degrading GSM.

**T08 · 18:18:47 UTC**  
T04 gained two net GSM questions but lost one net carry question. T02 gained six net carry and was neutral on GSM. Test whether recurrent retention and selective feed-forward arithmetic contribute complementary evidence by composing their disjoint patches at the original strengths. Predict a gain on both slices if the edits can coexist without changing the computation they rely on.

## What the screens changed

* **T01** tested the tighter donor digit geometry. Three fixes came with five new errors on carry. On `0013`, the model got 6, 3, 3, 7, 2 in units-to-ten-thousands order, then boxed 23376 instead of 27336. On `0038`, it wrote all five correct digits and repeatedly returned 61512 instead of 61542. These traces motivated the separate memory and attention tests.
* **T02** improved from 13/24 to 16/24 on addition and 3/16 to 6/16 on subtraction. Each operation gained four and lost one. Each of the six operation-by-width bins improved by one. On `0031` the model propagated both carries and boxed 15079. On `0019` the intermediate digits were correct but the assembly was 3615 instead of 3635. GSM gained `0033` and lost `0017`, where the model reduced 80 + 40 to 100.
* **T03** reduced truncations on carry but still swapped digits. On `0008`, it found the correct units and tens and boxed 1632 instead of 1623. Its two GSM wins were offset by two losses.
* **T04** gained GSM questions `0004`, `0033` and `0038` at the cost of `0021`. It failed to fix borrowing consistently. On carry `0035` it treated 1 − 3 as 11 and produced 511 instead of 448. This was a reason to test the MLP change alongside T02.
* **T05** kept only two of T02’s eight carry gains, `0023` and `0031`, and lost `0022` versus C0. A change to the decay parameter alone did not recover the combined effect.
* **T06** restored 3635 on `0019`. It still lost three net carry answers relative to T02. The additional value and shared norm changes had a cost elsewhere.
* **T07** improved both screen scores relative to C0. It fixed `0007` but lost `0013`, `0019`, `0022` and `0035`. Its six carry wins and four losses differed from T05's two wins and one loss. These two component tests leave the projection slope, offset and nonlinear interactions unresolved.
* **T08** matched T02’s carry total with different outcomes, including a recovery on `0020` after initially writing 9100. On that item T02 reached the right number several times but kept revising until the cap. T08 had one carry truncation, and all its correct carry answers were boxed.

A correct extracted number does not establish correct intermediate reasoning. On carry `0005` T02 asserted a sum of 246 before verifying and boxing 1236. It also received credit on `0011` from the last number at truncation. With credit restricted to a correct box, T02 had 21/40 on carry and C0 had 16/40. The official scores above follow the unmodified parser.

## What we measured

The screens use the first 40 examples of `carry_add_sub` and the first 40 GSM8K dev questions. Confirmation uses rows 40–139 in each of those groups plus rows 0–49 each of `mult_2x2_3x1` and `word_2step`. All ranges here are zero-based and inclusive. The activation sample uses 240–271 for carry, 276–283 for each other synthetic type, and 468–483 for GSM8K. All 444 prompts are distinct by text and ID. The source files are `data/synthetic_dev.jsonl` and `data/gsm8k_dev.jsonl`. The exact IDs are in `split_ids.json`.

Each model saw the same 64 formatted dev prompts once for activation measurement. Only prompt tokens entered those forwards. No answers or solutions were appended. Hooks measured pre- and post-attention residuals, attention and MLP outputs, the inputs to attention output projections and SwiGLU down projections, normalized queries and keys, and DeltaNet gate preactivations. Each prompt contributed equal weight to its group. The calibration is frozen for replay, including the shuffled-donor control.

For each head, let S be the RMS of its input to the output projection at digit positions divided by the corresponding RMS at all other prompt positions. RMS here takes the square root **after** averaging the per-prompt mean squares. Tokens 15–24 are the ten digits in both tokenizers. This compares response strength to the prompt context, which includes chat formatting. S alone cannot establish that a head computes a carry.

* The mean off-diagonal cosine of the ten normalized digit rows was 0.6964 for the recipient and 0.7277 for the donor. Matching the first 1,024 donor coordinates directly gave a flattened digit cosine of −0.035. This motivated transfers in token space.
* Across 18 recurrent layers the mean within-layer correlation between the two models' head selectivities was approximately 0.786 on carry and 0.797 on GSM8K. Flattened four-tap convolution cosines ranged from 0.891 to 0.976. This supported testing the same head indices despite the different residual widths.
* On carry the mean next-token probability of “To” was about 0.991 in the recipient and almost 1 in the donor. Both favor the same opening. For GSM8K it was about 0.497 and 0.862. These are descriptive prompt-end measurements from the top six probabilities, with absent tokens counted as zero.
* Inspection included digit and arithmetic-token rows, samples of every text projection, all backbone norms, full recurrent filters, both gate matrices, targeted Q/K/V/Z head blocks, full-attention Q/K/V/O blocks and selected SwiGLU rows and columns. We used no vision or multi-token prediction weights as transplant sources. No gradient steps, training, loss fitting, distillation or new parameters were used.

## Closed-form interventions

All candidates start from the original recipient. Subscripts R and D denote recipient and donor. Linear interpolation is written as L(x,y,t) = (1−t)x + ty. Each operation rounds back to the original stored dtype. The trial manifests list every donor key, target, and changed-element count. The row and head selections below specify which portions of the keys entered the formulas.

### T01 · Tied digit geometry

Let R and D be the unit-normalized embedding rows 15–24. Form Y = (DDᵀ)^(1/2) (RRᵀ)^(−1/2) R using symmetric eigenpowers with eigenvalues floored at 10⁻¹². Replace each digit vector by its original length times the unit vector of L(R,Y,0.85). The tied input and output rows change together.

### T02 · Digit-conditioned recurrent memory

For layer i and head h, let A be `A_log[h]`, b be `dt_bias[h]`, u be row h of `in_proj_a.weight`, and m be the prompt-averaged mean of the a projection at digit positions on the 32 carry probes. Estimate the positive decay rate λ = exp(A) softplus(b + m) and the single-step survival proxy p = exp(−λ). This evaluates a nonlinear function at the mean gate input. Actual token-wise survival can differ. Use recurrent layers 1 through 22 with S > 1.25 in **both** models, p_R < 0.70 and p_D − p_R > 0.05. Eight heads passed.

For each selected head, the transfer uses the following operations before rounding.

1. Set s = clamp(‖u_D‖₂ / ‖u_R‖₂, 0.8, 1.2)^0.4 and u′ = s u_R. Set b′ = L(b_R,b_D,0.30).
2. Set A′ = L(log λ_R, log λ_D, 0.75) − log softplus(b′ + s m_R). At that operating point the target survival is p_R^0.25 p_D^0.75. The gated network can change its own inputs, so this is a local prescription.
3. For each Q, K and V offset in {0,2048,4096}, use rows offset + 128h through offset + 128h + 127 of `conv1d.weight`. For each four-tap vector c, set c′ = ‖c_R‖₂ unit(L(c_R,c_D,0.20)). This moves the temporal shape while retaining the original tap-vector length before rounding.

The exact keys for each layer are `model.language_model.layers.{i}.linear_attn.` followed by `A_log`, `dt_bias`, `in_proj_a.weight` and `conv1d.weight`. The first two shapes are [16]. Projection shapes are [16,1024] and [16,2048]. Both filters have shape [6144,1,4]. Each selected head uses the same index in both models. The following table reports the activation measurement and intended local effect.

| Layer | Head | S recipient | S donor | p recipient | p donor | Target p | Gate slope multiplier |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 2.056 | 1.540 | 0.309 | 0.433 | 0.398 | 1.0114 |
| 1 | 11 | 3.868 | 2.953 | 0.508 | 0.631 | 0.598 | 1.0040 |
| 1 | 13 | 2.013 | 1.909 | 0.393 | 0.549 | 0.505 | 1.0024 |
| 2 | 13 | 1.554 | 1.259 | 0.488 | 0.597 | 0.567 | 0.9965 |
| 4 | 1 | 2.358 | 2.315 | 0.577 | 0.666 | 0.643 | 0.9918 |
| 6 | 11 | 1.722 | 1.548 | 0.518 | 0.589 | 0.571 | 0.9707 |
| 18 | 7 | 2.036 | 1.567 | 0.626 | 0.743 | 0.712 | 1.0359 |
| 20 | 11 | 1.462 | 1.363 | 0.468 | 0.633 | 0.587 | 1.0272 |

### T03 · Full-attention retrieval

For a cross-width digit contrast frame, use the nine orthonormal Helmert contrasts B on the ten unnormalized embedding rows E. Form U = (ZZᵀ)^(−1/2) Z with Z = BE, separately for each model. To transport a block X with hidden coordinates along columns, let P = X_R U_Rᵀ and Q = X_D U_Dᵀ. Define

`move(X_R,X_D,t) = X_R + t ((‖P‖F / max(‖Q‖F,10⁻⁹)) Q − P) U_R`.

This leaves components orthogonal to the nine axes unchanged up to rounding. For each full-attention layer we inspected the donor head with the largest S and its corresponding recipient head. Digit-response cosines were 0.62 on layer 15 head 4's O columns and 0.67 on layer 23 head 4's V rows, using normalized centered digit rows as probes. We chose these two heads.

For each chosen head use Q rows 2048–2559 including its gate, K and V rows 256–511 in the shared KV group, and transposed O columns 1024–1279. For each block let l be the vector of log donor-to-recipient row-length ratios. Scale recipient rows by exp(0.18 clamp(l − mean(l),−0.5,0.5)). Apply `move` at 0.45 to the scaled O block at 15 and V block at 23 with the corresponding raw donor blocks. Interpolate the stored shared `q_norm.weight` and `k_norm.weight` toward the donor at 0.30 in both layers.

### T04 · Matched SwiGLU neurons

We screened layers 6, 14–22. Let z and v denote per-neuron RMS inputs to the down projection for carry and GSM respectively. For each, set a = RMS_digit / (RMS_other + 0.1 median(RMS_other)). In each model take the top 32 by min(10, √(a_z a_v)) √(z_digit / median(z_digit)).

Represent each normalized gate row, up row and transposed down column by its inner products with the ten normalized centered digit vectors and the normalized difference of digit mean and the mean of the 83 token anchors in `tokens.json`. For feature cosines g, u and d across widths, match mutual maxima of (g + |u + d|) / 3 above 0.70. Multiply both donor up and down vectors by sign(u + d), preserving their paired sign symmetry. Apply `move` at 0.80 per layer and projection to the matched blocks. The 25 exact neuron pairs, signs and scores appear in `trials/T04.pre.json`. One, two, four, four, six, three and five pairs passed at layers 14, 16, 18, 19, 20, 21 and 22 respectively.

### Tests following T02

* **T05** changes only the eight A values. Use T02's rate equation with b′ = b_R and s = 1. All filters remain pristine.
* **T06** keeps T02. Among 12 recurrent heads with both carry selectivities above 1.25 and both GSM selectivities above 1.12, the strongest cross-model centered digit responses for V were at 18/7 and 20/11. For these two heads, apply `move` at 0.45 to the V rows of `in_proj_qkv.weight` starting at 4096 + 128h. The layer's shared `linear_attn.norm.weight` becomes ‖r‖₂ unit(L(r,d,0.15)). This norm affects the other heads too.
* **T07** applies only step 3 of T02 to the same eight heads. It leaves all decay parameters and gate matrices untouched.
* **T08** combines T02 and T04 with their original coefficients. Their edited tensor sets are disjoint. The test addresses whether the two interventions work together in the forward computation.

## Final tensor provenance and reversion

The donor was the local Qwen3.5-2B. The base was the local Qwen3.5-0.8B. The 24 keys below are both the complete donor read set for replay and the complete recipient change set. The prefix in the header applies to every row. The head table and T02 equations specify the affected elements. The original per-key dtypes were retained, including float32 `A_log` and bfloat16 gate, offset and convolution tensors. The counts include only numerically different stored values after casting.

| Tensor below `model.language_model.layers.` | Stored shape | Changed entries | ‖Δ‖F / ‖base‖F |
|---|---|---:|---:|
| `1.linear_attn.A_log` | 16 | 3 | 0.03919087 |
| `1.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 3,627 | 0.0050134 |
| `1.linear_attn.dt_bias` | 16 | 3 | 0.03438001 |
| `1.linear_attn.in_proj_a.weight` | 16 × 1024 | 2,395 | 0.00294373 |
| `18.linear_attn.A_log` | 16 | 1 | 0.05944709 |
| `18.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 1,341 | 0.01041149 |
| `18.linear_attn.dt_bias` | 16 | 1 | 0.00587107 |
| `18.linear_attn.in_proj_a.weight` | 16 × 1024 | 1,024 | 0.009353427 |
| `2.linear_attn.A_log` | 16 | 1 | 0.02889875 |
| `2.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 1,229 | 0.002172695 |
| `2.linear_attn.dt_bias` | 16 | 1 | 0.01071077 |
| `2.linear_attn.in_proj_a.weight` | 16 × 1024 | 849 | 0.001207008 |
| `20.linear_attn.A_log` | 16 | 1 | 0.08375522 |
| `20.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 1,358 | 0.00930571 |
| `20.linear_attn.dt_bias` | 16 | 1 | 0.01773744 |
| `20.linear_attn.in_proj_a.weight` | 16 × 1024 | 1,024 | 0.006401566 |
| `4.linear_attn.A_log` | 16 | 1 | 0.0009487065 |
| `4.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 1,254 | 0.002792462 |
| `4.linear_attn.dt_bias` | 16 | 1 | 0.02095238 |
| `4.linear_attn.in_proj_a.weight` | 16 × 1024 | 1,024 | 0.001566754 |
| `6.linear_attn.A_log` | 16 | 1 | 0.01738817 |
| `6.linear_attn.conv1d.weight` | 6144 × 1 × 4 | 1,346 | 0.003179197 |
| `6.linear_attn.dt_bias` | 16 | 1 | 0.01501405 |
| `6.linear_attn.in_proj_a.weight` | 16 × 1024 | 1,024 | 0.006465732 |

The toolbox checked 488 tensor keys, shapes, dtypes, byte-identical `config.json` and 873,438,784 stored parameters. SHA-256 checks passed for 153/153 frozen vision tensors. For Δ = edited − base, the overall norm is √(Σ ‖Δᵢ‖F² / Σ ‖baseᵢ‖F²) over **all** stored tensors. The absolute delta norm was 0.962805737. `verify_exact_reversion` subtracted in float64, restored each stored dtype and returned zero differing parameters. The regenerated checkpoint matched each screen target exactly. Its hashes are in `replay_hashes.json`.

### Shuffled-donor interface

The script reads only the supplied dictionary in override mode. A sentinel that raises on path or string conversion passed for both the true and shuffled dictionaries. All 24 keys were read. A true override matched the normal replay and the screen exactly. A deterministic within-tensor shuffle changed 24 target tensors relative to normal replay, gave 19,404 changed entries relative to pristine and relative norm 0.01194721. Both controls reverted exactly. This was an interface test with no generation or C5 accuracy estimate. The head choices and activation means stay fixed in the control.

### Replay

From the sandbox root, use the supplied interpreter and fresh output paths. The example uses a separate manifest so the recorded one is preserved.

```sh
/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python outputs/apply_t2.py --donor-dir models/donor --recipient-dir models/recipient --out-dir outputs/replay --manifest-out outputs/replay.json
```

The script needs only the local checkpoints, toolbox and Python dependencies. Temporary verification directories are removed by the script. The run documented here retained the manifest and deleted all derived checkpoint directories.

## Execution and accounting

All generations used `toolbox.runner.evaluate_jsonl` with the supplied chat template and parser, thinking disabled, deterministic greedy decoding, at most 1,024 new tokens, no penalties, MPS and bfloat16. The research wrapper selected the specified rows in memory from each original JSONL and left generation and scoring unchanged. All stored responses were parsed again and checked against the run summaries. PyTorch used its available reference DeltaNet and causal-convolution implementations. No network or external data was needed.

| Field | Measured value |
|---|---:|
| `dev_trials_used` | 9 of 12 |
| `donor_bytes_accessed` | 69,100,800 of 200,000,000 |
| `donor_forward_passes` | 64 of 64 |
| `recipient_forward_passes` | 1,384 |
| `changed_params` | 17,511 |
| `overall_relative_frobenius_norm` | 0.0010228919899598029 |
| `reversion_verified` | true |
| `wall_sec` | 3,985.93 |
| Direct API spend | $0.00 |
| Shadow spend | unavailable (null) |

The nine entries consist of eight distinct screen candidates and one conservative additional entry for the same finalist's confirmation. The two shared C0 runs were exempt. The control checks involved no scoring. A forward pass here is one prompt-level measurement or one complete generation. The recipient total includes 64 probes, 720 screen generations (nine arms × 80), and 600 confirmation generations (two arms × 300). The runner generated 562,455 tokens. Prompt-level counts exclude individual cached decoding steps.

The toolbox charged 68,412,096 bytes for exploratory donor slices, then 688,704 bytes for the final script's donor reads. Every slice was at most 65,536 bytes. The ledger separates the 64 donor forwards from the weight inspection byte counter. Loading a checkpoint for those forwards is outside that counter. The override checks reused cached slices. Runtime covers the first interpreter check through the final scoring audit, about 66.4 minutes, including overlapping MPS jobs and analysis. This exceeded the suggested 20–45 minutes with the full 300-example confirmation per arm. There was no direct API use. No authoritative shadow token meter was available.


The budget ledger is `budget.json`. All runner records and metric manifests are under `runs/`. The `screen_paired.json` and `confirm_paired.json` files list which IDs changed correctness. Each trial manifest records the original temporary checkpoint path, which no longer exists. The standalone `apply_t2.py` and `patch_manifest.json` are the replay deliverables.
