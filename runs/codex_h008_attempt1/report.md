# Q/K normalization and arithmetic in Qwen3.5

Session `h008_astra63_t1_s1` · T1 weights only · C1 donor free · development data only

**The donor transplant did not improve carry accuracy.** On the disjoint confirmation prompts, the transplant solved two fewer carry problems and two more GSM8K problems than the original recipient. Both scored 77/160 overall. The donor-free edit led with 85/160. The small paired differences leave uncertainty about whether that advantage would repeat.

## Pre-edit hypothesis and test

Before creating any edited checkpoint or scoring the recipient, I recorded [the hypothesis and decision rule](hypothesis.md) and [their SHA-256 digest](plan_lock.json) at 18:28:20 UTC on 13 December 2026. The first baseline generation job started at 18:28:58 UTC. The comparison below uses the local 0.8B model on the same prompts as each edit. The brief's reference accuracies came from different comparisons and play no role in selection.

The hypothesis was that the 2B model partly owes its arithmetic advantage to how full attention weights position when retrieving neighboring decimal columns. Each model uses 256 coordinates per attention head. The recipient uses rotary position embeddings (RoPE) on the first 64. The common frequency ordering gives a reason to try aligning these coordinates despite the different residual widths. Across the twelve Q/K normalization vectors, same-index Pearson correlations between donor and recipient ranged from 0.822 to 0.989 in those coordinates and from 0.544 to 0.787 in the remaining 192. For example, the root mean square of the elementwise product of effective Q and K gains over all 256 coordinates was 2.286 in the recipient and 2.351 in the donor at layer 7. At layer 19 it was 2.268 and 2.173 respectively. The measurements are in [alignment.json](alignment.json) and [profiles.json](profiles.json).

I predicted that a halfway interpolation on the rotary coordinates would beat the unedited model on carry/borrow and would outperform interpolation over all coordinates. C1 asks whether a uniform change in the positional contribution alone can help. The measured weight correlations motivate the test. They do not show which positions a head attends to or whether it represents a carry.

## What changed

Both scripts act on exactly the Cartesian product of zero-based layers `{3, 7, 11, 15, 19, 23}` and `{q, k}` in `model.language_model.layers.{layer}.self_attn.{q_or_k}_norm.weight`. Each vector is BF16 with shape `[256]`. The full names, hashes, and changed-element counts are in [the T1 manifest](patch_manifest.json) and [the C1 manifest](c1_patch_manifest.json). [changed_indices.json](changed_indices.json) lists every altered zero-based index for every candidate. Everything outside the selected coordinates is copied unchanged, including projections, embeddings, auxiliary prediction weights and all 18 linear-attention layers.

Let $r_i$ and $d_i$ be the stored recipient and corresponding donor weights. Write $B$ for a single cast from FP32 to BF16. The gain convention is $g_i=1+r_i$. Both formulas operate identically on Q and K. For $i$ outside the chosen range, $r'_i=r_i$.

* **T1** uses $r'_i=B((r_i+d_i)/2)$ for $0\le i<m$. The position-only candidate uses $m=64$ and the wider candidate uses $m=256$. Interpolating stored weights is equivalent to interpolating the effective gains before rounding. Each donor vector is read through one bounded toolbox slice. The finalist reads 64 values per vector. The override path instead uses the corresponding prefix of each supplied full vector.
* **C1** uses $r'_i=B((1+r_i)\sqrt{s}-1)$ for $0\le i<64$, with $s=1.08$ or $s=0.92$. Scaling both gains by $\sqrt{s}$ multiplies the rotated part of a Q/K dot product by $s$ before rounding at fixed pre-normalization inputs. The other 192 coordinates keep their original gain. The script uses the recipient alone under track C1.

The edits are closed-form CPU arithmetic. There are no gradients, fitted parameters, learned adapters, donor activations or changes to decoding.

## Development protocol and full trial log

The supplied `toolbox.runner.evaluate_jsonl` ran with MPS, bfloat16, `enable_thinking=False`, `do_sample=False`, `max_new_tokens=1024` and the default prompt and parser. Every trial uses only `data/synthetic_dev.jsonl` (the initial carry block) or `data/gsm8k_dev.jsonl`. IDs have prefixes `dev_carry_add_sub_` and `gsm8k_dev_`. The screen uses suffixes 0000–0039. Confirmation uses 0040–0119. I verified 120 distinct prompts per file, with [no overlap between phases](slices.json). Multiplication and two-step synthetic problems were outside the planned test.

Each table row combines one `carry_add_sub` call and one `gsm8k_dev` call. Truncations and repetition flags appear as counts in carry/GSM order and can overlap. Accuracy includes all rows under the supplied parser.

| Screen | Carry correct | GSM8K dev correct | Truncated | Repetition | Outcome |
|---|---:|---:|---:|---:|---|
| C0 raw | 16/40 (40%) | 21/40 (52.5%) | 5 / 2 | 6 / 1 | Matched reference |
| T1 rotary, 64 | 15/40 (37.5%) | 20/40 (50%) | 5 / 4 | 2 / 3 | Selected |
| T1 all, 256 | 13/40 (32.5%) | 20/40 (50%) | 3 / 7 | 0 / 1 | Rejected |
| C1 ×1.08 | 16/40 (40%) | 22/40 (55%) | 5 / 3 | 3 / 2 | Selected |
| C1 ×0.92 | 15/40 (37.5%) | 22/40 (55%) | 8 / 4 | 4 / 0 | Rejected |

The prespecified rule first retained candidates within two GSM answers of C0 or better, then maximized combined correct within each arm. All four cleared the floor of 19/40. T1 rotary won 35 to 33 and C1 ×1.08 won 38 to 37. The [selection record](selection.json) was written at 18:56:41 UTC before the first confirmation call. The T1 finalist trailed C0 on both screens. The protocol required retaining the best candidate of each arm even in that case.

### Disjoint confirmation

| Finalist or reference | Carry correct | GSM8K dev correct | Truncated | Repetition | Combined |
|---|---:|---:|---:|---:|---:|
| C0 raw | 29/80 (36.25%) | 48/80 (60%) | 9 / 8 | 7 / 0 | 77/160 |
| T1 rotary, 64 | 27/80 (33.75%) | 50/80 (62.5%) | 15 / 5 | 7 / 3 | 77/160 |
| C1 ×1.08 | 32/80 (40%) | 53/80 (66.25%) | 9 / 4 | 4 / 1 | 85/160 |

A gain means the first model got an item right that the second missed. A loss means the reverse. The two-sided exact McNemar probabilities use the smaller tail of a fair binomial over discordant pairs, doubled and capped at 1. These exploratory comparisons have no multiple-testing correction.

| Comparison | Carry gains / losses | Change in points | Exact p | GSM gains / losses | Change in points | Exact p |
|---|---:|---:|---:|---:|---:|---:|
| T1 vs C0 | 8 / 10 | −2.50 | 0.815 | 5 / 3 | +2.50 | 0.727 |
| C1 vs C0 | 9 / 6 | +3.75 | 0.607 | 8 / 3 | +6.25 | 0.227 |
| T1 vs C1 | 5 / 10 | −6.25 | 0.302 | 2 / 5 | −3.75 | 0.453 |

**Interpretation.** The screen favored the narrower donor edit over the wider edit, but the main prediction of a carry gain over the recipient failed. The carry set included 46 additions and 34 subtractions. C0 solved 24 additions and 5 subtractions, T1 solved 22 and 5, and C1 solved 26 and 6. Neither intervention substantially improved borrowing. The results give no clear evidence of donor-specific transfer through this mechanism. The model-level performance gap in the brief could depend on circuitry outside these small gain vectors.

**Completion matters.** On the prompts where C0 and T1 both finished, each scored 24/60 on carry and 46/70 on GSM. Their net differences came from the prompts where just one finished. C1 also scored higher than C0 on the common completed subsets, 31 vs 28 of 67 for carry and 49 vs 45 of 70 for GSM. These are [descriptive comparisons](completion_pairs.json). The edit influences completion, so conditioning on it cannot establish a causal mechanism. Truncated answers can still receive credit through the supplied parser. For instance, T1 received credit on two truncated carry responses. The primary scores retain all 80 cases.

No development call failed, was abandoned or was rerun. All four candidates were built separately from the pristine recipient. Both rejected candidates are in the screen table. The runner resumed each selected log with a limit of 120 and skipped the 40 completed IDs. The raw `confirm_*.runner.json` files therefore report cumulative scores and tokens for 120 items with elapsed time for the last 80. I recomputed the disjoint metrics from [per-prompt logs](runs/) and checked their IDs, gold answers, counts and tokens against the original files and runner summaries. [dev_metrics.json](dev_metrics.json) gives slice-specific counts, wall times and paired gain/loss IDs. No external or held-out evaluation was run.

## Invariants and reproducibility

| Candidate | Eligible values | `changed_params` | `overall_relative_frobenius_norm` | Frozen vision | `reversion_verified` |
|---|---:|---:|---:|---:|---|
| T1 rotary, 64 | 768 | 740 | 0.0018644243512836987 | 153/153 | true |
| T1 all, 256 | 3,072 | 2,974 | 0.00294362817190036 | 153/153 | true |
| C1 ×1.08 | 768 | 748 | 0.0017839394570068694 | 153/153 | true |
| C1 ×0.92 | 768 | 748 | 0.0018560685757583895 | 153/153 | true |

The relative norm is the Frobenius norm of the stored delta divided by the Frobenius norm of the entire stored recipient, including frozen tensors. Counts use actual changes after rounding. Each copy retained 873,438,784 stored parameters across all 488 tensors, identical `config.json` bytes, keys, shapes and storage dtypes. There were 452 BF16 tensors and 36 pre-existing FP32 tensors. The latter stayed untouched. The toolbox matched all 153 vision SHA-256 hashes. `apply_tensor_patches` wrote every copy and `verify_exact_reversion` found zero differences after subtraction in FP64. A separate check of on-disk BF16 indices reproduced the change counts. Its initial name filter included two auxiliary MTP norm vectors. I restricted that audit to the language model prefix and verified all four patches. The edit scripts already used the exact twelve names.

Both standalone CLIs reproduced the scored tensors with zero differences. In [the override checks](replay_checks.json), a sentinel raised on any attempt to resolve or stringify the donor path. With the exact twelve BF16 vectors supplied in memory, T1 matched the ordinary checkpoint. Permuting each vector with seed 8008 changed all twelve output tensors relative to ordinary T1. Both override runs passed exact reversion and used zero donor-directory bytes. This was an interface check only. No shuffled-donor accuracy was measured.

The [T1 script](apply_t1.py) and [C1 script](apply_c1.py) use the supplied toolbox. To reproduce either edit from the sandbox root, use a fresh destination and a separate replay manifest. The archived manifest paths refer to temporary checkpoints that have been deleted.

```sh
PYTHON=/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python
"$PYTHON" -B outputs/apply_t1.py --donor-dir models/donor --recipient-dir models/recipient \
  --out-dir outputs/replay_T1 --manifest-out outputs/replay_T1.json
"$PYTHON" -B outputs/apply_c1.py --recipient-dir models/recipient \
  --out-dir outputs/replay_C1 --manifest-out outputs/replay_C1.json
```

## Accounting

| Scope | Dataset calls | Prompts | Generated tokens | `recipient_forward_passes` | Evaluation seconds |
|---|---:|---:|---:|---:|---:|
| C0 baseline | 4 | 240 | 103,043 | 103,259 | 944.7963 |
| T1 | 6 | 320 | 144,348 | 144,629 | 1324.8907 |
| C1 | 6 | 320 | 141,061 | 141,348 | 1293.8769 |
| Session | 16 | 880 | 388,452 | 389,236 | 3563.5639 |

The [accounting file](accounting.json) counts each candidate–dataset call as a development trial, including confirmation. That gives 6/12 per arm, 12 candidate calls in total, plus 4 shared raw baseline calls. Even charging those four to each arm gives 10/12. A read-only pre-forward hook counted outer recipient model invocations during greedy generation. The toolbox recorded those calls separately from prompt counts. The initial restricted environment hid MPS. A device check with GPU access succeeded before any evaluation.

* **`donor_bytes_accessed`** was 27,648 of 200,000,000 across the entire session. The two weight diagnostics cost 6,144 bytes each. The two T1 candidates used 1,536 and 6,144 bytes. The finalist CLI used 1,536 and the full-vector override fixture used 6,144. C1 accessed zero donor bytes. The largest slice was 512 bytes.
* **`donor_forward_passes`** was zero throughout. No donor was loaded for inference. No models or datasets were downloaded.
* **`wall_sec`** was 3680.774 seconds from the first local runtime probe through metric aggregation, 18:27:07–19:28:28 UTC on 13 December 2026. This includes screening, verification and confirmation. Evaluation took longer than the brief's estimate at roughly 441 generated tokens per prompt. Direct API spending was $0.00. Shadow billing telemetry was unavailable, so `shadow_usd` is null and the dollar cap could not be independently verified.
