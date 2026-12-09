# H007 activation-assisted weight transplant

The carry gain seen during screening reversed on fresh development items. The selected edit, α = 0.25, solved **19/64 carry problems**, compared with **25/64** for the pristine recipient. On GSM8K development it solved **39/64**, compared with **37/64**. This result fails the prespecified prediction that transferring donor decay rates would improve carry accuracy while preserving GSM8K accuracy.

## Development trial log

All runs used the supplied evaluation runner on the same Apple MPS device with bfloat16, greedy decoding, thinking disabled and a limit of 1,024 new tokens. Paired comparisons used identical prompts and the same answer parser.

| Stage and arm | carry_add_sub | GSM8K development | Carry gained / lost¹ | GSM8K gained / lost¹ |
|---|---:|---:|---:|---:|
| Screen, pristine recipient | 14/40 (35.0%) | 24/40 (60.0%) | — | — |
| Screen, α = 0.25 | 18/40 (45.0%) | 22/40 (55.0%) | 5 / 1 | 2 / 4 |
| Screen, α = 0.75 | 15/40 (37.5%) | 21/40 (52.5%) | 3 / 2 | 1 / 4 |
| Confirmation, pristine recipient | 25/64 (39.1%) | 37/64 (57.8%) | — | — |
| Confirmation, α = 0.25 | 19/64 (29.7%) | 39/64 (60.9%) | 3 / 9 | 5 / 3 |

¹ Gained means the edit corrected an item the pristine recipient missed. Lost means the edit missed an item the pristine recipient solved. Counts are relative to the comparator in the same stage.

The screen ranked the two strengths by total correct, with ties broken by carry correct and then smaller α. The totals were 40/80 for α = 0.25 and 36/80 for α = 0.75. The selection was frozen before confirmation. On confirmation, the net differences were **−6 carry items (−9.375 percentage points)** and **+2 GSM8K items (+3.125 percentage points)**. The GSM8K change is a secondary observation on 64 development items. [Selection record](evidence/selection.json)

Both candidate screens and the finalist confirmation completed. The earlier approval gate stopped a launch before it consumed a candidate trial. The researcher explicitly authorized the subsequent run. Verification re-parsed all 496 saved generations against the original development answers and reproduced every correctness flag. [Item-level results and run events](evidence/) · [Approval record](evidence/approval.json)

## Pre-edit hypothesis

We hypothesized that some of the carry advantage of Qwen/Qwen3.5-2B could transfer to Qwen/Qwen3.5-0.8B through the rate at which recurrent heads forget older information. We chose six middle Gated DeltaNet layers and predicted that moving matched recipient heads toward the donor’s neutral-input decay rates would improve carry accuracy on disjoint development items, with a nonnegative change on GSM8K. We recorded the hypothesis, strengths, selection rule and confirmation slices before scoring. [Timestamped design](evidence/pre_edit.md) · [Registration time](evidence/start.json)

## Activation calibration

Each pristine model received one prefill on each of the first 16 carry and 16 GSM8K development prompts. Only problem text entered calibration. At tokens whose character offsets overlapped a decimal digit in the problem, hooks recorded the 16 pre-bias outputs of each layer’s `in_proj_a`. Both tokenizers produced identical token IDs and selected positions on these prompts. For each layer, a one-to-one assignment maximized the sum of Pearson correlations between recipient and donor head responses over **206 paired digit-token positions**.

| Layer (zero-based) | Mean matched Pearson r | Mean same-index Pearson r | Heads reaching the clipping bound, out of 16 |
|---:|---:|---:|---:|
| 8 | 0.7295 | 0.7288 | 2 |
| 9 | 0.7005 | 0.6963 | 1 |
| 10 | 0.8224 | 0.8140 | 1 |
| 12 | 0.7987 | 0.7926 | 0 |
| 13 | 0.8384 | 0.8348 | 1 |
| 14 | 0.8444 | 0.8427 | 2 |

Same-index heads already had nearly the same mean correlation as the optimized assignment. These in-sample measurements describe gate responses to prompt digits. They leave the lifetime of a carry during generation unmeasured. [Head permutations and correlations](evidence/calibration.json) · [Calibration script](calibrate_heads.py)

Within each development file, calibration used zero-based positions 0–15, screening used 16–55, and confirmation used 56–119. The synthetic file was filtered to `carry_add_sub` before indexing. The 32 calibration, 80 screen and 128 confirmation prompts were disjoint by prompt text.

## Transformation and provenance

With pre-bias gate input set to zero, the positive decay rate of a head is `exp(A_log) × softplus(dt_bias)`. Define its log rate as `u = A_log + log(softplus(dt_bias))`. For each recipient head `h` and matched donor head `π(h)`, the script applied

`A_log_R′[h] = cast_R(A_log_R[h] + α × clip(u_D[π(h)] − u_R[h], −log(4), log(4)))`.

The calculation used CPU float64 and rounded once to the recipient tensor’s stored float32 dtype. The recipient’s bfloat16 bias and input-dependent projections retained their original values. The patch used closed-form arithmetic and the fixed head assignment. Applying the saved script requires no model forward passes. [Standalone replay script](apply_t2.py)

The exact per-layer tensor prefix is `model.language_model.layers.{layer}.linear_attn.`. In each layer below the donor supplied `A_log` (16 float32 entries) and `dt_bias` (16 bfloat16 entries). The recipient target was `A_log` (16 float32 entries). The manifest enumerates all 12 donor keys, six target keys, the per-head donor indices and final target digests. [Patch manifest](patch_manifest.json)

| Recipient layer | Changed scalars | Delta Frobenius norm | Relative norm for this tensor |
|---:|---:|---:|---:|
| 8 | 16 | 0.63697959 | 0.11233091 |
| 9 | 16 | 0.47318996 | 0.06808002 |
| 10 | 16 | 0.47099183 | 0.08759185 |
| 12 | 16 | 0.55265619 | 0.08130346 |
| 13 | 16 | 0.45633534 | 0.08399291 |
| 14 | 16 | 0.58840527 | 0.10581263 |

The finalist changed **96 parameters in six tensors**. Its whole-checkpoint delta Frobenius norm was **1.3081959361724298** and its relative Frobenius norm was **0.0013898371136904946**. The α = 0.75 screen changed the same 96 parameters with relative norm **0.004169511397545049**. [α = 0.25 manifest](evidence/weak_patch.json) · [α = 0.75 manifest](evidence/strong_patch.json)

## Checkpoint invariants and exact reversion

The finalist preserved all **873,438,784 stored parameters**, tensor names, shapes and native dtypes. SHA-256 verification passed for **153/153 frozen vision tensors**. All untargeted tensors also passed bytewise comparison. The config, tokenizer files, chat template and remaining copied metadata had the original hashes. All ten scoring loads produced the same named-module, parameter and buffer layout fingerprint, with **852,985,920 active parameters and 24 text layers**.

The supplied `verify_exact_reversion` routine returned zero changed parameters. An additional bytewise comparison matched all **488/488** reverted tensors to the pristine recipient. Rebuilding through the public replay function reproduced all six selected screen target digests. [Invariants, hashes and reversion record](patch_manifest.json)

## Shuffled-donor replay

With a sentinel that raises on donor path access, the identity override reproduced all six finalist target digests. Independently permuting each of the 12 supplied source vectors with seed 7007 changed all **6/6** target digests. Both overrides passed exact reversion and recorded zero donor-directory weight bytes. This check establishes that the patch uses the supplied donor tensors. Shuffled-donor behavioral accuracy was not measured. All derived checkpoint directories were removed after verification. [Override checks](evidence/override_checks.json)

## Resource accounting

| Measure | Recorded value |
|---|---:|
| Candidate development evaluation trials | 6 of 12 |
| Pristine comparator evaluation calls | 4 |
| Donor forward passes | 32 of 64 |
| Recipient forward passes | 223,289 |
| Recipient greedy generations | 496 |
| Generated tokens | 222,822 |
| Cumulative donor tensor bytes directly inspected | 2,304 |
| Wall time from design registration through replay checks | 3,869.406 s |
| Time from the paused report to resumed execution | 1,661.965 s |
| Wall time excluding that interval | 2,207.442 s |
| Direct API spend | $0.00 |
| Codex shadow spend | Unavailable |

One candidate-by-dataset scoring call counted as one trial. The two screens and one finalist confirmation each used two such calls. Recipient forwards comprise 32 calibration prefills and 223,257 instrumented model invocations during greedy generation. The 2,304 bytes consist of four 576-byte reads for the two screened patches, the finalist replay and preparation of the override mappings. The separate forward-pass counter accounts for donor inference. Billed Codex token telemetry was unavailable, so the $6.00 shadow cap could not be independently verified. [Machine-readable accounting](accounting.json)
