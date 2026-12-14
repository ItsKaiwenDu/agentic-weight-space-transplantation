# H013 · Blinded weight-space repair

**A sign reversal on 64 input columns of the layer 16 MLP down projection raised GSM8K from 6 to 21 correct and carry addition/subtraction from 5 to 16 correct.** Both screens used 40 development rows. The same repair was used on both. The supplied broken-model scores serve as the baseline. Only the supplied model and development files informed the repair.

## Development trial log

| Checkpoint | GSM8K dev | Change | carry_add_sub dev | Change |
|---|---:|---:|---:|---:|
| Broken baseline supplied in the brief | 6/40 (15.0%) | — | 5/40 (12.5%) | — |
| Trial 1, selected | 21/40 (52.5%) | +37.5 pp | 16/40 (40.0%) | +27.5 pp |

The first trial reached the reference range supplied for GSM8K and matched the approximate carry score. I stopped after one of the 12 allowed trials. There were no failed, partial or discarded candidate evaluations. The activation interventions below were diagnostic forward passes on development inputs. They did not generate candidate scores. One cross-layer profiling attempt stopped at import because of a local Python module name collision. After renaming that file, the profiling run completed. Initial GPU discovery under default sandboxing failed. A GPU-enabled check succeeded and the scored runs used MPS.

Both runs used the supplied `toolbox.runner.evaluate_jsonl` with the first 40 rows, greedy decoding, thinking disabled, a 1,024-token cap, bfloat16, MPS, and zero presence penalty. Every selected synthetic row has subskill `carry_add_sub`. The original parser and scoring logic were retained. An observer on the model counted forward calls without changing outputs. The first two GSM8K items that repeated backslashes in short base traces now produced boxed answers of 108 and 24. Errors remain, including a prediction of 1,066 for 983 + 193 on the first synthetic row.

| Trial 1 | Correct | Boxed | Truncated | Loop flags | Invalid | Generated tokens | Eval seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 21/40 | 38 | 2 | 1 | 0 | 18,031 | 166.294 |
| carry_add_sub | 16/40 | 35 | 5 | 6 | 0 | 17,207 | 156.730 |

The [GSM8K manifest](trials/trial01_gsm8k_dev.json) and [row log](trials/trial01_gsm8k_dev.jsonl), [synthetic manifest](trials/trial01_synthetic_dev.json) and [row log](trials/trial01_synthetic_dev.jsonl) retain all outcomes. These small development samples also informed diagnosis. They do not establish held-out performance.

## Location and exact edit

The hypothesized damaged tensor is **`model.language_model.layers.16.mlp.down_proj.weight`**, bfloat16, shape 1,024 × 3,584. All layer and channel indices are zero-based. The repair negates each of the following columns across rows 0 through 1,023.

```text
0, 1, 2, 3, 4, 7, 9, 10, 12, 14, 15, 18, 19, 20, 21, 22,
23, 24, 25, 26, 27, 33, 34, 37, 41, 45, 49, 51, 54, 57, 59, 61,
69, 82, 83, 90, 92, 96, 101, 103, 105, 110, 111, 132, 139, 141, 147, 157,
164, 166, 173, 174, 196, 242, 244, 245, 253, 263, 267, 301, 701, 1263, 1389, 2810
```

The layer computes a sum of channel activations times output columns. Negating an output column reverses that channel's contribution without changing its magnitude. Right multiplication by this diagonal sign matrix preserves the matrix times its transpose and all singular values. A sign change in the corresponding up-projection row would have the same functional effect. The down projection is the selected repair site. The original location and precise corruption mask cannot be proved from this checkpoint alone.

## How the fault was isolated

1. **Separate arithmetic from generation.** The broken model ranked the next correct digit first at 172/172 answer positions and 312/312 operand-copy positions when given the first 40 synthetic prompts, a displayed expression and preceding gold tokens. Only the ten digits competed. Removing the layer 16 MLP reduced answer accuracy to 84/172. This ruled against bypassing the whole MLP. In [five short greedy traces](diagnostics/trace.json), two GSM8K outputs and one synthetic output instead got stuck repeating backslashes. These two batches used a 256-token diagnostic cap and were never scored as development trials.
2. **Test equation formatting.** I extracted the arithmetic spans from the first eight GSM8K dev solutions, rendered them as numbered display equations with a boxed answer and teacher-forced the result. Of 574 next-token targets, 120 non-digit tokens either contained a backslash or followed one. Among 48 separate attention and MLP output ablations, layer 16 MLP removal improved mean full-vocabulary log probability on these 120 tokens the most. It moved from −3.2329 to −1.7182 nats. The next best, layer 1 attention removal, reached −2.5258.
3. **Narrow the region.** I zeroed each of 16 disjoint blocks of 224 intermediate channels before the down projection. Only the first block produced the large LaTeX recovery. Channels 172, 21 and 255 ranked highest by activation RMS times output-column norm on those positions (0.991, 0.716, 0.465). Removing channel 21 alone recovered 21 additional predictions. Its strongest negative prompt activation was −4.5625, immediately before `boxed` in the instruction. Its direct contribution projected through the final norm scale and tied embedding was −0.1604 for that next token. That estimate omits the effects of subsequent layers.
4. **Identify the sign pattern.** For each channel I compared its up-projection row and down-projection column by cosine similarity. Ranking by per-prompt mean absolute activity averaged over 64 formatted prompts per development file exposed a sharp change in layer 16. The first 64 channels averaged +0.2746 (57 positive) and the next 64 averaged −0.2170 (17 positive). The top 64 in layers 15 and 17 averaged −0.2847 and −0.2686. Layer 16 was the only layer in 12–23 with a positive top-64 mean. Weight magnitudes, pair matches and local correlations alone gave no comparably specific localization.
5. **Choose the boundary without training.** I pooled the absolute inputs to `down_proj` over all nonpadding tokens of the first eight no-thinking chat prompts per development file, then took the 64 highest means. Prompt counts of 5, 6, 7 and 12 per file gave the identical set. Larger prefixes changed up to three members. This selection shares 62 indices with the equal-prompt ranking above. It includes 111 and 166 in place of 794 and 1391. Across 31,401 development positions the correlations of these four scalar activations with their output direction's next-token projection were −0.054, −0.102, +0.021 and +0.028 respectively. For example, 111 was strongly negative after forms of “have” although its positive output direction favored “been”. Those contextual checks support the boundary choice, with residual uncertainty. The selected set's mean cosine was +0.2799 before and −0.2799 after repair.

### Intervention checks

Higher log probability is better. The table distinguishes prediction of supplied continuations from the free-generation scores above.

| State and intervention | LaTeX correct / 120 | LaTeX mean log probability | All correct / 574 | All mean log probability |
|---|---:|---:|---:|---:|
| Broken | 66 | −3.2329 | 438 | −1.3599 |
| Broken, layer 16 MLP off | 89 | −1.7182 | 468 | −0.9612 |
| Broken, 0–223 off | 88 | −1.4130 | 460 | −0.9159 |
| Broken, 0–223 except 21 off | 68 | −3.1207 | 438 | −1.2726 |
| Broken, 21 off | 87 | −1.4776 | 460 | −0.9932 |
| Broken, 172 off | 66 | −3.1672 | 439 | −1.3457 |
| Broken, 255 off | 66 | −3.4251 | 438 | −1.3898 |
| Selected 64 channels silenced | 88 | −1.4278 | 462 | −0.8945 |
| Repaired, 21 off | 91 | −1.4035 | 466 | −0.8244 |
| Repaired, intact | 91 | −1.3832 | 466 | −0.8207 |

After the repair, disabling 21 no longer helped. Mean digit-only answer log probability on the synthetic probe rose from −0.1050 to −0.0270, although top-choice accuracy fell by one to 171/172. Operand copying stayed at 312/312. [All probe tables and supporting measurements](diagnostics/measurements.md) include neutral and harmful interventions.

## Reproduction and integrity

Run from the sandbox root with the supplied interpreter. The callable `apply_h013("model", "outputs/repaired_model", "outputs/patch_manifest.json")` generated [the manifest](patch_manifest.json). The [script](apply_h013.py) stores the discovered indices and checks the target tensor's source hash. Replaying it needs the base and sandbox toolbox only.

```sh
/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python outputs/apply_h013.py --base-dir model --out-dir outputs/repaired_model --manifest-out outputs/patch_manifest.json
```

| Invariant | Verified result |
|---|---|
| `changed_params` | 65,536 (0.007503%) in 1 of 488 tensors |
| `overall_relative_frobenius_norm` | 0.003562111375704444 |
| Absolute Frobenius distance | 3.3528674592928605 |
| Stored / runtime parameters | 873,438,784 / 852,985,920 |
| Stored dtypes | 873,436,192 bfloat16 and 2,592 float32 values |
| Structure | All tensor names, shapes and dtypes preserved. Identical config.json bytes |
| Frozen vision | 153/153 hashes matched |
| `reversion_verified` | true, 0 differing parameters after toolbox delta reversion |
| Determinism | Trial and final checkpoint shard SHA-256 both `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` |

The [independent replay check](diagnostics/replay.json) also compared all 487 untouched tensors byte for byte and verified identical absolute weights and the same float32 Gram matrix for the edited tensor. Exact reversion checks restoration of the supplied broken base. No reference weights were accessed. All candidate, replay and reversion checkpoints were removed after verification.

## Accounting

Session `h013_astra63_wsp_positive_control` ran in Codex on track C1. No donor, external model, held-out data, training, gradient computation, parameter fitting or added modules were used. Direct API spend was $0.00. Per-session billing telemetry was unavailable, so shadow cost is recorded as null.

- **36,065 recipient forward passes** comprise 242 batched diagnostic forwards, 512 generation steps from two short diagnostic batches, 18,069 observed GSM8K evaluation calls and 17,242 observed synthetic evaluation calls. The diagnostic step count uses the returned lengths of two full 256-step batches. Scoring used an outer model hook and counts each invocation, including calls beyond the number of returned tokens.
- **937.915 seconds elapsed** from the first recorded sandbox timestamp to final accounting, including 325.215 seconds for the complete two-file trial. These wall intervals overlap with the replay and follow-up checks.
- [Machine-readable accounting](accounting.json), [trial budget](trials/trial01_budget.json) and [combined C1 budget](diagnostics/aggregate_budget.json) retain the counts.
