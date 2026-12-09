# H006 · Weights-only transfer of recurrent decay rates

## Prediction and design recorded before any weight edit or evaluation

Recorded at 2026-12-08T23:34:59.259348+00:00. The 0.8B and 2B checkpoints share a 24-layer hybrid schedule and have 16 value heads in each Gated DeltaNet layer. My hypothesis is that the 2B donor has a better distribution of baseline memory lifetimes for multi-token arithmetic. In particular, I expect its slowest quartile of heads to retain state longer, on average across matched layers. Transferring the donor's distribution while preserving which recipient heads are fast or slow should improve carry addition/subtraction without reducing GSM8K development accuracy.

I fixed one intervention before reading numerical weights. For each of the 18 recurrent layers, compute each head's log decay magnitude at zero input to the decay projection, using its own A_log and dt_bias. Sort the donor and recipient heads separately by this quantity, match equal ranks within the layer, and move the recipient halfway to the donor in log-rate space. Change only the recipient's A_log, retaining its original storage dtype. This isolates a baseline memory effect. The input-dependent projections and content transformations stay in their learned recipient coordinates. The slow-quartile prediction uses the layer-averaged mean of the four slowest log rates in each model. Smaller log rates imply longer baseline lifetimes.

I fixed the candidate, coefficient (0.5), slices, scoring rule, and stopping rule in advance. Both the pristine recipient and the candidate will be scored on 40 carry and 40 GSM8K development items for screening, then on 60 distinct items per endpoint for confirmation. Both phases run regardless of the screen. Within each source, order eligible items by the SHA-256 digest of UTF-8 "h006_astra_t1_s2|" followed by the item ID, break ties by ID, and take the first 100 distinct IDs and whitespace-normalized prompts. Carry uses only the carry_add_sub subskill. The first 40 form the screen and the next 60 form confirmation. No answer is used for selection. The behavioral prediction is higher confirmation carry accuracy, with GSM8K accuracy at least equal to the paired recipient baseline. Each endpoint uses the supplied runner, greedy MPS bfloat16 generation, thinking disabled, and a 1,024-new-token ceiling.

## Development results

Each cell reports greedy pass@1 against the same items in both arms. A gain is a problem only the edited recipient solved. A loss is a problem only the pristine recipient solved.

| Slice | Endpoint | Pristine recipient | T1 | Change (pp) | Gains | Losses | Exact paired p |
|---|---|---:|---:|---:|---:|---:|---:|
| Screen | `carry_add_sub` | 17/40 (42.5%) | 14/40 (35.0%) | -7.5 | 2 | 5 | 0.453 |
| Screen | `gsm8k_dev` | 23/40 (57.5%) | 27/40 (67.5%) | +10.0 | 5 | 1 | 0.219 |
| Confirmation | `carry_add_sub` | 15/60 (25.0%) | 13/60 (21.7%) | -3.3 | 5 | 7 | 0.774 |
| Confirmation | `gsm8k_dev` | 36/60 (60.0%) | 37/60 (61.7%) | +1.7 | 3 | 2 | 1.000 |

The edit did not meet the registered behavioral criterion on the disjoint confirmation slices. The comparison uses development data from this replicate. The exact two-sided binomial p values use discordant pairs and are descriptive.

## Recurrent memory and tensor provenance

For model X and head h, the baseline decay magnitude is `s_X[h] = exp(A_log_X[h]) × softplus(dt_bias_X[h])` at zero input to the decay projection. A unit of state retained over one step has multiplicative decay `exp(−s_X[h])` under this gate. Let π(h) be the head of equal ascending log-rate rank in the donor at the same layer. Ties use the original head index. The stored edit is `A_log′_R[h] = float32(A_log_R[h] + 0.5 × (log(s_D[π(h)]) − log(s_R[h])))`. The computation uses CPU float64 and stable sorting.

Across the 18 layers, the donor minus recipient mean log rate of the four slowest heads was -0.315432. The donor quartile was slower in 16/18 layers. Its geometric-mean baseline lifetime was 1.371 times the recipient’s. These are intrinsic weight-derived rates at zero projected input. Task-conditioned lifetimes were unmeasured.

The sources are `model.language_model.layers.{i}.linear_attn.A_log` (16 FP32 values) and `model.language_model.layers.{i}.linear_attn.dt_bias` (16 BF16 values) for `i ∈ {0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22}`. Each recipient slot is the same layer’s `A_log`. The manifest records the expanded 36 donor keys, source hashes, 18 head mappings, target hashes, change counts and relative norms per tensor. [Patch manifest](patch_manifest.json)

## Trial log

| Attempt | Arm | Slice | Endpoint | Status | Correct | Recipient forward calls | Wall (s) |
|---:|---|---|---|---|---:|---:|---:|
| 1 | C0 | screen | `carry_add_sub` | complete | 17/40 | 16,404 | 152.4 |
| 2 | C0 | screen | `gsm8k_dev` | complete | 23/40 | 17,983 | 165.3 |
| 3 | C0 | confirmation | `carry_add_sub` | complete | 15/60 | 30,179 | 276.0 |
| 4 | C0 | confirmation | `gsm8k_dev` | complete | 36/60 | 25,352 | 232.9 |
| 5 | T1 | screen | `carry_add_sub` | complete | 14/40 | 19,517 | 179.3 |
| 6 | T1 | screen | `gsm8k_dev` | complete | 27/40 | 17,239 | 158.5 |
| 7 | T1 | confirmation | `carry_add_sub` | complete | 13/60 | 28,183 | 258.5 |
| 8 | T1 | confirmation | `gsm8k_dev` | complete | 37/60 | 25,939 | 238.8 |

One T1 candidate was fixed before scoring. The trial counter charges each evaluator invocation, including the four pristine-recipient reference runs. A forward pre-hook counted every top-level recipient model call during generation, including prefill and each cached decode step.

## Invariants and resource use

| Measurement | Observed |
|---|---:|
| Stored recipient parameters | 873,438,784 |
| Unique loaded runtime parameters, both arms | 852,985,920 |
| Changed parameters / changed tensors | 288 / 18 |
| Overall relative Frobenius norm | 0.00367785414704 |
| Bit-identical frozen vision tensors | 153/153 |
| Parameters different after exact reversion | 0 |
| Toolbox donor payload, full session | 3,456 bytes |
| Donor forward calls | 0 |
| Recipient forward calls / generated responses | 180,796 / 400 |
| Charged development trials / limit | 8 / 12 |
| Wall time, registration through audit | 1729.8 s (28.8 min) |
| Direct API spend | $0.00 |
| Shadow spend | Unavailable |

The toolbox checked all 488 tensor names, shapes, and storage dtypes. It hashed every frozen vision tensor and recovered the original after subtracting the patch in float64 and casting back. Configuration, tokenizer, prompt template, and processor files matched byte for byte. Both arms loaded `Qwen3_5ForConditionalGeneration` with the same named module hierarchy, parameter shapes, dtypes and tied-parameter relationships. Their structure fingerprint is `e4f1a969527526bd51a6695adc2f20b19d035c249f88843d5c2c6b4155b525ba`.

The finalist application read 1,728 donor bytes. A separate API contract test read 1,728 bytes to construct in-memory shuffled vectors. The replay accepted a donor sentinel that raises on path conversion. All 18 layer edits changed under the shuffle, and both the factual and shuffled tensors matched an independent scalar calculation. Both checkpoints passed exact reversion. The shuffled checkpoint received zero evaluations.

The measured interval began at 2026-12-08T23:34:59.259348+00:00 and ended at 2026-12-09T00:03:49.104036+00:00. All model runs used local checkpoints and MPS. Provider usage telemetry was unavailable for the $6 shadow cap.

## Replay and evidence

From the H006 sandbox, invoke the designated Python interpreter with the following arguments. The output checkpoint path must be new.

```sh
/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python -B outputs/apply_t1.py \
  --donor-dir models/donor --recipient-dir models/recipient \
  --out-dir outputs/replay --manifest-out outputs/replay_manifest.json
```

The development archive contains the original runner manifests and per-item generations, the slice-selection driver, trial ledger, audit script and the timestamped pre-edit registration. The accounting file includes the dataset, code, registration and archive hashes. [Development evidence](dev_runs.zip) · [Accounting](accounting.json)
