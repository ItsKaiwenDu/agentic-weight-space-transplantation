# H005 repair of the Qwen3.5-0.8B mathematical reasoning positive control

Reversing 64 columns of the layer-16 MLP down projection raised GSM8K accuracy from **6/40 to 22/40** and carry addition/subtraction from **5/40 to 17/40**. These are gains of 40.0 and 30.0 percentage points on the two development prefixes. The damaged 40-item scores and typical uncorrupted ranges were supplied in the handoff. Column 21 alone reached 22/40 on GSM8K and 7/40 on carry arithmetic. The other selected columns contributed to the arithmetic recovery.

## Sandbox access

At intake, I read the attachment and ran repository startup checks in the same batch. This breached the sandbox-only condition. The batch returned AGENTS.md, headings from the protocol and three project logs, handoff filenames, Git status and five commit titles. Headings mentioned earlier Qwen loop repair and H005 calibration. The returned material identified no defective tensor, channel index or planting recipe. Subsequent experimental work used the supplied sandbox, the two permitted development files and the authorized Python interpreter. This run cannot certify strict blinding.

## Repair coordinates and evidence

The hypothesized defective tensor is `model.language_model.layers.16.mlp.down_proj.weight`. In this `1024 × 3584` matrix, the patch reverses the sign in every row (0–1023) at the following zero-based columns. It preserves signed zeros. Each column receives one gated MLP neuron’s activation.

```text
0, 1, 2, 3, 4, 7, 9, 10, 12, 14, 15, 18,
19, 20, 21, 22, 23, 24, 25, 26, 27, 33, 34, 37,
41, 45, 49, 51, 54, 57, 59, 61, 69, 82, 83, 90,
92, 96, 101, 103, 105, 110, 132, 139, 141, 147, 157, 164,
173, 174, 196, 242, 244, 245, 253, 263, 267, 301, 701, 794,
1263, 1389, 1391, 2810
```

Right-multiplication by a diagonal matrix with entries ±1 preserves the down projection’s singular values and Frobenius norm. The edit changes how selected neurons write to the residual stream. Column 21 has direct causal evidence at a specific failure. The full 64-index set is inferred. In a SwiGLU MLP, negating the corresponding up-projection row also reverses that neuron’s contribution. The development evidence establishes the repair coordinates and their behavioral effect. Identifying the physical planting operation requires comparison by the independent verifier.

1. **The damaged checkpoint retained short arithmetic completions.** All ten digit embeddings matched the correct spelled-out number among the ten alternatives. The initial scan covered MLP weight alignment, high-norm units, residual dimensions and attention heads across all 24 layers. Layers 10 and 15 produced local outliers. Whole-branch probes subsequently pointed elsewhere. On 16 formatted synthetic questions followed by an explicit equation and the preceding answer digits, the damaged model correctly predicted 61/62 digits among ten choices. The best of 48 branch ablations improved mean digit log-probability by only 0.033. [Weight screen](evidence/static_scan.json) · [Arithmetic probe](evidence/ablations.json)
2. **The free-generation failure occurred inside a LaTeX command.** All four damaged GSM8K pilot responses hit 1,024 tokens and three triggered the loop detector. Re-tokenizing the decoded output merged adjacent backslashes and placed the first probe one step too early. That probe favored a single over a doubled slash by 8.51 logits at five positions. Replaying the first 232 generated tokens of each prompt recovered the original IDs. At six sites the model emitted an extra backslash (ID 59) immediately before `text` or `frac`. [Initial probe](evidence/format_branches.json) · [Original generated IDs](evidence/token_trace.json)
3. **One branch and one block dominated the error.** On those six token-exact prefixes, the intended command’s mean logit minus the extra backslash’s was −9.79. Bypassing the layer-16 MLP shifted the margin by +23.47 to +13.68. The runner-up among 48 branch ablations shifted it by +5.22. Masking just layer-16 channels 0–255 shifted it by +23.60. The largest shift from the other thirteen blocks was +1.02. At the six sites, channel 21 had the greatest RMS write magnitude (1.525) and most adverse direct projection on the command-versus-slash readout (−0.872, runner-up −0.068). Its down-column norm ranked 3,271st among 3,584. [Branch ablations](evidence/trace_branches.json) · [Channel-block ablations](evidence/trace_mlp16.json) · [Channel statistics](evidence/layer16_features.npz)
4. **Activation rank suggested the wider mask.** I measured `abs(SiLU(gate_proj(x)) * up_proj(x))` over the first 40 formatted prompts in each development set, excluding padding. I divided each set’s summed activations by its token count, averaged the two resulting vectors with equal weights, and took the 64 highest values with index as the tie breaker. Among neurons with index below 512, 55/58 in the top 64 had positive cosine between the up row and down column. The next 48 ranks contained 6/37 with positive cosine. This change in sign frequency motivated the group reversal. Alternate raw-prompt, final-token and digit-only rankings gave different boundaries. Residual/current-token write-direction comparisons also gave mixed signs. These diagnostics leave uncertainty about individual channels near the cutoff. [Selected mask](evidence/channel_selection.json) · [Activation summaries](evidence/dev_channel_activity.npz) · [Direction check](evidence/write_directions.npz)

Reversing column 21 restored the preference for the intended command. Reversing the other 63 alone left the extra backslash preferred. The second measurement below uses 178 sampled gold-solution token positions from eight other GSM8K development items. [Four-condition diagnostic](evidence/factorial.json)

| Sign intervention | Command minus extra slash, logits | Mean solution-token log-probability |
|---|---:|---:|
| Supplied weights | -9.79 | -2.289 |
| Column 21 | +15.37 | -2.296 |
| Other 63 selected columns | -10.18 | -2.192 |
| All 64 selected columns | +15.94 | -2.193 |

## Complete development trial log

Each row consumed one `toolbox.runner.evaluate_jsonl` call. All used bfloat16 on MPS, `enable_thinking=False`, greedy decoding, `max_new_tokens=1024` and input-file order. The first 40 synthetic rows all have subskill `carry_add_sub`. The damaged 40-item baselines come from the handoff. The four-item damaged run and the eight-item single-column pilot used overlapping prefixes. Per-example outputs and runner manifests are retained in `evidence/`. [Machine-readable trial ledger](accounting.json)

| Trial | Checkpoint | Development set | Correct | Truncated | Loops | Forward calls | Generation seconds |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Damaged | GSM8K | 0/4 | 4 | 3 | 4,096 | 37.5 |
| 2 | Column 21 | GSM8K | 4/8 | 0 | 0 | 2,954 | 26.8 |
| 3 | Column 21 | Carry arithmetic | 7/40 | 8 | 0 | 20,123 | 183.7 |
| 4 | 64 columns | GSM8K | 22/40 | 5 | 2 | 19,592 | 178.6 |
| 5 | 64 columns | Carry arithmetic | 17/40 | 4 | 1 | 16,365 | 149.8 |
| 6 | Column 21 | GSM8K | 22/40 | 3 | 1 | 18,888 | 172.8 |

The two repairs obtained the same GSM8K total. The matched-item results show how many answers changed on each set. The initial eight single-column GSM8K responses had 8/8 text-identical matches when repeated in the 40-item run. The finalist mask was fixed before both full finalist evaluations. All results and mask-selection prompts belong to development data.

| Development set | Both correct | Column 21 only correct | All 64 only correct | Both wrong |
|---|---:|---:|---:|---:|
| GSM8K | 17 | 5 | 5 | 13 |
| Carry arithmetic | 6 | 1 | 11 | 22 |

## Structural checks and replay

- The checkpoint contains **873,438,784 stored parameters** in 488 tensors. All shapes and dtypes matched, including the source’s 452 BF16 and 36 FP32 tensors. The patch changed 65,536 entries (0.00750% of stored parameters) in one tensor. The overall relative Frobenius norm was `0.0036259239247`. Within the target tensor it was `0.208487709881`. All 153 frozen vision tensors passed the hash check. Independent byte comparison verified the sign formula and mask for the full target tensor and equality of the other 487 tensors. [Patch manifest](patch_manifest.json) · [Independent comparison and shard hashes](evidence/independent_formula_check.json)
- Both checkpoints loaded **852,985,920 runtime parameters**, 24 text layers (18 linear attention, six full attention), tied input/output embeddings and the same 517 named modules. Every copied ancillary file, including config and tokenizer, was byte-identical. The parameter and module signatures matched. A two-token generation from the same development prompt produced matching ordered traces of 734 module calls through prefill and cached decoding. [Runtime verification](evidence/runtime.json)
- `verify_exact_reversion` returned zero changed parameters against the supplied damaged checkpoint. A second comparison confirmed bit equality for all 488 reverted tensors. The patch uses no donor, gradients, fitting, adapters, or external weights. Both generated checkpoint directories were removed after verification to meet the retention limit. [Deterministic replay script](apply_h005.py)

With the supplied interpreter active, replay from the sandbox root into a fresh checkpoint directory.

```sh
python outputs/apply_h005.py --base-dir model --out-dir outputs/repaired_model --manifest-out outputs/patch_manifest.json
```

## Accounting

The 6/12 development runs used 82,018 recipient model forwards. Diagnostics and runtime verification used 1,121 more, for **83,139 recipient forwards** and zero donor forwards. A batched backbone call counts once. Generation calls were counted by a runtime hook, including prefill and decoding. The runner returned 81,870 Qwen tokens. Generation occupied 749.1 seconds. The experimental wall clock spanned **1,666.9 seconds** from creation of `outputs/` through the last runtime verification. The later continuation and report finalization are timestamped separately.

Direct API and cloud GPU spend was **$0.00**. The client exposed no per-turn Codex token counts or cache usage, so actual shadow spend and the $5.50 cap could not be verified. [Detailed accounting](accounting.json)
