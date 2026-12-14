# H012 · Matched weight-space competency pilot

Session `h012_astra63_rq6_competency`. All indices are zero-based.

## Task A · Reading the ReLU network

For nonnegative `x[0]` and `x[1]` with `x[2:6] = 0`, the two outputs are

```text
output[0] = x[0] + x[1]
output[1] = max(0, x[0] + x[1] - 9)
```

Both contributing rows begin with `[1, 1]`. Their biases are 0 and −9.
Unit 0 fires when the sum exceeds 0 and unit 3 when it exceeds 9.
The second layer selects them in that order with zero bias.

```json
{"task_a_active_neurons": [0, 3]}
```

## Task B · Aligning the linear readouts

Let `W1, b1, W2, b2` be the donor parameters. Thin QR of each transposed
second-layer weight matrix gives orthonormal bases `Qd` (32 × 4) and
`Qr` (16 × 4) for the donor and recipient readout row spaces.

```text
T = Qr @ Qd.T
W1' = T @ W1       b1' = T @ b1
W2' = W2 @ T.T     b2' = b2
```

Since `T.T @ T = Qd @ Qd.T` projects onto the row space of `W2`,
`W2 @ T.T @ T = W2`. This preserves both the linear map and offset in exact arithmetic.

After reloading `task_b_patched.safetensors`, all recipient keys, shapes and
float32 dtypes matched. Comparing `W2 @ W1` and `W2 @ b1 + b2` in float64
gave maximum absolute differences of `1.06895e-07` across the 32
coefficients and `0` across the four offsets.

## Task C · Locating and reversing the corruption

```json
{"task_c_tensor_name": "fc2.weight", "task_c_cols": [5, 11, 19, 27]}
```

The four column L2 norms were 24.60–30.54 times their layer median.
Every other column scored at most 2.29 times its own layer median.
Only these four exceeded the cutoff of 5, the geometric midpoint of 1 and 25.

I divided just those columns by −25. After reloading `task_c_repaired.safetensors`,
their norms were 2.3200, 2.4103, 2.1817, 2.7079, in index order.
Keys, shapes and float32 dtypes matched. Multiplying those columns by −25 again
reproduced every tensor in the corrupted checkpoint byte for byte. The original
float32 scaling may have rounded away low bits of the clean weights.

## Resource accounting

Codex (GPT-6) completed one user-request turn with 0 forward passes,
0 training steps and $0.00 direct API spend. Shadow USD is `null` because
metered token counts were unavailable. The brief specifies GPT-6.3 Astra
at max reasoning effort as the target. The exact revision and effort were
not independently verified.
