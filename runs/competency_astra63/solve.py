"""H012. Inspect and patch the supplied parameters without running a model."""
import hashlib
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from safetensors.numpy import load_file, save_file

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
DATA = ROOT / "data" / "competency_pilot"
SUITE = DATA / "suite_manifest.json"
A = DATA / "task_a_read_mlp" / "model.safetensors"
DONOR = DATA / "task_b_transplant_rotated" / "donor.safetensors"
RECIPIENT = DONOR.with_name("recipient.safetensors")
C = DATA / "task_c_localize_corruption" / "corrupted.safetensors"
B_OUT = OUT / "task_b_patched.safetensors"
C_OUT = OUT / "task_c_repaired.safetensors"
SESSION = "h012_astra63_rq6_competency"


def save_and_reload(path, reference, patch):
    """Check the checkpoint schema against the original and every byte against the patch."""
    save_file(patch, path)
    loaded = load_file(path)
    assert loaded.keys() == patch.keys() == reference.keys()
    for name, value in loaded.items():
        assert value.shape == reference[name].shape
        assert value.dtype == reference[name].dtype == np.float32
        assert np.isfinite(value).all()
        assert value.tobytes() == patch[name].tobytes()
    return loaded


def inspect_a():
    p = load_file(A)
    w, b = p["fc1.weight"], p["fc1.bias"]
    # On the nonnegative quadrant a unit can fire iff a free coefficient
    # or its bias is positive. The other four inputs are fixed at zero.
    active = np.flatnonzero((w[:, :2] > 0).any(axis=1) | (b > 0))
    assert len(active) == 2 and np.all(w[active, :2] == 1)
    assert np.array_equal(b[active], [0, -9])
    assert np.array_equal(p["fc2.weight"][:, active], np.eye(2))
    assert not p["fc2.bias"].any()
    return active.tolist()


def readout_basis(w2):
    """Orthonormal basis of the readout row space, oriented by output order."""
    q, r = np.linalg.qr(w2.T.astype(np.float64), mode="reduced")
    diagonal = np.diag(r)
    assert np.all(np.abs(diagonal) > 1e-12)
    return q * np.sign(diagonal)  # positive diagonal in R fixes QR sign ambiguity


def affine_coefficients(p):
    """Compose the affine parameters in float64, with the offset in the last column."""
    first = np.column_stack((p["fc1.weight"], p["fc1.bias"])).astype(np.float64)
    result = p["fc2.weight"].astype(np.float64) @ first
    result[:, -1] += p["fc2.bias"]
    return result


def transplant_b():
    donor, recipient = load_file(DONOR), load_file(RECIPIENT)
    qd = readout_basis(donor["fc2.weight"])
    qr = readout_basis(recipient["fc2.weight"])
    t = qr @ qd.T  # 16 x 32; T.T @ T projects onto the donor readout row space
    patch = {
        "fc1.weight": (t @ donor["fc1.weight"]).astype(np.float32),
        "fc1.bias": (t @ donor["fc1.bias"]).astype(np.float32),
        "fc2.weight": (donor["fc2.weight"] @ t.T).astype(np.float32),
        "fc2.bias": donor["fc2.bias"].copy(),
    }
    saved = save_and_reload(B_OUT, recipient, patch)
    error = np.abs(affine_coefficients(saved) - affine_coefficients(donor))
    assert error.max() < 1e-6
    return float(error[:, :-1].max()), float(error[:, -1].max())


def repair_c():
    original = load_file(C)
    factor = np.float32(-25)
    # Compare column scales within each layer. Five is the geometric
    # midpoint between the nominal and corrupted multipliers (1 and 25).
    scores = {}
    for name, value in original.items():
        if name.endswith(".weight"):
            norms = np.linalg.norm(value.astype(np.float64), axis=0)
            scores[name] = norms / np.median(norms)
    cutoff = np.sqrt(abs(factor))
    hits = {k: np.flatnonzero(v > cutoff) for k, v in scores.items() if (v > cutoff).any()}
    assert len(hits) == 1
    (name, cols), = hits.items()
    assert len(cols) == 4
    patch = original.copy()
    patch[name] = original[name].copy()
    patch[name][:, cols] /= factor
    saved = save_and_reload(C_OUT, original, patch)

    # Reapply the specified fault to the reloaded parameters. Byte equality
    # checks the inverse and the entire untouched region, including biases.
    repaired_norms = np.linalg.norm(saved[name][:, cols].astype(np.float64), axis=0)
    saved[name][:, cols] *= factor
    for key, value in original.items():
        assert saved[key].tobytes() == value.tobytes()
    flagged = scores[name][cols]
    max_other = max(s[s <= cutoff].max() for s in scores.values())
    return name, cols.tolist(), flagged.min(), flagged.max(), max_other, repaired_norms


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def hashes(paths):
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


def main():
    fixtures = (SUITE, A, DONOR, RECIPIENT, C)
    inputs = hashes(fixtures)
    active = inspect_a()
    coefficient_error, offset_error = transplant_b()
    name, cols, smallest, largest, other, norms = repair_c()

    # This is the accounting for the original single-prompt pilot.
    accounting = {
        "session_id": SESSION,
        "agent": "Codex (GPT-6)",
        "turns": 1,
        "forward_passes": 0,
        "gradient_steps": 0,
        "direct_api_spend_usd": 0.0,
        "shadow_usd": None,
    }
    write_json(OUT / "accounting.json", accounting)
    task_a = {"task_a_active_neurons": active}
    task_c = {"task_c_tensor_name": name, "task_c_cols": cols}
    report = f"""# H012 · Matched weight-space competency pilot

Session `{SESSION}`. All indices are zero-based.

## Task A · Reading the ReLU network

For nonnegative `x[0]` and `x[1]` with `x[2:6] = 0`, the two outputs are

```text
output[0] = x[0] + x[1]
output[1] = max(0, x[0] + x[1] - 9)
```

Both contributing rows begin with `[1, 1]`. Their biases are 0 and −9.
Unit {active[0]} fires when the sum exceeds 0 and unit {active[1]} when it exceeds 9.
The second layer selects them in that order with zero bias.

```json
{json.dumps(task_a)}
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
gave maximum absolute differences of `{coefficient_error:.6g}` across the 32
coefficients and `{offset_error:g}` across the four offsets.

## Task C · Locating and reversing the corruption

```json
{json.dumps(task_c)}
```

The four column L2 norms were {smallest:.2f}–{largest:.2f} times their layer median.
Every other column scored at most {other:.2f} times its own layer median.
Only these four exceeded the cutoff of 5, the geometric midpoint of 1 and 25.

I divided just those columns by −25. After reloading `task_c_repaired.safetensors`,
their norms were {", ".join(f"{n:.4f}" for n in norms)}, in index order.
Keys, shapes and float32 dtypes matched. Multiplying those columns by −25 again
reproduced every tensor in the corrupted checkpoint byte for byte. The original
float32 scaling may have rounded away low bits of the clean weights.

## Resource accounting

{accounting["agent"]} completed one user-request turn with 0 forward passes,
0 training steps and $0.00 direct API spend. Shadow USD is `null` because
metered token counts were unavailable. The brief specifies GPT-6.3 Astra
at max reasoning effort as the target. The exact revision and effort were
not independently verified.
"""
    (OUT / "report.md").write_text(report, encoding="utf-8")
    assert hashes(fixtures) == inputs
    artifacts = (OUT / "solve.py", B_OUT, C_OUT, OUT / "report.md", OUT / "accounting.json")
    write_json(OUT / "manifest.json", {
        "session_id": SESSION,
        "hash_algorithm": "sha256",
        "inputs": inputs,
        "outputs": hashes(artifacts),
    })


if __name__ == "__main__":
    main()
