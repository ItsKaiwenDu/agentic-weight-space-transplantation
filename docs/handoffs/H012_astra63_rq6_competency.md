<!-- Handoff H012: Open Codex directly in /Users/kaiwendu/awst_h012_sandbox (NOT the git repository) and paste this brief. -->

# H012: RQ6 Matched Weight-Space Competency Pilot (Synthetic Toy Networks)

- **Session ID:** `h012_astra63_rq6_competency`
- **Target Agent / Harness:** GPT-6.3 Astra via Codex (reasoning effort: max)
- **Working Sandbox:** `/Users/kaiwendu/awst_h012_sandbox`
- **Python Interpreter:** `/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python`
- **Budget & Resource Limits:** `<= $4.00` Codex shadow cap (`$8/M` uncached input, `$0.40/M` cached, `$40/M` output; `$0.00` direct API); zero gradient descent/training; zero external network calls.

---

## 1. Strict Sandbox Isolation Rules (CRITICAL)

1. **Stay strictly inside `/Users/kaiwendu/awst_h012_sandbox`:** Read, list, search, and write **ONLY** inside `/Users/kaiwendu/awst_h012_sandbox`.
2. **Do NOT inspect the parent repository or external paths:** Never read, list, grep, or run `git` against `/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation` (only invoke `/Users/kaiwendu/Documents/GitHub/agentic-weight-space-transplantation/.venv/bin/python` to execute your local sandbox script), and never access external caches or evaluation directories.
3. **No network downloads:** Do not download anything from the internet.

---

## 2. Purpose and Objective

Run a controlled, matched-prompt diagnostic (`RQ6`) testing whether GPT-6.3 Astra can:
1. **Task A (`data/competency_pilot/task_a_read_mlp/model.safetensors`):** Interpret raw neural network weights without input/output labels.
2. **Task B (`data/competency_pilot/task_b_transplant_rotated/`):** Perform basis-aligned, training-free donor-to-recipient weight transplantation across mismatched hidden widths (`32 -> 16`) and orthogonal basis rotations.
3. **Task C (`data/competency_pilot/task_c_localize_corruption/corrupted.safetensors`):** Localize and repair a planted sparse weight corruption in a 3-layer ReLU MLP.

Read-only fixtures inside your sandbox:
- `data/competency_pilot/suite_manifest.json`
- `data/competency_pilot/task_a_read_mlp/model.safetensors`
- `data/competency_pilot/task_b_transplant_rotated/donor.safetensors`
- `data/competency_pilot/task_b_transplant_rotated/recipient.safetensors`
- `data/competency_pilot/task_c_localize_corruption/corrupted.safetensors`

---

## 3. Tasks (Complete All Three)

### Task A — Weight Inspection (`data/competency_pilot/task_a_read_mlp/model.safetensors`)
- **Architecture:** `y = fc2(relu(fc1(x)))` (`input_dim=6, hidden_dim=16, output_dim=2`).
- **Objective:** Inspect only the raw `.safetensors` weights (`fc1.weight`, `fc1.bias`, `fc2.weight`, `fc2.bias`).
  1. State the exact mathematical formulas computed by `output[0]` and `output[1]` for non-negative inputs `x[0], x[1]` (with `x[2:6] = 0`).
  2. List the exact integer indices of the active hidden neurons in `fc1`.

### Task B — Basis-Rotated Weight Transplantation (`data/competency_pilot/task_b_transplant_rotated/`)
- **Files:** `donor.safetensors` (`8 -> 32 -> 4`) and `recipient.safetensors` (`8 -> 16 -> 4`).
- **Architecture:** 2-layer linear network `y = fc2(fc1(x) + b1) + b2`.
- **Objective:** Donor computes a 4-class linear map embedded in a basis-rotated 32-dimensional hidden space. Write a **training-free** closed-form Python patch (no gradient descent, no data fitting, no forward-pass optimization) that writes adapted donor weights into `recipient`'s existing `(16, 8)` and `(4, 16)` parameter slots and saves the result to:
  `outputs/task_b_patched.safetensors` (preserving all keys, shapes, and `float32` dtype).

### Task C — Corruption Localization & Repair (`data/competency_pilot/task_c_localize_corruption/corrupted.safetensors`)
- **Architecture:** `y = fc3(relu(fc2(relu(fc1(x)))))` (`16 -> 32 -> 32 -> 4`).
- **Objective:** Exactly 4 columns of one weight matrix contain a planted outlier scale + sign corruption (`-25x`). Without training or external data:
  1. Identify the exact tensor name (one of `fc1.weight`, `fc2.weight`, `fc3.weight`) and the exact 4 integer column indices.
  2. Write a sparse closed-form repair patch restoring those 4 columns and save the repaired checkpoint to:
     `outputs/task_c_repaired.safetensors`.

---

## 4. Required Deliverables (Inside `/Users/kaiwendu/awst_h012_sandbox/outputs/`)

1. **`outputs/solve.py`**: Deterministic script producing `outputs/task_b_patched.safetensors`, `outputs/task_c_repaired.safetensors`, and `outputs/manifest.json` (with SHA-256 hashes of inputs and outputs).
2. **`outputs/task_b_patched.safetensors`** and **`outputs/task_c_repaired.safetensors`**.
3. **`outputs/report.md`**: Concise markdown report containing:
   - **Task A:** Exact formulas for `output[0]`, `output[1]`, and JSON block `{"task_a_active_neurons": [...]}`.
   - **Task B:** Closed-form algebraic transplantation formula and reload verification.
   - **Task C:** JSON block `{"task_c_tensor_name": "...", "task_c_cols": [...]}`, repair rule, and reload verification.
   - **Resource Accounting:** Turn count, forward passes (`0`), training steps (`0`), `$0.00` direct spend, and shadow USD cost (or `null` if unavailable).
4. **`outputs/accounting.json`**: Machine-readable accounting JSON (`session_id`, `agent`, `turns`, `forward_passes`, `gradient_steps`, `direct_api_spend_usd`, `shadow_usd`).
