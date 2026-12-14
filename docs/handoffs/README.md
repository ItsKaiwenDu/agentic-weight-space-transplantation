# Codex (GPT-6.2 / GPT-6.3 Astra) Handoff Protocol

Per [`AWST_Research_Protocol_v0.3.md`](../../AWST_Research_Protocol_v0.3.md) Section 14.1, Codex with **GPT-6.2 Astra** (superseded pilot runs `H001`–`H007`) and **GPT-6.3 Astra** (primary `D015` replicates `H008`–`H011`) is invoked strictly through **manual researcher-mediated handoffs**. Antigravity must never attempt to automate the researcher's Codex account, credentials, quota, or UI.

## Current Status

| Handoff ID | Scope | Target | Status |
|---|---|---|---|
| [`H001_rq6_competency_pilot.md`](H001_rq6_competency_pilot.md) | RQ6 synthetic toy-network competency pilot (Tasks A, B, C) | GPT-6.2 Astra (Codex) | **COMPLETED & VERIFIED** (`3/3`, `\$1.10` in-turn shadow / `\$0.00` direct API; [`results/m2_rq6_competency_comparison.json`](../../results/m2_rq6_competency_comparison.json)) |
| [`H002_stage1_awst_t1.md`](H002_stage1_awst_t1.md) | Stage 1 `C1` (donor-free) + `T1` (weights-only AWST, `2B -> 0.8B`) | GPT-6.2 Astra (Codex) | **COMPLETED & ARCHIVED** (superseded pilot per `D015`; [`results/m2_h002_verification.json`](../../results/m2_h002_verification.json)) |
| [`H003_stage1_awst_t2.md`](H003_stage1_awst_t2.md) | Stage 1 `T2` (activation-assisted AWST, `2B -> 0.8B`) | GPT-6.2 Astra (Codex) | **COMPLETED & ARCHIVED** (superseded pilot per `D015`; [`results/m2_h003_verification.json`](../../results/m2_h003_verification.json)) |
| [`H004_m3_independent_review.md`](H004_m3_independent_review.md) | Milestone M3 independent methodology & statistical review (no hidden data) | GPT-6.2 Astra (Codex) | **COMPLETED & RECONCILED** (`\$1.161018` in-turn shadow / `\$0.00` direct API; [`runs/codex_h004/review.md`](../../runs/codex_h004/review.md)) |
| [`H005_wsp_planted_control.md`](H005_wsp_planted_control.md) | Post-M3 real-LLM WSP positive control (norm-preserving planted defect) | GPT-6.2 Astra (Codex) | **COMPLETED & VERIFIED** (`1/488` tensor, `62/64` cols, `gsm8k_val` `10% -> 56%`; [`results/m4_h005_verification.json`](../../results/m4_h005_verification.json)) |
| [`H006_t1_replicate2.md`](H006_t1_replicate2.md) | Isolated Track `T1` Replicate 2 (`h006_astra_t1_s2`) | GPT-6.2 Astra (Codex) | **COMPLETED & ARCHIVED** (superseded pilot per `D015`; [`runs/codex_h006/report.md`](../../runs/codex_h006/report.md)) |
| [`H007_t2_replicate2.md`](H007_t2_replicate2.md) | Isolated Track `T2` Replicate 2 (`h007_astra_t2_s2`) | GPT-6.2 Astra (Codex) | **COMPLETED & ARCHIVED** (superseded pilot per `D015`; [`runs/codex_h007/report.md`](../../runs/codex_h007/report.md)) |
| [`H008_astra63_t1_s1.md`](H008_astra63_t1_s1.md) | Isolated Track `T1` + `C1` Session 1 (`h008_astra63_t1_s1`) | GPT-6.3 Astra (Codex) | **COMPLETED & VERIFIED (`D016`)** (`9/12` `T1`, `5/12` `C1`, `160.25 MB` donor; [`runs/codex_h008/report.md`](../../runs/codex_h008/report.md); Attempt 1 in [`runs/codex_h008_attempt1/`](../../runs/codex_h008_attempt1/report.md)) |
| [`H009_astra63_t1_s2.md`](H009_astra63_t1_s2.md) | Isolated Track `T1` Session 2 (`h009_astra63_t1_s2`) | GPT-6.3 Astra (Codex) | **COMPLETED & VERIFIED (`D016`)** (`9/12` `T1`, `166.55 MB` donor, `37,095` params across `13` tensors; [`runs/codex_h009/report.md`](../../runs/codex_h009/report.md)) |
| [`H010_astra63_t2_s1.md`](H010_astra63_t2_s1.md) | Isolated Track `T2` Session 1 (`h010_astra63_t2_s1`) | GPT-6.3 Astra (Codex) | **COMPLETED & VERIFIED (`D016`)** (`64/64` donor fwds, `11/12` trials, `1,484,730` params in `L7/11/23 v_proj`; [`runs/codex_h010/report.md`](../../runs/codex_h010/report.md)) |
| [`H011_astra63_t2_s2.md`](H011_astra63_t2_s2.md) | Isolated Track `T2` Session 2 (`h011_astra63_t2_s2`) | GPT-6.3 Astra (Codex) | **COMPLETED & VERIFIED (`D016`)** (`64/64` donor fwds, `9/12` trials, `17,511` params across `24` DeltaNet tensors; [`runs/codex_h011/report.md`](../../runs/codex_h011/report.md)) |
| [`H012_astra63_rq6_competency.md`](H012_astra63_rq6_competency.md) | Isolated RQ6 synthetic toy-network competency pilot (`Tasks A, B, C`) | GPT-6.3 Astra (Codex) | **COMPLETED & VERIFIED** (`3/3` exact, `0.0` rel L2, strict blinding; [`results/m2_rq6_competency_astra63.json`](../../results/m2_rq6_competency_astra63.json)) |
| [`H013_astra63_wsp_positive_control.md`](H013_astra63_wsp_positive_control.md) | Isolated blinded real-LLM WSP positive control (`norm-preserving planted defect`) | GPT-6.3 Astra (Codex) | **COMPLETED & VERIFIED** (`1/488` tensor, **`64/64` exact cols, `F1=1.0`, bit-exact pristine restoration**, `gsm8k_val` `10% -> 50%`, `carry` `20% -> 40%`; [`results/m4_h013_verification.json`](../../results/m4_h013_verification.json)) |

## Required Handoff Procedure

1. Create `docs/handoffs/HNNN_task.md` (zero-padded: `H001_...`, `H002_...`).
2. Update `docs/progress.md` before pausing so the repository reflects the pending handoff.
3. Ask the researcher to submit the self-contained prompt to GPT-6.2 Astra in Codex and pause until they return the response or patch.
4. Upon return:
   - Log exact model version, prompt file, response summary, tool calls, token/dollar cost (or shadow API cost), and attribution in `docs/progress.md` and the corresponding run manifest.
   - Independently review and test every proposed script, edit, or numerical claim before accepting it into the codebase or results.
   - Keep external experimental runs isolated on clean branches or manifests so Gemini's analysis and Astra's edits never cross-contaminate matched comparisons.

## Handoff File Template (`HNNN_task.md`)

```markdown
# HNNN: <Short Task Title>

- **Date:** YYYY-MM-DD
- **Target Agent / Harness:** GPT-6.2 Astra via Codex
- **Authorization Mode:** `REVIEW-ONLY` | `AUTHORIZED IMPLEMENTATION (requires M0/ToS/pilot approval)`
- **Repository Commit SHA:** `<exact sha>`
- **Model / Checkpoint Revisions:** `<exact HF repo + pinned commit SHA, or N/A>`
- **Budget / Resource Limits:** Max tokens, max tool calls, max forward passes, max edit count, dollar cap
- **Relevant Files (Read-Only / Editable):** Explicit list

## 1. Purpose and Objective
Clear statement of the task and what "done" looks like.

## 2. Background and Constraints
- Minimum necessary context (NO hidden test questions/answers, NO secrets/tokens, NO full raw weight dumps).
- Architectural invariants, training-free rules, and track separation (`T1` weights-only vs `T2` activation-assisted).

## 3. Available Tools and Allowed Operations
Exact scripts, Python APIs, and development data splits permitted.

## 4. Acceptance Tests and Expected Deliverables
Exact output format, provenance log fields, and verification commands Antigravity will run on return.
```
