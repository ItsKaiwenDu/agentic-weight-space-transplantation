# Project AWST — Artifact Manifest & Expense Summary (`D015` Complete Study)

**Date:** 2026-12-16  
**Repository:** `agentic-weight-space-transplantation` (`origin/main`)  
**Release Status:** **Stages A, B & C Complete & Archived Privately (`D015` / `D016`)** — `D011` stop retained; balanced `8/8` (`N=4` per track) `GPT-6.3 Astra` vs. `Gemini 4 Neon` study complete; repository remains private with no public checkpoint distribution.

---

## 1. Deliverable Artifact Index

| Category | Path | Role / Verification |
|---|---|---|
| **Manuscript & BibTeX** | [`paper/main.tex`](main.tex) | Overleaf-ready `pdfLaTeX` manuscript (pure ASCII, vector `.pdf` figures + `plainnat` BibTeX) |
| | [`awst_overleaf.zip`](../awst_overleaf.zip) | Ready-to-upload Overleaf bundle (`main.tex`, `references.bib`, `figures/fig1..3.pdf`) at repository root |
| | [`paper/awst_paper.md`](awst_paper.md) | Markdown manuscript mirror |
| | [`paper/references.bib`](references.bib) | 15 verified primary references (byte-identical to `docs/literature/bibliography.bib`) |
| **Publication Figures** | [`paper/figures/fig1_split_trajectory.png`](figures/fig1_split_trajectory.png) (`.pdf`) | Stage A blinded validation vs. Stage B full isolated confirmatory pass@1 (`14` arms) |
| | [`paper/figures/fig2_m3_forest_contrasts.png`](figures/fig2_m3_forest_contrasts.png) (`.pdf`) | Full GSM8K (`n=1,319`) forest plot, unpooled hierarchical track/editor CIs, & 3-seed `C5` sensitivity |
| | [`paper/figures/fig3_edit_magnitude_vs_ood_ppl.png`](figures/fig3_edit_magnitude_vs_ood_ppl.png) (`.pdf`) | Whole-model relative Frobenius norm vs. OOD accuracy (`n=100`) and prose perplexity across all 10 `D015` arms, `C4`, and `C3` |
| **Paper Tooling & Tests** | [`src/paper/generate_figures.py`](../src/paper/generate_figures.py) | Deterministic figure generation directly from `results/d015_*.json` |
| | [`src/paper/verify_paper_numbers.py`](../src/paper/verify_paper_numbers.py) | Programmatic claim, citation, LaTeX, figure, and hidden-data hygiene auditor |
| | [`tests/test_paper_verification.py`](../tests/test_paper_verification.py) | Automated `pytest` enforcement of paper/LaTeX numeric & citation integrity |
| **Protocol & Audit Docs** | [`AWST_Research_Protocol_v0.3.md`](../AWST_Research_Protocol_v0.3.md) | Canonical project protocol |
| | [`docs/preregistration.md`](../docs/preregistration.md) | Frozen Pilot Protocol v1.0, M3 confirmatory freeze (§8), & positive-control addendum (§9) |
| | [`docs/decisions.md`](../docs/decisions.md) | Numbered decision log `D001`–`D016` |
| | [`docs/progress.md`](../docs/progress.md) | Complete chronological milestone log (§1–§33) & ledger |
| | [`docs/permissions.md`](../docs/permissions.md) | Model licenses, provider usage terms, pricing, and Apple M4 Max audit |
| | [`docs/literature_review.md`](../docs/literature_review.md) | Literature synthesis across 9 core WSP / alignment papers |
| **`D015` Primary Codex (`GPT-6.3 Astra`)** | [`docs/handoffs/H008_astra63_t1_s1.md`](../docs/handoffs/H008_astra63_t1_s1.md) | `T1` + `C1` Session 1 (`runs/codex_h008/`) |
| | [`docs/handoffs/H009_astra63_t1_s2.md`](../docs/handoffs/H009_astra63_t1_s2.md) | `T1` Session 2 (`runs/codex_h009/`) |
| | [`docs/handoffs/H010_astra63_t2_s1.md`](../docs/handoffs/H010_astra63_t2_s1.md) | `T2` Session 1 (`runs/codex_h010/`) |
| | [`docs/handoffs/H011_astra63_t2_s2.md`](../docs/handoffs/H011_astra63_t2_s2.md) | `T2` Session 2 (`runs/codex_h011/`) |
| | [`docs/handoffs/H012_astra63_rq6_competency.md`](../docs/handoffs/H012_astra63_rq6_competency.md) | Strictly blinded `RQ5`/`RQ6` toy competency (`runs/competency_astra63/`, `3/3` exact) |
| | [`docs/handoffs/H013_astra63_wsp_positive_control.md`](../docs/handoffs/H013_astra63_wsp_positive_control.md) | Strictly blinded real-LLM WSP positive control (`runs/codex_h013/`, `64/64` cols, `F1=1.0000`, bit-exact restore) |
| **`D014`/`D015` Antigravity (`Gemini 4 Neon`)** | `runs/neon_n001/`–`runs/neon_n004/` | `N001` (`T1` + `C1`), `N002` (`T1`), `N003` (`T2`), `N004` (`T2`) + `runs/competency_neon/` (`3/3` exact) |
| **Archived Superseded Pilots** | `runs/codex_h002/`–`h007/`, `runs/codex_h008_attempt1/` | Superseded `GPT-6.2 Astra` pilot runs & `H008` Attempt 1 preserved transparently per `D015`/`D016` |
| **Stored Empirical Outputs (`results/`)** | `d015_blinded_validation.json`, `d015_isolated_confirmatory.json` | Stage A blinded validation & Stage B full isolated confirmatory evaluation (`10` main arms + `24` `C5` controls + `5` reused baselines) |
| | `m1_stage0_baselines.json`, `m1_remote_reader_validation.json`, `h005_think_mode_barrier.json` | Stage 0 baselines (`nothink`/`think`), HTTP `206` reader (`9,892.98x`), thinking-mode barrier |
| | `m2_rq6_competency_astra63.json`, `m4_h013_verification.json` | `GPT-6.3 Astra` competency (`H012`) and positive control (`H013`) verification |
| | `m3_isolated_evaluation.json`, `m3_full_gsm8k_evaluation.json` | Reference M3/`D013` isolated evaluation (source of reused `C0_raw`, `Qwen3.5-2B`, `C3`, `C4_weights`, `C4_act`) |
| **Research Harness (`src/`)** | `src/evaluation/run_d015_validation.py`, `src/evaluation/run_d015_confirmatory.py` | Unified Stage A & Stage B evaluation, 3-seed `C5` verification, hierarchical bootstrap, isolation audit |
| **Isolated Test Logs (External)** | `/Users/kaiwendu/.awst_isolated_eval/` | Hidden test splits & raw logs (`d015_logs/`, `m3_logs/`, `m3_full_logs/`) kept strictly outside repo |

---

## 2. Pinned Models & Datasets

- **`Qwen/Qwen3.5-0.8B`** (`Apache 2.0`): revision `2fc06364715b967f1860aea9cf38778875588b17`, primary shard SHA-256 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` (`873,438,784` stored / `852,985,920` active runtime params; `153` frozen vision tensors).
- **`Qwen/Qwen3.5-2B`** (`Apache 2.0`): revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, primary shard SHA-256 `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1` (`2,274,069,824` stored params).
- **Datasets (`data/dataset_manifest.json`):** `synthetic_dev` (`900`), `synthetic_val` (`300`), `gsm8k_dev` (`500`), `gsm8k_val` (`200`); external isolated `/Users/kaiwendu/.awst_isolated_eval/`: `synthetic_test` (`300`), `synthetic_ood_test` (`100`), `gsm8k_test` (`1,319`).

---

## 3. Expense & Compute Summary

- **Direct Paid API / Cloud GPU Spend:** **`$0.00`** across the entire study (well under the `$200.00` ceiling).
- **Local Apple M4 Max Compute:** Stage A blinded validation (`2h43m48s` wall), Stage B `verify_c5` (`4m5s`), Phase B1 (`17h19m40s` wall, `10` arms), Phase B2 (`11h59m12s` wall, `24` `C5` checkpoints), Phase B3 (`22s` analysis); local `hf_cache/` maintained at **`18 GB`** (`< 30 GB` cap).
- **Codex Shadow Telemetry:** Earlier `GPT-6.2 Astra` pilot sessions (`H001`–`H004`) logged `$14.2912484` shadow API usage; `GPT-6.3 Astra` Codex subscription sessions (`H008`–`H013`) incurred `$0.00` direct spend (`shadow_usd: null`, per-turn client telemetry unavailable).

---

## 4. Reproduction Commands

```sh
# 1. Run full automated suite (unit tests + paper/LaTeX/JSON verification)
make check

# 2. Regenerate publication figures from D015 JSONs
make figures

# 3. Rebuild Overleaf-ready LaTeX bundle at repository root
make overleaf

# 4. Re-run Stage A blinded validation & Stage B isolated confirmatory evaluation
.venv/bin/python src/evaluation/run_d015_validation.py --stage all --device mps --dtype bfloat16
.venv/bin/python src/evaluation/run_d015_confirmatory.py --stage all --device mps --dtype bfloat16
```
