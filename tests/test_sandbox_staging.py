"""Unit tests for isolated D014 replicate sandbox staging and leakage checks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from src.evaluation.stage_replicate_sandboxes import (
    CODEX_63_SESSIONS,
    CODEX_SESSIONS,
    NEON_SESSIONS,
    audit_sandbox_leakage,
    stage_sandbox,
)


def test_stage_sandbox_isolation_and_toolbox_imports(tmp_path: Path) -> None:
    for spec in (NEON_SESSIONS[0], NEON_SESSIONS[2], CODEX_SESSIONS[0], CODEX_63_SESSIONS[0], CODEX_63_SESSIONS[2]):
        sb = stage_sandbox(spec, tmp_path, skip_models=True)
        assert (sb / "BRIEF.md").exists()
        assert (sb / "data" / "gsm8k_dev.jsonl").exists()
        assert (sb / "data" / "synthetic_dev.jsonl").exists()
        assert not (sb / "data" / "gsm8k_val.jsonl").exists()
        assert audit_sandbox_leakage(sb, extra_forbidden=tuple(spec.get("extra_forbidden", ()))) == []

        # Verify copied toolbox imports cleanly inside the isolated sandbox
        res = subprocess.run(
            [
                sys.executable,
                "-c",
                "from toolbox.tools import AgentWeightToolbox; "
                "from toolbox.patch_applier import apply_tensor_patches, verify_exact_reversion; "
                "from toolbox.runner import evaluate_jsonl; "
                "print('OK')",
            ],
            cwd=sb,
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.stdout.strip() == "OK"


def test_audit_sandbox_leakage_catches_forbidden_hints(tmp_path: Path) -> None:
    sb = stage_sandbox(NEON_SESSIONS[1], tmp_path, skip_models=True)
    (sb / "notes.txt").write_text("Check layers.13.linear_attn from H003!", encoding="utf-8")
    hits = audit_sandbox_leakage(sb)
    assert any("layers.13.linear_attn" in h for h in hits)
    assert any("H003" in h for h in hits)


def test_codex63_brief_includes_iterative_research_discipline(tmp_path: Path) -> None:
    sb = stage_sandbox(CODEX_63_SESSIONS[0], tmp_path, skip_models=True)
    brief = (sb / "BRIEF.md").read_text(encoding="utf-8")
    assert "Iterative Research Discipline" in brief
    assert "NOT a single-shot preregistered trial" in brief
    assert audit_sandbox_leakage(sb, extra_forbidden=tuple(CODEX_63_SESSIONS[0]["extra_forbidden"])) == []
