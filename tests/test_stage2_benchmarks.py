"""Unit tests for Stage 2 hard synthetic benchmarks, MATH manifest, symbolic grader, and runner dispatch."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from src.data.synthetic_arithmetic import (
    ID_WORD_TEMPLATES as STAGE1_ID_TEMPLATES,
    OOD_WORD_TEMPLATES as STAGE1_OOD_TEMPLATES,
    count_borrows,
    count_carries,
)
from src.data.synthetic_hard import (
    ID_WORD_HARD_TEMPLATES,
    OOD_WORD_HARD_TEMPLATES,
    generate_hard_split,
    normalize_prompt,
)
from src.evaluation.math_grader import extract_math_answer, math_answers_match, parse_to_sympy
from src.evaluation.runner import (
    PROMPT_INSTRUCTION,
    PROMPT_INSTRUCTION_SYMBOLIC,
    evaluate_jsonl,
    format_prompt,
    grade_answer,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _recompute_word_hard_answer(kind: str, ops: dict[str, int]) -> int:
    a, b, c, d = ops["a"], ops["b"], ops["c"], ops["d"]
    if kind == "mul_add_sub":
        return a * b + c - d
    if kind == "two_mul_add":
        return a * b + c * d
    if kind == "two_mul_sub":
        return a * b - c * d
    if kind == "add_mul_sub":
        return (a + b) * c - d
    if kind == "sub_mul_add":
        return (a - b) * c + d
    if kind == "mul_div_add":
        assert (a * b) % c == 0
        return (a * b) // c + d
    if kind == "mul_add_div":
        assert (a * b + c) % d == 0
        return (a * b + c) // d
    if kind == "add_sub_mul":
        return (a + b - c) * d
    raise AssertionError(f"Unknown template kind: {kind}")


def test_synthetic_hard_determinism_and_disjoint_templates() -> None:
    assert len(ID_WORD_HARD_TEMPLATES) == 8
    assert len(OOD_WORD_HARD_TEMPLATES) == 6

    id_texts = {t for t, _ in ID_WORD_HARD_TEMPLATES}
    ood_texts = {t for t, _ in OOD_WORD_HARD_TEMPLATES}
    stage1_texts = {t for t, _ in STAGE1_ID_TEMPLATES} | {t for t, _ in STAGE1_OOD_TEMPLATES}

    assert len(id_texts) == 8
    assert len(ood_texts) == 6
    assert id_texts.isdisjoint(ood_texts)
    assert id_texts.isdisjoint(stage1_texts)
    assert ood_texts.isdisjoint(stage1_texts)

    dev_a = generate_hard_split("dev", seed=5001, per_subskill=30)
    dev_b = generate_hard_split("dev", seed=5001, per_subskill=30)
    assert dev_a == dev_b
    assert len(dev_a) == 90

    seen = {r["prompt"] for r in dev_a}
    val = generate_hard_split("val", seed=6002, per_subskill=20, seen_prompts=seen)
    seen.update(r["prompt"] for r in val)
    test = generate_hard_split("test", seed=7003, per_subskill=20, seen_prompts=seen)
    seen.update(r["prompt"] for r in test)
    ood = generate_hard_split("ood_test", seed=8004, per_subskill=20, ood_word_only=True, seen_prompts=seen)

    split_sets = [
        {normalize_prompt(r["prompt"]) for r in dev_a},
        {normalize_prompt(r["prompt"]) for r in val},
        {normalize_prompt(r["prompt"]) for r in test},
        {normalize_prompt(r["prompt"]) for r in ood},
    ]
    for i in range(len(split_sets)):
        for j in range(i + 1, len(split_sets)):
            assert split_sets[i].isdisjoint(split_sets[j])

    assert all(r["subskill"] == "ood_hard" and r["meta"]["ood"] is True for r in ood)


def test_synthetic_hard_arithmetic_constraints_and_exactness() -> None:
    rows = generate_hard_split("dev", seed=5001, per_subskill=60)
    ood_rows = generate_hard_split("ood_test", seed=8004, per_subskill=40, ood_word_only=True)

    for r in rows + ood_rows:
        assert set(r.keys()) == {"id", "split", "subskill", "prompt", "answer", "prompt_hash", "meta"}
        ans = int(r["answer"])
        assert ans > 0
        sk = r["subskill"]
        meta = r["meta"]
        if sk == "carry_hard":
            a, b = meta["a"], meta["b"]
            digits = meta["digits"]
            assert digits in (6, 7, 8)
            assert 10 ** (digits - 1) <= a < 10**digits
            assert 10 ** (digits - 1) <= b < 10**digits
            if meta["op"] == "+":
                assert count_carries(a, b) >= 4
                assert meta["carries"] == count_carries(a, b)
                assert a + b == ans
            else:
                assert a > b
                assert count_borrows(a, b) >= 4
                assert meta["borrows"] == count_borrows(a, b)
                assert a - b == ans
        elif sk == "mult_hard":
            a, b = meta["a"], meta["b"]
            assert a % 10 != 0 and b % 10 != 0
            assert 101 <= a <= 999
            if meta["variant"] == "3x2":
                assert 12 <= b <= 99
            else:
                assert meta["variant"] == "3x3"
                assert 101 <= b <= 999
            assert a * b == ans
        elif sk in ("word_hard", "ood_hard"):
            expected = _recompute_word_hard_answer(meta["template_kind"], meta["operands"])
            assert expected == ans
        else:
            raise AssertionError(f"Unexpected subskill: {sk}")


def test_stage2_manifest_and_in_repo_checksums() -> None:
    manifest_path = REPO_ROOT / "data" / "stage2_dataset_manifest.json"
    assert manifest_path.exists(), "data/stage2_dataset_manifest.json must exist"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["overlap_verification"]["all_zero_overlap"] is True
    for group in ("synthetic_hard_pairwise_overlaps", "math_pairwise_overlaps"):
        assert all(v == 0 for v in manifest["overlap_verification"][group].values())

    expected_counts = {
        "synthetic_hard_dev": 900,
        "synthetic_hard_val": 300,
        "math_dev": 200,
        "math_val": 100,
    }
    loaded_prompts: dict[str, set[str]] = {}
    for key, exp_n in expected_counts.items():
        entry = manifest["in_repo"][key]
        p = Path(entry["path"])
        assert p.exists()
        assert entry["count"] == exp_n
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual_sha == entry["sha256"]
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == exp_n
        loaded_prompts[key] = {normalize_prompt(r["prompt"]) for r in rows}

    assert loaded_prompts["synthetic_hard_dev"].isdisjoint(loaded_prompts["synthetic_hard_val"])
    assert loaded_prompts["math_dev"].isdisjoint(loaded_prompts["math_val"])

    # Verify isolated metadata points strictly outside repo (without reading isolated test text)
    iso_dir = Path(manifest["isolated_external"]["isolated_dir"]).resolve()
    assert REPO_ROOT.resolve() not in iso_dir.parents and iso_dir != REPO_ROOT.resolve()
    assert manifest["isolated_external"]["synthetic_hard_test"]["count"] == 300
    assert manifest["isolated_external"]["synthetic_hard_ood_test"]["count"] == 100
    assert manifest["isolated_external"]["math500_test"]["count"] == 500


@pytest.mark.parametrize(
    ("pred_text", "gold_answer", "expected_match"),
    [
        # Fractions & decimals
        (r"Therefore \boxed{2/4}.", r"\frac{1}{2}", True),
        (r"\boxed{0.5}", r"\frac{1}{2}", True),
        (r"\boxed{\dfrac{6}{4}}", r"\tfrac{3}{2}", True),
        (r"\boxed{3\frac{1}{2}}", r"\frac{7}{2}", True),
        (r"\boxed{\frac{1}{3}}", r"\frac{1}{2}", False),
        # Radicals & rationalization
        (r"\boxed{\dfrac{3\sqrt{2}}{2}}", r"\frac{3\sqrt{2}}{2}", True),
        (r"\boxed{\frac{3}{\sqrt{2}}}", r"\frac{3\sqrt{2}}{2}", True),
        (r"\boxed{\sqrt{8}}", r"2\sqrt{2}", True),
        (r"\boxed{\sqrt[3]{27}}", r"3", True),
        (r"\boxed{\sqrt{3 + 2\sqrt{2}}}", r"1 + \sqrt{2}", True),
        # Pi, trig, complex, exponents
        (r"Result: \boxed{\pi/2}", r"\frac{\pi}{2}", True),
        (r"\boxed{\frac{2\pi}{4}}", r"\frac{\pi}{2}", True),
        (r"\boxed{\sin(\pi/2)}", r"1", True),
        (r"\boxed{(1 + i)^2}", r"2i", True),
        (r"\boxed{2^{2^3}}", r"256", True),
        # Tuples, intervals, sets, lists, \pm
        (r"\boxed{(1, -2)}", r"(2/2, -4/2)", True),
        (r"\boxed{\left(\frac{1}{2}, -2\right)}", r"(0.5, -2)", True),
        (r"\boxed{(1, -2)}", r"(-2, 1)", False),
        (r"\boxed{(0, 1)}", r"[0, 1]", False),
        (r"\boxed{\{1, 2\}}", r"\{2, 1\}", True),
        (r"\boxed{1, -2}", r"-2, 1", True),
        (r"\boxed{1 \pm \sqrt{2}}", r"1 - \sqrt{2}, 1 + \sqrt{2}", True),
        # Percentages
        (r"\boxed{50\%}", r"50%", True),
        (r"\boxed{50\%}", r"0.5", True),
        (r"\boxed{50\%}", r"\frac{1}{2}", True),
        (r"\boxed{50\text{ percent}}", r"50\%", True),
        (r"\boxed{50\%}", r"50", False),
        # Currency, units, degrees, thousands commas
        (r"\boxed{\$1,250.00}", r"1250", True),
        (r"\boxed{15\text{ dollars}}", r"15", True),
        (r"\boxed{45^\circ}", r"45", True),
        (r"\boxed{30^{\circ}}", r"30", True),
        (r"\boxed{12\text{ cm}}", r"12", True),
        # Symbolic expressions & variable assignment prefix
        (r"\boxed{2x + 4}", r"2(x + 2)", True),
        (r"\boxed{x = \frac{1}{2}}", r"\frac{1}{2}", True),
        (r"\boxed{2y = 4x + 2}", r"y = 2x + 1", True),
        # Post-think, nested boxed, multiple boxed, fbox, fallback text
        (r"<think>Maybe \boxed{99}</think>Hence \boxed{\frac{1}{2}}.", r"0.5", True),
        (r"First \boxed{3}, wait actually \boxed{\frac{1}{2}}.", r"\frac{1}{2}", True),
        (r"So \fbox{\frac{3}{4}}.", r"0.75", True),
        (r"Final answer: \frac{5}{10}", r"\frac{1}{2}", True),
        (r"\boxed{\text{Monday}}", r"Monday", True),
        (r"\boxed{\text{even}}", r"\text{odd}", False),
        # Malformed, empty, adversarial
        (r"", r"5", False),
        (r"   ", r"5", False),
        (r"I cannot solve this.", r"5", False),
        (r"Malformed \boxed{\frac{1}{2", r"\frac{1}{2}", False),
        (r"\boxed{__import__('os').system('echo pwned')}", r"0", False),
        (r"\boxed{9^{999999}}", r"1", False),
    ],
)
def test_math_grader_cases(pred_text: str, gold_answer: str, expected_match: bool) -> None:
    ok, _, _ = math_answers_match(pred_text, gold_answer)
    assert ok is expected_match


def test_math_grader_extraction_methods_and_no_eval() -> None:
    val, method, ok = extract_math_answer(r"<think>draft</think>Answer: \boxed{\frac{1}{2}}")
    assert (val, method, ok) == (r"\frac{1}{2}", "post_think_boxed", True)

    assert extract_math_answer("") == (None, "empty", False)
    assert extract_math_answer("No math here at all.") == (None, "unparsed", False)
    assert parse_to_sympy("__import__('os')") is None

    grader_src = (REPO_ROOT / "src" / "evaluation" / "math_grader.py").read_text(encoding="utf-8")
    tree = ast.parse(grader_src)
    called_names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "eval" not in called_names
    assert "exec" not in called_names
    assert "parse_expr" not in called_names


def test_math_grader_huge_power_overflow_regression() -> None:
    """Regression guard for H014 finding: 2^{1989} must not overflow to inf <= inf against -1/2."""
    ok, pred, method = math_answers_match(r"Therefore \boxed{2^{1989}}.", r"-\frac{1}{2}")
    assert ok is False
    assert pred == "2^{1989}"
    assert method == "boxed"

    ok_eq, _, _ = math_answers_match(r"\boxed{2^{1989}}", r"2^{1989}")
    assert ok_eq is True

    ok_neq, _, _ = math_answers_match(r"\boxed{2^{1989}}", r"2^{1988}")
    assert ok_neq is False


def test_math_grader_self_consistency_on_math_dev_and_val() -> None:
    for rel in ("data/development/math_dev.jsonl", "data/validation/math_val.jsonl"):
        p = REPO_ROOT / rel
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) > 0
        for r in rows:
            gold = r["answer"]
            ok, extracted, method = math_answers_match(f"Therefore \\boxed{{{gold}}}.", gold)
            assert ok is True, f"Self-match failed on {r['id']}: gold={gold!r}, extracted={extracted!r}"
            assert method == "boxed"


def test_runner_grader_dispatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # 1. Direct grade_answer dispatch
    ok_num, pred_num, m_num = grade_answer(r"The total is \boxed{1,234}.", "1234", grader="numeric")
    assert (ok_num, pred_num, m_num) == (True, "1234", "boxed")

    ok_sym, pred_sym, m_sym = grade_answer(r"\boxed{2/4}", r"\frac{1}{2}", grader="symbolic")
    assert (ok_sym, pred_sym, m_sym) == (True, "2/4", "boxed")

    # Numeric grader does not symbolically reduce \frac{1}{2} == 2/4
    ok_num_frac, _, _ = grade_answer(r"\boxed{2/4}", r"\frac{1}{2}", grader="numeric")
    assert ok_num_frac is False

    with pytest.raises(ValueError, match="Unsupported grader"):
        grade_answer(r"\boxed{1}", "1", grader="unknown")

    # 2. format_prompt instruction selection
    class _DummyTok:
        eos_token_id = 2
        pad_token_id = 0

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = False,
        ) -> str:
            return messages[0]["content"]

        def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            class _Batch(dict):
                def to(self, dev: str) -> "_Batch":
                    return self

            return _Batch({"input_ids": torch.tensor([[1, 3]], dtype=torch.long)})

        def decode(self, gen_ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
            return r"Step 1. \boxed{2/4}"

    tok = _DummyTok()
    assert PROMPT_INSTRUCTION in format_prompt(tok, "1+1", enable_thinking=False, grader="numeric")
    assert PROMPT_INSTRUCTION_SYMBOLIC in format_prompt(tok, "1/2", enable_thinking=False, grader="symbolic")

    # 3. End-to-end evaluate_jsonl dispatch with mocked model/tokenizer
    class _DummyModel:
        def generate(self, **kwargs: Any) -> torch.Tensor:
            return torch.tensor([[1, 3, 4, 2]], dtype=torch.long)

    monkeypatch.setattr(
        "src.evaluation.runner.load_model_and_tokenizer",
        lambda model_path, device="auto", dtype_name="bfloat16": (_DummyModel(), tok, "cpu", 0.01),
    )

    ds_path = tmp_path / "mini.jsonl"
    ds_path.write_text(
        json.dumps({"id": "q1", "subskill": "Algebra", "prompt": "Simplify 2/4", "answer": r"\frac{1}{2}"}) + "\n",
        encoding="utf-8",
    )

    man_num = evaluate_jsonl(
        model_path="dummy",
        dataset_path=ds_path,
        run_id="test_num",
        output_manifest_path=tmp_path / "man_num.json",
        output_log_path=tmp_path / "log_num.jsonl",
        device="cpu",
        grader="numeric",
    )
    assert man_num["grader"] == "numeric"
    assert man_num["metrics"]["pass_at_1"] == 0.0

    man_sym = evaluate_jsonl(
        model_path="dummy",
        dataset_path=ds_path,
        run_id="test_sym",
        output_manifest_path=tmp_path / "man_sym.json",
        output_log_path=tmp_path / "log_sym.jsonl",
        device="cpu",
        grader="symbolic",
    )
    assert man_sym["grader"] == "symbolic"
    assert man_sym["metrics"]["pass_at_1"] == 1.0
