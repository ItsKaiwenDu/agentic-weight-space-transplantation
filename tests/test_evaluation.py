"""Unit tests for answer extraction, loop detection, and evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.evaluation.metrics import compute_eval_metrics, detect_repetition_loop
from src.evaluation.parser import answers_match, extract_numeric_answer
from src.evaluation.run_full_gsm8k_eval import (
    connor_mcnemar_power,
    partition_carry_rows,
    partition_gsm8k_rows,
)
from src.evaluation.runner import (
    PresencePenaltyLogitsProcessor,
    load_completed_jsonl_records,
    load_dataset_rows,
)


def test_extract_numeric_answer_formats() -> None:
    assert extract_numeric_answer("Thus \\boxed{1,234} is the answer.") == ("1234", "boxed", True)
    assert extract_numeric_answer("Step 1...\n#### 42.00") == ("42", "gsm8k_hash", True)
    assert extract_numeric_answer("<think>wait 99</think>\nFinal answer: $150") == (
        "150",
        "post_think_final_answer_phrase",
        True,
    )
    assert answers_match("The total is \\boxed{305}.", "305")[0] is True
    assert answers_match("No digits here.", "10") == (False, None, "unparsed")


def test_repetition_loop_and_metrics() -> None:
    loop_text = "\n".join(["Let me recheck the carry step carefully."] * 5)
    assert detect_repetition_loop(loop_text) is True
    assert detect_repetition_loop("345 + 678 = 1023. \\boxed{1023}") is False

    records = [
        {
            "correct": True,
            "truncated": False,
            "repetition_loop": False,
            "parse_valid": True,
            "generated_tokens": 120,
            "subskill": "carry_add_sub",
        },
        {
            "correct": False,
            "truncated": True,
            "repetition_loop": True,
            "parse_valid": False,
            "generated_tokens": 512,
            "subskill": "carry_add_sub",
        },
    ]
    m = compute_eval_metrics(records, token_budgets=(256, 512))
    assert m["pass_at_1"] == 0.5
    assert m["completion_rate"] == 0.5
    assert m["truncation_rate"] == 0.5
    assert m["repetition_loop_rate"] == 0.5
    assert m["invalid_parse_rate"] == 0.5
    assert m["completed_only_accuracy"] == 1.0
    assert m["matched_token_budget"]["pass_at_1_le_256_tok"] == 0.5


def test_load_dataset_rows_unicode_separator_and_stratification(tmp_path: Path) -> None:
    p = tmp_path / "sample.jsonl"
    rows = [
        {"id": "1", "subskill": "a", "prompt": "Line1\u2028Line2", "answer": "1"},
        {"id": "2", "subskill": "a", "prompt": "A2", "answer": "2"},
        {"id": "3", "subskill": "b", "prompt": "B1", "answer": "3"},
        {"id": "4", "subskill": "b", "prompt": "B2", "answer": "4"},
    ]
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    loaded_all = load_dataset_rows(p)
    assert len(loaded_all) == 4
    assert "\u2028" in loaded_all[0]["prompt"]

    strat = load_dataset_rows(p, per_subskill_limit=1)
    assert [r["id"] for r in strat] == ["1", "3"]


def test_presence_penalty_logits_processor() -> None:
    input_ids = torch.tensor([[10, 11, 20, 21, 21]], dtype=torch.long)
    base_scores = torch.zeros((1, 30), dtype=torch.float32)

    noop = PresencePenaltyLogitsProcessor(prompt_length=2, presence_penalty=0.0)
    out_noop = noop(input_ids, base_scores)
    assert torch.equal(out_noop, base_scores)

    proc = PresencePenaltyLogitsProcessor(prompt_length=2, presence_penalty=1.5)
    out = proc(input_ids, base_scores)
    # Prompt tokens (< prompt_length) must remain untouched
    assert float(out[0, 10]) == 0.0
    assert float(out[0, 11]) == 0.0
    # Generated tokens appearing once or multiple times get flat -1.5 penalty
    assert float(out[0, 20]) == -1.5
    assert float(out[0, 21]) == -1.5
    # Unseen token remains untouched
    assert float(out[0, 25]) == 0.0
    # Input scores tensor should not be mutated in place
    assert torch.equal(base_scores, torch.zeros((1, 30), dtype=torch.float32))


def test_parse_method_breakdown_and_resumable_jsonl(tmp_path: Path) -> None:
    records = [
        {
            "id": "g1",
            "correct": True,
            "truncated": False,
            "repetition_loop": False,
            "parse_valid": True,
            "parse_method": "boxed",
            "generated_tokens": 100,
        },
        {
            "id": "g2",
            "correct": False,
            "truncated": True,
            "repetition_loop": False,
            "parse_valid": True,
            "parse_method": "last_number_fallback",
            "generated_tokens": 1024,
        },
        {
            "id": "g3",
            "correct": True,
            "truncated": False,
            "repetition_loop": False,
            "parse_valid": True,
            "parse_method": "last_number_fallback",
            "generated_tokens": 200,
        },
    ]
    m = compute_eval_metrics(records)
    assert m["by_parse_method"]["boxed"]["n"] == 1
    assert m["by_parse_method"]["boxed"]["pass_at_1"] == 1.0
    assert m["by_parse_method"]["last_number_fallback"]["n"] == 2
    assert m["by_parse_method"]["last_number_fallback"]["pass_at_1"] == 0.5
    assert m["by_parse_method"]["last_number_fallback"]["truncation_rate"] == 0.5

    log_file = tmp_path / "resume.jsonl"
    # Duplicate id 'g1' should be skipped on load
    log_file.write_text(
        "\n".join(json.dumps(r) for r in [records[0], records[0], records[1]]) + "\n",
        encoding="utf-8",
    )
    loaded, seen_ids, tok_sum = load_completed_jsonl_records(log_file)
    assert [r["id"] for r in loaded] == ["g1", "g2"]
    assert seen_ids == {"g1", "g2"}
    assert tok_sum == 1124


def test_full_gsm8k_partition_disjointness_and_power() -> None:
    all_gsm = [{"id": f"gsm_{i}", "prompt": f"p{i}", "answer": str(i)} for i in range(1319)]
    m3_rows, rest_rows = partition_gsm8k_rows(all_gsm, seed=20261126, sample_n=200)
    assert len(m3_rows) == 200
    assert len(rest_rows) == 1119
    m3_ids = {r["id"] for r in m3_rows}
    rest_ids = {r["id"] for r in rest_rows}
    assert m3_ids.isdisjoint(rest_ids)
    assert len(m3_ids | rest_ids) == 1319

    all_syn = []
    for sk in ("carry_add_sub", "mult_2x2_3x1", "word_2step"):
        for i in range(100):
            all_syn.append({"id": f"{sk}_{i}", "subskill": sk, "prompt": "p", "answer": "1"})
    c_m3, c_rest = partition_carry_rows(all_syn, m3_per_subskill=50)
    assert len(c_m3) == 50
    assert len(c_rest) == 50
    assert {r["id"] for r in c_m3}.isdisjoint({r["id"] for r in c_rest})

    p200 = connor_mcnemar_power(0.14, n=200, delta=0.05, alpha=0.05)
    p1319 = connor_mcnemar_power(0.14, n=1319, delta=0.05, alpha=0.025)
    assert 0.40 < p200 < 0.55
    assert p1319 > 0.99
