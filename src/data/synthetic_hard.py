"""Seeded deterministic hard synthetic arithmetic generator with disjoint OOD templates."""

from __future__ import annotations

import hashlib
import random
from typing import Any

from src.data.synthetic_arithmetic import count_borrows, count_carries

NAMES = [
    "Maya", "Liam", "Noah", "Sofia", "Ethan", "Zoe", "Lucas", "Aria",
    "Mateo", "Chloe", "Owen", "Nora", "Caleb", "Elena", "Isaac", "Leah",
]

ITEMS = [
    ("folders", "binders"),
    ("markers", "highlighters"),
    ("envelopes", "stamps"),
    ("batteries", "chargers"),
    ("notebooks", "planners"),
    ("badges", "lanyards"),
    ("packets", "labels"),
    ("tiles", "blocks"),
]

# 8 in-distribution 3-step integer word-problem templates (dev, val, test)
ID_WORD_HARD_TEMPLATES: list[tuple[str, str]] = [
    (
        "{name} arranges {a} shelves with {b} {item1} on each shelf, receives a delivery of {c} more {item1}, and then ships out {d} {item1}. How many {item1} remain?",
        "mul_add_sub",
    ),
    (
        "A school supply room orders {a} cartons of {item1} with {b} {item1} per carton, plus {c} cartons of {item2} with {d} {item2} per carton. How many total items did the supply room order?",
        "two_mul_add",
    ),
    (
        "A bakery prepares {a} trays with {b} rolls per tray, and customers buy {c} bags containing {d} rolls each. How many rolls are left at the bakery?",
        "two_mul_sub",
    ),
    (
        "Each morning {name} collects {a} {item1} and {b} {item2}. After doing this for {c} mornings, {name} donates {d} of those items. How many items does {name} still have?",
        "add_mul_sub",
    ),
    (
        "Each of {c} crates originally holds {a} {item1}, but {b} damaged {item1} are removed from every crate. Then {name} adds {d} spare {item1} to the total shipment. How many {item1} are in the shipment now?",
        "sub_mul_add",
    ),
    (
        "A club packs {a} cases with {b} {item1} per case, divides all of them equally among {c} teams, and gives each team {d} bonus {item1}. How many {item1} does each team get?",
        "mul_div_add",
    ),
    (
        "{name} buys {a} bundles of {b} {item1} and adds {c} extra {item1} from storage, then splits the entire pile equally into {d} bins. How many {item1} go into each bin?",
        "mul_add_div",
    ),
    (
        "In a tournament, each of {d} identical squads begins with {a} {item1}, wins {b} more {item1}, and pays a fee of {c} {item1}. How many {item1} do all {d} squads hold combined?",
        "add_sub_mul",
    ),
]

# 6 strictly held-out 3-step OOD templates (used ONLY for isolated synthetic_hard_ood_test)
OOD_WORD_HARD_TEMPLATES: list[tuple[str, str]] = [
    (
        "At a botanical conservatory, {a} greenhouses each house {b} ferns. Gardeners propagate {c} new ferns and later transplant {d} ferns to an outdoor park. How many ferns remain in the conservatory?",
        "mul_add_sub",
    ),
    (
        "A cargo ferry carries {a} pallets holding {b} bricks each and {c} containers holding {d} tiles each. How many bricks and tiles are on the ferry altogether?",
        "two_mul_add",
    ),
    (
        "A cinema auditorium has {a} sections with {b} seats in each section. During a matinee, {c} school groups of {d} students occupy seats. How many seats stay empty?",
        "two_mul_sub",
    ),
    (
        "A courier delivers {a} letters and {b} magazines on every route. After completing {c} routes, {d} items are returned as undeliverable. How many items were successfully delivered?",
        "add_mul_sub",
    ),
    (
        "An orchard fills {c} wagons that each start with {a} peaches, but {b} bruised peaches are discarded from every wagon before departure. At the market, the grower adds {d} extra peaches from a basket. How many peaches are available to sell?",
        "sub_mul_add",
    ),
    (
        "An astronomy camp distributes {a} kits of {b} star charts equally among {c} cabins, and the camp director hands each cabin {d} extra star charts. How many star charts does each cabin receive?",
        "mul_div_add",
    ),
]


def normalize_prompt(prompt: str) -> str:
    """Normalize whitespace and case for strict cross-split deduplication."""
    return " ".join(prompt.lower().split())


def _sample_carry_hard(rng: random.Random) -> dict[str, Any]:
    """Sample 6- to 8-digit integer addition/subtraction with >= 4 carries or borrows."""
    op = rng.choice(["+", "-"])
    digits = rng.choice([6, 7, 8])
    lo = 10 ** (digits - 1)
    hi = (10**digits) - 1
    while True:
        a = rng.randint(lo, hi)
        b = rng.randint(lo, hi)
        if op == "+":
            carries = count_carries(a, b)
            if carries >= 4:
                return {
                    "subskill": "carry_hard",
                    "prompt": f"Compute the exact integer value: {a} + {b}",
                    "answer": str(a + b),
                    "meta": {"op": "+", "digits": digits, "carries": carries, "a": a, "b": b},
                }
        else:
            if a < b:
                a, b = b, a
            if a > b:
                borrows = count_borrows(a, b)
                if borrows >= 4:
                    return {
                        "subskill": "carry_hard",
                        "prompt": f"Compute the exact integer value: {a} - {b}",
                        "answer": str(a - b),
                        "meta": {"op": "-", "digits": digits, "borrows": borrows, "a": a, "b": b},
                    }


def _sample_nontrivial_int(rng: random.Random, lo: int, hi: int) -> int:
    """Sample integer in [lo, hi] avoiding trivial multiples of 10."""
    while True:
        val = rng.randint(lo, hi)
        if val % 10 != 0:
            return val


def _sample_mult_hard(rng: random.Random) -> dict[str, Any]:
    """Sample 3x2-digit or 3x3-digit integer multiplication avoiding multiples of 10."""
    variant = rng.choice(["3x2", "3x3"])
    a = _sample_nontrivial_int(rng, 101, 999)
    if variant == "3x2":
        b = _sample_nontrivial_int(rng, 12, 99)
    else:
        b = _sample_nontrivial_int(rng, 101, 999)
    return {
        "subskill": "mult_hard",
        "prompt": f"Compute the exact product: {a} * {b}",
        "answer": str(a * b),
        "meta": {"variant": variant, "a": a, "b": b},
    }


def _sample_word_hard(rng: random.Random, use_ood: bool) -> dict[str, Any]:
    """Sample a 3-step integer word problem from ID or strictly held-out OOD templates."""
    pool = OOD_WORD_HARD_TEMPLATES if use_ood else ID_WORD_HARD_TEMPLATES
    tmpl_idx = rng.randrange(len(pool))
    tmpl, kind = pool[tmpl_idx]
    name = rng.choice(NAMES)
    item1, item2 = rng.choice(ITEMS)

    if kind == "mul_add_sub":
        a = rng.randint(12, 45)
        b = rng.randint(15, 65)
        c = rng.randint(40, 450)
        d = rng.randint(25, a * b + c - 20)
        ans = a * b + c - d
    elif kind == "two_mul_add":
        a = rng.randint(12, 48)
        b = rng.randint(14, 55)
        c = rng.randint(11, 45)
        d = rng.randint(13, 52)
        ans = a * b + c * d
    elif kind == "two_mul_sub":
        while True:
            a = rng.randint(18, 55)
            b = rng.randint(22, 65)
            c = rng.randint(6, 25)
            d = rng.randint(10, 35)
            if a * b > c * d + 10:
                break
        ans = a * b - c * d
    elif kind == "add_mul_sub":
        a = rng.randint(25, 180)
        b = rng.randint(25, 180)
        c = rng.randint(6, 28)
        d = rng.randint(30, (a + b) * c - 25)
        ans = (a + b) * c - d
    elif kind == "sub_mul_add":
        a = rng.randint(65, 280)
        b = rng.randint(12, a - 15)
        c = rng.randint(6, 28)
        d = rng.randint(20, 350)
        ans = (a - b) * c + d
    elif kind == "mul_div_add":
        c = rng.randint(4, 15)
        q = rng.randint(3, 18)
        a = c * q
        b = rng.randint(12, 55)
        d = rng.randint(15, 250)
        assert (a * b) % c == 0
        ans = (a * b) // c + d
    elif kind == "mul_add_div":
        d = rng.randint(4, 18)
        a = rng.randint(12, 48)
        b = rng.randint(14, 55)
        rem = (a * b) % d
        k = rng.randint(5, 45)
        c = ((d - rem) % d) + k * d
        assert c > 0 and (a * b + c) % d == 0
        ans = (a * b + c) // d
    elif kind == "add_sub_mul":
        a = rng.randint(85, 340)
        b = rng.randint(35, 240)
        c = rng.randint(25, a + b - 20)
        d = rng.randint(6, 28)
        ans = (a + b - c) * d
    else:
        raise ValueError(f"Unknown word_hard template kind: {kind}")

    assert ans > 0
    prompt = tmpl.format(name=name, item1=item1, item2=item2, a=a, b=b, c=c, d=d)
    subskill = "ood_hard" if use_ood else "word_hard"
    return {
        "subskill": subskill,
        "prompt": prompt,
        "answer": str(ans),
        "meta": {
            "template_kind": kind,
            "template_idx": tmpl_idx,
            "ood": use_ood,
            "operands": {"a": a, "b": b, "c": c, "d": d},
        },
    }


def generate_hard_split(
    split_name: str,
    seed: int,
    per_subskill: int,
    ood_word_only: bool = False,
    seen_prompts: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate a deterministic, deduplicated Stage 2 hard synthetic arithmetic split."""
    rng = random.Random(seed)
    seen_norm = {normalize_prompt(p) for p in seen_prompts} if seen_prompts is not None else set()
    records: list[dict[str, Any]] = []

    subskills = ["ood_hard"] if ood_word_only else ["carry_hard", "mult_hard", "word_hard"]
    for subskill in subskills:
        count = 0
        while count < per_subskill:
            if subskill == "carry_hard":
                item = _sample_carry_hard(rng)
            elif subskill == "mult_hard":
                item = _sample_mult_hard(rng)
            else:
                item = _sample_word_hard(rng, use_ood=ood_word_only)
            prompt = item["prompt"]
            norm = normalize_prompt(prompt)
            if norm in seen_norm:
                continue
            seen_norm.add(norm)
            item_id = f"{split_name}_{subskill}_{count:04d}"
            item_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
            records.append(
                {
                    "id": item_id,
                    "split": split_name,
                    "subskill": item["subskill"],
                    "prompt": prompt,
                    "answer": item["answer"],
                    "prompt_hash": item_hash,
                    "meta": item["meta"],
                }
            )
            count += 1
    return records
