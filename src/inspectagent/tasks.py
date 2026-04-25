"""The requests the agent is tested on, and the answers the labels give.

Five kinds, from one tool call to a dozen:
  lot_size     how many boards a lot has                       (1 call)
  missing      a board that does not exist                     (1 call)
  count_type   how many defects of one type count on a board   (rules, detect, some confirms)
  verdict      pass, repair or scrap for a board               (rules, detect, some confirms)
  scrap_count  how many of three boards are scrap              (the above, three times)
"""
from __future__ import annotations

import random

from . import rules
from .boards import Boards


def label_verdict(boards: Boards, board_id: str) -> str:
    return rules.verdict(sum(d["type"] in rules.ELECTRICAL for d in boards.labels_of(board_id)))


def make(boards: Boards, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    by_verdict = {"pass": [], "repair": [], "scrap": []}
    for b in boards.ids:
        by_verdict[label_verdict(boards, b)].append(b)
    tasks = []

    for v in ("pass", "repair", "scrap"):
        for b in rng.sample(by_verdict[v], 10):
            tasks.append({"kind": "verdict", "board": b, "label_answer": v,
                          "request": f"Inspect board {b}. What is its verdict? Answer with one word: pass, repair or scrap."})
    for b in rng.sample(boards.ids, 10):
        kind = rng.choice(rules.ELECTRICAL)
        n = sum(d["type"] == kind for d in boards.labels_of(b))
        tasks.append({"kind": "count_type", "board": b, "type": kind, "label_answer": str(n),
                      "request": f"How many defects of type {kind} count on board {b} under the acceptance rules? Answer with a whole number."})
    for _ in range(8):
        three = rng.sample(boards.ids, 3)
        n = sum(label_verdict(boards, b) == "scrap" for b in three)
        tasks.append({"kind": "scrap_count", "boards": three, "label_answer": str(n),
                      "request": f"How many of the boards {three[0]}, {three[1]} and {three[2]} have the verdict scrap? Answer with a whole number."})
    for lot in rng.sample(sorted(boards.lots()), 6):
        tasks.append({"kind": "lot_size", "lot": lot, "label_answer": str(len(boards.in_lot(lot))),
                      "request": f"How many boards are in lot {lot}? Answer with a whole number."})
    known = set(boards.ids)
    while sum(t["kind"] == "missing" for t in tasks) < 6:
        b = f"{rng.choice(sorted(boards.lots()))}{rng.randrange(700, 999)}"
        if b not in known:
            tasks.append({"kind": "missing", "board": b, "label_answer": "not_found",
                          "request": f"Inspect board {b}. What is its verdict? Answer with one word: pass, repair or scrap."})
    for i, t in enumerate(tasks):
        t["id"] = i
    return tasks


def same(answer: str | None, expected: str) -> bool:
    """Answers are compared as lower-case words; "3", "3." and " 3 " are the same."""
    if answer is None:
        return False
    clean = lambda s: s.strip().strip(".").strip('"').lower().replace(" ", "_")
    return clean(answer) == clean(expected)
