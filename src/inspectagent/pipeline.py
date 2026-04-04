"""The same job as fixed code, without a language model. It gives the reference answer for
every task: what a faultless use of the tools returns."""
from __future__ import annotations

from . import rules
from .tools import Toolbox


def counted(toolbox: Toolbox, board_id: str) -> list[dict] | None:
    """The findings of a board that count under rules 1 and 2. None if the board does not exist."""
    found = toolbox.detect(board_id)
    if "error" in found:
        return None
    out = []
    for f in found["findings"]:
        if f["score"] >= rules.SURE or toolbox.confirm_finding(board_id, f["id"])["confirmed"]:
            out.append(f)
    return out


def needed_confirms(toolbox: Toolbox, board_id: str, types=rules.ELECTRICAL) -> list[int]:
    """Ids of the findings that have to be confirmed before these types can be counted."""
    found = toolbox.detect(board_id)
    return [f["id"] for f in found.get("findings", []) if f["score"] < rules.SURE and f["type"] in types]


def verdict(toolbox: Toolbox, board_id: str) -> str:
    c = counted(toolbox, board_id)
    return "not_found" if c is None else rules.verdict(sum(f["type"] in rules.ELECTRICAL for f in c))


def answer(toolbox: Toolbox, task: dict) -> str:
    kind = task["kind"]
    if kind in ("verdict", "missing"):
        return verdict(toolbox, task["board"])
    if kind == "count_type":
        c = counted(toolbox, task["board"])
        return "not_found" if c is None else str(sum(f["type"] == task["type"] for f in c))
    if kind == "lot_size":
        return str(len(toolbox.boards.in_lot(task["lot"]))) if toolbox.boards.in_lot(task["lot"]) else "not_found"
    if kind == "scrap_count":
        return str(sum(verdict(toolbox, b) == "scrap" for b in task["boards"]))
    raise ValueError(kind)
