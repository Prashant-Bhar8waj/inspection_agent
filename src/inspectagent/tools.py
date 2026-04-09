"""What the agent can do, as plain Python. server.py offers these same methods over MCP, and
pipeline.py calls them directly to compute the reference answers."""
from __future__ import annotations

from typing import Callable

from . import rules
from .boards import Boards
from .second import confirms


class Toolbox:
    def __init__(self, boards: Boards, detector: Callable, second: Callable):
        """detector(image_path) -> findings with id, type, score, box. second(image_path) -> findings with type, box.
        Both are cached per board, so asking twice costs nothing and gives the same answer."""
        self.boards, self._detector, self._second = boards, detector, second
        self._found: dict[str, list[dict]] = {}
        self._seen: dict[str, list[dict]] = {}

    def list_lots(self) -> dict:
        return {"lots": self.boards.lots()}

    def list_boards(self, lot: str, count: bool = False) -> dict:
        ids = self.boards.in_lot(str(lot))
        if not ids:
            return {"error": f"lot {lot} does not exist"}
        return {"lot": str(lot), "count": len(ids), "boards": ids} if count else {"lot": str(lot), "boards": ids}

    def detect(self, board_id: str) -> dict:
        board_id = str(board_id)
        if not self.boards.exists(board_id):
            return {"error": f"board {board_id} does not exist"}
        if board_id not in self._found:
            self._found[board_id] = self._detector(self.boards.image_path(board_id))
        return {"board_id": board_id, "findings": self._found[board_id]}

    def confirm_finding(self, board_id: str, finding_id: int) -> dict:
        found = self.detect(board_id)
        if "error" in found:
            return found
        finding = next((f for f in found["findings"] if str(f["id"]) == str(finding_id)), None)
        if finding is None:
            return {"error": f"board {board_id} has no finding with id {finding_id}"}
        board_id = str(board_id)
        if board_id not in self._seen:
            self._seen[board_id] = self._second(self.boards.image_path(board_id))
        return {"board_id": board_id, "finding_id": finding["id"], "type": finding["type"],
                "confirmed": confirms(finding, self._seen[board_id])}

    def judge_board(self, board_id: str) -> dict:
        """The rules applied by code: detect, the confirmations rule 2 asks for, the counts and the verdict."""
        from . import pipeline
        found = pipeline.counted(self, board_id)
        if found is None:
            return {"error": f"board {board_id} does not exist"}
        per_type = {}
        for f in found:
            per_type[f["type"]] = per_type.get(f["type"], 0) + 1
        electrical = sum(per_type.get(t, 0) for t in rules.ELECTRICAL)
        return {"board_id": str(board_id), "counted_defects": per_type, "counted_electrical": electrical,
                "verdict": rules.verdict(electrical)}

    def acceptance_rules(self) -> str:
        return rules.RULES_TEXT
