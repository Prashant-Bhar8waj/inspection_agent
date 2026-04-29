"""The boards waiting for inspection: the test images of DeepPCB in the YOLO layout.

A board id is the eight-digit file name, and its first five digits are the lot.
"""
from __future__ import annotations

from pathlib import Path

from . import NAMES, SIZE


class Boards:
    def __init__(self, root: Path, split: str = "test"):
        self.images = Path(root) / "images" / split
        self.labels = Path(root) / "labels" / split
        self.ids = sorted(p.stem for p in self.images.glob("*.jpg"))
        self._known = set(self.ids)

    def exists(self, board_id: str) -> bool:
        return board_id in self._known

    def image_path(self, board_id: str) -> Path:
        return self.images / f"{board_id}.jpg"

    def lots(self) -> dict[str, int]:
        """Lot -> number of boards."""
        out: dict[str, int] = {}
        for b in self.ids:
            out[b[:5]] = out.get(b[:5], 0) + 1
        return out

    def in_lot(self, lot: str) -> list[str]:
        return [b for b in self.ids if b[:5] == lot]

    def labels_of(self, board_id: str) -> list[dict]:
        """The labelled defects of a board: type and centre in pixels. Used for scoring only, never by a tool."""
        rows = []
        for line in (self.labels / f"{board_id}.txt").read_text().split("\n"):
            if line.strip():
                c, cx, cy, w, h = map(float, line.split())
                rows.append({"type": NAMES[int(c)], "x": round(cx * SIZE), "y": round(cy * SIZE),
                             "w": round(w * SIZE), "h": round(h * SIZE)})
        return rows
