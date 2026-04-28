"""A tiny world for the tests: three boards, a fake detector and a fake second model. No GPU, no model files."""
import pytest

from inspectagent.boards import Boards
from inspectagent.tools import Toolbox

FOUND = {
    "11111001": [{"id": 1, "type": "short", "score": 0.91, "box": [10, 10, 30, 30]},
                 {"id": 2, "type": "open", "score": 0.80, "box": [100, 100, 120, 120]},
                 {"id": 3, "type": "open", "score": 0.41, "box": [200, 200, 220, 220]},      # second model agrees
                 {"id": 4, "type": "spur", "score": 0.95, "box": [300, 300, 320, 320]}],
    "11111002": [{"id": 1, "type": "short", "score": 0.33, "box": [50, 50, 70, 70]},         # second model disagrees
                 {"id": 2, "type": "mousebite", "score": 0.88, "box": [400, 400, 420, 420]}],
    "22222001": [{"id": 1, "type": "open", "score": 0.77, "box": [10, 10, 30, 30]}],
}
SEEN = {"11111001": [{"type": "open", "box": [201, 199, 221, 219]}], "11111002": [], "22222001": []}


@pytest.fixture
def toolbox(tmp_path):
    for split in ("images", "labels"):
        (tmp_path / split / "test").mkdir(parents=True)
    for board in FOUND:
        (tmp_path / "images/test" / f"{board}.jpg").write_bytes(b"")
        (tmp_path / "labels/test" / f"{board}.txt").write_text("1 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.1 0.1")
    box = Toolbox(Boards(tmp_path), lambda path: FOUND[path.stem], lambda path: SEEN[path.stem])
    box.second_calls = 0
    inner = box._second

    def counting(path):
        box.second_calls += 1
        return inner(path)

    box._second = counting
    return box
