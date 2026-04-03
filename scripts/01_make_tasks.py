"""Write the task set with two answers per task: what the labels say, and what the tools say
when they are used without a mistake (the reference pipeline). Needs the GPU for the second model."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inspectagent import pipeline, tasks
from inspectagent.boards import Boards
from inspectagent.detector import Detector
from inspectagent.second import SecondModel
from inspectagent.tools import Toolbox


def main():
    boards = Boards(ROOT / "data/pcb")
    toolbox = Toolbox(boards, Detector(ROOT / "models/yolo11n_int8_body.onnx"), SecondModel(ROOT / "models/florence_pcb"))
    todo = tasks.make(boards)
    for t in todo:
        t["tool_answer"] = pipeline.answer(toolbox, t)
        used = [t["board"]] if "board" in t else t.get("boards", [])
        types = (t["type"],) if t["kind"] == "count_type" else ("open", "short")
        t["needed_confirms"] = {b: pipeline.needed_confirms(toolbox, b, types) for b in used if boards.exists(b)}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/tasks.json").write_text(json.dumps(todo, indent=1))
    agree = sum(t["tool_answer"] == t["label_answer"] for t in todo)
    print(f"{len(todo)} tasks; the reference pipeline agrees with the labels on {agree}")
    for kind in sorted({t["kind"] for t in todo}):
        some = [t for t in todo if t["kind"] == kind]
        print(f"  {kind:<12}{sum(t['tool_answer'] == t['label_answer'] for t in some)} of {len(some)}")


if __name__ == "__main__":
    main()
