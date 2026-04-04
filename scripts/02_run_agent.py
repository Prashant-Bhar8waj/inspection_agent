"""Run the agent on every task with one local model. The tools run in a separate MCP server process."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import anyio
from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inspectagent import agent
from inspectagent.llm import TransformersLLM
from inspectagent.tasks import same


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face id of a chat model with tool calling")
    ap.add_argument("--setup", default="plain", choices=["plain", "guided", "judge"])
    ap.add_argument("--kinds", default=None, help="only these task kinds, comma separated")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tasks", default=str(ROOT / "results/tasks.json"))
    args = ap.parse_args()

    todo = json.loads(Path(args.tasks).read_text())
    if args.kinds:
        todo = [t for t in todo if t["kind"] in args.kinds.split(",")]
    todo = todo[:args.limit]
    llm = TransformersLLM(args.model)
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "inspectagent.server"],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "INSPECT_DATA": str(ROOT / "data/pcb"),
             "INSPECT_DETECTOR": str(ROOT / "models/yolo11n_int8_body.onnx"), "INSPECT_SECOND": str(ROOT / "models/florence_pcb"), "INSPECT_SETUP": args.setup})
    runs, start = [], time.time()
    async with Client(server) as client:
        for t in todo:
            trace = await agent.run(llm, client, t["request"], setup=args.setup)
            trace["task"] = t
            trace["right_by_tools"] = same(trace["answer"], t.get("tool_answer", t["label_answer"]))
            trace["right_by_labels"] = same(trace["answer"], t["label_answer"])
            runs.append(trace)
            calls = [s["name"] for s in trace["steps"] if s["kind"] == "tool"]
            print(f"{t['id']:>3} {t['kind']:<12} answer {str(trace['answer']):<10} expected {t.get('tool_answer', t['label_answer']):<10}"
                  f"{'ok ' if trace['right_by_tools'] else 'WRONG '}{trace['seconds']:>6.1f}s  {' '.join(calls)}", flush=True)
    name = args.model.split("/")[-1]
    out = {"model": args.model, "setup": args.setup, "minutes": round((time.time() - start) / 60, 1), "runs": runs}
    (ROOT / "results" / f"runs_{args.setup}_{name}.json").write_text(json.dumps(out, indent=1))
    print(f"{sum(r['right_by_tools'] for r in runs)} of {len(runs)} right")


if __name__ == "__main__":
    anyio.run(main)
