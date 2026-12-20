"""Results table, two figures for the README and a page to step through every run (docs/traces.html)."""
import base64
import json
import statistics
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inspectagent import rules

sys.path.insert(0, str(Path(__file__).resolve().parent))
import notes_style  # noqa: E402  (the look of my study notes)

notes_style.use()


KINDS = ["lot_size", "missing", "count_type", "verdict", "scrap_count"]
KIND_TITLE = {"lot_size": "size of a lot", "missing": "board that\ndoes not exist", "count_type": "count one\ndefect type",
              "verdict": "verdict for\none board", "scrap_count": "scrap among\nthree boards"}
NEEDS_RULES = {"count_type", "verdict", "scrap_count"}
BLUE, ORANGE, GREY, RED = "#2F80ED", "#E8590C", "#b8c4d0", "#D62828"


def tool_steps(run):
    return [s for s in run["steps"] if s["kind"] == "tool" and s["name"] != "final_answer"]


def followed_rules(run, setup) -> bool:
    """Did the run have what the answer depends on: the rules, and every confirmation rule 2 asks for
    (or, in the judge setup, a judge_board result for every board)?"""
    calls = [s for s in tool_steps(run) if not s["failed"]]
    task = run["task"]
    if task["kind"] not in NEEDS_RULES:
        return True
    boards = task.get("boards") or [task["board"]]
    judged = {str(s["arguments"].get("board_id")) for s in calls if s["name"] == "judge_board"}
    if setup == "judge" and set(boards) <= judged:
        return True
    if setup == "plain" and not any(s["name"] == "acceptance_rules" for s in calls):
        return False
    asked = {(str(s["arguments"].get("board_id")), str(s["arguments"].get("finding_id"))) for s in calls if s["name"] == "confirm_finding"}
    needed = {(b, str(i)) for b, ids in task.get("needed_confirms", {}).items() for i in ids if b not in judged}
    detected = {str(s["arguments"].get("board_id")) for s in calls if s["name"] == "detect"} | judged
    return needed <= asked and set(boards) <= detected


def summary(result) -> dict:
    runs = result["runs"]
    stops = {}
    for r in runs:
        stops[r["stop"]] = stops.get(r["stop"], 0) + 1
    row = {"model": result["model"].split("/")[-1], "setup": result["setup"], "tasks": len(runs), "stops": stops,
           "minutes": result["minutes"],
           "right": sum(r["right_by_tools"] for r in runs), "right_by_labels": sum(r["right_by_labels"] for r in runs),
           "by_kind": {k: [sum(r["right_by_tools"] for r in runs if r["task"]["kind"] == k), sum(r["task"]["kind"] == k for r in runs)] for k in KINDS},
           "followed_rules": sum(followed_rules(r, result["setup"]) for r in runs if r["task"]["kind"] in NEEDS_RULES),
           "needs_rules": sum(r["task"]["kind"] in NEEDS_RULES for r in runs),
           "right_without_following": sum(r["right_by_tools"] and not followed_rules(r, result["setup"]) for r in runs),
           "tool_calls": sum(len(tool_steps(r)) for r in runs), "failed_calls": sum(s["failed"] for r in runs for s in tool_steps(r)),
           "no_answer": sum(r["answer"] is None for r in runs),
           "median_seconds": round(statistics.median(r["seconds"] for r in runs), 1),
           "model_seconds": round(sum(s["seconds"] for r in runs for s in r["steps"] if s["kind"] == "model")),
           "tool_seconds": round(sum(s["seconds"] for r in runs for s in r["steps"] if s["kind"] == "tool"))}
    return row


SETUPS = ["plain", "guided", "judge"]
SETUP_TITLE = {"plain": "plain: rules behind a tool", "guided": "guided: rules in the prompt",
               "judge": "judge: rules applied by a tool"}


def figure_accuracy(rows):
    models = sorted({r["model"] for r in rows}, reverse=True)
    fig, axes = plt.subplots(1, len(models), figsize=(6.2 * len(models), 3.9), sharey=True, squeeze=False)
    width, colors = 0.26, [GREY, BLUE, ORANGE]
    for ax, model in zip(axes[0], models):
        for i, setup in enumerate(SETUPS):
            row = next((r for r in rows if r["model"] == model and r["setup"] == setup), None)
            if row is None:
                continue
            values = [row["by_kind"][k][0] / max(1, row["by_kind"][k][1]) for k in KINDS]
            bars = ax.bar(np.arange(len(KINDS)) + (i - 1) * width, values, width * 0.92, color=colors[i],
                          label=f"{SETUP_TITLE[setup]} ({row['right']} of {row['tasks']})")
            for bar, k in zip(bars, KINDS):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, str(row["by_kind"][k][0]), ha="center", fontsize=7.5)
        ax.set_xticks(np.arange(len(KINDS)), [f"{KIND_TITLE[k]}\n({row['by_kind'][k][1]} tasks)" for k in KINDS], fontsize=8)
        ax.set_ylim(0, 1.45); ax.set_yticks([0, 0.5, 1.0]); ax.set_title(model, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("share of tasks answered\nlike the fixed-code reference")
    fig.tight_layout(); fig.savefig(ROOT / "docs/figures/accuracy.png", dpi=120); plt.close(fig)


def board_picture(run, size=420):
    """The board of a one-board task with the detector findings the run saw; None for other tasks."""
    board = run["task"].get("board")
    path = ROOT / "data/pcb/images/test" / f"{board}.jpg"
    found = next((json.loads(s["result"]) for s in run["steps"] if s.get("name") == "detect" and not s["failed"]), None)
    if board is None or not path.exists() or found is None:
        return None
    image = (cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2RGB) * 0.8).astype(np.uint8)
    for f in found["findings"]:
        sure = f["score"] >= rules.SURE
        color = (220, 50, 50) if f["type"] in rules.ELECTRICAL else (60, 140, 230)
        x1, y1, x2, y2 = f["box"]
        cv2.rectangle(image, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), color, 2 if sure else 1)
        cv2.putText(image, f"{f['id']} {f['type']} {f['score']:.2f}", (max(2, x1 - 4), max(12, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def label_of(step) -> str:
    if step["kind"] == "model":
        return "model"
    a = step["arguments"]
    if step["name"] == "final_answer":
        return f"final_answer: {a.get('value')}"
    return f"{step['name']}({', '.join(str(v) for v in a.values())})"


def figure_timeline(run, model):
    picture = board_picture(run)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=[1, 1.9])
    if picture is not None:
        axes[0].imshow(picture)
    axes[0].axis("off")
    axes[0].set_title(f"board {run['task'].get('board', '')}: findings of the detector\nred = electrical, thin box = score under {rules.SURE:.2f}", fontsize=8.5)
    ax, t = axes[1], 0.0
    steps = run["steps"]
    for i, s in enumerate(steps):
        y = len(steps) - i
        width = max(s["seconds"], 0.03)
        color = BLUE if s["kind"] == "model" else RED if s["failed"] else ORANGE
        ax.barh(y, width, left=t, color=color, height=0.62)
        text = "model decides" if s["kind"] == "model" else label_of(s)
        if s["kind"] == "tool" and s["name"] == "confirm_finding" and not s["failed"]:
            text += "  ->  " + ("confirmed" if json.loads(s["result"])["confirmed"] else "not confirmed")
        ax.text(t + width + run["seconds"] * 0.012, y, text, va="center", fontsize=8)
        t += s["seconds"]
    ax.set_xlim(0, run["seconds"] * 1.75); ax.set_yticks([]); ax.set_xlabel("seconds")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title(f"\"{run['request']}\"\n{model}: answer {run['answer']}, {run['seconds']:.0f} s    blue = language model, orange = tool",
                 fontsize=8.5, loc="left")
    fig.tight_layout(); fig.savefig(ROOT / "docs/figures/timeline.png", dpi=120); plt.close(fig)


PAGE = """<!doctype html><meta charset="utf-8"><title>Inspection agent runs</title>
<style>
body{font:14px/1.45 system-ui,sans-serif;margin:0;display:flex;height:100vh;color:#1c2733}
#list{width:330px;overflow:auto;border-right:1px solid #d5dbe1;background:#f6f8fa}
#list select{margin:10px;width:calc(100% - 20px);font-size:14px}
.item{padding:7px 12px;border-bottom:1px solid #e3e8ed;cursor:pointer;font-size:13px}
.item.on{background:#dbe9f6}.ok{color:#1a7f37}.bad{color:#c62828}
#run{flex:1;overflow:auto;padding:18px 26px}
h2{font-size:17px;margin:0 0 6px}.meta{color:#5b6875;margin-bottom:14px}
.row{display:flex;align-items:center;margin:3px 0}.bar{height:14px;border-radius:2px;min-width:3px}
.model{background:#1f77b4}.tool{background:#e8890c}.failed{background:#d62728}
.lab{margin-left:8px;font-size:12.5px;white-space:nowrap}
details{margin:6px 0;border:1px solid #d5dbe1;border-radius:4px;padding:6px 10px}
summary{cursor:pointer}pre{white-space:pre-wrap;word-break:break-word;font-size:12px;background:#f6f8fa;padding:8px;margin:6px 0}
img{float:right;margin:0 0 12px 18px;border:1px solid #d5dbe1}
</style>
<div id="list"><select id="model"></select><div id="items"></div></div><div id="run"></div>
<script>
const DATA = __DATA__, PICTURES = __PICTURES__;
const $ = id => document.getElementById(id), esc = s => String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
let model = 0, pick = 0;
function label(s){ if(s.kind==='model') return 'model decides'; const a=Object.values(s.arguments).join(', ');
  return s.name==='final_answer' ? 'final_answer: '+a : s.name+'('+a+')'; }
function show(){
  const runs = DATA[model].runs;
  $('items').innerHTML = runs.map((r,i)=>`<div class="item ${i===pick?'on':''}" onclick="pick=${i};show()"><b class="${r.right_by_tools?'ok':'bad'}">${r.right_by_tools?'right':'wrong'}</b> ${esc(r.task.kind)} &middot; ${esc(r.request.slice(0,60))}</div>`).join('');
  const r = runs[pick], total = Math.max(r.seconds, 0.1);
  let h = `<h2>${esc(r.request)}</h2><div class="meta">answer <b>${esc(r.answer)}</b> &middot; reference ${esc(r.task.tool_answer)} &middot; labels ${esc(r.task.label_answer)} &middot; ${r.seconds} s &middot; ended: ${esc(r.stop)}</div>`;
  if(PICTURES[r.task.board]) h += `<img src="data:image/jpeg;base64,${PICTURES[r.task.board]}" width="300">`;
  h += r.steps.map(s=>`<div class="row"><div class="bar ${s.kind==='model'?'model':s.failed?'failed':'tool'}" style="width:${Math.round(420*s.seconds/total)}px"></div><span class="lab">${esc(label(s))} &middot; ${s.seconds} s</span></div>`).join('');
  h += '<div style="clear:both;height:14px"></div>' + r.steps.map((s,i)=>`<details><summary>${i+1}. ${esc(label(s))}</summary><pre>${esc(s.kind==='model'?s.text:s.result)}</pre></details>`).join('');
  $('run').innerHTML = h;
}
$('model').innerHTML = DATA.map((d,i)=>`<option value="${i}">${esc(d.model)}</option>`).join('');
$('model').onchange = e => { model = +e.target.value; pick = 0; show(); };
show();
</script>"""


def write_page(results):
    data, pictures = [], {}
    for result in results:
        for r in result["runs"]:
            board = r["task"].get("board")
            if board and board not in pictures:
                picture = board_picture(r, 300)
                if picture is not None:
                    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(picture, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
                    pictures[board] = base64.b64encode(jpg.tobytes()).decode()
        data.append({"model": f"{result['model'].split('/')[-1]}, {result['setup']} setup", "runs": result["runs"]})
    page = PAGE.replace("__DATA__", json.dumps(data).replace("</", "<\\/")).replace("__PICTURES__", json.dumps(pictures))
    (ROOT / "docs/traces.html").write_text(page)


def main():
    results = sorted((json.loads(p.read_text()) for p in (ROOT / "results").glob("runs_*.json")),
                     key=lambda r: (r["model"], SETUPS.index(r["setup"])))
    todo = json.loads((ROOT / "results/tasks.json").read_text())
    rows = [summary(r) for r in results]
    labels = {"tasks": len(todo), "pipeline_right_by_labels": sum(t["tool_answer"] == t["label_answer"] for t in todo),
              "by_kind": {k: [sum(t["tool_answer"] == t["label_answer"] for t in todo if t["kind"] == k), sum(t["kind"] == k for t in todo)] for k in KINDS}}
    (ROOT / "results/summary.json").write_text(json.dumps({"runs": rows, "reference": labels}, indent=1))
    print(json.dumps({"runs": rows, "reference": labels}, indent=1))
    (ROOT / "docs/figures").mkdir(parents=True, exist_ok=True)
    figure_accuracy(rows)
    for want in sys.argv[1:2] or ["guided"]:
        pool = [res for res in results if res["setup"] == want]
        best = max(pool, key=lambda r: sum(x["right_by_tools"] for x in r["runs"]))
        shown = [r for r in best["runs"] if r["task"]["kind"] == "verdict" and r["right_by_tools"]
                 and any(s.get("name") == "confirm_finding" for s in r["steps"])]
        if shown:
            needed = [r for r in shown if followed_rules(r, want) and any(r["task"]["needed_confirms"].values())]
            run = min(needed or shown, key=lambda r: len(r["steps"]))
            figure_timeline(run, f"{best['model'].split('/')[-1]}, {want} setup")
    write_page(results)


if __name__ == "__main__":
    main()
