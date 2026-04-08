# An inspection agent with local models and MCP tools

A small language model answers an operator's questions about circuit boards ("what is the verdict
for board 90100081?") by calling inspection tools over the Model Context Protocol. Everything runs
on one machine: the language model, a YOLO11n detector and a fine-tuned Florence-2 as a second opinion.

The question behind the project is where the acceptance rules should sit: behind a tool the model has
to call, in the prompt, or in code. The same 60 requests were run in all three setups with two models.

![One run, step by step](docs/figures/timeline.png)

## What came out

![Right answers per setup and task kind](docs/figures/accuracy.png)

| Setup | Qwen3 4B | Qwen3 1.7B |
|---|---|---|
| plain: the rules are behind a tool | 11 of 60 | 15 of 60 |
| guided: the rules are in the prompt | 52 of 60 | 9 of 60 |
| judge: a tool applies the rules in code | 59 of 60 | 38 of 60 |

An answer is right if it equals the answer of fixed code that uses the same tools without a language model.

1. **In the plain setup the 4B model made up its own rules.** It read the rules in 14 of the 30
   verdict requests. In the others it wrote things like "any defect with a score above 0.9 counts as
   a critical defect", which is nowhere in the rules. It also asked the second model about every
   finding, where only findings with a score under 0.50 need it.
2. **With the rules in the prompt the 4B model gets 52 right, and 4 of those by luck.** In these four
   it skipped a confirmation the rules ask for, and the answer happened to match. Its wrong answers
   are counting mistakes, or a cosmetic defect counted as electrical.
3. **With the rules in code the 4B model gets 59 right in a quarter of the time.** A request takes
   about 6 seconds instead of 18, with 76 tool calls in total instead of 243. The model only has to
   pick the tool and pass the answer on.
4. **The 1.7B model is too small for this job in every setup.** It gets all 30 verdicts with the judge
   tool, but it never answers "not_found" for a missing board there, and for "how many shorts" it
   returns the number of all electrical defects. With the rules in the prompt it often passes a board
   id to the lot tool and then repeats the same call until the run is stopped.

Every run can be stepped through in [docs/traces.html](docs/traces.html): the request, each model
turn, each tool call with its result, and the time of every step.

## Things to keep in mind

- **The acceptance rules are made up for this project.** DeepPCB comes with defect labels and no
  rules. They are in [src/inspectagent/rules.py](src/inspectagent/rules.py): a finding counts from a
  score of 0.50, a lower one only if the second model confirms it, and the number of opens and
  shorts decides between pass, repair and scrap.
- The guided and the judge setup were added after the plain setup had failed on these same 60
  requests. There is no second set of requests that the setups were not shaped on.
- The guided setup changes three things at once: the rules move into the prompt, the lot tool also
  returns the count, and the reminder after a turn without a tool call spells out the form of the
  call. The runs do not separate these.
- One run per setup and model, with greedy decoding. The requests follow five templates and name
  the board by its id.
- The reference is the fixed code, not the labels. Against the DeepPCB labels the fixed code itself
  is right on 54 of the 60 requests, because the detector misses or adds a defect on some boards.
- A first version of the parser dropped tool calls with a missing closing tag, which both models
  write now and then. The numbers above are from the corrected parser, which has a test.
- Times are from a Quadro RTX 6000, with the models in bfloat16 through transformers and no serving
  engine. The language model takes over 95% of the time, the tools the rest.

## How it works

```
request -> agent loop -> local language model (Qwen3, transformers)
               |
               | MCP over stdin/stdout
               v
        inspection-tools server
          list_lots, list_boards        the boards on disk
          detect                        YOLO11n, int8 ONNX, on the CPU
          confirm_finding               Florence-2, fine-tuned, on the GPU
          acceptance_rules              the rules as text
          judge_board                   the rules applied in code (judge setup only)
```

- [src/inspectagent/server.py](src/inspectagent/server.py) is the MCP server. Any MCP client can
  use it; the agent starts it as a separate process.
- [src/inspectagent/agent.py](src/inspectagent/agent.py) is the loop: the model writes a tool call,
  the loop runs it and gives the result back, until the model calls `final_answer`. A wrong tool
  name, wrong arguments or a missing board go back to the model as an error. The loop ends a run
  after 20 turns, after the same call a third time, or when the conversation passes 8,000 tokens.
- [src/inspectagent/pipeline.py](src/inspectagent/pipeline.py) is the same job as fixed code. It
  gives the reference answers.
- The detector is the int8 YOLO11n from the [edge-defect-detector](../edge-defect-detector) project.
  The second model is Florence-2 fine-tuned on 857 images as in
  [vlm-defect-inspection](../vlm-defect-inspection).

## Run it

The data is the YOLO-format DeepPCB copy from the edge-defect-detector project, linked to `data/pcb`.
The detector goes to `models/yolo11n_int8_body.onnx` and the Florence-2 weights to `models/florence_pcb`
(`01_florence.py --mode finetune --epochs 15 --save ...` in the vlm-defect-inspection project).

```bash
pip install -e . pytest
pytest                                   # 18 tests, no GPU and no model files needed
python scripts/01_make_tasks.py          # the 60 requests and their reference answers
python scripts/02_run_agent.py --model Qwen/Qwen3-4B-Instruct-2507 --setup plain
python scripts/02_run_agent.py --model Qwen/Qwen3-4B-Instruct-2507 --setup guided
python scripts/02_run_agent.py --model Qwen/Qwen3-4B-Instruct-2507 --setup judge
python scripts/03_report.py              # summary, both figures, docs/traces.html
```

Tested with mcp 2.4.0, transformers 5.16.1, torch 2.5.1 and onnxruntime 1.32.0. The 4B model needs
about 10 GB of GPU memory.

## What is not here

- No larger or hosted model for comparison, and no serving engine such as vLLM or llama.cpp.
- No requests in free wording, no follow-up questions, no conversation over several requests.
- No tool that changes anything. All tools only read, so a wrong call costs time and nothing else.
- No check of the model's reasoning text, only of its final answer and of the calls it made.

## Data and models

DeepPCB (Tang et al., 2019, MIT licence). Qwen3-4B-Instruct-2507 and Qwen3-1.7B (Alibaba, Apache 2.0),
Florence-2-base-ft (Microsoft, MIT licence), YOLO11n (Ultralytics, AGPL-3.0), MCP Python SDK (MIT licence).
