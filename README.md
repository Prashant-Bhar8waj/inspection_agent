# An inspection agent with local models and MCP tools

An operator asks a question about a circuit board, for example "what is the verdict for board
90100081?", and a small language model answers it by calling inspection tools over the Model Context
Protocol. Everything runs on one machine: the language model, a YOLO11n detector and a fine-tuned
Florence-2 as a second opinion.

The question I wanted to answer is where the acceptance rules should sit. They can be behind a tool
the model has to call, in the prompt, or in code. I ran the same 60 requests in all three setups with
two models.

![One run, step by step](docs/figures/timeline.png)

## What came out

![Right answers per setup and task kind](docs/figures/accuracy.png)

| Setup | Qwen3 4B | Qwen3 1.7B |
|---|---|---|
| plain: the rules are behind a tool | 11 of 60 | 15 of 60 |
| guided: the rules are in the prompt | 52 of 60 | 9 of 60 |
| judge: a tool applies the rules in code | 59 of 60 | 38 of 60 |

I count an answer as right if it equals the answer of fixed code that uses the same tools without a
language model.

1. In the plain setup the 4B model made up its own rules. It read the rules in only 14 of the 30
   verdict requests. In the others it wrote things like "any defect with a score above 0.9 counts as
   a critical defect", and that is nowhere in the rules. It also asked the second model about every
   finding, though only findings with a score under 0.50 need it.
2. With the rules in the prompt the 4B model gets 52 right, but 4 of those are luck. In these four it
   skipped a confirmation the rules ask for, and the answer happened to match anyway. Its wrong
   answers are counting mistakes, or a cosmetic defect counted as electrical.
3. With the rules in code the 4B model gets 59 right in a quarter of the time. A request takes about
   6 seconds instead of 18, and there are 76 tool calls in total instead of 243. The model only has
   to pick the tool and pass the answer on.
4. The 1.7B model is too small for this job in every setup. With the judge tool it gets all 30
   verdicts. But there it never answers "not_found" for a missing board, and for "how many shorts" it
   returns the number of all electrical defects. With the rules in the prompt it often passes a board
   id to the lot tool, then repeats the same call until the run is stopped.

You can step through every run in [docs/traces.html](docs/traces.html). It shows the request, each
model turn, each tool call with its result, and the time of every step.

## Things to keep in mind

- I made up the acceptance rules for this project. DeepPCB comes with defect labels and no rules.
  The rules are in [src/inspectagent/rules.py](src/inspectagent/rules.py): a finding counts from a
  score of 0.50, a lower one only if the second model confirms it, and the number of opens and
  shorts decides between pass, repair and scrap.
- I added the guided and the judge setup after the plain setup had failed on these same 60
  requests. There is no second set of requests that the setups were not shaped on.
- The guided setup changes three things at once. The rules move into the prompt, the lot tool also
  returns the count, and the reminder after a turn without a tool call spells out the form of the
  call. The runs do not separate these.
- There is one run per setup and model, with greedy decoding. The requests follow five templates
  and name the board by its id.
- The reference is the fixed code, not the labels. Against the DeepPCB labels the fixed code itself
  is right on 54 of the 60 requests, because the detector misses or adds a defect on some boards.
- My first version of the parser dropped tool calls with a missing closing tag, and both models
  write those now and then. The numbers above are from the corrected parser, which has a test.
- The times are from a Quadro RTX 6000, with the models in bfloat16 through transformers and no
  serving engine. The language model takes over 95% of the time and the tools the rest.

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
  use it. The agent starts it as a separate process.
- [src/inspectagent/agent.py](src/inspectagent/agent.py) is the loop. The model writes a tool call,
  the loop runs it and gives the result back, and this goes on until the model calls `final_answer`.
  A wrong tool name, wrong arguments or a missing board go back to the model as an error. The loop
  ends a run after 20 turns, after the same call a third time, or when the conversation passes 8,000
  tokens.
- [src/inspectagent/pipeline.py](src/inspectagent/pipeline.py) does the same job as fixed code and
  gives the reference answers.
- The detector is the int8 YOLO11n from my [edge-defect-detector](https://github.com/Prashant-Bhar8waj/edge_defect_detector) project.
  The second model is Florence-2 fine-tuned on 857 images, the same way as in
  [vlm-defect-inspection](https://github.com/Prashant-Bhar8waj/vlm_defect_inspection).

## Run it

The data is the YOLO-format DeepPCB copy from the edge-defect-detector project, linked to `data/pcb`.
Put the detector at `models/yolo11n_int8_body.onnx` and the Florence-2 weights at `models/florence_pcb`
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

I tested it with mcp 2.4.0, transformers 5.16.1, torch 2.5.1 and onnxruntime 1.32.0. The 4B model
needs about 10 GB of GPU memory.

## What is not here

- No larger or hosted model for comparison, and no serving engine such as vLLM or llama.cpp.
- No requests in free wording, no follow-up questions, no conversation over several requests.
- No tool that changes anything. All tools only read, so a wrong call costs time and nothing else.
- No check of the model's reasoning text. I only checked its final answer and the calls it made.

## Data and models

DeepPCB (Tang et al., 2019, MIT licence). Qwen3-4B-Instruct-2507 and Qwen3-1.7B (Alibaba, Apache 2.0),
Florence-2-base-ft (Microsoft, MIT licence), YOLO11n (Ultralytics, AGPL-3.0), MCP Python SDK (MIT licence).
