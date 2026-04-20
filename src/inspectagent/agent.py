"""The agent loop: the model reads the request, asks for tools, sees the results, and repeats
until it calls final_answer. Every step is written to a trace with its duration."""
from __future__ import annotations

import json
import time

HEAD = ("You are the inspection assistant of a circuit-board line. Answer the operator's request by calling tools. "
        "Never guess what is on a board: every statement about a board must come from a tool result. ")
TAIL = "If a board or a lot does not exist, the answer is not_found. When you have the answer, call final_answer once."
SYSTEM = (HEAD + "Verdicts and defect counts follow the acceptance rules. Read them with acceptance_rules before you give "
          "a verdict or a count. " + TAIL)
REMIND = "Call a tool, or call final_answer with your answer."
REMIND_FORMAT = ('That was not a tool call. Write it exactly in this form:\n<tool_call>\n'
                 '{"name": "final_answer", "arguments": {"value": "your answer"}}\n</tool_call>')


def system_prompt(setup: str, rules_text: str) -> str:
    """plain: the model has to fetch the rules itself. guided and judge: the rules are part of the prompt."""
    if setup == "plain":
        return SYSTEM
    return HEAD + "Verdicts and defect counts follow these rules.\n\n" + rules_text + "\n\n" + TAIL

FINAL = {"type": "function", "function": {
    "name": "final_answer",
    "description": "Give the answer to the operator's request and end the conversation.",
    "parameters": {"type": "object", "required": ["value"], "properties": {
        "value": {"type": "string", "description": "The answer in the form the request asks for, with nothing else."}}}}}


def as_function(tool) -> dict:
    """An MCP tool description in the form chat templates expect."""
    return {"type": "function", "function": {"name": tool.name, "description": tool.description or "",
                                             "parameters": tool.input_schema}}


def result_text(result) -> str:
    return "\n".join(block.text for block in result.content if getattr(block, "text", None))


async def run(llm, client, request: str, max_turns: int = 20, setup: str = "plain") -> dict:
    """Answer one request. client is a connected mcp.Client. Returns the trace.
    In the plain setup the model is reminded once if it writes no tool call; otherwise twice, with the form spelled out."""
    tools = [as_function(t) for t in (await client.list_tools()).tools] + [FINAL]
    names = {t["function"]["name"] for t in tools}
    rules_text = "" if setup == "plain" else result_text(await client.call_tool("acceptance_rules", {}))
    messages = [{"role": "system", "content": system_prompt(setup, rules_text)}, {"role": "user", "content": request}]
    steps, answer, stop, start = [], None, "turn limit", time.perf_counter()
    reminders, allowed = 0, 1 if setup == "plain" else 2
    seen: dict[str, int] = {}
    for _ in range(max_turns):
        t0 = time.perf_counter()
        reply = llm.chat(messages, tools)
        steps.append({"kind": "model", "seconds": round(time.perf_counter() - t0, 3), "text": reply["text"],
                      "tokens_in": reply["tokens_in"], "tokens_out": reply["tokens_out"]})
        if reply.get("too_long"):
            stop = "context limit"
            break
        messages.append({"role": "assistant", "content": reply["text"]})
        if not reply["tool_calls"]:
            if reminders == allowed:
                stop = "no tool call"
                break
            reminders += 1
            messages.append({"role": "user", "content": REMIND if setup == "plain" else REMIND_FORMAT})
            continue
        key = json.dumps(reply["tool_calls"], sort_keys=True)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] == 3:                                # the same calls a third time: the model is going in circles
            stop = "repeated call"
            break
        for call in reply["tool_calls"]:
            t0 = time.perf_counter()
            name, arguments = call.get("name"), call.get("arguments", {})
            if "error" in call:
                text, failed = json.dumps({"error": call["error"]}), True
            elif name == "final_answer":
                answer, stop = str(arguments.get("value", "")).strip(), "answered"
                steps.append({"kind": "tool", "name": name, "arguments": arguments, "result": "", "failed": False, "seconds": 0.0})
                break
            elif name not in names:
                text, failed = json.dumps({"error": f"there is no tool called {name}"}), True
            else:
                try:
                    result = await client.call_tool(name, arguments)
                    text = result_text(result)
                    failed = bool(result.is_error) or text.startswith('{"error"')
                except Exception as e:                      # wrong argument names or types
                    text, failed = json.dumps({"error": str(e)[:300]}), True
            steps.append({"kind": "tool", "name": name, "arguments": arguments, "result": text, "failed": failed,
                          "seconds": round(time.perf_counter() - t0, 3)})
            messages.append({"role": "tool", "content": text})
        if answer is not None:
            break
    return {"request": request, "answer": answer, "stop": stop, "seconds": round(time.perf_counter() - start, 2), "steps": steps}
