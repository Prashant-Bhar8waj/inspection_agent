"""The agent loop, driven by a scripted model that says exactly what the test wants."""
import json

import anyio
from mcp import Client

from inspectagent import agent
from inspectagent.llm import parse_tool_calls
from inspectagent.server import build
from inspectagent.tasks import same


def call(name, **arguments):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"


class Scripted:
    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []

    def chat(self, messages, tools):
        self.seen.append([dict(m) for m in messages])
        text = self.turns.pop(0) if self.turns else "I do not know."
        return {"text": text, "tool_calls": parse_tool_calls(text), "tokens_in": 0, "tokens_out": 0}


def run(toolbox, llm, request="Inspect board 11111001.", setup="plain", **kw):
    async def main():
        async with Client(build(toolbox, setup)) as client:
            return await agent.run(llm, client, request, setup=setup, **kw)
    return anyio.run(main)


def test_parse_reads_one_several_and_broken_calls():
    assert parse_tool_calls("no call here") == []
    assert parse_tool_calls(call("detect", board_id="1"))[0] == {"name": "detect", "arguments": {"board_id": "1"}}
    two = parse_tool_calls(call("detect", board_id="1") + call("acceptance_rules"))
    assert [c["name"] for c in two] == ["detect", "acceptance_rules"]
    assert "error" in parse_tool_calls("<tool_call>{name: detect}</tool_call>")[0]
    as_text = '<tool_call>{"name": "detect", "arguments": "{\\"board_id\\": \\"7\\"}"}</tool_call>'
    assert parse_tool_calls(as_text)[0]["arguments"] == {"board_id": "7"}


def test_parse_reads_calls_with_a_missing_closing_tag_or_no_tags():
    one = {"name": "final_answer", "arguments": {"value": "pass"}}
    assert parse_tool_calls('<tool_call>\n' + json.dumps(one)) == [one]
    assert parse_tool_calls(json.dumps(one)) == [one]
    assert parse_tool_calls('<tool_call>' + json.dumps(one) + '<tool_call>' + json.dumps(one) + '</tool_call>') == [one, one]
    assert parse_tool_calls('{"value": "pass"}') == [] and parse_tool_calls('final_answer("pass")') == []


def test_full_run_calls_tools_in_order_and_stops_at_the_answer(toolbox):
    llm = Scripted(call("acceptance_rules"), call("detect", board_id="11111001"),
                   call("confirm_finding", board_id="11111001", finding_id=3), call("final_answer", value="scrap"),
                   call("detect", board_id="22222001"))
    trace = run(toolbox, llm)
    assert trace["answer"] == "scrap" and trace["stop"] == "answered"
    assert [s["name"] for s in trace["steps"] if s["kind"] == "tool"] == ["acceptance_rules", "detect", "confirm_finding", "final_answer"]
    assert len(llm.turns) == 1                                   # nothing runs after the answer
    assert '"confirmed":true' in llm.seen[3][-1]["content"]      # the model saw the tool result


def test_several_calls_in_one_turn_all_run(toolbox):
    llm = Scripted(call("detect", board_id="11111001") + call("detect", board_id="11111002"), call("final_answer", value="1"))
    trace = run(toolbox, llm)
    assert [s["arguments"].get("board_id") for s in trace["steps"] if s.get("name") == "detect"] == ["11111001", "11111002"]


def test_errors_go_back_to_the_model_and_the_run_goes_on(toolbox):
    llm = Scripted(call("measure_board", board_id="11111001"),                 # no such tool
                   "<tool_call>{broken</tool_call>",                           # not JSON
                   call("confirm_finding", board=1),                           # wrong argument name
                   call("detect", board_id="99999999"),                        # no such board
                   call("final_answer", value="not_found"))
    trace = run(toolbox, llm)
    tools = [s for s in trace["steps"] if s["kind"] == "tool"]
    assert [t["failed"] for t in tools] == [True, True, True, True, False]
    assert "no tool called measure_board" in tools[0]["result"]
    assert "does not exist" in tools[3]["result"]
    assert trace["answer"] == "not_found"


def test_model_that_only_talks_is_reminded_once_then_stopped(toolbox):
    llm = Scripted("The board looks fine.", "It really does.", call("final_answer", value="pass"))
    trace = run(toolbox, llm)
    assert trace["answer"] is None and trace["stop"] == "no tool call"
    assert llm.seen[1][-1]["role"] == "user"                     # the reminder


def test_turn_limit_ends_a_long_run(toolbox):
    llm = Scripted(*[call("confirm_finding", board_id="11111001", finding_id=i) for i in range(50)])
    trace = run(toolbox, llm, max_turns=5)
    assert trace["answer"] is None and trace["stop"] == "turn limit"
    assert sum(s["kind"] == "model" for s in trace["steps"]) == 5


def test_same_call_a_third_time_ends_the_run(toolbox):
    llm = Scripted(*[call("detect", board_id="11111001")] * 50)
    trace = run(toolbox, llm)
    assert trace["stop"] == "repeated call" and sum(s["kind"] == "tool" for s in trace["steps"]) == 2


def test_guided_setup_puts_the_rules_in_the_prompt_and_reminds_twice(toolbox):
    llm = Scripted("scrap", 'final_answer("scrap")', call("final_answer", value="scrap"))
    trace = run(toolbox, llm, setup="guided")
    assert "Verdict scrap: 3 or more" in llm.seen[0][0]["content"]
    assert trace["answer"] == "scrap" and "<tool_call>" in llm.seen[2][-1]["content"]


def test_judge_tool_gives_the_same_verdict_as_the_reference(toolbox):
    from inspectagent import pipeline
    llm = Scripted(call("judge_board", board_id="11111001"), call("final_answer", value="scrap"))
    trace = run(toolbox, llm, setup="judge")
    result = json.loads(trace["steps"][1]["result"])
    assert result["verdict"] == pipeline.verdict(toolbox, "11111001") == "scrap"
    assert result["counted_defects"] == {"short": 1, "open": 2, "spur": 1}
    assert toolbox.judge_board("99999999") == {"error": "board 99999999 does not exist"}


def test_only_guided_setups_return_the_lot_count(toolbox):
    assert "count" not in toolbox.list_boards("11111") and toolbox.list_boards("11111", count=True)["count"] == 2


def test_answers_are_compared_loosely_but_not_wrongly():
    assert same(" Scrap. ", "scrap") and same("3", "3") and same("not found", "not_found")
    assert not same("repair", "scrap") and not same(None, "pass") and not same("13", "3")
