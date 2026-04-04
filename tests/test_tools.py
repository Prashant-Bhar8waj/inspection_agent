import json

import anyio
from mcp import Client

from inspectagent import pipeline, rules
from inspectagent.agent import result_text
from inspectagent.server import build


def test_rules_give_the_three_verdicts():
    assert [rules.verdict(n) for n in (0, 1, 2, 3, 7)] == ["pass", "repair", "repair", "scrap", "scrap"]


def test_low_score_finding_counts_only_when_confirmed(toolbox):
    assert toolbox.confirm_finding("11111001", 3)["confirmed"] is True
    assert toolbox.confirm_finding("11111002", 1)["confirmed"] is False
    assert pipeline.verdict(toolbox, "11111001") == "scrap"      # short, open and the confirmed open
    assert pipeline.verdict(toolbox, "11111002") == "pass"       # its only short is not confirmed


def test_second_model_runs_once_per_board(toolbox):
    for _ in range(3):
        toolbox.confirm_finding("11111001", 3)
    assert toolbox.second_calls == 1


def test_unknown_board_lot_and_finding_are_errors_not_guesses(toolbox):
    assert "error" in toolbox.detect("99999999")
    assert "error" in toolbox.list_boards("99999")
    assert "error" in toolbox.confirm_finding("11111001", 42)
    assert pipeline.verdict(toolbox, "99999999") == "not_found"


def test_only_electrical_low_score_findings_need_a_confirm(toolbox):
    assert pipeline.needed_confirms(toolbox, "11111001") == [3]
    assert pipeline.needed_confirms(toolbox, "22222001") == []


def test_server_offers_the_tools_over_mcp(toolbox):
    async def main():
        async with Client(build(toolbox)) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert set(tools) == {"list_lots", "list_boards", "detect", "confirm_finding", "acceptance_rules"}
            assert set(tools["confirm_finding"].input_schema["required"]) == {"board_id", "finding_id"}
            found = json.loads(result_text(await client.call_tool("detect", {"board_id": 11111002})))   # a number works too
            assert [f["type"] for f in found["findings"]] == ["short", "mousebite"]
            assert "scrap" in result_text(await client.call_tool("acceptance_rules", {}))
            assert json.loads(result_text(await client.call_tool("list_lots", {})))["lots"] == {"11111": 2, "22222": 1}
    anyio.run(main)
