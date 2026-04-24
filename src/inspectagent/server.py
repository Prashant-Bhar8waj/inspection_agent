"""The MCP server: the inspection tools, offered to any MCP client over stdin and stdout.

Run as a program it reads three paths from the environment:
  INSPECT_DATA      the board images in the YOLO layout
  INSPECT_DETECTOR  the detector as an ONNX file
  INSPECT_SECOND    the fine-tuned Florence-2 weights
  INSPECT_SETUP     plain, guided or judge (optional, default plain)
"""
from __future__ import annotations

import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from .tools import Toolbox


SETUPS = ("plain", "guided", "judge")


def build(toolbox: Toolbox, setup: str = "plain") -> MCPServer:
    """plain: five tools that return raw data. guided: list_boards also returns the count.
    judge: guided plus judge_board, which applies the acceptance rules in code."""
    if setup not in SETUPS:
        raise ValueError(f"setup must be one of {SETUPS}")
    server = MCPServer("inspection-tools", log_level="WARNING")

    @server.tool(structured_output=False)
    def list_lots() -> dict:
        """List all lots and how many boards each has."""
        return toolbox.list_lots()

    @server.tool(structured_output=False)
    def list_boards(lot: str | int) -> dict:
        """List the ids of all boards in one lot. A lot is a five-digit number."""
        return toolbox.list_boards(str(lot), count=setup != "plain")

    @server.tool(structured_output=False)
    def detect(board_id: str | int) -> dict:
        """Run the defect detector on one board. Returns its findings: id, type, score between 0 and 1, and box in pixels."""
        return toolbox.detect(str(board_id))

    @server.tool(structured_output=False)
    def confirm_finding(board_id: str | int, finding_id: int) -> dict:
        """Ask the slower second model whether it also sees one detector finding. Call detect on the board first."""
        return toolbox.confirm_finding(str(board_id), finding_id)

    @server.tool(structured_output=False)
    def acceptance_rules() -> str:
        """The acceptance rules: which findings count and which verdict a board gets."""
        return toolbox.acceptance_rules()

    if setup == "judge":
        @server.tool(structured_output=False)
        def judge_board(board_id: str | int) -> dict:
            """Apply the acceptance rules to one board. Runs the detector and every confirmation the rules ask for,
            and returns the counted defects per type and the verdict. Use this for any verdict or count."""
            return toolbox.judge_board(str(board_id))

    return server


def main() -> None:
    from .boards import Boards
    from .detector import Detector

    second = None

    def lazy_second(image_path):                 # the second model is loaded on its first use
        nonlocal second
        if second is None:
            from .second import SecondModel
            second = SecondModel(Path(os.environ["INSPECT_SECOND"]))
        return second(image_path)

    toolbox = Toolbox(Boards(Path(os.environ["INSPECT_DATA"])), Detector(Path(os.environ["INSPECT_DETECTOR"])), lazy_second)
    build(toolbox, os.environ.get("INSPECT_SETUP", "plain")).run("stdio")


if __name__ == "__main__":
    main()
