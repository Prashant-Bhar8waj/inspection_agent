"""The acceptance rules and the verdict they give.

The rules are made up for this project. DeepPCB comes without any; they are here so that a
request such as "can this board ship?" has a checkable answer.
"""
from __future__ import annotations

ELECTRICAL = ("open", "short")
SURE = 0.50          # detector score from which a finding counts without a second look

RULES_TEXT = f"""Acceptance rules for bare boards

1. A detector finding with a score of {SURE:.2f} or more counts.
2. A detector finding with a score under {SURE:.2f} counts only if confirm_finding returns confirmed = true for it.
3. Electrical defects are the types open and short. All other types are cosmetic and do not change the verdict.
4. Verdict scrap: 3 or more counted electrical defects.
5. Verdict repair: 1 or 2 counted electrical defects.
6. Verdict pass: no counted electrical defect."""


def counts(finding: dict, confirmed: bool | None) -> bool:
    """Rules 1 and 2. confirmed is the answer of the second model, or None if it was not asked."""
    return finding["score"] >= SURE or bool(confirmed)


def verdict(electrical: int) -> str:
    """Rules 4 to 6."""
    return "scrap" if electrical >= 3 else "repair" if electrical >= 1 else "pass"
