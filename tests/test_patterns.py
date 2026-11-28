from dataclasses import replace

import pytest

from decisionengine.cases import Decision, generate, ground_truth
from decisionengine.metrics import COST, accuracy, confusion, cost_per_claim, leakage, macro_f1
from decisionengine.patterns import PATTERNS, decide, default_team


@pytest.mark.parametrize("pattern", list(PATTERNS))
def test_every_pattern_returns_a_decision_and_rationale(pattern: str) -> None:
    s = decide(pattern, generate(1)[0])
    assert isinstance(s["decision"], Decision) and s["rationale"] and s["agent_calls"] >= 1


@pytest.mark.parametrize("pattern", ["supervisor", "debate", "critic_revise"])
def test_policy_rules_enforced(pattern: str) -> None:
    c = replace(generate(1)[0], policy_active=False)
    assert decide(pattern, c)["decision"] is Decision.DENY


def test_supervisor_fans_out_to_three_specialists() -> None:
    s = decide("supervisor", generate(1)[0])
    assert {o.agent for o in s["opinions"]} == {"policy", "network", "documents"}
    assert s["agent_calls"] == 3


def test_supervisor_beats_single_agent() -> None:
    claims = generate(400, seed=11)
    y = [ground_truth(c) for c in claims]
    team = default_team()
    acc = {
        p: accuracy(y, [decide(p, c, team)["decision"] for c in claims])
        for p in ("single_agent", "supervisor")
    }
    assert acc["supervisor"] > acc["single_agent"] + 0.15


def test_metrics() -> None:
    a, i, d = Decision.APPROVE, Decision.INVESTIGATE, Decision.DENY
    y, p = [a, i, d, d], [a, a, d, i]
    assert accuracy(y, p) == 0.5
    assert 0 < macro_f1(y, p) < 1
    assert cost_per_claim(y, p) == (COST[(i, a)] + COST[(d, i)]) / 4
    assert leakage(y, p) == 1 / 3
    assert confusion(y, p)["deny"]["investigate"] == 1
