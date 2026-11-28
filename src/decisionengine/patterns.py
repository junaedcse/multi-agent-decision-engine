"""Orchestration patterns as LangGraph graphs.

| Pattern      | Topology                                                    |
|--------------|-------------------------------------------------------------|
| single       | generalist                                                  |
| vote         | all analysts in parallel -> plurality vote                  |
| supervisor   | Send() fan-out to specialists -> rule precedence + evidence pooling |
| debate       | specialists -> N rounds of peer exchange -> consensus       |
| critic       | generalist proposes -> critic reviews -> revise (loop)      |

All patterns share the same analysts, so differences come from orchestration alone.
"""

from __future__ import annotations

import operator
from collections import Counter
from collections.abc import Sequence
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from decisionengine.agents import (
    Analyst,
    DocumentAnalyst,
    GeneralistAnalyst,
    NetworkAnalyst,
    Opinion,
    PolicyAnalyst,
)
from decisionengine.cases import Claim, Decision, sigmoid

SEVERITY = {Decision.APPROVE: 0, Decision.INVESTIGATE: 1, Decision.DENY: 2}
STANCE = {Decision.APPROVE: -1.0, Decision.INVESTIGATE: 0.5, Decision.DENY: 2.0}  # log-odds


class State(TypedDict, total=False):
    claim: Claim
    opinions: Annotated[list[Opinion], operator.add]
    decision: Decision
    rationale: str
    revisions: int
    agent_calls: Annotated[int, operator.add]


class Task(TypedDict):
    claim: Claim
    analyst: str


def default_team() -> dict[str, Analyst]:
    return {
        "policy": PolicyAnalyst(),
        "network": NetworkAnalyst(),
        "documents": DocumentAnalyst(),
        "generalist": GeneralistAnalyst(),
    }


def decide_from_logodds(lo: float) -> Decision:
    p = sigmoid(lo)
    return Decision.DENY if p > 0.85 else Decision.INVESTIGATE if p > 0.5 else Decision.APPROVE


def _run(team: dict[str, Analyst], name: str):  # type: ignore[no-untyped-def]
    def node(task: Task) -> State:
        return {"opinions": [team[name].assess(task["claim"])], "agent_calls": 1}

    return node


def _fan_out(names: Sequence[str]):  # type: ignore[no-untyped-def]
    def route(state: State) -> list[Send]:
        return [Send(n, {"claim": state["claim"], "analyst": n}) for n in names]

    return route


# ------------------------------------------------------------------ patterns
def single(team: dict[str, Analyst]) -> Any:
    g = StateGraph(State)

    def run(state: State) -> State:
        o = team["generalist"].assess(state["claim"])
        return {"opinions": [o], "decision": o.decision, "rationale": o.rationale, "agent_calls": 1}

    g.add_node("generalist", run)
    g.add_edge(START, "generalist")
    g.add_edge("generalist", END)
    return g.compile()


def vote(team: dict[str, Analyst]) -> Any:
    names = ["policy", "network", "documents", "generalist"]
    g = StateGraph(State)
    for n in names:
        g.add_node(n, _run(team, n))

    def tally(state: State) -> State:
        counts = Counter(o.decision for o in state["opinions"])
        top = max(counts.values())
        tied = [d for d, c in counts.items() if c == top]
        d = Decision.INVESTIGATE if len(tied) > 1 else tied[0]
        return {"decision": d, "rationale": f"votes {dict(counts)}"}

    g.add_node("tally", tally)
    g.add_node("dispatch", lambda s: {})
    g.add_edge(START, "dispatch")
    g.add_conditional_edges("dispatch", _fan_out(names), names)
    for n in names:
        g.add_edge(n, "tally")
    g.add_edge("tally", END)
    return g.compile()


def supervisor(team: dict[str, Analyst]) -> Any:
    """Supervisor dispatches specialists in parallel, applies hard-rule precedence, then
    pools fraud evidence additively in log-odds space (independent evidence sources)."""
    names = ["policy", "network", "documents"]
    g = StateGraph(State)
    for n in names:
        g.add_node(n, _run(team, n))

    def aggregate(state: State) -> State:
        ops = {o.agent: o for o in state["opinions"]}
        rule = ops["policy"]
        if rule.rule_triggered:
            return {"decision": rule.decision, "rationale": f"policy rule: {rule.rationale}"}
        lo = ops["network"].fraud_logodds + ops["documents"].fraud_logodds
        why = (
            f"pooled fraud p={sigmoid(lo):.2f} ({ops['network'].rationale}; "
            f"{ops['documents'].rationale})"
        )
        return {"decision": decide_from_logodds(lo), "rationale": why}

    g.add_node("supervisor", lambda s: {})
    g.add_node("aggregate", aggregate)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", _fan_out(names), names)
    for n in names:
        g.add_edge(n, "aggregate")
    g.add_edge("aggregate", END)
    return g.compile()


def debate(team: dict[str, Analyst], rounds: int = 2, stubbornness: float = 0.5) -> Any:
    """All analysts exchange views. Hard-rule evidence is persuasive; otherwise every
    participant moves its fraud belief toward the group mean (DeGroot averaging) each round.
    The generalist has no calibrated log-odds, so its verdict enters as a stance."""
    names = ["policy", "network", "documents", "generalist"]
    g = StateGraph(State)
    for n in names:
        g.add_node(n, _run(team, n))

    def deliberate(state: State) -> State:
        ops = state["opinions"]
        rule = next(o for o in ops if o.agent == "policy")
        if rule.rule_triggered:
            return {
                "decision": rule.decision,
                "rationale": "consensus on policy rule",
                "agent_calls": rounds * 2,
            }
        beliefs = [
            STANCE[o.decision] if o.agent == "generalist" else o.fraud_logodds
            for o in ops
            if o.agent != "policy"
        ]
        for _ in range(rounds):
            mean = sum(beliefs) / len(beliefs)
            beliefs = [stubbornness * b + (1 - stubbornness) * mean for b in beliefs]
        consensus = sum(beliefs) / len(beliefs)
        return {
            "decision": decide_from_logodds(consensus),
            "rationale": f"consensus fraud p={sigmoid(consensus):.2f} after {rounds} rounds",
            "agent_calls": rounds * 2,
        }

    g.add_node("moderator", lambda s: {})
    g.add_node("deliberate", deliberate)
    g.add_edge(START, "moderator")
    g.add_conditional_edges("moderator", _fan_out(names), names)
    for n in names:
        g.add_edge(n, "deliberate")
    g.add_edge("deliberate", END)
    return g.compile()


def critic(team: dict[str, Analyst], max_revisions: int = 2) -> Any:
    """Generalist proposes; a critic consults the policy and document specialists and
    sends the proposal back for revision when it contradicts their evidence."""
    g = StateGraph(State)

    def propose(state: State) -> State:
        if state.get("revisions"):
            return {}
        o = team["generalist"].assess(state["claim"])
        return {
            "decision": o.decision,
            "rationale": o.rationale,
            "opinions": [o],
            "revisions": 0,
            "agent_calls": 1,
        }

    def review(state: State) -> State:
        c = state["claim"]
        rule = team["policy"].assess(c)
        docs = team["documents"].assess(c)
        d = state["decision"]
        if rule.rule_triggered and d != rule.decision:
            return {
                "decision": rule.decision,
                "rationale": f"revised: {rule.rationale}",
                "revisions": state["revisions"] + 1,
                "agent_calls": 2,
            }
        if SEVERITY[docs.decision] > SEVERITY[d] and docs.confidence > 0.8:
            return {
                "decision": docs.decision,
                "rationale": f"revised: {docs.rationale}",
                "revisions": state["revisions"] + 1,
                "agent_calls": 2,
            }
        return {"revisions": max_revisions, "agent_calls": 2}

    g.add_node("propose", propose)
    g.add_node("critic", review)
    g.add_edge(START, "propose")
    g.add_edge("propose", "critic")
    g.add_conditional_edges(
        "critic",
        lambda s: END if s["revisions"] >= max_revisions else "propose",
        {"propose": "propose", END: END},
    )
    return g.compile()


PATTERNS = {
    "single_agent": single,
    "majority_vote": vote,
    "debate": debate,
    "critic_revise": critic,
    "supervisor": supervisor,
}


def decide(pattern: str, claim: Claim, team: dict[str, Analyst] | None = None) -> State:
    graph = PATTERNS[pattern](team or default_team())
    result: State = graph.invoke({"claim": claim, "opinions": [], "agent_calls": 0})
    return result
