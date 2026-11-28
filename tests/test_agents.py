from dataclasses import replace
from typing import Any

from langchain_core.runnables import RunnableLambda

from decisionengine.agents import (
    DocumentAnalyst,
    GeneralistAnalyst,
    LLMAnalyst,
    NetworkAnalyst,
    PolicyAnalyst,
    _Verdict,
)
from decisionengine.cases import Decision, generate
from tests.stubs import ScriptedChatModel


def test_policy_analyst_rules() -> None:
    c = generate(1)[0]
    lapsed = PolicyAnalyst().assess(replace(c, policy_active=False))
    assert lapsed.decision is Decision.DENY and lapsed.rule_triggered
    over = PolicyAnalyst().assess(replace(c, policy_active=True, amount=c.coverage_limit + 1))
    assert over.decision is Decision.INVESTIGATE


def test_specialists_respond_to_their_signals() -> None:
    c = replace(
        generate(1)[0],
        provider_risk=0.05,
        doc_consistency=0.98,
        code_mismatch=False,
        prior_claims=0,
        region_fraud_index=0.1,
    )
    risky = replace(c, provider_risk=0.95, doc_consistency=0.2, code_mismatch=True)
    assert (
        NetworkAnalyst(noise=0).assess(risky).fraud_logodds
        > NetworkAnalyst(noise=0).assess(c).fraud_logodds
    )
    assert DocumentAnalyst(noise=0).assess(risky).decision is not Decision.APPROVE
    assert GeneralistAnalyst().assess(risky).decision is not Decision.APPROVE


class _StructuredScripted(ScriptedChatModel):
    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return RunnableLambda(
            lambda _: _Verdict(decision=Decision.INVESTIGATE, confidence=0.7, rationale="docs odd")
        )


def test_llm_analyst_structured_output() -> None:
    a = LLMAnalyst(
        "docs",
        "document forensics",
        ("doc_consistency", "code_mismatch"),
        _StructuredScripted(responses=["unused"]),
    )
    o = a.assess(generate(1)[0])
    assert o.decision is Decision.INVESTIGATE and o.confidence == 0.7 and o.agent == "docs"
