"""Specialist and generalist analyst agents.

Every agent returns an ``Opinion``: a decision, a probability-like confidence, a fraud
log-odds contribution and a one-line rationale. Specialists see only the signals their
real-world counterpart would have access to, observed with noise; this partial,
noisy view is what makes collaboration worthwhile.

``LLMAnalyst`` wraps any LangChain chat model with structured output so the same
patterns run on live models; the deterministic analysts make the benchmark reproducible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from decisionengine.cases import Claim, Decision, sigmoid


@dataclass(frozen=True, slots=True)
class Opinion:
    agent: str
    decision: Decision
    confidence: float
    fraud_logodds: float = 0.0
    rule_triggered: bool = False
    rationale: str = ""


class Analyst(Protocol):
    name: str

    def assess(self, claim: Claim) -> Opinion: ...


def _from_logodds(name: str, lo: float, why: str) -> Opinion:
    p = sigmoid(lo)
    d = Decision.DENY if p > 0.85 else Decision.INVESTIGATE if p > 0.5 else Decision.APPROVE
    return Opinion(name, d, max(p, 1 - p), lo, False, why)


class PolicyAnalyst:
    """Reads the policy administration system: exact, but blind to fraud."""

    name = "policy"

    def assess(self, c: Claim) -> Opinion:
        if not c.policy_active:
            return Opinion(self.name, Decision.DENY, 0.99, 0.0, True, "policy lapsed")
        if c.amount > c.coverage_limit:
            return Opinion(
                self.name,
                Decision.INVESTIGATE,
                0.97,
                0.0,
                True,
                f"amount {c.amount:,.0f} exceeds limit {c.coverage_limit:,.0f}",
            )
        return Opinion(self.name, Decision.APPROVE, 0.55, 0.0, False, "within coverage")


class NetworkAnalyst:
    """Provider-network and claimant-history analytics (noisy feed)."""

    name = "network"

    def __init__(self, noise: float = 0.15, seed: int = 1) -> None:
        self._rng, self._noise = random.Random(seed), noise

    def assess(self, c: Claim) -> Opinion:
        pr = min(1.0, max(0.0, c.provider_risk + self._rng.gauss(0, self._noise)))
        lo = 3.2 * pr + 1.1 * c.region_fraud_index + 0.35 * c.prior_claims - 0.025 * c.tenure_months
        return _from_logodds(
            self.name, lo - 2.2, f"provider risk {pr:.2f}, priors {c.prior_claims}"
        )


class DocumentAnalyst:
    """Document forensics and medical-coding review."""

    name = "documents"

    def __init__(self, noise: float = 0.12, seed: int = 2) -> None:
        self._rng, self._noise = random.Random(seed), noise

    def assess(self, c: Claim) -> Opinion:
        dc = min(1.0, max(0.0, c.doc_consistency + self._rng.gauss(0, self._noise)))
        lo = 2.6 * (1 - dc) + 1.6 * c.code_mismatch
        why = f"doc consistency {dc:.2f}" + (", code mismatch" if c.code_mismatch else "")
        return _from_logodds(self.name, lo - 1.2, why)


class GeneralistAnalyst:
    """One agent that sees everything but reasons with a coarse, equal-weight checklist,
    a stand-in for a single prompt asked to weigh many signals at once."""

    name = "generalist"

    def assess(self, c: Claim) -> Opinion:
        flags = sum(
            [
                c.provider_risk > 0.35,
                c.doc_consistency < 0.7,
                c.code_mismatch,
                c.region_fraud_index > 0.7,
                c.prior_claims >= 2,
                c.amount > 0.9 * c.coverage_limit,
                not c.policy_active,
            ]
        )
        d = (
            Decision.DENY
            if flags >= 4
            else Decision.INVESTIGATE
            if flags >= 2
            else Decision.APPROVE
        )
        return Opinion(self.name, d, 0.5 + 0.1 * abs(flags - 2), 0.0, False, f"{flags} red flags")


# ----------------------------------------------------------------- LLM-backed analyst
class _Verdict(BaseModel):
    decision: Decision
    confidence: float = Field(ge=0, le=1)
    rationale: str


_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are the {role} analyst for health-insurance claims. Using only the "
            "fields given, decide approve / investigate / deny.",
        ),
        ("human", "{fields}"),
    ]
)


class LLMAnalyst:
    def __init__(self, name: str, role: str, fields: tuple[str, ...], model: BaseChatModel) -> None:
        self.name, self._role, self._fields = name, role, fields
        self._chain = _PROMPT | model.with_structured_output(_Verdict)

    def assess(self, c: Claim) -> Opinion:
        fields = "\n".join(f"{f}: {getattr(c, f)}" for f in self._fields)
        v = self._chain.invoke({"role": self._role, "fields": fields})
        assert isinstance(v, _Verdict)
        return Opinion(self.name, v.decision, v.confidence, 0.0, False, v.rationale)
