"""Claims-adjudication cases with a hidden ground-truth policy.

The adjudication rules mirror real claim operations: hard policy rules take precedence
(lapsed policy -> deny; amount over coverage -> investigate), then a latent fraud risk
built from signals that live in *different* systems (provider network, documents,
medical coding, claimant history). No single analyst sees all of them.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import StrEnum


class Decision(StrEnum):
    APPROVE = "approve"
    INVESTIGATE = "investigate"
    DENY = "deny"


@dataclass(frozen=True, slots=True)
class Claim:
    claim_id: str
    amount: float
    coverage_limit: float
    policy_active: bool
    tenure_months: int
    prior_claims: int
    doc_consistency: float  # 1.0 = documents fully consistent
    provider_risk: float  # 0..1 from provider-network analytics
    code_mismatch: bool  # billed procedure inconsistent with diagnosis
    region_fraud_index: float  # 0..1
    claim_velocity: int = 0  # claims filed in the last 30 days; NOT visible to any analyst
    label_noise: bool = False  # reviewers disagreed; truth flips one severity step


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def fraud_logit(c: Claim) -> float:
    """The hidden fraud model (agents never see this function's weights)."""
    return (
        3.2 * c.provider_risk
        + 2.6 * (1 - c.doc_consistency)
        + 1.6 * c.code_mismatch
        + 1.1 * c.region_fraud_index
        + 0.35 * c.prior_claims
        - 0.025 * c.tenure_months
        + 0.9 * c.claim_velocity
        - 3.4
    )


def ground_truth(c: Claim) -> Decision:
    d = _policy_decision(c)
    if c.label_noise:  # adjudicators disagree: one step more or less severe
        order = [Decision.APPROVE, Decision.INVESTIGATE, Decision.DENY]
        i = order.index(d)
        return order[i + 1] if i < 2 else order[i - 1]
    return d


def _policy_decision(c: Claim) -> Decision:
    if not c.policy_active:
        return Decision.DENY
    if c.amount > c.coverage_limit:
        return Decision.INVESTIGATE
    p = sigmoid(fraud_logit(c))
    if p > 0.85:
        return Decision.DENY
    if p > 0.5:
        return Decision.INVESTIGATE
    return Decision.APPROVE


def generate(n: int, seed: int = 7) -> list[Claim]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        limit = rng.choice([5_000, 10_000, 25_000, 50_000])
        out.append(
            Claim(
                claim_id=f"CLM-{i:05d}",
                amount=round(min(limit * 1.6, rng.lognormvariate(math.log(limit * 0.35), 0.7)), 2),
                coverage_limit=float(limit),
                policy_active=rng.random() > 0.06,
                tenure_months=rng.randint(1, 120),
                prior_claims=min(6, int(rng.expovariate(1.0))),
                doc_consistency=round(rng.betavariate(5, 1.6), 3),
                provider_risk=round(rng.betavariate(1.4, 4.5), 3),
                code_mismatch=rng.random() < 0.12,
                region_fraud_index=round(rng.random(), 3),
                claim_velocity=min(4, int(rng.expovariate(1.6))),
                label_noise=rng.random() < 0.03,
            )
        )
    return out
