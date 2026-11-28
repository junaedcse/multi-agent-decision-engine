"""Decision-quality metrics, including a business cost matrix.

Costs (illustrative, relative units): paying a claim that should be denied is the most
expensive error; denying a legitimate claim harms a customer; an unnecessary
investigation costs analyst time.
"""

from __future__ import annotations

from collections.abc import Sequence

from decisionengine.cases import Decision

APP, INV, DEN = Decision.APPROVE, Decision.INVESTIGATE, Decision.DENY
COST: dict[tuple[Decision, Decision], float] = {  # (truth, predicted) -> cost
    (APP, APP): 0,
    (APP, INV): 1,
    (APP, DEN): 8,
    (INV, APP): 6,
    (INV, INV): 0,
    (INV, DEN): 3,
    (DEN, APP): 10,
    (DEN, INV): 2,
    (DEN, DEN): 0,
}


def accuracy(y: Sequence[Decision], p: Sequence[Decision]) -> float:
    return sum(a == b for a, b in zip(y, p, strict=True)) / max(1, len(y))


def macro_f1(y: Sequence[Decision], p: Sequence[Decision]) -> float:
    f1s = []
    for cls in Decision:
        tp = sum(a == cls and b == cls for a, b in zip(y, p, strict=True))
        fp = sum(a != cls and b == cls for a, b in zip(y, p, strict=True))
        fn = sum(a == cls and b != cls for a, b in zip(y, p, strict=True))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(f1s)


def cost_per_claim(y: Sequence[Decision], p: Sequence[Decision]) -> float:
    return sum(COST[(a, b)] for a, b in zip(y, p, strict=True)) / max(1, len(y))


def leakage(y: Sequence[Decision], p: Sequence[Decision]) -> float:
    """Share of should-not-pay claims (investigate or deny) that were approved."""
    risky = [(a, b) for a, b in zip(y, p, strict=True) if a != APP]
    return sum(b == APP for _, b in risky) / max(1, len(risky))


def confusion(y: Sequence[Decision], p: Sequence[Decision]) -> dict[str, dict[str, int]]:
    return {
        t.value: {
            q.value: sum(a == t and b == q for a, b in zip(y, p, strict=True)) for q in Decision
        }
        for t in Decision
    }
