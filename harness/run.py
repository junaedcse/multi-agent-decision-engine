"""Benchmark five orchestration patterns on 2,000 claims.

    python -m harness.run [--out results] [--n 2000]

Reports accuracy and macro-F1 with bootstrap 95% CIs, business cost per claim, payout
leakage, agent calls and latency, plus an *observable-information ceiling*: the best
achievable accuracy for any agent that sees every observable field without noise.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from decisionengine.cases import Claim, Decision, generate, ground_truth
from decisionengine.metrics import accuracy, confusion, cost_per_claim, leakage, macro_f1
from decisionengine.patterns import PATTERNS, decide_from_logodds, default_team
from harness.plots import bars, grouped_bars


def ceiling(c: Claim) -> Decision:
    """Noise-free decision from every *observable* field (excludes claim velocity)."""
    if not c.policy_active:
        return Decision.DENY
    if c.amount > c.coverage_limit:
        return Decision.INVESTIGATE
    lo = (
        3.2 * c.provider_risk
        + 2.6 * (1 - c.doc_consistency)
        + 1.6 * c.code_mismatch
        + 1.1 * c.region_fraud_index
        + 0.35 * c.prior_claims
        - 0.025 * c.tenure_months
        - 3.4
    )
    return decide_from_logodds(lo)


def bootstrap_ci(
    y: list[Decision], p: list[Decision], n: int = 1000, seed: int = 0
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    correct = np.array([a == b for a, b in zip(y, p, strict=True)], dtype=float)
    idx = rng.integers(0, len(correct), size=(n, len(correct)))
    means = correct[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    claims = generate(args.n)
    y = [ground_truth(c) for c in claims]
    table: dict[str, Any] = {}
    traces: dict[str, list[dict[str, Any]]] = {}
    for name, build in PATTERNS.items():
        graph = build(default_team())
        t0 = time.perf_counter()
        states = [graph.invoke({"claim": c, "opinions": [], "agent_calls": 0}) for c in claims]
        ms = (time.perf_counter() - t0) * 1000 / len(claims)
        p = [s["decision"] for s in states]
        lo, hi = bootstrap_ci(y, p)
        table[name] = {
            "accuracy": accuracy(y, p),
            "accuracy_ci95": [round(lo, 4), round(hi, 4)],
            "macro_f1": macro_f1(y, p),
            "cost_per_claim": cost_per_claim(y, p),
            "payout_leakage": leakage(y, p),
            "agent_calls": sum(s["agent_calls"] for s in states) / len(states),
            "ms_per_claim": round(ms, 3),
            "confusion": confusion(y, p),
        }
        traces[name] = [
            {
                "claim": s["claim"].claim_id,
                "truth": t.value,
                "decision": s["decision"].value,
                "rationale": s["rationale"],
            }
            for s, t in list(zip(states, y, strict=True))[:6]
        ]
    ceil = [ceiling(c) for c in claims]
    table["observable_ceiling"] = {
        "accuracy": accuracy(y, ceil),
        "macro_f1": macro_f1(y, ceil),
        "cost_per_claim": cost_per_claim(y, ceil),
        "payout_leakage": leakage(y, ceil),
    }
    table["dataset"] = {
        "claims": len(claims),
        "approve": y.count(Decision.APPROVE),
        "investigate": y.count(Decision.INVESTIGATE),
        "deny": y.count(Decision.DENY),
    }

    (out / "metrics.json").write_text(json.dumps(table, indent=2) + "\n")
    (out / "sample_traces.json").write_text(json.dumps(traces, indent=2) + "\n")

    names = list(PATTERNS)
    grouped_bars(
        {n: table[n] for n in [*names, "observable_ceiling"]},
        ["accuracy", "macro_f1", "payout_leakage"],
        "Decision quality by orchestration pattern",
        out / "quality.png",
    )
    bars(
        {n: table[n]["cost_per_claim"] for n in names},
        "Business cost per claim (lower is better)",
        out / "cost.png",
        "cost units",
    )

    print(f"{'pattern':<20}{'acc':>7}{'95% CI':>17}{'F1':>7}{'cost':>7}{'leak':>7}{'calls':>7}")
    for n in names:
        m = table[n]
        ci = f"[{m['accuracy_ci95'][0]:.3f},{m['accuracy_ci95'][1]:.3f}]"
        print(
            f"{n:<20}{m['accuracy']:>7.3f}{ci:>17}{m['macro_f1']:>7.3f}"
            f"{m['cost_per_claim']:>7.3f}{m['payout_leakage']:>7.3f}{m['agent_calls']:>7.1f}"
        )
    c = table["observable_ceiling"]
    print(
        f"{'observable_ceiling':<20}{c['accuracy']:>7.3f}{'':>17}{c['macro_f1']:>7.3f}"
        f"{c['cost_per_claim']:>7.3f}{c['payout_leakage']:>7.3f}"
    )


if __name__ == "__main__":
    main()
