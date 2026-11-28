<div align="center">

# Multi-Agent Decision Engine

**Which multi-agent pattern actually improves decisions? A controlled benchmark on claims adjudication.**

[![CI](https://github.com/junaedcse/multi-agent-decision-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/junaedcse/multi-agent-decision-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Send%20fan--out-1C3C3C?logo=langchain&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-structured%20output-1C3C3C)
![Coverage](https://img.shields.io/badge/coverage-97%25-22C55E)
![mypy](https://img.shields.io/badge/mypy-strict-2A6DB2)
![License](https://img.shields.io/badge/license-MIT-64748B)

</div>

---

> [!IMPORTANT]
> **What this achieves.** Five orchestration patterns share the *same* analyst agents and are scored on 2,000 health-insurance claims. A **supervisor** that fans out to specialists in parallel, enforces hard policy rules first and pools independent fraud evidence lifts decision accuracy from **0.667 to 0.939** (95% CIs do not overlap). That is within **1.3 points of the best any agent could achieve** with the information available, using **3 agent calls per claim**. Debate gets close (0.927) but needs 8 calls, and naive majority voting *increases* business cost.

## Headline results

| Pattern | Accuracy (95% CI) | Macro-F1 | Business cost / claim ↓ | Payout leakage ↓ | Agent calls |
|---|:---:|:---:|:---:|:---:|:---:|
| Single generalist agent | 0.667 (0.646–0.689) | 0.425 | 0.796 | 0.307 | 1.0 |
| Majority vote (4 agents) | 0.783 (0.764–0.801) | 0.482 | 0.927 | 0.529 | 4.0 |
| Critic → revise loop | 0.738 (0.719–0.758) | 0.690 | 0.468 | **0.126** | 3.2 |
| Debate (2 rounds, 4 agents) | 0.927 (0.916–0.939) | 0.864 | **0.272** | 0.198 | 8.0 |
| **Supervisor + `Send` fan-out** | **0.939 (0.928–0.949)** | **0.874** | 0.283 | 0.222 | **3.0** |
| *Observable-information ceiling* | *0.952* | *0.893* | *0.277* | *0.227* | — |

<p align="center"><img src="results/quality.png" width="90%" alt="Decision quality"/></p>
<p align="center"><img src="results/cost.png" width="62%" alt="Business cost"/></p>

### What the numbers say

| Finding | Evidence |
|---|---|
| **Orchestration matters more than agent count.** Four agents voting do *worse* on cost than one agent | Vote raises leakage from 0.31 → 0.53: specialists that see no fraud signal outvote the one that does |
| **Rule precedence + evidence pooling is the winning combination** | Supervisor reaches 98.6% of the ceiling's accuracy at a third of debate's calls |
| **No pattern dominates every metric.** The best pattern depends on the cost of each error | Critic-revise has the lowest leakage (0.126) because it only ever escalates severity; debate has the lowest cost |
| **The remaining gap is information, not orchestration** | Ceiling = 0.952: one fraud signal (claim velocity) is invisible to every agent, plus 3% reviewer disagreement |

## The task

Claims are adjudicated as **approve / investigate / deny** by a hidden policy:

1. Lapsed policy → **deny**; amount over coverage → **investigate** (hard rules)
2. Otherwise a latent fraud probability from signals that live in **different systems**:

| Analyst agent | Sees | Real-world counterpart |
|---|---|---|
| `policy` | policy status, amount, coverage limit | Policy administration system |
| `network` | provider risk *(noisy)*, region index, prior claims, tenure | Provider-network analytics |
| `documents` | document consistency *(noisy)*, diagnosis/procedure mismatch | Forensics & medical coding |
| `generalist` | **everything**, but weighs it with an equal-weight checklist | A single prompt asked to weigh many signals |

No agent sees `claim_velocity`, which drives part of the true fraud risk. That gap is what sets the 0.952 ceiling.

## Architecture

```mermaid
flowchart LR
    C([Claim]):::input --> S{{Supervisor}}:::sup
    S -- "Send()" --> P[policy<br/>analyst]:::agent
    S -- "Send()" --> N[network<br/>analyst]:::agent
    S -- "Send()" --> D[documents<br/>analyst]:::agent
    P & N & D --> A{Aggregate}:::agg
    A -- "hard rule fired" --> R1([deny / investigate<br/>with rule citation]):::out
    A -- "otherwise" --> L["Pool fraud log-odds<br/>(independent evidence)"]:::agg
    L --> R2([approve / investigate / deny<br/>with pooled p(fraud)]):::out

    classDef input fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef sup fill:#FEF3C7,stroke:#D97706,color:#78350F
    classDef agent fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef agg fill:#FCE7F3,stroke:#DB2777,color:#831843
    classDef out fill:#DCFCE7,stroke:#16A34A,color:#14532D
```

| Pattern | LangGraph construct |
|---|---|
| Supervisor | `add_conditional_edges(..., lambda s: [Send(n, task) ...])`: parallel map, `operator.add` reducer on `opinions` |
| Debate | Same fan-out, then a `deliberate` node running DeGroot belief averaging for *N* rounds |
| Critic → revise | `propose → critic → (propose \| END)` conditional loop with a revision budget |
| Majority vote | Fan-out → plurality tally (ties → investigate) |

## Quickstart

```bash
git clone https://github.com/junaedcse/multi-agent-decision-engine.git
cd multi-agent-decision-engine
python -m venv .venv && source .venv/bin/activate
make install
make all                    # lint → mypy --strict → tests → 2,000-claim benchmark
```

```python
from decisionengine.cases import generate
from decisionengine.patterns import decide

claim = generate(1)[0]
state = decide("supervisor", claim)
state["decision"], state["rationale"]
# (<Decision.DENY: 'deny'>, 'policy rule: policy lapsed')
```

**Swap in LLM analysts (LangChain structured output)**

```python
from langchain_openai import ChatOpenAI
from decisionengine.agents import LLMAnalyst, PolicyAnalyst
from decisionengine.patterns import supervisor

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
team = {
    "policy": PolicyAnalyst(),  # keep deterministic rules deterministic
    "network": LLMAnalyst(
        "network",
        "provider-network fraud",
        ("provider_risk", "region_fraud_index", "prior_claims"),
        llm,
    ),
    "documents": LLMAnalyst(
        "documents", "document forensics", ("doc_consistency", "code_mismatch"), llm
    ),
}
graph = supervisor(team)
```

## Evaluation methodology

* **2,000 claims**, seeded ([`cases.py`](src/decisionengine/cases.py)): 81% approve, 12% investigate, 7% deny. The skew is realistic, which is why macro-F1 is reported next to accuracy.
* **Business cost matrix** ([`metrics.py`](src/decisionengine/metrics.py)): paying a claim that should be denied = 10, wrongly denying = 8, missing an investigation = 6, unnecessary investigation = 1.
* **Payout leakage:** the share of should-not-pay claims that were approved.
* **Bootstrap 95% CIs**, 1,000 resamples.
* **Observable ceiling:** the noise-free policy applied to every *observable* field. No agent design can beat it on average.
* **Sample decision traces** for every pattern: [`results/sample_traces.json`](results/sample_traces.json).

## Design decisions

| Decision | Why |
|---|---|
| Same agents across patterns | Isolates the effect of orchestration; otherwise you are benchmarking prompts |
| Specialists report **calibrated log-odds**, not just labels | Labels throw away evidence strength; log-odds from independent sources add up (naive-Bayes pooling) |
| Deterministic policy agent even in LLM mode | Hard business rules should never depend on sampling temperature |
| Report cost and leakage, not only accuracy | On imbalanced decisions, accuracy alone rewards approving everything |
| Ceiling reported next to results | Shows where further gains must come from: **new data**, not more agents |

## Project layout

```text
src/decisionengine/
├── cases.py      # claim generator + hidden adjudication policy
├── agents.py     # policy / network / documents / generalist + LLMAnalyst
├── patterns.py   # five LangGraph orchestration patterns
└── metrics.py    # accuracy, macro-F1, cost matrix, leakage, confusion
harness/run.py    # benchmark, bootstrap CIs, ceiling, charts, traces
```

## Quality gates

```text
ruff ✔   mypy --strict ✔   pytest ✔ 17 passed (97% coverage)   benchmark ✔ runs in CI
```

## Limitations & next steps

- [ ] Live-LLM run of the same benchmark (quantify prompt sensitivity and cost per decision)
- [ ] Learned aggregation (stacking) vs. fixed log-odds pooling
- [ ] Dynamic routing: call the expensive specialist only when the cheap ones disagree
- [ ] Fairness slice analysis by region (see the governance kit repo)

## License

MIT © Md Junaedur Rahman
