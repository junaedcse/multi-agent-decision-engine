from dataclasses import replace

from decisionengine.cases import Decision, generate, ground_truth


def test_generation_is_deterministic_and_plausible() -> None:
    a, b = generate(200, seed=3), generate(200, seed=3)
    assert a == b
    assert all(0 <= c.doc_consistency <= 1 and c.amount > 0 for c in a)


def test_hard_rules_take_precedence() -> None:
    c = replace(generate(1)[0], policy_active=False, label_noise=False)
    assert ground_truth(c) is Decision.DENY
    c = replace(c, policy_active=True, amount=c.coverage_limit * 1.5)
    assert ground_truth(c) is Decision.INVESTIGATE


def test_label_noise_moves_one_step() -> None:
    base = replace(generate(1)[0], policy_active=False, label_noise=False)
    assert ground_truth(replace(base, label_noise=True)) is Decision.INVESTIGATE
