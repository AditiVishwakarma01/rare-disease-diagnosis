"""Entropy, expected information gain, and the greedy policy.

IG(q) = H(b) - E_r[ H(b') ]

The expectation runs over the three responses, each weighted by its marginal
probability under the current belief. "unknown" leaves the belief unchanged,
so its term contributes u * H(b), which cancels part of H(b). Net effect: IG
is scaled by roughly (1 - u). Kept explicit rather than optimised away,
because E3 varies u and the cancellation would hide that.
"""
import numpy as np
from interfaces import Belief, RESPONSES


def entropy(b: Belief) -> float:
    p = b[b > 0]
    return float(-(p * np.log2(p)).sum()) + 0.0


def info_gain(model, b: Belief, q: str) -> float:
    h0 = entropy(b)
    exp_h = 0.0
    for r in RESPONSES:
        o = model.obs_prob_all(r, q)
        pr = float(b @ o)
        if pr <= 0:
            continue
        exp_h += pr * entropy((b * o) / pr)
    return h0 - exp_h


def info_gain_batch(model, b: Belief, qs) -> np.ndarray:
    return np.array([info_gain(model, b, q) for q in qs])


def greedy_choice(model, b: Belief, qs) -> str:
    """Argmax expected information gain over the given candidate set.
    Ties broken by term id so runs are reproducible."""
    best, best_v = None, -np.inf
    for q in qs:
        v = info_gain(model, b, q)
        if v > best_v or (v == best_v and best is not None and q < best):
            best, best_v = q, v
    return best


def top5_mass(b: Belief) -> float:
    """Posterior mass on the five most probable diseases. This is the MCTS
    value function, exposed here so a greedy arm can be scored by the same
    objective. Without that arm, E4 cannot separate "lookahead helps" from
    "optimising the evaluation metric helps"."""
    k = min(5, b.size)
    return float(np.partition(b, -k)[-k:].sum())


def greedy_choice_top5(model, b: Belief, qs) -> str:
    """Greedy arm maximising expected top-5 mass instead of entropy
    reduction. Confound control for E4."""
    best, best_v = None, -np.inf
    for q in qs:
        v = 0.0
        for r in RESPONSES:
            o = model.obs_prob_all(r, q)
            pr = float(b @ o)
            if pr <= 0:
                continue
            v += pr * top5_mass((b * o) / pr)
        if v > best_v or (v == best_v and best is not None and q < best):
            best, best_v = q, v
    return best
