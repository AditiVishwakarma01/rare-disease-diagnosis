"""Ranking baselines. These are MODELS, not policies: they rank diseases from
evidence, and any policy can drive them.

FlatNaiveBayes is the E2 comparison. It must receive the same prior, the same
candidate set and the same tuned parameters as the ontology-aware model,
otherwise E2 measures tuning effort rather than ontology awareness.
"""
import numpy as np
from interfaces import Belief, Response


class FlatNaiveBayes:
    """No hierarchy. A question about q tests annotation of q ALONE: no
    subtree aggregation, no true-path rule. This is the ablation that
    isolates what ontology awareness buys."""

    def __init__(self, kb, p_hit=0.9, p_fa=0.05, u=0.2):
        self.kb = kb
        self.N = kb.N
        self.p_hit = p_hit     # P(present | disease annotated with q)
        self.p_fa = p_fa       # P(present | not annotated)
        self.u = u
        self._cache = {}

    def set_params(self, p_hit=None, p_fa=None, u=None):
        if p_hit is not None: self.p_hit = p_hit
        if p_fa is not None: self.p_fa = p_fa
        if u is not None: self.u = u
        self._cache.clear()

    def prior(self) -> Belief:
        return np.full(self.N, 1.0 / self.N)

    def _annotated(self, q: str) -> np.ndarray:
        hit = self._cache.get(q)
        if hit is None:
            j = self.kb.term_idx.get(q)
            v = np.zeros(self.N)
            if j is not None:
                col = self.kb.L[:, [j]].toarray().ravel()
                v = (col != 0).astype(np.float64)   # nonzero log(1-f) means annotated
            self._cache[q] = v
            hit = v
        return hit

    def m(self, q: str) -> np.ndarray:
        """Present-probability per disease before non-assessment, the flat
        analogue of BayesianBeliefModel.m. CandidateGenerator uses it for the
        balanced quota, so both models go through the same candidate procedure."""
        a = self._annotated(q)
        return a * self.p_hit + (1.0 - a) * self.p_fa

    def obs_prob_all(self, r: Response, q: str) -> np.ndarray:
        if r == "unknown":
            return np.full(self.N, self.u)
        a = self._annotated(q)
        p_present = (1.0 - self.u) * (a * self.p_hit + (1.0 - a) * self.p_fa)
        return p_present if r == "present" else (1.0 - self.u) - p_present

    def obs_prob(self, r: Response, d: int, q: str) -> float:
        return float(self.obs_prob_all(r, q)[d])

    def belief_update(self, b: Belief, q: str, r: Response) -> Belief:
        if r == "unknown":
            return b
        nb = b * self.obs_prob_all(r, q)
        s = nb.sum()
        return nb / s if s > 0 else self.prior()

    def log_likelihood(self, b: Belief, q: str, r: Response) -> float:
        return float(np.log(max(float(b @ self.obs_prob_all(r, q)), 1e-300)))


def seed_only(model, seeds) -> Belief:
    """Rank from the seed phenotypes alone, no follow-up questions.
    The floor every adaptive policy must beat."""
    b = model.prior()
    for s in seeds:
        b = model.belief_update(b, s, "present")
    return b


def jaccard_rank(kb, observed) -> Belief:
    """Set-similarity ranking, no probability model at all. Returns a
    normalised score vector so it slots into the same metrics code."""
    obs = set(observed)
    if not obs:
        return np.full(kb.N, 1.0 / kb.N)
    sc = np.empty(kb.N)
    for i, d in enumerate(kb.disease_order):
        a = kb.ann[d]
        inter = len(obs & a)
        sc[i] = inter / len(obs | a) if inter else 0.0
    t = sc.sum()
    return sc / t if t > 0 else np.full(kb.N, 1.0 / kb.N)
