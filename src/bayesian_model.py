"""Ontology-aware Bayesian belief model.

For disease d and question q, the probability that the true answer is
"present" is a noisy-OR over the annotated terms of d inside sub(q),
with a leak beta for unannotated causes:

    m_d(q) = 1 - (1 - beta) * prod_{p in A(d) cap sub(q)} (1 - f_d(p))
           = 1 - (1 - beta) * exp( sum log(1 - f_d(p)) )      <- one sparse op

The reported answer adds assumed noise eps and non-assessment rate u:

    O(present | d, q) = (1 - u) * [ m(1 - eps) + (1 - m) eps ]
    O(absent  | d, q) = (1 - u) - O(present | d, q)
    O(unknown | d, q) = u

Update is exact: b'(d) is proportional to b(d) O(r | d, q). "unknown" leaves b
unchanged, because u is constant across diseases.
"""
import numpy as np
from interfaces import Belief, Response


class BayesianBeliefModel:
    def __init__(self, kb, beta=0.01, eps=0.05, u=0.2):
        self.kb = kb
        self.N = kb.N
        self.beta = beta
        self.eps = eps
        self.u = u
        self._m_cache = {}

    def set_params(self, beta=None, eps=None, u=None):
        if beta is not None: self.beta = beta
        if eps is not None: self.eps = eps
        if u is not None: self.u = u
        self._m_cache.clear()

    def prior(self) -> Belief:
        return np.full(self.N, 1.0 / self.N)

    def m(self, q: str) -> np.ndarray:
        """Noisy-OR true-present probability per disease. Shape (N,)."""
        key = (q, self.beta)
        hit = self._m_cache.get(key)
        if hit is not None:
            return hit
        s = self.kb.log_sum_over(self.kb.ont.sub(q))
        val = 1.0 - (1.0 - self.beta) * np.exp(s)
        self._m_cache[key] = val
        return val

    def obs_prob_all(self, r: Response, q: str) -> np.ndarray:
        if r == "unknown":
            return np.full(self.N, self.u)
        m = self.m(q)
        p_present = (1.0 - self.u) * (m * (1.0 - self.eps) + (1.0 - m) * self.eps)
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
        """log P(r | b, q), marginalised over diseases. Used for fitting."""
        return float(np.log(max(float(b @ self.obs_prob_all(r, q)), 1e-300)))
