"""Placeholder belief model so the simulator and policies can be built
before the real model lands. Binary presence, no frequencies, no ontology.
Replaced by bayesian_model.BayesianBeliefModel."""
import numpy as np
from interfaces import Belief, Response


class ReferenceModel:
    def __init__(self, annotations: dict[str, set[str]], disease_order: list[str]):
        self.ann = annotations          # disease_id -> set of HPO term ids
        self.order = disease_order
        self.N = len(disease_order)
        self.eps = 0.1
        self.u = 0.2

    def prior(self) -> Belief:
        return np.full(self.N, 1.0 / self.N)

    def obs_prob_all(self, r: Response, q: str) -> np.ndarray:
        m = np.fromiter((q in self.ann[d] for d in self.order),
                        dtype=np.float64, count=self.N)
        p_present = (1 - self.u) * (m * (1 - self.eps) + (1 - m) * self.eps)
        if r == "present":
            return p_present
        if r == "absent":
            return (1 - self.u) - p_present
        return np.full(self.N, self.u)

    def obs_prob(self, r: Response, d: int, q: str) -> float:
        return float(self.obs_prob_all(r, q)[d])

    def belief_update(self, b: Belief, q: str, r: Response) -> Belief:
        if r == "unknown":
            return b
        nb = b * self.obs_prob_all(r, q)
        s = nb.sum()
        return nb / s if s > 0 else self.prior()
