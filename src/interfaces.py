"""Frozen contract between the belief model and the planner.
Agreed Nov 22. Changes require both of us.

Design note: single-source evaluation. The disease set is the OMIM-prefixed
rows of phenotype.hpoa. Dev and test splits are over DISEASES, not over an
OMIM/Orphanet overlap set. Simulator noise is deliberately unlike the agent's
assumed noise.
"""
from typing import Literal, Protocol
import numpy as np

Response = Literal["present", "absent", "unknown"]
RESPONSES: tuple[Response, ...] = ("present", "absent", "unknown")

# Belief: float64, shape (N,), sums to 1.
# Index i corresponds to DISEASE_ORDER[i] from data_loader.
Belief = np.ndarray
Asked = list[tuple[str, Response]]   # [("HP:0001250", "present"), ...]


class BeliefModel(Protocol):
    def prior(self) -> Belief:
        """Uniform over the N diseases."""
        ...

    def obs_prob_all(self, r: Response, q: str) -> np.ndarray:
        """P(r | d, q) for every disease at once. Shape (N,).
        Vectorised on purpose: the planner calls this thousands of times."""
        ...

    def obs_prob(self, r: Response, d: int, q: str) -> float:
        """Scalar version. For tests and readability, not for inner loops."""
        ...

    def belief_update(self, b: Belief, q: str, r: Response) -> Belief:
        """Exact update, normalised. 'unknown' returns b unchanged."""
        ...


def info_gain(model: BeliefModel, b: Belief, q: str) -> float:
    """H(b) - E_r[H(b')]."""
    ...


def candidates(model: BeliefModel, b: Belief, asked: Asked, k: int = 20) -> list[str]:
    """Policy-neutral candidate terms. Must NOT rank by information gain:
    every policy draws from the same set, including random and static.
    Excludes terms implied by earlier answers, and never returns both an
    ancestor and its descendant."""
    ...
