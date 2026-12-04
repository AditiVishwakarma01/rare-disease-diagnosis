"""Vectorized candidate generator for MCTS profiling experiments.

This is a sidecar implementation: it does not modify the team's original
src/candidates.py. The candidate-selection rules, quotas, exclusions, tie
ordering, and RNG use mirror CandidateGenerator; only the computation of the
balanced-question split scores is batched in bounded-size matrix-vector
multiplications.
"""
from __future__ import annotations

import numpy as np

from candidates import CandidateGenerator


class FastCandidateGenerator(CandidateGenerator):
    """CandidateGenerator with batched expected-present score computation.

    ``score_batch_size`` bounds temporary memory. The default 128 rows uses
    about 6.5 MB for 6,335 diseases with float64 scores.
    """

    def __init__(self, *args, score_batch_size: int = 128, **kwargs):
        super().__init__(*args, **kwargs)
        if score_batch_size < 1:
            raise ValueError("score_batch_size must be >= 1")
        self.score_batch_size = int(score_batch_size)

    def _balanced_split_scores(self, belief: np.ndarray, pool: list[str]) -> np.ndarray:
        scores = np.empty(len(pool), dtype=np.float64)
        b = np.asarray(belief, dtype=np.float64)
        for start in range(0, len(pool), self.score_batch_size):
            end = min(start + self.score_batch_size, len(pool))
            terms = pool[start:end]
            matrix = np.stack([self.model.m(q) for q in terms], axis=0)
            scores[start:end] = np.abs(matrix @ b - 0.5)
        return scores

    def __call__(self, b, asked, k: int = 20) -> list[str]:
        pool = self._pool(b, self._excluded(asked))
        if not pool:
            return []

        # Same score as the original generator, evaluated in batches.
        split = self._balanced_split_scores(b, pool)
        depth = np.array([self.depth(q) for q in pool])
        chosen: list[str] = []

        for q in [pool[i] for i in np.argsort(split)]:
            if len(chosen) >= self.n_bal:
                break
            self._add(chosen, q)

        target = self.n_bal + self.n_spec
        for q in [pool[i] for i in np.argsort(-depth)]:
            if len(chosen) >= target:
                break
            self._add(chosen, q)

        target += self.n_gen
        for q in [pool[i] for i in np.argsort(depth)]:
            if len(chosen) >= target:
                break
            self._add(chosen, q)

        target += self.n_rand
        for q in [pool[i] for i in self.rng.permutation(len(pool))]:
            if len(chosen) >= target:
                break
            self._add(chosen, q)

        for q in [pool[i] for i in np.argsort(split)]:
            if len(chosen) >= min(k, len(pool)):
                break
            self._add(chosen, q)

        return chosen
