"""Depth-2 expectimax over disease-belief states.

The policy enumerates all three responses to each of two questions and uses
top-five posterior mass as its terminal reward. Future candidate sets come
from a private, seeded generator. The expectation is exact over responses,
conditional on those sets, not over random candidate-set sampling.
"""
from __future__ import annotations

import copy
import numpy as np

from interfaces import RESPONSES
from information_gain import top5_mass


class Depth2ExpectimaxPolicy:
    """Choose a question using exact two-step response lookahead.

    A private copy of the candidate generator is used at future states.
    ``candidate_k`` sets the maximum number of second-step candidates per branch.
    """

    def __init__(self, candidate_generator, candidate_k: int = 20):
        if candidate_generator is None:
            raise ValueError(
                "Depth2ExpectimaxPolicy requires a CandidateGenerator")
        if candidate_k < 1:
            raise ValueError("candidate_k must be at least 1")
        self.candidate_generator = candidate_generator
        self.candidate_k = int(candidate_k)
        self.last_values: dict[str, float] = {}

    @staticmethod
    def _response_probabilities(model, belief: np.ndarray, question: str) -> np.ndarray:
        """Return the predictive probabilities in RESPONSES order."""
        probabilities = np.asarray(
            [float(belief @ model.obs_prob_all(r, question))
             for r in RESPONSES],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(probabilities)):
            raise ValueError(
                f"Non-finite response probabilities for {question!r}: {probabilities}"
            )
        if np.any(probabilities < -1e-12):
            raise ValueError(
                f"Negative response probabilities for {question!r}: {probabilities}"
            )
        probabilities = np.clip(probabilities, 0.0, None)
        total = float(probabilities.sum())
        if total <= 0.0 or not np.isclose(total, 1.0, atol=1e-8, rtol=1e-8):
            raise ValueError(
                f"Response probabilities for {question!r} must sum to 1; "
                f"got {probabilities} (sum={total})"
            )
        return probabilities / total

    def _private_candidate_generator(self, model, rng):
        """Copy the candidate generator and give it a private RNG stream."""
        local = copy.copy(self.candidate_generator)
        if hasattr(local, "model"):
            local.model = model
        if hasattr(local, "rng"):
            seed = int(rng.integers(0, 2**32, dtype=np.uint64))
            local.rng = np.random.default_rng(seed)
        if hasattr(local, "_depth"):
            local._depth = dict(local._depth)
        return local

    def _second_question_value(self, model, belief: np.ndarray, question: str) -> float:
        """Expected terminal top-five mass after the second question."""
        response_probabilities = self._response_probabilities(
            model, belief, question)
        expected_value = 0.0
        for response, probability in zip(RESPONSES, response_probabilities):
            if probability <= 0.0:
                continue
            next_belief = model.belief_update(belief, question, response)
            expected_value += float(probability) * top5_mass(next_belief)
        return float(expected_value)

    def __call__(self, model, belief, candidates, rng, asked):
        root_actions = sorted(set(candidates))
        if not root_actions:
            self.last_values = {}
            return None
        # Use a private stream for candidate generation; responses are enumerated.
        if rng is None:
            search_rng = np.random.default_rng(0)
        else:
            seed = int(rng.integers(0, 2**32, dtype=np.uint64))
            search_rng = np.random.default_rng(seed)
        local_candgen = self._private_candidate_generator(model, search_rng)
        root_belief = np.asarray(belief, dtype=np.float64)

        root_values: dict[str, float] = {}
        for first_question in root_actions:
            first_probabilities = self._response_probabilities(
                model, root_belief, first_question
            )
            expected_value = 0.0

            for first_response, first_probability in zip(RESPONSES, first_probabilities):
                if first_probability <= 0.0:
                    continue
                next_belief = model.belief_update(
                    root_belief, first_question, first_response
                )
                next_asked = list(asked) + [(first_question, first_response)]
                second_candidates = list(dict.fromkeys(
                    local_candgen(next_belief, next_asked, k=self.candidate_k)
                ))

                if not second_candidates:
                    branch_value = top5_mass(next_belief)
                else:
                    branch_value = max(
                        self._second_question_value(
                            model, next_belief, second_question)
                        for second_question in second_candidates
                    )
                expected_value += float(first_probability) * \
                    float(branch_value)

            root_values[first_question] = float(expected_value)

        self.last_values = root_values
        # Break equal-value ties by question ID.
        return min(root_values, key=lambda q: (-root_values[q], q))
