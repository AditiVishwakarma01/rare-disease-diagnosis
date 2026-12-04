"""UCT search over disease-belief states.

Simulated responses are sampled from the agent's predictive model and
followed by its Bayesian update. A private candidate-generator copy keeps
search from changing the episode's RNG state.
"""
from __future__ import annotations

import copy
import math
import numpy as np

from interfaces import RESPONSES
from information_gain import top5_mass
from information_gain import greedy_choice


class _Node:
    """One decision node in the belief-state search tree."""

    def __init__(self, belief, asked, depth, actions):
        self.belief = np.asarray(belief, dtype=np.float64).copy()
        self.asked = list(asked)
        self.depth = int(depth)
        self.actions = sorted(set(actions))
        self.untried_actions = list(self.actions)
        self.visits = 0
        self.action_visits = {q: 0 for q in self.actions}
        self.action_value = {q: 0.0 for q in self.actions}
        # Child key is (question, simulated response).
        self.children = {}


class MCTSPolicy:
    """Select questions with UCT.

    ``simulations`` is the search budget; ``depth`` includes the root
    question. ``candidate_k`` controls future candidate-set size, and
    ``exploration`` sets the UCT exploration weight. The generator is copied
    so hypothetical states use a separate random stream.
    """

    def __init__(self, candidate_generator, simulations=150, depth=3,
                 exploration=math.sqrt(2.0), candidate_k=20):
        if simulations < 1:
            raise ValueError("simulations must be at least 1")
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if exploration < 0:
            raise ValueError("exploration must be non-negative")
        if candidate_k < 1:
            raise ValueError("candidate_k must be at least 1")

        self.candidate_generator = candidate_generator
        self.simulations = int(simulations)
        self.depth = int(depth)
        self.exploration = float(exploration)
        self.candidate_k = int(candidate_k)

    def __call__(self, model, belief, candidates, rng, asked):
        root_actions = sorted(set(candidates))
        if not root_actions:
            return None
        if len(root_actions) == 1:
            return root_actions[0]

        # Use a separate stream so search does not advance the caller's RNG.
        if rng is None:
            search_rng = np.random.default_rng()
        else:
            search_seed = int(rng.integers(0, 2**32, dtype=np.uint64))
            search_rng = np.random.default_rng(search_seed)

        local_candgen = self._private_candidate_generator(model, search_rng)
        root = _Node(belief, asked, 0, root_actions)

        for _ in range(self.simulations):
            self._simulate(root, model, local_candgen, search_rng)

        visited = [q for q in root.actions if root.action_visits[q] > 0]
        if not visited:
            return root_actions[0]

        # Choose the best mean reward; break ties by visits and question ID.
        return min(
            visited,
            key=lambda q: (
                -root.action_value[q] / root.action_visits[q],
                -root.action_visits[q],
                q,
            ),
        )

    def _private_candidate_generator(self, model, search_rng):
        """Copy generator state while sharing its immutable KB/model data."""
        if self.candidate_generator is None:
            raise ValueError("MCTSPolicy requires a CandidateGenerator")
        local = copy.copy(self.candidate_generator)
        if hasattr(local, "model"):
            local.model = model
        if hasattr(local, "rng"):
            seed = int(search_rng.integers(0, 2**32, dtype=np.uint64))
            local.rng = np.random.default_rng(seed)
        if hasattr(local, "_depth"):
            local._depth = dict(local._depth)
        return local

    def _get_candidates(self, candgen, belief, asked):
        return list(dict.fromkeys(
            candgen(belief, asked, k=self.candidate_k)
        ))

    @staticmethod
    def _sample_response(model, belief, question, rng):
        """Sample from P(response | belief, question) under the agent model."""
        probabilities = np.asarray(
            [float(belief @ model.obs_prob_all(r, question))
             for r in RESPONSES],
            dtype=np.float64,
        )
        probabilities = np.clip(probabilities, 0.0, None)
        total = float(probabilities.sum())
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError(
                f"Invalid response probabilities for question {question!r}: "
                f"{probabilities}"
            )
        probabilities /= total
        index = int(rng.choice(len(RESPONSES), p=probabilities))
        return RESPONSES[index]

    def _select_uct_action(self, node, rng):
        """Select an untried action first, then maximise the UCT score."""
        if node.untried_actions:
            index = int(rng.integers(len(node.untried_actions)))
            return node.untried_actions.pop(index)

        log_parent = math.log(max(node.visits, 1))
        best_question = None
        best_score = -math.inf
        for question in node.actions:
            count = node.action_visits[question]
            if count == 0:
                return question
            mean_value = node.action_value[question] / count
            exploration_bonus = self.exploration * \
                math.sqrt(log_parent / count)
            score = mean_value + exploration_bonus
            if (score > best_score or
                    (score == best_score and
                     (best_question is None or question < best_question))):
                best_score = score
                best_question = question
        return best_question

    def _simulate(self, node, model, candgen, rng):
        """Run one tree traversal and back-propagate its terminal reward."""
        if node.depth >= self.depth or not node.actions:
            return top5_mass(node.belief)

        node.visits += 1
        question = self._select_uct_action(node, rng)
        response = self._sample_response(model, node.belief, question, rng)
        child_key = (question, response)

        child = node.children.get(child_key)
        if child is None:
            next_belief = model.belief_update(node.belief, question, response)
            next_asked = node.asked + [(question, response)]
            next_actions = []
            if node.depth + 1 < self.depth:
                next_actions = self._get_candidates(
                    candgen, next_belief, next_asked)
            child = _Node(next_belief, next_asked,
                          node.depth + 1, next_actions)
            node.children[child_key] = child
            reward = self._rollout(child, model, candgen, rng)
        else:
            reward = self._simulate(child, model, candgen, rng)

        node.action_visits[question] += 1
        node.action_value[question] += reward
        return reward

    def _rollout(self, node, model, candgen, rng):
        """Complete an unexpanded path with greedy-IG questions."""
        belief = node.belief.copy()
        asked = list(node.asked)
        depth = node.depth
        actions = list(node.actions)

        while depth < self.depth and actions:
            question = greedy_choice(model, belief, actions)
            if question is None:
                break
            response = self._sample_response(model, belief, question, rng)
            belief = model.belief_update(belief, question, response)
            asked.append((question, response))
            depth += 1
            if depth < self.depth:
                actions = self._get_candidates(candgen, belief, asked)

        return top5_mass(belief)
