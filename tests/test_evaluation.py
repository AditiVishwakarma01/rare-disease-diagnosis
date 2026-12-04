"""Unit tests for the episode and experiment evaluation helpers.

These tests use small deterministic doubles; they do not load the HPO files
or run a large experiment. Run from the repository root with:

    PYTHONPATH=src python3 tests/test_evaluation.py
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from evaluation import episode_rngs, run_episode, run_experiment


class ToyBeliefModel:
    """Minimal normalized belief model with three diseases."""

    beta = 0.01
    eps = 0.05
    u = 0.20

    def prior(self) -> np.ndarray:
        return np.asarray([0.60, 0.30, 0.10], dtype=np.float64)

    def belief_update(self, belief, question, response):
        belief = np.asarray(belief, dtype=np.float64)
        if response == "unknown":
            return belief.copy()
        likelihoods = {
            ("q0", "present"): np.asarray([0.8, 0.5, 0.2]),
            ("q0", "absent"): np.asarray([0.2, 0.5, 0.8]),
            ("q1", "present"): np.asarray([0.3, 0.8, 0.6]),
            ("q1", "absent"): np.asarray([0.7, 0.2, 0.4]),
            ("q2", "present"): np.asarray([0.6, 0.3, 0.9]),
            ("q2", "absent"): np.asarray([0.4, 0.7, 0.1]),
            ("seed", "present"): np.asarray([0.9, 0.6, 0.2]),
        }
        likelihood = likelihoods[(question, response)]
        updated = belief * likelihood
        total = float(updated.sum())
        if total <= 0 or not np.isfinite(total):
            raise AssertionError("Toy model produced an invalid posterior")
        return updated / total


class ToyCandidateGenerator:
    """Randomly orders a shared pool, respecting already-known terms."""

    def __init__(self):
        self.rng = np.random.default_rng(123)
        self.calls = []

    def __call__(self, belief, asked, k=20):
        excluded = {question for question, _ in asked}
        eligible = [q for q in ("q0", "q1", "q2") if q not in excluded]
        if eligible:
            order = self.rng.permutation(len(eligible))
            result = [eligible[int(i)] for i in order[:k]]
        else:
            result = []
        self.calls.append((tuple(asked), tuple(result), int(k)))
        return result


class ToyCase:
    d = 0
    disease_id = "TOY:DISEASE"
    seeds = ["seed"]


class ToySimulator:
    lam = 0.15
    eps = 0.05
    u = 0.20
    n_seeds = 1

    def answer(self, case, question, rng=None):
        # Consume the supplied stream so reproducibility tests cover it.
        if rng is not None:
            rng.random()
        return {"q0": "present", "q1": "absent", "q2": "unknown"}[question]


def first_available_policy(model, belief, candidates, rng, asked):
    """Small policy double that records exactly what evaluation passes in."""
    if not candidates:
        return None
    return candidates[0]


def make_recording_policy(log):
    def policy(model, belief, candidates, rng, asked):
        log.append((tuple(candidates), tuple(asked)))
        return candidates[0] if candidates else None
    return policy


class EvaluationHarnessTests(unittest.TestCase):
    def setUp(self):
        self.model = ToyBeliefModel()
        self.case = ToyCase()
        self.sim = ToySimulator()

    def test_episode_passes_shared_candidates_and_seed_context_to_policy(self):
        candgen = ToyCandidateGenerator()
        seen = []

        def policy(model, belief, candidates, rng, asked):
            seen.append((tuple(candidates), tuple(asked)))
            return candidates[0] if candidates else None

        _, trace, asked = run_episode(
            case=self.case,
            model=self.model,
            policy=policy,
            candgen=candgen,
            sim=self.sim,
            budget=2,
            answer_rng=np.random.default_rng(10),
            policy_rng=np.random.default_rng(20),
            k=3,
        )

        self.assertEqual(len(trace), 3)  # budget + initial seed rank
        self.assertLessEqual(len(asked), 2)
        self.assertEqual(seen[0][0], candgen.calls[0][1])
        self.assertIn(("seed", "present"), seen[0][1])
        if len(seen) > 1:
            self.assertIn(asked[0], seen[1][1])
            self.assertNotIn(asked[0][0], seen[1][0])

    def test_episode_early_stop_pads_trace_and_does_not_invent_questions(self):
        candgen = ToyCandidateGenerator()

        def stop_policy(model, belief, candidates, rng, asked):
            return None

        final_belief, trace, asked = run_episode(
            case=self.case,
            model=self.model,
            policy=stop_policy,
            candgen=candgen,
            sim=self.sim,
            budget=4,
            answer_rng=np.random.default_rng(1),
            policy_rng=np.random.default_rng(2),
            k=3,
        )

        self.assertEqual(asked, [])
        self.assertEqual(len(trace), 5)
        self.assertTrue(all(rank == trace[0] for rank in trace))
        expected = self.model.belief_update(
            self.model.prior(), "seed", "present")
        np.testing.assert_allclose(final_belief, expected)

    def test_episode_respects_question_budget_and_trace_length(self):
        candgen = ToyCandidateGenerator()
        _, trace, asked = run_episode(
            case=self.case,
            model=self.model,
            policy=first_available_policy,
            candgen=candgen,
            sim=self.sim,
            budget=2,
            answer_rng=np.random.default_rng(3),
            policy_rng=np.random.default_rng(4),
            k=3,
        )
        self.assertEqual(len(asked), 2)
        self.assertEqual(len(trace), 3)
        self.assertEqual(len({q for q, _ in asked}), len(asked))

    def test_episode_rngs_are_repeatable_and_independent(self):
        answer_a, policy_a, candidate_a = episode_rngs(20261204, 7)
        answer_b, policy_b, candidate_b = episode_rngs(20261204, 7)

        np.testing.assert_array_equal(answer_a.integers(0, 2**31, size=8),
                                      answer_b.integers(0, 2**31, size=8))
        np.testing.assert_array_equal(policy_a.integers(0, 2**31, size=8),
                                      policy_b.integers(0, 2**31, size=8))
        np.testing.assert_array_equal(candidate_a.integers(0, 2**31, size=8),
                                      candidate_b.integers(0, 2**31, size=8))

        # Consuming the answer stream must not advance the policy stream.
        answer_c, policy_c, _ = episode_rngs(20261204, 7)
        _, policy_fresh, _ = episode_rngs(20261204, 7)
        answer_c.random(100)
        np.testing.assert_array_equal(
            policy_c.random(8), policy_fresh.random(8))

    def test_run_experiment_reuses_same_step_zero_candidate_set_across_policies(self):
        candgen = ToyCandidateGenerator()
        alpha_log, beta_log = [], []
        policies = {
            "alpha": make_recording_policy(alpha_log),
            "beta": make_recording_policy(beta_log),
        }

        results = run_experiment(
            policies=policies,
            cases=[self.case],
            model=self.model,
            candgen=candgen,
            sim=self.sim,
            budget=1,
            run_seeds=[101],
            out_path=None,
            k=3,
            config={"test_name": "shared-candidate-set"},
            verbose=False,
        )

        self.assertEqual(len(candgen.calls), 2)
        self.assertEqual(alpha_log[0][0], beta_log[0][0])
        self.assertEqual(candgen.calls[0][1], candgen.calls[1][1])
        self.assertEqual(len(results["episodes"]), 2)
        self.assertEqual({r["policy"]
                         for r in results["episodes"]}, {"alpha", "beta"})

    def test_run_experiment_serializes_json_and_episode_records(self):
        candgen = ToyCandidateGenerator()
        policies = {"first": first_available_policy}

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "nested" / "evaluation.json"
            results = run_experiment(
                policies=policies,
                cases=[self.case],
                model=self.model,
                candgen=candgen,
                sim=self.sim,
                budget=2,
                run_seeds=[11, 12],
                out_path=output_path,
                k=3,
                config={"experiment": "evaluation-regression"},
                verbose=False,
            )

            self.assertTrue(output_path.exists())
            loaded = json.loads(output_path.read_text())

        self.assertEqual(loaded["config"]["budget"], 2)
        self.assertEqual(loaded["config"]["run_seeds"], [11, 12])
        self.assertEqual(loaded["config"]["experiment"],
                         "evaluation-regression")
        self.assertEqual(len(loaded["episodes"]), 2)
        for record in loaded["episodes"]:
            self.assertEqual(record["n_questions"], 2)
            self.assertEqual(len(record["rank_trace"]), 3)
            self.assertEqual(len(record["asked"]), 2)
            self.assertIn("final_rank", record)
        self.assertIn("first", results["summary"])
        self.assertIn("seed_only_recall@10", results["summary"]["first"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
