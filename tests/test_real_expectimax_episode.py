"""One real-HPO episode using the project's exact depth-2 expectimax policy.

This is an integration smoke test, not a benchmark. It uses one development
 disease only, never samples or scores the held-out test split.
"""
from __future__ import annotations

import numpy as np

from data_loader import load_or_build_kb, splits
from patient_simulator import PatientSimulator
from bayesian_model import BayesianBeliefModel
from candidates import CandidateGenerator
from policies import make_policies
from evaluation import episode_rngs, run_episode


def main() -> None:
    kb = load_or_build_kb()
    dev_idx, test_idx = splits(kb)
    if np.intersect1d(dev_idx, test_idx).size:
        raise RuntimeError("Development and test splits overlap")
    if len(dev_idx) == 0:
        raise RuntimeError("Development split is empty")

    # Preliminary parameters selected using development-only fitting.
    model = BayesianBeliefModel(kb, beta=0.01, eps=0.05, u=0.30)
    simulator = PatientSimulator(
        kb, lam=0.15, eps=0.05, u=0.20,
        n_seeds=3, seed=20261122,
    )
    candidate_generator = CandidateGenerator(kb, model, seed=20261204)
    policies = make_policies(candidate_generator)
    policy = policies["expectimax"]

    case_rng = np.random.default_rng(20261205)
    case = simulator.case(int(dev_idx[0]), rng=case_rng)
    answer_rng, policy_rng, cand_rng = episode_rngs(20261206, 0)
    candidate_generator.rng = cand_rng

    final_belief, rank_trace, asked = run_episode(
        case=case,
        model=model,
        policy=policy,
        candgen=candidate_generator,
        sim=simulator,
        budget=1,
        answer_rng=answer_rng,
        policy_rng=policy_rng,
        k=20,
    )

    if len(asked) != 1:
        raise AssertionError(f"Expected one question, got {len(asked)}")
    if len(rank_trace) != 2:
        raise AssertionError(f"Expected seed and post-question ranks, got {rank_trace}")
    if not np.isclose(float(np.sum(final_belief)), 1.0, atol=1e-8):
        raise AssertionError("Final posterior is not normalized")
    if not policy.last_values:
        raise AssertionError("Expectimax did not record root action values")

    question, response = asked[0]
    print("REAL HPO EXPECTIMAX EPISODE PASSED")
    print("Development disease:", case.disease_id)
    print("Initial seeds:", case.seeds)
    print("Selected question:", question)
    print("Simulated response:", response)
    print("Root candidate values evaluated:", len(policy.last_values))
    print("Initial rank:", rank_trace[0])
    print("Final rank:", rank_trace[-1])
    print("Final posterior sum:", float(final_belief.sum()))
    print("Held-out test split was not sampled or scored.")


if __name__ == "__main__":
    main()
