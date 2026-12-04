"""Small exploratory MCTS-vs-baseline pilot on DEVELOPMENT diseases only.

This is a pipeline/runtime check, not the project's final held-out result.
"""
from pathlib import Path
import numpy as np

from data_loader import load_or_build_kb, splits
from patient_simulator import PatientSimulator
from bayesian_model import BayesianBeliefModel
from candidates import CandidateGenerator
from policies import make_policies
from mcts import MCTSPolicy
from evaluation import run_experiment


def main() -> None:
    kb = load_or_build_kb()
    dev_idx, test_idx = splits(kb)
    print(f"Knowledge base: {kb.N} diseases; development={len(dev_idx)}; test={len(test_idx)}")

    # Keep all pilot cases in development. Do not inspect/tune against test cases.
    simulator = PatientSimulator(
        kb, lam=0.15, eps=0.05, u=0.20, n_seeds=3, seed=20261122
    )
    cases = simulator.sample(
        dev_idx, n=30, rng=np.random.default_rng(20261204)
    )

    # Provisional parameters for a pipeline pilot only. Official evaluation
    # must use parameters selected by fit.grid_search on development cases.
    model = BayesianBeliefModel(kb, beta=0.01, eps=0.05, u=0.20)
    candgen = CandidateGenerator(kb, model)

    available = make_policies(candgen)
    policies = {
        "random": available["random"],
        "greedy_ig": available["greedy_ig"],
        "mcts": MCTSPolicy(
            candgen, simulations=30, depth=2, candidate_k=20
        ),
    }

    results = run_experiment(
        policies=policies,
        cases=cases,
        model=model,
        candgen=candgen,
        sim=simulator,
        budget=5,
        run_seeds=[20261204],
        out_path="results/mcts_dev_pilot.json",
        k=20,
        config={
            "split": "development",
            "purpose": "exploratory pipeline pilot; not final held-out evaluation",
            "mcts_simulations": 30,
            "mcts_depth": 2,
            "n_cases": 30,
        },
        verbose=True,
    )

    print("\nDEVELOPMENT PILOT SUMMARY (exploratory only)")
    for name, summary in results["summary"].items():
        print(
            f"{name:10s} "
            f"R@1={summary['recall@1']:.3f} "
            f"R@5={summary['recall@5']:.3f} "
            f"R@10={summary['recall@10']:.3f} "
            f"MRR={summary['mrr']:.3f} "
            f"median_rank={summary['median_rank']:.1f}"
        )
    print("\nSaved detailed episodes to results/mcts_dev_pilot.json")
    print("Reminder: these are development pilot numbers, not final test results.")


if __name__ == "__main__":
    main()
