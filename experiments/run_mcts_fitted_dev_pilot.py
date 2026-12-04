"""Development-only MCTS pilot using parameters selected by dev-only fitting.

This is still an exploratory development result, not the held-out test result.
It reads results/fitted_params_dev.json, uses the selected Bayesian parameters,
keeps the simulator's true noise settings fixed, and compares random, greedy
information gain, and MCTS on the same 30 development cases.
"""
from pathlib import Path
import json

import numpy as np

from data_loader import load_or_build_kb, splits
from patient_simulator import PatientSimulator
from bayesian_model import BayesianBeliefModel
from candidates import CandidateGenerator
from policies import make_policies
from mcts import MCTSPolicy
from evaluation import run_experiment


def main() -> None:
    fit_path = Path("results/fitted_params_dev.json")
    if not fit_path.exists():
        raise FileNotFoundError(
            f"Could not find {fit_path}. Run experiments/fit_params_dev.py first."
        )
    fit = json.loads(fit_path.read_text())
    best = fit["best_parameters"]
    beta, eps, u = float(best["beta"]), float(best["eps"]), float(best["u"])

    kb = load_or_build_kb()
    dev_idx, test_idx = splits(kb)
    print(
        f"Knowledge base: {kb.N} diseases; "
        f"development={len(dev_idx)}; held-out test={len(test_idx)}"
    )
    print(
        "Fitted development parameters: "
        f"beta={beta}, eps={eps}, u={u}; "
        f"fit cases={fit.get('n_cases', 'unknown')}"
    )

    # The simulator's true response process remains fixed. The fitted values
    # are the agent's assumed observation-model parameters.
    simulator = PatientSimulator(
        kb, lam=0.15, eps=0.05, u=0.20, n_seeds=3, seed=20261122
    )
    cases = simulator.sample(
        dev_idx, n=30, rng=np.random.default_rng(20261204)
    )
    model = BayesianBeliefModel(kb, beta=beta, eps=eps, u=u)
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
        out_path="results/mcts_fitted_dev_pilot.json",
        k=20,
        config={
            "split": "development",
            "purpose": "exploratory pilot using dev-fitted parameters; not held-out evaluation",
            "parameter_fit_file": str(fit_path),
            "parameter_fit_cases": fit.get("n_cases"),
            "mcts_simulations": 30,
            "mcts_depth": 2,
            "n_cases": len(cases),
        },
        verbose=True,
    )

    print("\nFITTED-PARAMETER DEVELOPMENT PILOT (exploratory only)")
    for name, summary in results["summary"].items():
        print(
            f"{name:10s} "
            f"R@1={summary['recall@1']:.3f} "
            f"R@5={summary['recall@5']:.3f} "
            f"R@10={summary['recall@10']:.3f} "
            f"MRR={summary['mrr']:.3f} "
            f"median_rank={summary['median_rank']:.1f}"
        )
    print("\nSaved detailed episodes to results/mcts_fitted_dev_pilot.json")
    print("These are development pilot results, not final test results.")


if __name__ == "__main__":
    main()
