"""Multi-seed development validation for adaptive questioning policies.

Uses 100 distinct development diseases, five episode-randomness seeds, and
case-level bootstrap confidence intervals. It never samples or scores the
held-out test split. MCTS settings deliberately match the earlier inexpensive
pilot (30 simulations, depth 2) so this run measures sampling variability
without simultaneously changing search compute.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from data_loader import load_or_build_kb, splits
from patient_simulator import PatientSimulator
from bayesian_model import BayesianBeliefModel
from candidates import CandidateGenerator
from policies import make_policies
from mcts import MCTSPolicy
from evaluation import run_experiment
from metrics import bootstrap_ci, paired_delta_ci, questions_to_top5


FIT_PATH = Path("results/fitted_params_dev.json")
U_SENS_PATH = Path("results/u_sensitivity_dev.json")
OUT_PATH = Path("results/mcts_dev_validation.json")

N_CASES = 100
CASE_SEED = 20261204
RUN_SEEDS = [20261204, 20261205, 20261206, 20261207, 20261208]
QUESTION_BUDGET = 5
CANDIDATE_K = 20
MCTS_SIMULATIONS = 30
MCTS_DEPTH = 2
N_BOOT = 2000


def _case_values(records: list[dict], policy_name: str, n_cases: int,
                 value_fn: Callable[[dict], float],
                 within_case_stat: Callable = np.mean) -> np.ndarray:
    """Average each outcome over run seeds within each fixed case."""
    grouped: list[list[float]] = [[] for _ in range(n_cases)]
    for record in records:
        if record["policy"] == policy_name:
            grouped[int(record["case_idx"])].append(float(value_fn(record)))
    missing = [i for i, values in enumerate(grouped) if not values]
    if missing:
        raise RuntimeError(
            f"Missing records for policy={policy_name!r}, cases={missing[:10]}"
        )
    return np.asarray([within_case_stat(values) for values in grouped], dtype=float)


def _metric_values(records: list[dict], policy: str, n_cases: int) -> dict[str, np.ndarray]:
    def rank(record: dict) -> float:
        return float(record["final_rank"])

    def trace(record: dict) -> list[float]:
        return [float(x) for x in record["rank_trace"]]

    return {
        "recall@1": _case_values(records, policy, n_cases,
                                 lambda r: float(rank(r) <= 1.0)),
        "recall@5": _case_values(records, policy, n_cases,
                                 lambda r: float(rank(r) <= 5.0)),
        "recall@10": _case_values(records, policy, n_cases,
                                  lambda r: float(rank(r) <= 10.0)),
        "mrr": _case_values(records, policy, n_cases,
                            lambda r: 1.0 / rank(r)),
        "mean_rank": _case_values(records, policy, n_cases, rank),
        "median_rank": _case_values(
            records, policy, n_cases, rank, within_case_stat=np.median
        ),
        "questions_to_top5": _case_values(
            records, policy, n_cases,
            lambda r: questions_to_top5(trace(r), cap=QUESTION_BUDGET),
        ),
        "mean_questions_asked": _case_values(
            records, policy, n_cases,
            lambda r: float(r["n_questions"]),
        ),
    }


def main() -> None:
    if not FIT_PATH.exists():
        raise FileNotFoundError(
            f"Missing {FIT_PATH}; run experiments/fit_params_dev.py first."
        )
    if not U_SENS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {U_SENS_PATH}; run experiments/fit_u_sensitivity_dev.py first."
        )

    fit = json.loads(FIT_PATH.read_text())
    sensitivity = json.loads(U_SENS_PATH.read_text())
    best = fit["best_parameters"]
    best_u = float(sensitivity["best"]["u"])
    beta = float(best["beta"])
    eps = float(best["eps"])
    u = best_u

    kb = load_or_build_kb()
    dev_idx, test_idx = splits(kb)
    if np.intersect1d(dev_idx, test_idx).size:
        raise RuntimeError(
            "Development and held-out test disease splits overlap")
    if N_CASES > len(dev_idx):
        raise ValueError(
            f"N_CASES={N_CASES} exceeds development diseases={len(dev_idx)}")

    # Sample 100 distinct development diseases, then generate one fixed case
    # per disease. Every policy and run seed receives these same cases.
    selection_rng = np.random.default_rng(CASE_SEED)
    selected_diseases = selection_rng.choice(
        dev_idx, size=N_CASES, replace=False)
    case_rng = np.random.default_rng(CASE_SEED + 1)

    simulator = PatientSimulator(
        kb, lam=0.15, eps=0.05, u=0.20, n_seeds=3, seed=20261122
    )
    cases = [simulator.case(int(d), rng=case_rng) for d in selected_diseases]

    model = BayesianBeliefModel(kb, beta=beta, eps=eps, u=u)
    candgen = CandidateGenerator(kb, model)
    policies = make_policies(candgen)
    policies["mcts"] = MCTSPolicy(
        candgen,
        simulations=MCTS_SIMULATIONS,
        depth=MCTS_DEPTH,
        candidate_k=CANDIDATE_K,
    )

    print(
        f"Development validation: {N_CASES} distinct cases; "
        f"development diseases={len(dev_idx)}; held-out test diseases={len(test_idx)}"
    )
    print(f"Agent parameters: beta={beta}, eps={eps}, u={u}")
    print(
        f"Simulator parameters: lambda={simulator.lam}, eps={simulator.eps}, "
        f"u={simulator.u}, seeds={simulator.n_seeds}"
    )
    print(
        f"Policies={list(policies)}; run seeds={RUN_SEEDS}; "
        f"budget={QUESTION_BUDGET}; MCTS={MCTS_SIMULATIONS} sims, depth={MCTS_DEPTH}"
    )
    print("Held-out test diseases are not sampled, tuned, or scored.\n")

    results = run_experiment(
        policies=policies,
        cases=cases,
        model=model,
        candgen=candgen,
        sim=simulator,
        budget=QUESTION_BUDGET,
        run_seeds=RUN_SEEDS,
        out_path=None,
        k=CANDIDATE_K,
        config={
            "split": "development",
            "purpose": "multi-seed development validation; not held-out test evaluation",
            "fit_file": str(FIT_PATH),
            "u_sensitivity_file": str(U_SENS_PATH),
            "n_cases": N_CASES,
            "distinct_diseases": True,
            "mcts_simulations": MCTS_SIMULATIONS,
            "mcts_depth": MCTS_DEPTH,
            "bootstrap_unit": "case; average over five run seeds within each case",
        },
        verbose=True,
    )

    policy_names = list(policies)
    all_case_metrics = {
        name: _metric_values(results["episodes"], name, N_CASES)
        for name in policy_names
    }

    confidence_intervals = {}
    for name, metrics in all_case_metrics.items():
        confidence_intervals[name] = {}
        for metric_name, values in metrics.items():
            stat = np.median if metric_name == "median_rank" else np.mean
            point, lo, hi = bootstrap_ci(
                values, stat=stat, n_boot=N_BOOT, seed=20261222
            )
            confidence_intervals[name][metric_name] = {
                "estimate": point,
                "ci95_low": lo,
                "ci95_high": hi,
            }

    paired_deltas = {}
    if "mcts" in all_case_metrics and "greedy_ig" in all_case_metrics:
        paired_deltas = {}
        for metric_name in ("recall@1", "recall@5", "recall@10", "mrr",
                            "mean_rank", "questions_to_top5"):
            a = all_case_metrics["mcts"][metric_name]
            b = all_case_metrics["greedy_ig"][metric_name]
            delta, lo, hi = paired_delta_ci(
                a, b, n_boot=N_BOOT, seed=20261223
            )
            paired_deltas[metric_name] = {
                "mcts_minus_greedy": delta,
                "ci95_low": lo,
                "ci95_high": hi,
                "interpretation": (
                    "positive favors MCTS" if metric_name.startswith("recall") or metric_name == "mrr"
                    else "negative favors MCTS"
                ),
            }

    results["case_bootstrap_ci95"] = confidence_intervals
    results["paired_mcts_minus_greedy_ci95"] = paired_deltas
    results["config"]["bootstrap_replicates"] = N_BOOT

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))

    print("\nDEVELOPMENT VALIDATION POINT ESTIMATES (pooled case-seed episodes)")
    for name, summary in results["summary"].items():
        print(
            f"{name:14s} R@1={summary['recall@1']:.3f} "
            f"R@5={summary['recall@5']:.3f} R@10={summary['recall@10']:.3f} "
            f"MRR={summary['mrr']:.3f} median_rank={summary['median_rank']:.1f}"
        )

    print("\nPAIRED MCTS MINUS GREEDY IG (95% case-bootstrap CI)")
    for metric_name, item in paired_deltas.items():
        print(
            f"{metric_name:20s} {item['mcts_minus_greedy']:+.4f} "
            f"[{item['ci95_low']:+.4f}, {item['ci95_high']:+.4f}] "
            f"({item['interpretation']})"
        )

    print(f"\nSaved episodes and confidence intervals to {OUT_PATH}")
    print("Development-only result. The held-out test split was not used.")


if __name__ == "__main__":
    main()
