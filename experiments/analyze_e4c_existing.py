"""Post-hoc E4c analysis on the 30 cases from mcts_fitted_dev_pilot.json.

Recreates the same development cases deterministically from the pilot's
case-generation seed, then evaluates exact depth-2 expectimax root values.
It does not simulate new patient answers or sample held-out diseases.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from data_loader import load_or_build_kb, splits
from patient_simulator import PatientSimulator
from bayesian_model import BayesianBeliefModel
from candidates import CandidateGenerator
from expectimax import Depth2ExpectimaxPolicy
from evaluation import episode_rngs

ROOT = Path(__file__).resolve().parents[1]
PILOT_PATH = ROOT / "results" / "mcts_fitted_dev_pilot.json"
FIT_PATH = ROOT / "results" / "fitted_params_dev.json"
OUT_JSON = ROOT / "results" / "e4c_dev_analysis.json"
OUT_CSV = ROOT / "results" / "e4c_case_values.csv"

N_BOOT = 2000
BOOT_SEED = 20261204


def bootstrap_mean_ci(values: list[float], n_boot: int = N_BOOT) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def get_first_action(record: dict) -> str | None:
    asked = record.get("asked", [])
    return str(asked[0][0]) if asked else None


def main() -> None:
    if not PILOT_PATH.exists():
        raise FileNotFoundError(f"Missing {PILOT_PATH}")
    if not FIT_PATH.exists():
        raise FileNotFoundError(f"Missing {FIT_PATH}")

    pilot = json.loads(PILOT_PATH.read_text())
    fit = json.loads(FIT_PATH.read_text())
    cfg = pilot.get("config", {})

    # This script is tied to the saved pilot's fixed case-generation recipe.
    expected_seed = 20261204
    expected_n = int(cfg.get("n_cases", 30))
    run_seeds = cfg.get("run_seeds", [20261204])
    if expected_n != 30 or run_seeds != [expected_seed]:
        raise RuntimeError(
            "The saved pilot does not match this script's reconstruction recipe: "
            f"n_cases={expected_n}, run_seeds={run_seeds}. Do not proceed with a mismatched case set."
        )

    best = fit.get("best_parameters", fit.get("best", {}))
    beta = float(best["beta"])
    eps = float(best["eps"])
    u = float(best["u"])

    kb = load_or_build_kb()
    dev_idx, test_idx = splits(kb)
    simulator = PatientSimulator(
        kb, lam=0.15, eps=0.05, u=0.20, n_seeds=3, seed=20261122
    )
    # Same deterministic case-generation call as run_mcts_fitted_dev_pilot.py.
    cases = simulator.sample(dev_idx, n=expected_n, rng=np.random.default_rng(expected_seed))
    model = BayesianBeliefModel(kb, beta=beta, eps=eps, u=u)
    candgen = CandidateGenerator(kb, model)

    episode_records = pilot.get("episodes", [])
    by_policy_case: dict[tuple[str, int], dict] = {}
    for rec in episode_records:
        if int(rec.get("run_seed", -1)) == expected_seed:
            by_policy_case[(str(rec["policy"]), int(rec["case_idx"]))] = rec

    rows: list[dict] = []
    missing: list[str] = []

    for ci, case in enumerate(cases):
        # Recreate the initial belief and the exact root candidate set used by
        # the evaluation harness at step zero for this case and run seed.
        belief = model.prior()
        known = [(s, "present") for s in case.seeds]
        for seed_term in case.seeds:
            belief = model.belief_update(belief, seed_term, "present")

        _, policy_rng, cand_rng = episode_rngs(expected_seed, ci)
        candgen.rng = cand_rng
        root_candidates = list(candgen(belief, known, k=int(cfg.get("k", 20))))
        if not root_candidates:
            missing.append(f"case {ci}: empty root candidate set")
            continue

        # Calculate exact two-question value for every root action.
        policy = Depth2ExpectimaxPolicy(candgen, candidate_k=int(cfg.get("k", 20)))
        expectimax_choice = policy(model, belief, root_candidates, policy_rng, known)
        root_values = policy.last_values
        if not root_values:
            missing.append(f"case {ci}: no expectimax root values")
            continue

        greedy_rec = by_policy_case.get(("greedy_ig", ci))
        mcts_rec = by_policy_case.get(("mcts", ci))
        if greedy_rec is None or mcts_rec is None:
            missing.append(f"case {ci}: saved Greedy/MCTS record missing")
            continue

        greedy_action = get_first_action(greedy_rec)
        mcts_action = get_first_action(mcts_rec)
        best_value = max(root_values.values())
        greedy_value = root_values.get(greedy_action) if greedy_action is not None else None
        mcts_value = root_values.get(mcts_action) if mcts_action is not None else None

        rows.append({
            "case_idx": ci,
            "disease_id": case.disease_id,
            "n_root_candidates": len(root_candidates),
            "expectimax_action": expectimax_choice,
            "expectimax_best_value": best_value,
            "greedy_first_action": greedy_action,
            "greedy_exact_two_step_value": greedy_value,
            "greedy_regret": (best_value - greedy_value) if greedy_value is not None else None,
            "greedy_matches_expectimax": (greedy_action == expectimax_choice),
            "mcts_first_action": mcts_action,
            "mcts_exact_two_step_value": mcts_value,
            "mcts_regret": (best_value - mcts_value) if mcts_value is not None else None,
            "mcts_matches_expectimax": (mcts_action == expectimax_choice),
            "expectimax_root_values": json.dumps(root_values, sort_keys=True),
        })

    if not rows:
        raise RuntimeError("No E4c case rows were produced. Check pilot and fit files.")

    def valid_values(key: str) -> list[float]:
        return [float(r[key]) for r in rows if r[key] is not None]

    stats = {}
    for key in (
        "expectimax_best_value",
        "greedy_exact_two_step_value",
        "greedy_regret",
        "mcts_exact_two_step_value",
        "mcts_regret",
    ):
        vals = valid_values(key)
        if vals:
            mean, lo, hi = bootstrap_mean_ci(vals)
            stats[key] = {"mean": mean, "ci95_low": lo, "ci95_high": hi, "n": len(vals)}

    result = {
        "experiment": "E4c",
        "status": "post-hoc development-case analysis; not held-out evaluation",
        "method": (
            "Reconstructed the same 30 development cases from the saved fitted-parameter pilot. "
            "For each initial seed belief, exact depth-2 expectimax calculated a root value for every "
            "candidate. The saved Greedy IG and MCTS first actions were scored using those exact root values."
        ),
        "config": {
            "source_pilot": str(PILOT_PATH.relative_to(ROOT)),
            "source_fit": str(FIT_PATH.relative_to(ROOT)),
            "n_cases_reconstructed": len(cases),
            "n_cases_analyzed": len(rows),
            "n_unique_diseases": len({r["disease_id"] for r in rows}),
            "run_seed": expected_seed,
            "candidate_k": int(cfg.get("k", 20)),
            "mcts_simulations_in_source_pilot": cfg.get("mcts_simulations"),
            "mcts_depth_in_source_pilot": cfg.get("mcts_depth"),
            "beta": beta,
            "assumed_eps": eps,
            "assumed_u": u,
            "simulator_lam": 0.15,
            "simulator_eps": 0.05,
            "simulator_u": 0.20,
            "held_out_test_split_used": False,
            "new_patient_answers_simulated": False,
            "exactness_note": (
                "Response expectations are enumerated exactly conditional on the private, seeded "
                "candidate sets generated by the CandidateGenerator; random-quota sampling itself "
                "is not integrated out."
            ),
        },
        "summary": stats,
        "choice_agreement": {
            "greedy_matches_expectimax": sum(bool(r["greedy_matches_expectimax"]) for r in rows) / len(rows),
            "mcts_matches_expectimax": sum(bool(r["mcts_matches_expectimax"]) for r in rows) / len(rows),
            "n_cases": len(rows),
        },
        "missing_records": missing,
        "cases": rows,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2))
    with OUT_CSV.open("w", newline="") as f:
        fieldnames = [k for k in rows[0] if k != "expectimax_root_values"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({k: r[k] for k in fieldnames} for r in rows)

    print("E4c POST-HOC DEVELOPMENT ANALYSIS COMPLETE")
    print(f"Cases analyzed: {len(rows)} / {len(cases)}")
    print(f"Unique diseases: {result['config']['n_unique_diseases']}")
    print(f"Greedy first action matches expectimax: {result['choice_agreement']['greedy_matches_expectimax']:.1%}")
    print(f"MCTS first action matches expectimax: {result['choice_agreement']['mcts_matches_expectimax']:.1%}")
    for key, item in stats.items():
        print(f"{key}: {item['mean']:.4f} [{item['ci95_low']:.4f}, {item['ci95_high']:.4f}] (n={item['n']})")
    print(f"Saved: {OUT_JSON}")
    print(f"Saved: {OUT_CSV}")
    print("Development-only post-hoc analysis; no new patient answers or held-out cases used.")
    if missing:
        print("Skipped records:", *missing, sep="\n  ")


if __name__ == "__main__":
    main()
