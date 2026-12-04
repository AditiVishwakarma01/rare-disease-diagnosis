"""Experiment definitions. The numbers here are the proposal's, pinned so a
script cannot silently run a different E1.

E1: policy comparison. B = 15 questions, 1000 test cases, five run seeds.
Cases are drawn once from the test split with the simulator's default seed
and are the same for every policy, run seed and spurious semantics (closure
consumes no random draws, so "subsumed" and "exact" give identical cases).

E2: ontology-aware model versus flat Naive Bayes. Same cases, run seeds and
budget as E1, greedy_ig only. Each model runs at the best row of its own
grid search (results/fit.json, results/fit_flat.json), and both grids were
searched with the same procedure: same 100 dev cases, same common-noise
answers, 64 settings each, same u values. Both models go through the same
candidate generator, so the flat model also gets the ontology-based
exclusion of settled subtrees and ancestors.

Run from the repo root:
    python src/experiments.py e1                  # results/e1.json
    python src/experiments.py e1 --exact          # results/e1_exact.json
    python src/experiments.py e2                  # results/e2.json
    python src/experiments.py report results/e1.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from baselines import FlatNaiveBayes
from bayesian_model import BayesianBeliefModel
from candidates import CandidateGenerator
from data_loader import load_or_build_kb, splits
from evaluation import run_experiment
from metrics import bootstrap_ci, paired_delta_ci
from patient_simulator import PatientSimulator
from policies import greedy_ig, make_policies

E1_BUDGET = 15
E1_N_CASES = 1000
E1_RUN_SEEDS = (0, 1, 2, 3, 4)

# Above this size the per-episode asked lists are dropped from the JSON.
# Rank traces are always kept: questions_to_top5 and the exit analysis need them.
MAX_JSON_BYTES = 30 * 1024 * 1024


def e1_cases(kb, spurious_semantics="subsumed"):
    _, test = splits(kb)
    sim = PatientSimulator(kb, spurious_semantics=spurious_semantics)
    return sim, sim.sample(test, E1_N_CASES)


def run_e1(spurious_semantics="subsumed", out_path=None):
    kb = load_or_build_kb()
    sim, cases = e1_cases(kb, spurious_semantics)
    model = BayesianBeliefModel(kb)
    res = run_experiment(make_policies(), cases, model, CandidateGenerator(kb, model),
                         sim, E1_BUDGET, E1_RUN_SEEDS, out_path=None,
                         config={"experiment": "E1",
                                 "spurious_semantics": spurious_semantics})
    _write(res, out_path)
    return res


def fitted_params(path):
    """Best row of a run_fit.py table, without its score."""
    best = json.load(open(path))["rows"][0]
    return {k: v for k, v in best.items() if k != "mean_ll"}


def run_e2(out_path=None, ont_fit="results/fit.json", flat_fit="results/fit_flat.json"):
    kb = load_or_build_kb()
    sim, cases = e1_cases(kb)
    arms = {"ontology": (BayesianBeliefModel, fitted_params(ont_fit)),
            "flat": (FlatNaiveBayes, fitted_params(flat_fit))}
    res = None
    for name, (Cls, params) in arms.items():
        model = Cls(kb, **params)
        r = run_experiment({name: greedy_ig}, cases, model, CandidateGenerator(kb, model),
                           sim, E1_BUDGET, E1_RUN_SEEDS, out_path=None)
        if res is None:
            res = {"config": {"experiment": "E2", "policy": "greedy_ig",
                              "budget": E1_BUDGET, "run_seeds": list(E1_RUN_SEEDS),
                              "n_cases": len(cases), "sim_params": r["config"]["sim_params"],
                              "spurious_semantics": sim.spurious_semantics, "arms": {}},
                   "summary": {}, "episodes": []}
        res["config"]["arms"][name] = {"model": Cls.__name__, "params": params}
        res["summary"].update(r["summary"])
        res["episodes"] += r["episodes"]
    _write(res, out_path)
    return res


def _write(res, out_path):
    text = json.dumps(res, indent=1)
    dropped = len(text.encode()) > MAX_JSON_BYTES
    if dropped:
        for e in res["episodes"]:
            del e["asked"]
    res["config"]["asked_dropped"] = dropped
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=1))
        print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, "
              f"asked lists {'dropped' if dropped else 'kept'})")


def per_case(res, policy, fn):
    """fn(episode) averaged over run seeds, one value per case. Bootstrap
    over these, never over (case, seed) pairs."""
    vals = {}
    for e in res["episodes"]:
        if e["policy"] == policy:
            vals.setdefault(e["case_idx"], []).append(fn(e))
    return np.array([np.mean(vals[k]) for k in sorted(vals)])


def in_top5(e):
    return float(e["final_rank"] <= 5)


def report(res, baseline="random", contrast="greedy_ig"):
    cols = ["recall@1", "recall@5", "recall@10", "mrr", "median_rank",
            "questions_to_top5", "top5_censored_frac", "top5_exit_frac"]
    print("policy         " + " ".join(f"{c:>9.9}" for c in cols))
    for p, s in res["summary"].items():
        print(f"{p:<14} " + " ".join(f"{s[c]:9.3f}" for c in cols))
    so = {p: s["seed_only_recall@10"] for p, s in res["summary"].items()}
    if len(set(so.values())) == 1:
        print(f"seed_only_recall@10 = {next(iter(so.values())):.3f}")
    else:   # differs by model in E2, since each model scores the seeds itself
        for p, v in so.items():
            print(f"seed_only_recall@10 {p:<14} = {v:.3f}")
    print("\nR@5, mean over seeds per case, 95% bootstrap CI over cases:")
    for p in res["summary"]:
        m, lo, hi = bootstrap_ci(per_case(res, p, in_top5))
        print(f"  {p:<14} {m:.3f} [{lo:.3f}, {hi:.3f}]")
    m, lo, hi = paired_delta_ci(per_case(res, contrast, in_top5),
                                per_case(res, baseline, in_top5))
    print(f"\npaired delta R@5 {contrast} - {baseline}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["e1", "e2", "report"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--exact", action="store_true")
    a = ap.parse_args()
    if a.cmd == "e1":
        sem = "exact" if a.exact else "subsumed"
        out = a.path or ("results/e1_exact.json" if a.exact else "results/e1.json")
        report(run_e1(sem, out))
    elif a.cmd == "e2":
        report(run_e2(a.path or "results/e2.json"), baseline="flat", contrast="ontology")
    else:
        report(json.load(open(a.path)))
