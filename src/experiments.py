"""Experiment definitions. The numbers here are the proposal's, pinned so a
script cannot silently run a different E1.

E1: policy comparison. B = 15 questions, 1000 test cases, five run seeds.
Cases are drawn once from the test split with the simulator's default seed
and are the same for every policy, run seed and spurious semantics (closure
consumes no random draws, so "subsumed" and "exact" give identical cases).

Run from the repo root:
    python src/experiments.py e1                  # results/e1.json
    python src/experiments.py e1 --exact          # results/e1_exact.json
    python src/experiments.py report results/e1.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from bayesian_model import BayesianBeliefModel
from candidates import CandidateGenerator
from data_loader import load_or_build_kb, splits
from evaluation import run_experiment
from metrics import bootstrap_ci, paired_delta_ci
from patient_simulator import PatientSimulator
from policies import make_policies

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
    text = json.dumps(res, indent=1)
    dropped = len(text.encode()) > MAX_JSON_BYTES
    if dropped:
        for e in res["episodes"]:
            del e["asked"]
        res["config"]["asked_dropped"] = True
        text = json.dumps(res, indent=1)
    res["config"].setdefault("asked_dropped", False)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=1))
        print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, "
              f"asked lists {'dropped' if dropped else 'kept'})")
    return res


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
    first = next(iter(res["summary"].values()))
    print(f"seed_only_recall@10 = {first['seed_only_recall@10']:.3f}")
    print("\nR@5, mean over seeds per case, 95% bootstrap CI over cases:")
    for p in res["summary"]:
        m, lo, hi = bootstrap_ci(per_case(res, p, in_top5))
        print(f"  {p:<14} {m:.3f} [{lo:.3f}, {hi:.3f}]")
    m, lo, hi = paired_delta_ci(per_case(res, contrast, in_top5),
                                per_case(res, baseline, in_top5))
    print(f"\npaired delta R@5 {contrast} - {baseline}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["e1", "report"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--exact", action="store_true")
    a = ap.parse_args()
    if a.cmd == "e1":
        sem = "exact" if a.exact else "subsumed"
        out = a.path or ("results/e1_exact.json" if a.exact else "results/e1.json")
        report(run_e1(sem, out))
    else:
        report(json.load(open(a.path)))
