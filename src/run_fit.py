"""Run the fit.py grid search on development cases and save the table.

    python src/run_fit.py [n_cases] [out_path] [--flat]

Answers use common random numbers: the answer to term q for case i is drawn
from a generator seeded by (i, q), so every parameter setting sees the same
answer when it asks the same question of the same case. Without this, each
setting would see different simulator noise and the log-likelihood gaps
between settings would partly be noise.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from bayesian_model import BayesianBeliefModel
from candidates import CandidateGenerator
from data_loader import load_or_build_kb, splits
from baselines import FlatNaiveBayes
from fit import FLAT_GRID, ONTOLOGY_GRID, grid_search
from patient_simulator import PatientSimulator


class CommonNoiseAnswers:
    def __init__(self, sim, cases):
        self.sim = sim
        self.idx = {id(c): i for i, c in enumerate(cases)}
        self.term_idx = sim.kb.term_idx

    def answer(self, case, q):
        key = [self.idx[id(case)], self.term_idx.get(q, len(self.term_idx) + abs(hash(q)) % 10**6)]
        return self.sim.answer(case, q, rng=np.random.default_rng(key))


def main(n_cases=100, out_path="results/fit.json", flat=False):
    ModelCls, grid = (FlatNaiveBayes, FLAT_GRID) if flat else (BayesianBeliefModel, ONTOLOGY_GRID)
    kb = load_or_build_kb()
    dev, _ = splits(kb)
    sim = PatientSimulator(kb)
    cases = sim.sample(dev, n_cases)
    t0 = time.perf_counter()
    rows = grid_search(kb, ModelCls, CandidateGenerator,
                       CommonNoiseAnswers(sim, cases), cases, grid=grid, verbose=False)
    out = {
        "model": ModelCls.__name__,
        "grid": {k: list(v) for k, v in grid.items()},
        "n_cases": n_cases,
        "split": "dev",
        "n_questions": 10,
        "policy": "greedy_ig",
        "sim_params": {"lam": sim.lam, "eps": sim.eps, "u": sim.u, "n_seeds": sim.n_seeds,
                       "spurious_semantics": sim.spurious_semantics},
        "seconds": time.perf_counter() - t0,
        "rows": [{"mean_ll": ll, **p} for ll, p in rows],
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1))
    print(f"{len(rows)} settings in {out['seconds']:.0f}s")
    for r in out["rows"][:10]:
        print(f"  LL {r['mean_ll']:9.4f}  " + " ".join(f"{k}={v}" for k, v in r.items() if k != "mean_ll"))


if __name__ == "__main__":
    flat = "--flat" in sys.argv
    a = [x for x in sys.argv[1:] if x != "--flat"]
    default = "results/fit_flat.json" if flat else "results/fit.json"
    main(int(a[0]) if a else 100, a[1] if len(a) > 1 else default, flat=flat)
