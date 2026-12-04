"""Parity and timing check for the optional vectorized MCTS candidate generator.

Run from the repository root:
  PYTHONPATH=src python3 test_fast_candidates.py
"""
from __future__ import annotations

import time
import numpy as np

from data_loader import load_or_build_kb, splits
from patient_simulator import PatientSimulator
from bayesian_model import BayesianBeliefModel
from candidates import CandidateGenerator
from fast_candidates import FastCandidateGenerator


def main() -> None:
    kb = load_or_build_kb()
    dev, _ = splits(kb)
    rng = np.random.default_rng(20261204)
    selected = rng.choice(dev, size=min(15, len(dev)), replace=False)

    sim = PatientSimulator(kb, lam=0.15, eps=0.05, u=0.20,
                           n_seeds=3, seed=20261122)
    model_a = BayesianBeliefModel(kb, beta=0.01, eps=0.05, u=0.30)
    model_b = BayesianBeliefModel(kb, beta=0.01, eps=0.05, u=0.30)
    standard = CandidateGenerator(kb, model_a, seed=314159)
    fast = FastCandidateGenerator(kb, model_b, seed=314159, score_batch_size=128)

    states = []
    checked = 0
    for case_number, disease_idx in enumerate(selected):
        case = sim.case(int(disease_idx), rng=np.random.default_rng(8000 + case_number))
        b_a, b_b = model_a.prior(), model_b.prior()
        asked = [(s, "present") for s in case.seeds]
        for seed_term in case.seeds:
            b_a = model_a.belief_update(b_a, seed_term, "present")
            b_b = model_b.belief_update(b_b, seed_term, "present")

        answer_rng = np.random.default_rng(9000 + case_number)
        for step in range(4):
            c_std = standard(b_a, asked, k=20)
            c_fast = fast(b_b, asked, k=20)
            if c_std != c_fast:
                raise AssertionError(
                    f"Candidate mismatch on case {case_number}, step {step}:\n"
                    f"standard={c_std}\nfast={c_fast}"
                )
            checked += 1
            states.append((b_a.copy(), list(asked)))
            if not c_std:
                break
            q = c_std[0]
            response = sim.answer(case, q, rng=answer_rng)
            b_a = model_a.belief_update(b_a, q, response)
            b_b = model_b.belief_update(b_b, q, response)
            asked.append((q, response))

    # Timed comparison on the same saved beliefs/asked contexts. Fresh
    # generators share the same RNG seed so each receives equivalent work.
    time_model_a = BayesianBeliefModel(kb, beta=0.01, eps=0.05, u=0.30)
    time_model_b = BayesianBeliefModel(kb, beta=0.01, eps=0.05, u=0.30)
    time_standard = CandidateGenerator(kb, time_model_a, seed=271828)
    time_fast = FastCandidateGenerator(kb, time_model_b, seed=271828,
                                       score_batch_size=128)

    t0 = time.perf_counter()
    out_a = [time_standard(b, asked, k=20) for b, asked in states]
    standard_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    out_b = [time_fast(b, asked, k=20) for b, asked in states]
    fast_seconds = time.perf_counter() - t0

    if out_a != out_b:
        raise AssertionError("Timed candidate outputs differ from standard outputs")

    print("\nCANDIDATE GENERATOR PARITY: PASSED")
    print(f"States checked: {checked}")
    print(f"Timed states: {len(states)}")
    print(f"Original generator: {standard_seconds:.3f}s")
    print(f"Vectorized generator: {fast_seconds:.3f}s")
    if fast_seconds > 0:
        print(f"Observed speedup: {standard_seconds / fast_seconds:.2f}x")
    print("Candidate lists matched exactly for all tested states.")
    print("This test does not change src/candidates.py or src/mcts.py.")


if __name__ == "__main__":
    main()
