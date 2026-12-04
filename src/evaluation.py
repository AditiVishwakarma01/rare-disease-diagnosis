"""Episode loop and experiment runner for E1 to E3.

One episode:
  1. Start from the model's prior and apply every seed as "present".
  2. For each of `budget` steps: build the candidate set from the current
     belief, ask the policy for one term, get the answer from the simulator,
     update the belief.
  3. Record the rank of the true disease after the seeds and after every
     question (rank_of, ties averaged).

Seeds count as known findings. They go into the context the candidate
generator and the policy see, so neither re-asks a seed or one of its
ancestors. They are not in the returned asked list, which holds questions
only. Note: fit.episode_loglik does not pass seeds to the candidate
generator, so a seed can be re-proposed there. That only affects fitting.

Early stop. If the policy returns None (nothing left to ask), the episode
stops and the trace is padded with the last rank up to length budget + 1.
The belief does not change after that, so padding is the true trace, and
questions_to_top5 stays censored at the budget as CLAUDE.md requires.
n_questions in each record says how many were actually asked.

Randomness. Each (run seed, case) pair gets three independent generators
spawned from one SeedSequence: one for the simulator's answers, one for the
policy, one for the candidate generator's random quota. Every policy in a run
gets the same three streams for the same case, so at step 0 every policy sees
the identical candidate set. The candidate generator's rng is reset per
episode; without that, its state would depend on which policy ran first.
"""
import json
import time
from pathlib import Path

import numpy as np

from metrics import rank_of, summarize


def episode_rngs(run_seed: int, case_idx: int):
    """(answer_rng, policy_rng, cand_rng), independent and reproducible."""
    ss = np.random.SeedSequence([int(run_seed), int(case_idx)])
    return tuple(np.random.default_rng(s) for s in ss.spawn(3))


def run_episode(case, model, policy, candgen, sim, budget,
                answer_rng, policy_rng, k=20):
    """Run one case under one policy.

    Returns (final belief, rank trace, asked list). The rank trace has length
    budget + 1: index 0 is after the seeds, index i is after question i.
    """
    b = model.prior()
    for s in case.seeds:
        b = model.belief_update(b, s, "present")
    known = [(s, "present") for s in case.seeds]

    trace = [rank_of(b, case.d)]
    asked = []
    for _ in range(budget):
        context = known + asked
        cands = candgen(b, context, k=k)
        q = policy(model, b, cands, policy_rng, context)
        if q is None:
            break
        r = sim.answer(case, q, rng=answer_rng)
        b = model.belief_update(b, q, r)
        asked.append((q, r))
        trace.append(rank_of(b, case.d))

    trace += [trace[-1]] * (budget + 1 - len(trace))
    return b, trace, asked


def run_experiment(policies, cases, model, candgen, sim, budget, run_seeds,
                   out_path=None, k=20, config=None, verbose=True):
    """Evaluate every policy on every case, once per run seed.

    policies   dict name -> policy. Use policies.make_policies() fresh for
               each model, since the static policies bind to one model.
    cases      list of patient_simulator.Case, fixed across seeds and policies
    run_seeds  seeds for the episode randomness (answers, random policy,
               candidate random quota). Cases themselves do not change.
    config     extra fields copied into the JSON, e.g. experiment name.

    Returns the results dict and writes it to out_path as JSON if given.

    The summary pools (case, seed) pairs, so it is a point estimate only.
    Confidence intervals must resample cases (metrics.bootstrap_ci), using
    the per-episode records.
    """
    records = []
    for name, policy in policies.items():
        t0 = time.perf_counter()
        for run_seed in run_seeds:
            for ci, case in enumerate(cases):
                answer_rng, policy_rng, cand_rng = episode_rngs(run_seed, ci)
                candgen.rng = cand_rng
                _, trace, asked = run_episode(case, model, policy, candgen, sim,
                                              budget, answer_rng, policy_rng, k=k)
                records.append({
                    "policy": name,
                    "run_seed": int(run_seed),
                    "case_idx": ci,
                    "disease_idx": int(case.d),
                    "disease_id": case.disease_id,
                    "seeds": list(case.seeds),
                    "n_questions": len(asked),
                    "asked": [[q, r] for q, r in asked],
                    "rank_trace": [float(x) for x in trace],
                    "final_rank": float(trace[-1]),
                })
        if verbose:
            print(f"  {name:<14} {len(run_seeds) * len(cases)} episodes "
                  f"in {time.perf_counter() - t0:.1f}s")

    summary = {}
    for name in policies:
        rs = [r for r in records if r["policy"] == name]
        s = summarize([r["final_rank"] for r in rs], [r["rank_trace"] for r in rs])
        # Seed-only numbers, from trace[0]. Identical across policies, and the
        # sanity check against the 0.54 recall@10 reference in CLAUDE.md.
        s["seed_only_recall@10"] = summarize([r["rank_trace"][0] for r in rs])["recall@10"]
        summary[name] = s

    results = {
        "config": {
            "budget": budget,
            "k": k,
            "run_seeds": [int(x) for x in run_seeds],
            "n_cases": len(cases),
            "model": type(model).__name__,
            "model_params": {n: getattr(model, n) for n in
                             ("beta", "eps", "u", "p_hit", "p_fa") if hasattr(model, n)},
            "sim_params": {"lam": sim.lam, "eps": sim.eps, "u": sim.u,
                           "n_seeds": sim.n_seeds},
            **(config or {}),
        },
        "summary": summary,
        "episodes": records,
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=1)
    return results
