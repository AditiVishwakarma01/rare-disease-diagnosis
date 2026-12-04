"""Episode runner and experiment evaluator.

Each episode applies seed findings, then repeats candidate generation,
policy selection, simulator response and Bayesian update up to the question
budget. It records the true-disease rank after seeding and after each question.

Seeds are included as known findings in the policy context, but not in the
list of questions asked. If a policy returns ``None``, the episode stops and
the rank trace is padded to ``budget + 1``; the actual number of questions is
stored separately. The fitting routine has a separate candidate-generation
path and may re-propose seeds.

Each (run seed, case) pair gets separate RNG streams for simulator answers,
policy choices and candidate sampling. Policies use matching streams for
paired comparisons. Confidence intervals should resample cases, not pooled
episodes.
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
    """Run one case and return its final belief, rank trace and asked list.

    The trace has length ``budget + 1``; its first value is after the seeds.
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
    """Evaluate all policies on the same cases and run seeds.

    Create fresh policies for each model because static policies cache a
    model-specific order. Returns per-episode records and summary statistics;
    writes JSON when ``out_path`` is provided. Bootstrap intervals should
    resample cases using the episode records.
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
        s = summarize([r["final_rank"]
                      for r in rs], [r["rank_trace"] for r in rs])
        # Seed-only numbers, from trace[0]. Identical across policies, and the
        # Record seed-only Recall@10 as a reference for policy comparisons.
        s["seed_only_recall@10"] = summarize([r["rank_trace"][0]
                                             for r in rs])["recall@10"]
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
