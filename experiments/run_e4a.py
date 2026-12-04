"""E4a: how often does MCTS choose a different question from greedy?

At every decision step of an MCTS episode we also compute what greedy
information gain (and greedy top-5 mass) would have asked from the same belief
and the same candidate set, then count disagreements. MCTS decides; the greedy
choices are only logged.

Reading the number. If MCTS and greedy disagree on fewer than 5 percent of
steps, the most lookahead can change is about 5 percent of decisions, so any
gain is bounded by that. Run this first, as soon as MCTS produces legal
actions, before spending compute on E1.

    PYTHONPATH=src python experiments/run_e4a.py --n-cases 50 --seeds 1 --workers 4
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

import common as C

SIM = dict(lam=0.15, eps=0.05, u=0.20, n_seeds=3, seed=20261122)


def rate_with_ci(flags_by_case, n_boot=2000, seed=20261222):
    """Disagreement rate, bootstrap over cases (steps within a case are not
    independent)."""
    cases = [np.array(v, dtype=float) for v in flags_by_case.values() if len(v)]
    pooled = float(np.concatenate(cases).mean())
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(cases), len(cases))
        boots.append(np.concatenate([cases[i] for i in pick]).mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pooled, float(lo), float(hi)


def main():
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--depth", type=int, default=3)
    ap.set_defaults(n_cases=50, seeds=1)
    args = ap.parse_args()

    agent = C.fitted_agent_params()
    run_seeds = C.DEFAULT_RUN_SEEDS[:args.seeds]
    specs = {"mcts": {"type": "logged", "inner": {
        "type": "mcts", "simulations": args.sims, "depth": args.depth}}}
    print(f"E4a split={args.split} cases={args.n_cases} seeds={len(run_seeds)} "
          f"budget={args.budget} MCTS {args.sims} sims depth {args.depth}")
    records = C.run_parallel(
        policy_specs=specs, agent=agent, sim_params=SIM, split=args.split,
        n_cases=args.n_cases, run_seeds=run_seeds, budget=args.budget,
        workers=args.workers, heavy=("mcts",), label="E4a")

    out = {"experiment": "E4a",
           "config": {"split": args.split, "n_cases": args.n_cases,
                      "run_seeds": run_seeds, "budget": args.budget,
                      "agent": agent, "sim": SIM, "mcts_simulations": args.sims,
                      "mcts_depth": args.depth}}
    for ref in ("greedy_ig", "greedy_top5"):
        by_case, by_step = defaultdict(list), defaultdict(list)
        for r in records:
            for step, d in enumerate(r["decisions"]):
                diff = float(d["chosen"] != d[ref])
                by_case[(r["run_seed"], r["case_idx"])].append(diff)
                by_step[step].append(diff)
        rate, lo, hi = rate_with_ci(by_case)
        n_steps = sum(len(v) for v in by_case.values())
        out[f"mcts_vs_{ref}"] = {
            "disagreement_rate": rate, "ci95_low": lo, "ci95_high": hi,
            "n_decision_steps": n_steps,
            "by_step": {str(s): {"rate": float(np.mean(v)), "n": len(v)}
                        for s, v in sorted(by_step.items())},
            "below_5_percent": bool(hi < 0.05),
        }
        print(f"\nMCTS vs {ref}: disagree on {rate:.1%} of {n_steps} decision "
              f"steps (95% CI {lo:.1%} to {hi:.1%})")
        steps = out[f"mcts_vs_{ref}"]["by_step"]
        print("  by step:", "  ".join(f"{s}:{v['rate']:.0%}" for s, v in steps.items()))
        if hi < 0.05:
            print("  Under 5 percent: the maximum possible gain from lookahead "
                  "is bounded by that share of steps.")

    # Are the disagreements real differences or near-ties? One-step exact values.
    dis = [d for r in records for d in r["decisions"] if d["chosen"] != d["greedy_ig"]]
    if dis:
        ig_ratio = [d["ig_chosen"] / d["ig_greedy"] for d in dis if d["ig_greedy"] > 0]
        gap = [d["top5_greedy_top5"] - d["top5_chosen"] for d in dis]
        out["disagreement_diagnostics"] = {
            "n_disagreements": len(dis),
            "median_ig_ratio_chosen_over_greedy": float(np.median(ig_ratio)),
            "mean_ig_ratio_chosen_over_greedy": float(np.mean(ig_ratio)),
            "median_one_step_top5_shortfall": float(np.median(gap)),
            "share_within_0.01_of_best_one_step_top5": float(np.mean(np.array(gap) < 0.01)),
        }
        dg = out["disagreement_diagnostics"]
        print(f"\nWhen MCTS disagrees with greedy_ig (n={dg['n_disagreements']}):")
        print(f"  its question has {dg['median_ig_ratio_chosen_over_greedy']:.0%} of "
              f"greedy's information gain (median)")
        print(f"  and sits {dg['median_one_step_top5_shortfall']:.3f} below the best "
              f"one-step top-5 mass (median); "
              f"{dg['share_within_0.01_of_best_one_step_top5']:.0%} are within 0.01")

    out["episodes"] = records
    C.save_json(out, args.out or f"results/e4a_{args.split}.json")


if __name__ == "__main__":
    main()
