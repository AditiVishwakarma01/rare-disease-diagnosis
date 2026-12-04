"""E4c: the exact depth-2 expectimax ceiling.

Exact expectimax enumerates all three responses to two consecutive questions
over the same candidate sets, so no depth-2 search over those candidates can
beat it on its own objective (expected top-5 mass after two questions). It is
therefore the ceiling for what two-step lookahead can buy, and MCTS is the
scalable approximation measured against it.

Arms, all on identical cases:
  greedy_ig      one-step, entropy objective
  greedy_top5    one-step, top-5 mass objective (same objective as the search)
  mcts_d2        MCTS at depth 2, the one expectimax can be compared to directly
  mcts_d3        MCTS at depth 3, the configuration in the proposal
  expectimax     exact depth 2

Reading the output:
  * expectimax - greedy_top5   what exact two-step lookahead adds when the
                               objective is held fixed
  * expectimax - greedy_ig     the same, plus the change of objective
  * mcts_d2 vs expectimax      how close the search gets to its ceiling
  * share of the ceiling gap closed by MCTS is reported only when the ceiling
    gap is itself positive and its interval excludes zero; otherwise the
    ratio is not meaningful and is left out.

    PYTHONPATH=src python experiments/run_e4c.py --n-cases 100 --seeds 2 --workers 4
"""
from __future__ import annotations

import argparse

import common as C

SIM = dict(lam=0.15, eps=0.05, u=0.20, n_seeds=3, seed=20261122)


def main():
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--no-d3", action="store_true", help="skip MCTS depth 3")
    ap.set_defaults(n_cases=100, seeds=2, budget=15)
    args = ap.parse_args()

    agent = C.fitted_agent_params()
    run_seeds = C.DEFAULT_RUN_SEEDS[:args.seeds]
    specs = {
        "greedy_ig": {"type": "greedy_ig"},
        "greedy_top5": {"type": "greedy_top5"},
        "mcts_d2": {"type": "mcts", "simulations": args.sims, "depth": 2},
        "expectimax": {"type": "expectimax"},
    }
    if not args.no_d3:
        specs["mcts_d3"] = {"type": "mcts", "simulations": args.sims, "depth": 3}
    heavy = tuple(n for n in specs if n.startswith(("mcts", "expect")))

    print(f"E4c split={args.split} cases={args.n_cases} seeds={len(run_seeds)} "
          f"budget={args.budget} arms={list(specs)}")
    records = C.run_parallel(
        policy_specs=specs, agent=agent, sim_params=SIM, split=args.split,
        n_cases=args.n_cases, run_seeds=run_seeds, budget=args.budget,
        workers=args.workers, heavy=heavy, label="E4c")

    summary = C.summarize_policies(records, args.budget)
    pairs = [("expectimax", "greedy_top5"), ("expectimax", "greedy_ig"),
             ("mcts_d2", "greedy_ig"), ("mcts_d2", "expectimax"),
             ("greedy_top5", "greedy_ig")]
    if "mcts_d3" in specs:
        pairs += [("mcts_d3", "greedy_ig"), ("mcts_d3", "expectimax")]
    paired = {f"{a}_minus_{b}": C.paired_summary(records, a, b, args.budget)
              for a, b in pairs}

    # Fraction of the ceiling gap that MCTS closes, only when the gap is real.
    gap_closed = {}
    ceil = paired["expectimax_minus_greedy_ig"]
    for arm in [n for n in ("mcts_d2", "mcts_d3") if n in specs]:
        got = paired[f"{arm}_minus_greedy_ig"]
        gap_closed[arm] = {}
        for m in ("recall@5", "mrr", "questions_to_top5"):
            c = ceil[m]
            if c["ci95_low"] > 0 or c["ci95_high"] < 0:
                gap_closed[arm][m] = got[m]["a_minus_b"] / c["a_minus_b"]
            else:
                gap_closed[arm][m] = None      # ceiling gap not distinguishable from 0

    C.save_json({"experiment": "E4c",
                 "config": {"split": args.split, "n_cases": args.n_cases,
                            "run_seeds": run_seeds, "budget": args.budget,
                            "agent": agent, "sim": SIM,
                            "mcts_simulations": args.sims},
                 "summary": summary, "paired": paired,
                 "share_of_ceiling_gap_closed_by_mcts": gap_closed,
                 "episodes": records},
                args.out or f"results/e4c_{args.split}.json")

    print(f"\n{'arm':<13}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'MRR':>7}{'Q->top5':>9}")
    for n, s in summary.items():
        print(f"{n:<13}{s['recall@1']:>7.3f}{s['recall@5']:>7.3f}"
              f"{s['recall@10']:>7.3f}{s['mrr']:>7.3f}{s['questions_to_top5']:>9.2f}")
    print("\nPaired a - b (Recall@5, MRR), 95% case-bootstrap CI")
    for key, tab in paired.items():
        r5, mr = tab["recall@5"], tab["mrr"]
        print(f"  {key:<30} R@5 {r5['a_minus_b']:+.3f} [{r5['ci95_low']:+.3f},"
              f"{r5['ci95_high']:+.3f}]  MRR {mr['a_minus_b']:+.3f} "
              f"[{mr['ci95_low']:+.3f},{mr['ci95_high']:+.3f}]")
    print("\nShare of the expectimax-over-greedy gap closed by MCTS:", gap_closed)


if __name__ == "__main__":
    main()
