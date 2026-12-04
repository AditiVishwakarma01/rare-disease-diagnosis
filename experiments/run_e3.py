"""E3: tolerance to imperfect answers.

Part 1, true versus assumed noise. The simulated clinician flips answers with
rate eps_true in {0, 0.1, 0.2, 0.3}. The agent's belief model assumes a flip
rate eps_assumed from its own grid. Cells where the two differ show what a
mis-specified noise model costs. The cases are the same patients in every
cell (see common.build_cases), so cells are paired.

Part 2, number of seed phenotypes k in {1, 3, 5}, at the default noise.

Policies are the cheap ones (random, static, greedy_ig) by default; pass
--with-mcts to add MCTS on the first --heavy-cases cases.

Example pilot:
    PYTHONPATH=src python experiments/run_e3.py --n-cases 60 --seeds 2 --workers 4
Final:
    PYTHONPATH=src python experiments/run_e3.py --split test --n-cases 300 \\
        --seeds 3 --workers 8
"""
from __future__ import annotations

import argparse

import common as C

BASE_SIM = dict(lam=0.15, eps=0.05, u=0.20, n_seeds=3, seed=20261122)


def floats(text):
    return [float(x) for x in text.split(",")]


def run_cell(args, specs, agent, sim, run_seeds, label):
    records = C.run_parallel(
        policy_specs=specs, agent=agent, sim_params=sim, split=args.split,
        n_cases=args.n_cases, run_seeds=run_seeds, budget=args.budget,
        workers=args.workers, heavy=("mcts",), heavy_cases=args.heavy_cases,
        label=label, verbose=not args.quiet)
    summary = C.summarize_policies(records, args.budget)
    paired = {}
    if "greedy_ig" in summary and "random" in summary:
        paired["greedy_ig_minus_random"] = C.paired_summary(
            records, "greedy_ig", "random", args.budget)
    if "mcts" in summary and "greedy_ig" in summary:
        paired["mcts_minus_greedy_ig"] = C.paired_summary(
            records, "mcts", "greedy_ig", args.budget)
    cell = {"summary": summary, "paired": paired}
    if args.save_episodes:
        cell["episodes"] = records
    return cell


def main():
    ap = C.add_common_args(argparse.ArgumentParser(
        description=__doc__.split("\n")[0]))
    ap.add_argument("--true-eps", type=floats, default=[0.0, 0.1, 0.2, 0.3])
    ap.add_argument("--assumed-eps", type=floats,
                    default=[0.05, 0.1, 0.2, 0.3])
    ap.add_argument("--k-values", type=lambda t: [int(x) for x in t.split(",")],
                    default=[1, 3, 5])
    ap.add_argument("--with-mcts", action="store_true")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--heavy-cases", type=int, default=None)
    ap.add_argument("--save-episodes", action="store_true",
                    help="store every episode (large file)")
    ap.add_argument("--quiet", action="store_true")
    ap.set_defaults(n_cases=60, seeds=2)
    args = ap.parse_args()

    fitted = C.fitted_agent_params()
    run_seeds = C.DEFAULT_RUN_SEEDS[:args.seeds]
    specs = {n: {"type": n} for n in ("random", "static", "greedy_ig")}
    if args.with_mcts:
        specs["mcts"] = {"type": "mcts", "simulations": args.sims,
                         "depth": args.depth}

    print(f"E3 split={args.split} cases={args.n_cases} seeds={len(run_seeds)} "
          f"budget={args.budget} policies={list(specs)}")
    results = {"noise_grid": [], "k_sweep": []}

    for eps_true in args.true_eps:
        for eps_assumed in args.assumed_eps:
            agent = {**fitted, "eps": eps_assumed}
            sim = {**BASE_SIM, "eps": eps_true}
            cell = run_cell(args, specs, agent, sim, run_seeds,
                            f"true={eps_true} assumed={eps_assumed}")
            results["noise_grid"].append(
                {"eps_true": eps_true, "eps_assumed": eps_assumed, **cell})
            g = cell["summary"]["greedy_ig"]
            print(f"  true={eps_true:<4} assumed={eps_assumed:<5} "
                  f"greedy R@5={g['recall@5']:.3f} MRR={g['mrr']:.3f}")

    for k in args.k_values:
        sim = {**BASE_SIM, "n_seeds": k}
        cell = run_cell(args, specs, fitted, sim, run_seeds, f"k={k}")
        results["k_sweep"].append({"k_seeds": k, **cell})
        g = cell["summary"]["greedy_ig"]
        print(f"  k={k} greedy R@5={g['recall@5']:.3f} MRR={g['mrr']:.3f}")

    out = args.out or f"results/e3_{args.split}.json"
    C.save_json({"experiment": "E3",
                 "config": {"split": args.split, "n_cases": args.n_cases,
                            "run_seeds": run_seeds, "budget": args.budget,
                            "fitted_agent": fitted, "base_sim": BASE_SIM,
                            "true_eps": args.true_eps,
                            "assumed_eps": args.assumed_eps,
                            "k_values": args.k_values,
                            "case_seed": C.CASE_SEED},
                 **results}, out)


if __name__ == "__main__":
    main()
