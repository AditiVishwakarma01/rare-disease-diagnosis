"""E4d: depth and noise sweeps for lookahead.

Depth sweep, at the default simulator noise. Depth 1 is greedy information
gain, as in the proposal. MCTS is run at depths in --depths (default 2 and 3).
greedy_top5 is included as the depth-1 arm with the same objective as the
search, so a gain at depth 2 or 3 is not credited to the objective change.

Noise sweep. The simulator flip rate eps_true runs over --noise-levels
(default 0, 0.1, 0.2, 0.3). The agent's assumed flip rate is matched to the
truth (0 is replaced by 0.01, the smallest value in the fit grid), so this
sweep isolates how noise changes the value of lookahead. Mismatch is studied
separately in E3. Arms: greedy_ig, greedy_top5 and MCTS at --noise-depth.

Both sweeps use the same patients in every cell (common.build_cases).

    PYTHONPATH=src python experiments/run_e4d.py --part both --n-cases 60 \\
        --seeds 2 --workers 4
"""
from __future__ import annotations

import argparse

import common as C

BASE_SIM = dict(lam=0.15, eps=0.05, u=0.20, n_seeds=3, seed=20261122)


def run_cell(args, specs, agent, sim, run_seeds, label):
    heavy = tuple(n for n in specs if n.startswith("mcts"))
    records = C.run_parallel(
        policy_specs=specs, agent=agent, sim_params=sim, split=args.split,
        n_cases=args.n_cases, run_seeds=run_seeds, budget=args.budget,
        workers=args.workers, heavy=heavy, label=label)
    summary = C.summarize_policies(records, args.budget)
    paired = {}
    for name in specs:
        if name.startswith("mcts"):
            paired[f"{name}_minus_greedy_ig"] = C.paired_summary(
                records, name, "greedy_ig", args.budget)
            paired[f"{name}_minus_greedy_top5"] = C.paired_summary(
                records, name, "greedy_top5", args.budget)
    cell = {"summary": summary, "paired": paired}
    if args.save_episodes:
        cell["episodes"] = records
    return cell


def main():
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--part", choices=["depth", "noise", "both"], default="both")
    ap.add_argument("--depths", type=lambda t: [int(x) for x in t.split(",")],
                    default=[2, 3])
    ap.add_argument("--noise-levels", type=lambda t: [float(x) for x in t.split(",")],
                    default=[0.0, 0.1, 0.2, 0.3])
    ap.add_argument("--noise-depth", type=int, default=3)
    ap.add_argument("--save-episodes", action="store_true")
    ap.set_defaults(n_cases=60, seeds=2)
    args = ap.parse_args()

    fitted = C.fitted_agent_params()
    run_seeds = C.DEFAULT_RUN_SEEDS[:args.seeds]
    out = {"experiment": "E4d",
           "config": {"split": args.split, "n_cases": args.n_cases,
                      "run_seeds": run_seeds, "budget": args.budget,
                      "fitted_agent": fitted, "base_sim": BASE_SIM,
                      "mcts_simulations": args.sims, "depths": args.depths,
                      "noise_levels": args.noise_levels,
                      "noise_depth": args.noise_depth,
                      "case_seed": C.CASE_SEED}}

    if args.part in ("depth", "both"):
        specs = {"greedy_ig": {"type": "greedy_ig"},
                 "greedy_top5": {"type": "greedy_top5"}}
        for d in args.depths:
            specs[f"mcts_d{d}"] = {"type": "mcts", "simulations": args.sims,
                                   "depth": d}
        out["depth_sweep"] = run_cell(args, specs, fitted, BASE_SIM,
                                      run_seeds, "depth sweep")
        print("\nDepth sweep (depth 1 = greedy)")
        for n, s in out["depth_sweep"]["summary"].items():
            print(f"  {n:<12} R@5={s['recall@5']:.3f} MRR={s['mrr']:.3f} "
                  f"Q->top5={s['questions_to_top5']:.2f}")

    if args.part in ("noise", "both"):
        out["noise_sweep"] = []
        for eps in args.noise_levels:
            agent = {**fitted, "eps": eps if eps > 0 else 0.01}
            specs = {"greedy_ig": {"type": "greedy_ig"},
                     "greedy_top5": {"type": "greedy_top5"},
                     f"mcts_d{args.noise_depth}": {
                         "type": "mcts", "simulations": args.sims,
                         "depth": args.noise_depth}}
            cell = run_cell(args, specs, agent, {**BASE_SIM, "eps": eps},
                            run_seeds, f"noise eps={eps}")
            out["noise_sweep"].append({"eps_true": eps,
                                       "eps_assumed": agent["eps"], **cell})
            print(f"\neps={eps}")
            for n, s in cell["summary"].items():
                print(f"  {n:<12} R@5={s['recall@5']:.3f} MRR={s['mrr']:.3f}")

    C.save_json(out, args.out or f"results/e4d_{args.split}.json")


if __name__ == "__main__":
    main()
