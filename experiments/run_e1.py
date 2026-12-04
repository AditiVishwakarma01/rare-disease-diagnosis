"""E1: does adaptive questioning help?

Arms (all on identical cases, seeds, candidate sets and budget):
  random, static, static_global, greedy_ig, greedy_top5, mcts
plus two seed-only references: seed_only (Bayesian model, no questions) and
jaccard (set similarity on the three seeds).

static_global is the genuine non-adaptive floor (it ignores the shared
candidate pool). greedy_top5 is the confound control: it optimises the same
top-5 mass that MCTS optimises, so greedy_ig vs greedy_top5 isolates the
objective and greedy_top5 vs mcts isolates lookahead.

Example, development-split pilot:
    PYTHONPATH=src python experiments/run_e1.py --n-cases 100 --seeds 3 --workers 4

Final run (frozen parameters, held-out diseases). MCTS is expensive, so it can
run on the first --heavy-cases cases only; every other arm uses all cases:
    PYTHONPATH=src python experiments/run_e1.py --split test --n-cases 1000 \\
        --seeds 5 --heavy-cases 200 --workers 8
"""
from __future__ import annotations

import argparse

import common as C
from bayesian_model import BayesianBeliefModel
from data_loader import load_or_build_kb
from patient_simulator import PatientSimulator

SIM = dict(lam=0.15, eps=0.05, u=0.20, n_seeds=3, seed=20261122)
ARMS = ["random", "static", "static_global", "greedy_ig", "greedy_top5", "mcts"]


def main():
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--depth", type=int, default=3, help="MCTS depth")
    ap.add_argument("--heavy-cases", type=int, default=None,
                    help="run MCTS on only the first N cases (default: all)")
    args = ap.parse_args()

    agent = C.fitted_agent_params()
    run_seeds = C.DEFAULT_RUN_SEEDS[:args.seeds]
    specs = {a: {"type": a} for a in ARMS}
    specs["mcts"] = {"type": "mcts", "simulations": args.sims, "depth": args.depth}

    print(f"E1 split={args.split} cases={args.n_cases} seeds={len(run_seeds)} "
          f"budget={args.budget} agent={agent} mcts={args.sims} sims depth {args.depth}")
    records = C.run_parallel(
        policy_specs=specs, agent=agent, sim_params=SIM, split=args.split,
        n_cases=args.n_cases, run_seeds=run_seeds, budget=args.budget,
        workers=args.workers, heavy=("mcts",), heavy_cases=args.heavy_cases,
        label="E1")

    # Seed-only references (no questions, no policy).
    kb = load_or_build_kb()
    model = BayesianBeliefModel(kb, **agent)
    sim = PatientSimulator(kb, **SIM)
    cases = C.build_cases(sim, C.split_indices(kb, args.split, banner=False),
                          args.n_cases)
    records += C.seed_only_and_jaccard(records, cases, kb, model)

    summary = C.summarize_policies(records, args.budget)
    paired = {}
    for a, b in [("greedy_ig", "random"), ("greedy_ig", "static"),
                 ("greedy_ig", "static_global"), ("greedy_top5", "greedy_ig"),
                 ("mcts", "greedy_ig"), ("mcts", "greedy_top5"),
                 ("greedy_ig", "seed_only")]:
        if a in summary and b in summary:
            paired[f"{a}_minus_{b}"] = C.paired_summary(records, a, b, args.budget)

    out = args.out or f"results/e1_{args.split}.json"
    C.save_json({
        "experiment": "E1",
        "config": {"split": args.split, "n_cases": args.n_cases,
                   "run_seeds": run_seeds, "budget": args.budget,
                   "agent": agent, "sim": SIM, "mcts_simulations": args.sims,
                   "mcts_depth": args.depth, "heavy_cases": args.heavy_cases,
                   "case_seed": C.CASE_SEED},
        "summary": summary, "paired": paired, "episodes": records}, out)

    print(f"\n{'arm':<14}{'n':>5}{'R@1':>8}{'R@5':>8}{'R@10':>8}{'MRR':>8}{'Q->top5':>9}")
    for name, s in summary.items():
        print(f"{name:<14}{s['n_cases']:>5}{s['recall@1']:>8.3f}{s['recall@5']:>8.3f}"
              f"{s['recall@10']:>8.3f}{s['mrr']:>8.3f}"
              f"{s.get('questions_to_top5', float('nan')):>9.2f}")
    print("\nPaired differences (a - b), Recall@5 with 95% case-bootstrap CI")
    for key, tab in paired.items():
        t = tab["recall@5"]
        print(f"  {key:<32}{t['a_minus_b']:+.3f} [{t['ci95_low']:+.3f}, "
              f"{t['ci95_high']:+.3f}]  n={t['n_cases']}")


if __name__ == "__main__":
    main()
