"""E4b: paired per-case differences in questions to the top five.

A mean can hide the shape of the effect: a small average gain can be a few big
wins and many losses, or the reverse. This script reports the whole
distribution of per-case differences as a histogram, plus how many cases
improve, tie or get worse, and a two-sided sign test on the non-ties.

Input is any results file with a top-level "episodes" list (E1 or E4c).
For each case the metric is questions_to_top5 averaged over run seeds, then
difference = A - B, so a NEGATIVE value means A needs fewer questions.

    PYTHONPATH=src python experiments/run_e4b.py --in results/e1_test.json \\
        --a mcts --b greedy_ig
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common as C


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", default="results/e1_dev.json")
    ap.add_argument("--a", default="mcts")
    ap.add_argument("--b", default="greedy_ig")
    ap.add_argument("--metric", default="questions_to_top5",
                    choices=list(C.METRICS))
    ap.add_argument("--out-prefix", default=None)
    args = ap.parse_args()

    data = json.loads(Path(args.inp).read_text())
    budget = data["config"]["budget"]
    records = data["episodes"]
    d, cases = C.paired_values(records, args.a, args.b, args.metric, budget)
    if len(d) == 0:
        raise SystemExit(f"No shared cases for {args.a} and {args.b} in {args.inp}")

    n_better = int((d < 0).sum()) if args.metric == "questions_to_top5" else int((d > 0).sum())
    n_worse = int((d > 0).sum()) if args.metric == "questions_to_top5" else int((d < 0).sum())
    n_tie = int((d == 0).sum())
    est, lo, hi = C.paired_delta_ci(d, np.zeros_like(d), seed=20261224)

    p_sign = None
    try:
        from scipy.stats import binomtest
        if n_better + n_worse:
            p_sign = float(binomtest(n_better, n_better + n_worse, 0.5).pvalue)
    except ImportError:
        pass

    summary = {
        "experiment": "E4b", "input": args.inp, "a": args.a, "b": args.b,
        "metric": args.metric, "difference": "a minus b, case-level, mean over run seeds",
        "n_cases": len(d), "mean": est, "ci95_low": lo, "ci95_high": hi,
        "median": float(np.median(d)),
        "a_better": n_better, "ties": n_tie, "a_worse": n_worse,
        "share_a_better": n_better / len(d), "share_ties": n_tie / len(d),
        "share_a_worse": n_worse / len(d),
        "sign_test_p": p_sign,
        "quantiles": {str(q): float(np.quantile(d, q))
                      for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
    }

    prefix = args.out_prefix or f"results/e4b_{args.a}_vs_{args.b}"
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    Path(prefix + ".json").write_text(json.dumps(summary, indent=1))

    print(f"{args.a} minus {args.b}, {args.metric}, {len(d)} paired cases")
    print(f"  mean {est:+.3f} [{lo:+.3f}, {hi:+.3f}], median {summary['median']:+.3f}")
    print(f"  {args.a} better in {n_better} cases ({n_better / len(d):.0%}), "
          f"tied in {n_tie} ({n_tie / len(d):.0%}), worse in {n_worse} "
          f"({n_worse / len(d):.0%})")
    if p_sign is not None:
        print(f"  sign test p = {p_sign:.3g}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: histogram not drawn (summary saved).")
        return
    lim = max(1.0, float(np.ceil(np.abs(d).max())))
    bins = np.linspace(-lim, lim, int(2 * lim * 2) + 1)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    ax.hist(d, bins=bins, color="#4C72B0", edgecolor="white")
    ax.axvline(0, color="black", lw=1)
    ax.axvline(est, color="#C44E52", lw=1.5, ls="--",
               label=f"mean {est:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    unit = "questions to top five" if args.metric == "questions_to_top5" else args.metric
    ax.set_xlabel(f"{args.a} minus {args.b}, per-case {unit}"
                  + ("  (negative favours " + args.a + ")"
                     if args.metric == "questions_to_top5" else ""))
    ax.set_ylabel("cases")
    ax.set_title(f"{args.a} vs {args.b}: better {n_better}, tied {n_tie}, worse {n_worse}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(prefix + ".png")
    print(f"Saved {prefix}.png and {prefix}.json")


if __name__ == "__main__":
    main()
