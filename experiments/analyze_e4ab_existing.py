#!/usr/bin/env python3
"""Analyze E4a/E4b from an existing development pilot; runs no simulations."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from metrics import questions_to_top5


ROOT = Path.cwd()
INPUT = ROOT / "results" / "mcts_dev_fastcand.json"
OUT_JSON = ROOT / "results" / "e4ab_dev_analysis.json"
OUT_CSV = ROOT / "results" / "e4b_case_deltas.csv"
OUT_PNG = ROOT / "results" / "e4b_case_delta_histogram.png"


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(f"Expected existing pilot file: {INPUT}")

    data = json.loads(INPUT.read_text())
    config = data.get("config", {})
    episodes = data.get("episodes", [])
    if not episodes:
        raise ValueError("No episode records found in the input JSON")

    by_key = {
        (e["policy"], int(e["run_seed"]), int(e["case_idx"])): e
        for e in episodes
    }
    pair_keys = sorted({(int(e["run_seed"]), int(e["case_idx"])) for e in episodes})

    # E4a: first decision compares the same initial case/belief. Later
    # positions are paired trajectory decisions; the histories may differ.
    first_compared = first_disagree = 0
    step_compared = step_disagree = 0
    by_step: dict[int, list[int]] = defaultdict(lambda: [0, 0])

    # E4b: average run-seed results within each case, then compare policies.
    q_by_case: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: {"mcts": [], "greedy_ig": []}
    )

    for seed, case_idx in pair_keys:
        greedy = by_key.get(("greedy_ig", seed, case_idx))
        mcts = by_key.get(("mcts", seed, case_idx))
        if greedy is None or mcts is None:
            continue

        g_asked = greedy.get("asked", [])
        m_asked = mcts.get("asked", [])
        if g_asked and m_asked:
            first_compared += 1
            if g_asked[0][0] != m_asked[0][0]:
                first_disagree += 1

        for step, (g_item, m_item) in enumerate(zip(g_asked, m_asked), start=1):
            step_compared += 1
            by_step[step][1] += 1
            if g_item[0] != m_item[0]:
                step_disagree += 1
                by_step[step][0] += 1

        q_by_case[case_idx]["mcts"].append(
            questions_to_top5(mcts.get("rank_trace", []))
        )
        q_by_case[case_idx]["greedy_ig"].append(
            questions_to_top5(greedy.get("rank_trace", []))
        )

    case_rows = []
    for case_idx in sorted(q_by_case):
        values = q_by_case[case_idx]
        if not values["mcts"] or not values["greedy_ig"]:
            continue
        mcts_mean = float(np.mean(values["mcts"]))
        greedy_mean = float(np.mean(values["greedy_ig"]))
        case_rows.append({
            "case_idx": case_idx,
            "mcts_questions_to_top5": mcts_mean,
            "greedy_questions_to_top5": greedy_mean,
            "mcts_minus_greedy": mcts_mean - greedy_mean,
            "n_run_seeds": min(len(values["mcts"]), len(values["greedy_ig"])),
        })

    deltas = np.asarray([r["mcts_minus_greedy"] for r in case_rows], dtype=float)
    if len(deltas) == 0:
        raise ValueError("No matched case-level MCTS/Greedy pairs found")

    delta_counts = Counter(str(float(x)) for x in deltas)
    saved_ci = (
        data.get("paired_mcts_minus_greedy_ci95", {})
        .get("questions_to_top5", {})
    )

    summary = {
        "source_file": str(INPUT.relative_to(ROOT)),
        "purpose": config.get("purpose"),
        "split": config.get("split"),
        "n_cases_config": config.get("n_cases"),
        "run_seeds": config.get("run_seeds"),
        "budget": config.get("budget"),
        "mcts_simulations": config.get("mcts_simulations"),
        "mcts_depth": config.get("mcts_depth"),
        "E4a": {
            "first_decision_disagreements": first_disagree,
            "first_decisions_compared": first_compared,
            "first_decision_disagreement_rate": (
                first_disagree / first_compared if first_compared else None
            ),
            "paired_trajectory_step_disagreements": step_disagree,
            "paired_trajectory_steps_compared": step_compared,
            "paired_trajectory_step_disagreement_rate": (
                step_disagree / step_compared if step_compared else None
            ),
            "disagreement_by_step": {
                str(k): {
                    "disagreements": v[0],
                    "compared": v[1],
                    "rate": v[0] / v[1] if v[1] else None,
                }
                for k, v in sorted(by_step.items())
            },
            "interpretation_note": (
                "The first-decision comparison is at the same initial case/belief. "
                "Later aligned positions compare paired trajectories whose beliefs "
                "may differ after earlier questions diverge."
            ),
        },
        "E4b": {
            "matched_cases": len(case_rows),
            "delta_definition": "MCTS questions_to_top5 minus Greedy IG questions_to_top5; positive means MCTS used more questions",
            "mean_delta_supplementary": float(np.mean(deltas)),
            "median_delta": float(np.median(deltas)),
            "negative_cases_mcts_used_fewer": int(np.sum(deltas < 0)),
            "tie_cases": int(np.sum(deltas == 0)),
            "positive_cases_mcts_used_more": int(np.sum(deltas > 0)),
            "histogram_counts": dict(delta_counts),
            "saved_paired_case_bootstrap_ci95": saved_ci,
            "reporting_note": "The case-level histogram is primary; the mean is supplementary.",
        },
        "case_deltas": case_rows,
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(case_rows[0].keys()))
        writer.writeheader()
        writer.writerows(case_rows)

    plt.figure()
    plt.hist(deltas, bins="auto", edgecolor="black")
    plt.xlabel("MCTS minus Greedy IG questions to top five")
    plt.ylabel("Number of development cases")
    plt.title("E4b: paired case-level differences (development pilot)")
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=200)
    plt.close()

    print("E4a/E4b DEVELOPMENT-ONLY ANALYSIS COMPLETE")
    print("Source:", INPUT)
    print("Split:", config.get("split"), "Purpose:", config.get("purpose"))
    print("E4a first decision:", first_disagree, "/", first_compared,
          f"({first_disagree / first_compared:.1%})" if first_compared else "(n/a)")
    print("E4a aligned trajectory steps:", step_disagree, "/", step_compared,
          f"({step_disagree / step_compared:.1%})" if step_compared else "(n/a)")
    print("E4b matched cases:", len(case_rows))
    print("E4b delta counts (negative/tie/positive):",
          int(np.sum(deltas < 0)), int(np.sum(deltas == 0)), int(np.sum(deltas > 0)))
    print("E4b histogram counts:", dict(delta_counts))
    print("E4b supplementary mean delta:", round(float(np.mean(deltas)), 4))
    print("Saved:", OUT_JSON)
    print("Saved:", OUT_CSV)
    print("Saved:", OUT_PNG)
    print("Reminder: these are development-pilot analyses, not held-out final results.")


if __name__ == "__main__":
    main()
