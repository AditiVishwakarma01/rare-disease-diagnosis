"""E4c on the MCTS development pilot: exact depth-2 expectimax, paired with the
recorded greedy and MCTS arms of results/mcts_dev_fastcand.json.

    PYTHONPATH=src python experiments/run_e4c_dev_pilot.py

The pilot file was not written by any runner in the repo (run_mcts_dev_quick.py
writes mcts_dev_quick.json with the plain CandidateGenerator). Its setup is
rebuilt from the file's own config and run_mcts_dev_quick.py's case recipe,
and every piece is checked against the file before anything is computed:

  1. cases     30 distinct dev diseases, cases drawn in order from one
               generator seeded 20261205. Diseases and seeds must match all
               360 recorded episodes.
  2. pipeline  greedy_ig and greedy_top5 are rerun with FastCandidateGenerator
               and must reproduce the recorded asked lists and rank traces
               exactly. This proves the candidate sets and answer streams
               match, so expectimax episodes are paired with the recorded ones.
  3. MCTS      not rerun as an arm. Its outcome metrics come from the file.
               For cost only, each recorded MCTS episode is replayed: at each
               recorded state MCTS is called and timed, its choice is compared
               with the recorded question, and the RECORDED answer is applied.
               The replayed choices are discarded.

Writes results/e4c_dev_pilot.json (not e4c_dev.json, which is run_e4c.py's default).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from bayesian_model import BayesianBeliefModel
from data_loader import load_or_build_kb, splits
from evaluation import episode_rngs, run_episode
from expectimax import Depth2ExpectimaxPolicy
from fast_candidates import FastCandidateGenerator
from information_gain import greedy_choice, greedy_choice_top5
from mcts import MCTSPolicy
from metrics import bootstrap_ci, paired_delta_ci, questions_to_top5, rank_of
from patient_simulator import PatientSimulator

PILOT = Path("results/mcts_dev_fastcand.json")
OUT = Path("results/e4c_dev_pilot.json")
CASE_SEED = 20261204
N_BOOT = 1000          # same as the pilot, so recorded intervals reproduce
BOOT_SEED = 20261223   # the pilot's paired-delta seed


class Timed:
    """Times each decision and logs what greedy_ig and greedy_top5 would ask
    in the same state from the same candidates. The log never affects the
    episode."""

    def __init__(self, inner):
        self.inner = inner
        self.log = []

    def __call__(self, model, belief, candidates, rng, asked):
        t0 = time.perf_counter()
        q = self.inner(model, belief, candidates, rng, asked)
        dt = time.perf_counter() - t0
        if q is not None:
            self.log.append({"seconds": dt, "chosen": q,
                             "greedy_ig": greedy_choice(model, belief, candidates),
                             "greedy_top5": greedy_choice_top5(model, belief, candidates)})
        return q


def build(pilot_cfg):
    kb = load_or_build_kb()
    dev, _ = splits(kb)
    n = pilot_cfg["n_cases"]
    chosen = np.random.default_rng(CASE_SEED).choice(dev, size=n, replace=False)
    case_rng = np.random.default_rng(CASE_SEED + 1)
    sp = pilot_cfg["sim_params"]
    sim = PatientSimulator(kb, lam=sp["lam"], eps=sp["eps"], u=sp["u"],
                           n_seeds=sp["n_seeds"], seed=20261122)
    cases = [sim.case(int(d), rng=case_rng) for d in chosen]
    model = BayesianBeliefModel(kb, **pilot_cfg["model_params"])
    return kb, sim, cases, model, FastCandidateGenerator(kb, model)


def run_arm(policy, cases, model, candgen, sim, budget, run_seeds, k):
    recs = []
    for rs in run_seeds:
        for ci, case in enumerate(cases):
            a_rng, p_rng, c_rng = episode_rngs(rs, ci)
            candgen.rng = c_rng
            n0 = len(policy.log)
            _, trace, asked = run_episode(case, model, policy, candgen, sim,
                                          budget, a_rng, p_rng, k=k)
            recs.append({"run_seed": rs, "case_idx": ci,
                         "disease_id": case.disease_id, "seeds": list(case.seeds),
                         "asked": [[q, r] for q, r in asked],
                         "rank_trace": [float(x) for x in trace],
                         "final_rank": float(trace[-1]),
                         "decisions": policy.log[n0:]})
    return recs


def replay_mcts(rec_eps, cases, model, candgen, budget, k, sims, depth):
    """Time MCTS at each recorded MCTS state. Recorded answers drive the
    belief; replayed choices are only compared and discarded."""
    mcts = MCTSPolicy(candgen, simulations=sims, depth=depth, candidate_k=k)
    out = []
    for e in rec_eps:
        case = cases[e["case_idx"]]
        _, p_rng, c_rng = episode_rngs(e["run_seed"], e["case_idx"])
        candgen.rng = c_rng
        b = model.prior()
        for s in case.seeds:
            b = model.belief_update(b, s, "present")
        context = [(s, "present") for s in case.seeds]
        for q_rec, r_rec in e["asked"]:
            cands = candgen(b, context, k=k)
            t0 = time.perf_counter()
            q = mcts(model, b, cands, p_rng, context)
            dt = time.perf_counter() - t0
            out.append({"seconds": dt, "replayed": q, "recorded": q_rec,
                        "greedy_ig": greedy_choice(model, b, cands),
                        "greedy_top5": greedy_choice_top5(model, b, cands)})
            b = model.belief_update(b, q_rec, r_rec)
            context.append((q_rec, r_rec))
    return out


def per_case(eps, n_cases, fn):
    g = [[] for _ in range(n_cases)]
    for e in eps:
        g[e["case_idx"]].append(fn(e))
    return np.array([np.mean(v) for v in g])


def metric_fns(budget):
    return {
        "questions_to_top5": lambda e: questions_to_top5(e["rank_trace"], cap=budget),
        "recall@5": lambda e: float(e["final_rank"] <= 5),
        "recall@1": lambda e: float(e["final_rank"] <= 1),
    }


def main():
    pilot = json.loads(PILOT.read_text())
    cfg = pilot["config"]
    budget, k, run_seeds, n = cfg["budget"], cfg["k"], cfg["run_seeds"], cfg["n_cases"]
    kb, sim, cases, model, candgen = build(cfg)

    rec = {name: sorted([e for e in pilot["episodes"] if e["policy"] == name],
                        key=lambda e: (e["run_seed"], e["case_idx"]))
           for name in ("greedy_ig", "greedy_top5", "mcts")}

    # 1. cases
    for e in pilot["episodes"]:
        c = cases[e["case_idx"]]
        assert (c.disease_id, list(c.seeds)) == (e["disease_id"], e["seeds"]), e["case_idx"]
    print(f"check 1: {len(pilot['episodes'])} recorded episodes match the rebuilt cases")

    # 2. pipeline: greedy arms reproduce exactly
    timed = {}
    for name, fn in (("greedy_ig", greedy_choice), ("greedy_top5", greedy_choice_top5)):
        pol = Timed(lambda m, b, c, r, a, fn=fn: fn(m, b, c) if c else None)
        mine = run_arm(pol, cases, model, candgen, sim, budget, run_seeds, k)
        for a, b in zip(mine, rec[name]):
            assert (a["run_seed"], a["case_idx"]) == (b["run_seed"], b["case_idx"])
            assert a["asked"] == b["asked"] and a["rank_trace"] == b["rank_trace"], \
                (name, a["run_seed"], a["case_idx"])
        timed[name] = mine
        print(f"check 2: {name} reproduces all {len(mine)} recorded episodes exactly")

    # 3. expectimax, new arm
    t0 = time.perf_counter()
    ex = Timed(Depth2ExpectimaxPolicy(candgen, candidate_k=k))
    ex_eps = run_arm(ex, cases, model, candgen, sim, budget, run_seeds, k)
    print(f"expectimax: {len(ex_eps)} episodes in {time.perf_counter() - t0:.0f}s")

    # 4. MCTS cost replay
    t0 = time.perf_counter()
    mr = replay_mcts(rec["mcts"], cases, model, candgen, budget, k,
                     cfg["mcts_simulations"], cfg["mcts_depth"])
    print(f"mcts replay: {len(mr)} decisions in {time.perf_counter() - t0:.0f}s, "
          f"replayed choice equals recorded on {sum(d['replayed'] == d['recorded'] for d in mr)}")

    arms = {"greedy_ig": rec["greedy_ig"], "greedy_top5": rec["greedy_top5"],
            "mcts": rec["mcts"], "expectimax": ex_eps}
    fns = metric_fns(budget)
    vals = {a: {m: per_case(eps, n, f) for m, f in fns.items()} for a, eps in arms.items()}

    summary = {}
    for a in arms:
        summary[a] = {}
        for m in fns:
            est, lo, hi = bootstrap_ci(vals[a][m], n_boot=N_BOOT, seed=20261222)
            summary[a][m] = {"estimate": est, "ci95_low": lo, "ci95_high": hi}
        summary[a]["top5_censored_frac"] = float(np.mean(
            [all(r > 5 for r in e["rank_trace"]) for e in arms[a]]))

    pairs = [("mcts", "greedy_ig"), ("expectimax", "greedy_ig"),
             ("expectimax", "mcts"), ("expectimax", "greedy_top5"),
             ("greedy_top5", "greedy_ig")]
    paired = {}
    for a, b in pairs:
        paired[f"{a}_minus_{b}"] = {}
        for m in fns:
            d, lo, hi = paired_delta_ci(vals[a][m], vals[b][m], n_boot=N_BOOT, seed=BOOT_SEED)
            diff = vals[a][m] - vals[b][m]
            paired[f"{a}_minus_{b}"][m] = {
                "a_minus_b": d, "ci95_low": lo, "ci95_high": hi,
                "cases_a_better": int(np.sum(diff < 0) if m == "questions_to_top5" else np.sum(diff > 0)),
                "cases_tied": int(np.sum(diff == 0)),
                "cases_b_better": int(np.sum(diff > 0) if m == "questions_to_top5" else np.sum(diff < 0)),
                "better_when": "lower" if m == "questions_to_top5" else "higher"}

    ex_dec = [d for e in ex_eps for d in e["decisions"]]
    first = [e["decisions"][0] for e in ex_eps if e["decisions"]]
    divergence = {
        "expectimax_vs_greedy_ig_steps": [sum(d["chosen"] != d["greedy_ig"] for d in ex_dec), len(ex_dec)],
        "expectimax_vs_greedy_ig_first_question": [sum(d["chosen"] != d["greedy_ig"] for d in first), len(first)],
        "expectimax_vs_greedy_top5_steps": [sum(d["chosen"] != d["greedy_top5"] for d in ex_dec), len(ex_dec)],
        "mcts_vs_greedy_ig_steps_replayed": [sum(d["recorded"] != d["greedy_ig"] for d in mr), len(mr)],
        "mcts_vs_greedy_top5_steps_replayed": [sum(d["recorded"] != d["greedy_top5"] for d in mr), len(mr)],
    }

    def cost(ds):
        s = np.array([d["seconds"] for d in ds])
        return {"n_decisions": int(s.size), "mean_s": float(s.mean()),
                "median_s": float(np.median(s)), "p95_s": float(np.percentile(s, 95)),
                "max_s": float(s.max())}
    timing = {"greedy_ig": cost([d for e in timed["greedy_ig"] for d in e["decisions"]]),
              "greedy_top5": cost([d for e in timed["greedy_top5"] for d in e["decisions"]]),
              "mcts": {**cost(mr), "source": "replay of recorded states, choices discarded"},
              "expectimax": cost(ex_dec)}

    out = {
        "experiment": "E4c development pilot: exact depth-2 expectimax ceiling",
        "config": {**cfg, "pilot_file": str(PILOT), "case_seed": CASE_SEED,
                   "case_rng_seed": CASE_SEED + 1, "expectimax_candidate_k": k,
                   "bootstrap_replicates": N_BOOT, "bootstrap_seed": BOOT_SEED,
                   "bootstrap_unit": "case; average over the two run seeds within each case"},
        "checks": {"cases_match_pilot": True,
                   "greedy_ig_reproduces_pilot_exactly": True,
                   "greedy_top5_reproduces_pilot_exactly": True,
                   "mcts_replay_matches_recorded_choice":
                       [sum(d["replayed"] == d["recorded"] for d in mr), len(mr)]},
        "summary": summary, "paired": paired, "divergence": divergence,
        "wall_clock_per_decision": timing,
        "episodes": {"expectimax": ex_eps},
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT}")
    print(json.dumps({"summary": summary, "paired": paired, "divergence": divergence,
                      "timing": timing, "checks": out["checks"]}, indent=1))


if __name__ == "__main__":
    main()
