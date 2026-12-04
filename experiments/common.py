"""Shared plumbing for the E1, E3 and E4 runners.

Run every script from the repository root with the source folder on the path:

    PYTHONPATH=src python experiments/run_e1.py --help

What lives here
  * build_cases        fixed, paired cases (one RNG stream per case)
  * run_parallel       the same episode loop as evaluation.run_experiment,
                       spread over worker processes
  * case_table         per-case metric values for bootstrap intervals
  * paired_summary     paired policy A minus policy B with a case bootstrap

Why a parallel runner instead of evaluation.run_experiment: MCTS costs about
1 to 15 seconds per episode, so 1000 cases x 5 seeds does not finish serially.
Each worker rebuilds the knowledge base, model, candidate generator and
policies once, then pulls (policy, run_seed, case) tasks. Episodes call
evaluation.run_episode and evaluation.episode_rngs unchanged, so a record
produced here is identical to one from run_experiment for the same inputs.

Held-out test diseases are used only when --split test is passed. Parameters
are always read from the development fit files, never fitted here.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from bayesian_model import BayesianBeliefModel
from candidates import CandidateGenerator
from data_loader import load_or_build_kb, splits
from evaluation import episode_rngs, run_episode
from expectimax import Depth2ExpectimaxPolicy
from information_gain import (greedy_choice, greedy_choice_top5, info_gain,
                              top5_mass)
from interfaces import RESPONSES
from mcts import MCTSPolicy
from metrics import bootstrap_ci, paired_delta_ci, questions_to_top5, rank_of, summarize
from patient_simulator import PatientSimulator
from policies import (StaticGlobalPolicy, StaticPolicy, greedy_ig,
                      greedy_top5, random_policy)

FIT_PATH = Path("results/fitted_params_dev.json")
U_SENS_PATH = Path("results/u_sensitivity_dev.json")

CASE_SEED = 20261204
DEFAULT_RUN_SEEDS = [20261204, 20261205, 20261206, 20261207, 20261208]


# --------------------------------------------------------------------------
# Parameters and cases
# --------------------------------------------------------------------------
def fitted_agent_params() -> dict:
    """beta, eps, u chosen on development cases (fit.py plus u sensitivity)."""
    fit = json.loads(FIT_PATH.read_text())["best_parameters"]
    u = float(json.loads(U_SENS_PATH.read_text())["best"]["u"])
    return {"beta": float(fit["beta"]), "eps": float(fit["eps"]), "u": u}


def split_indices(kb, split: str, banner: bool = True):
    dev_idx, test_idx = splits(kb)
    if np.intersect1d(dev_idx, test_idx).size:
        raise RuntimeError("Development and test disease splits overlap")
    if split == "dev":
        return dev_idx
    if split == "test":
        if not banner:
            return test_idx
        print("=" * 70)
        print("HELD-OUT TEST SPLIT. Parameters are frozen from development.")
        print("Do not tune anything on what this run prints.")
        print("=" * 70)
        return test_idx
    raise ValueError(f"split must be 'dev' or 'test', got {split!r}")


def build_cases(sim: PatientSimulator, disease_pool, n_cases: int,
                case_seed: int = CASE_SEED):
    """n_cases distinct diseases, one case each.

    Every case draws from its own generator, SeedSequence([case_seed, 1, i]).
    Case i therefore has the same sampled phenotypes and spurious terms under
    any simulator eps or u, and changing n_seeds changes only how many seeds
    are drawn (they are drawn last). That pairing is what lets E3 and E4d
    compare noise levels and seed counts on the same patients.
    """
    if n_cases > len(disease_pool):
        raise ValueError(f"n_cases={n_cases} exceeds pool size {len(disease_pool)}")
    chosen = np.random.default_rng(case_seed).choice(
        disease_pool, size=n_cases, replace=False)
    return [
        sim.case(int(d), rng=np.random.default_rng(
            np.random.SeedSequence([case_seed, 1, i])))
        for i, d in enumerate(chosen)
    ]


# --------------------------------------------------------------------------
# Policy factory (specs are plain dicts so they pickle into workers)
# --------------------------------------------------------------------------
def one_step_top5(model, belief, q) -> float:
    """Expected top-5 posterior mass after asking q once (exact)."""
    v = 0.0
    for r in RESPONSES:
        o = model.obs_prob_all(r, q)
        pr = float(belief @ o)
        if pr > 0:
            v += pr * top5_mass((belief * o) / pr)
    return v


class LoggingPolicy:
    """Wraps a policy and records what greedy would have asked in the same
    state. Used by E4a. The wrapped policy still decides; the logged greedy
    choices never influence the episode."""

    def __init__(self, inner, candgen_for_log=None):
        self.inner = inner
        self.log = []

    def __call__(self, model, belief, candidates, rng, asked):
        q = self.inner(model, belief, candidates, rng, asked)
        if q is not None and candidates:
            g_ig = greedy_choice(model, belief, candidates)
            g_t5 = greedy_choice_top5(model, belief, candidates)
            self.log.append({
                "n_context": len(asked),
                "n_candidates": len(candidates),
                "chosen": q,
                "greedy_ig": g_ig,
                "greedy_top5": g_t5,
                # One-step exact values, to tell near-ties from real differences.
                "ig_chosen": info_gain(model, belief, q),
                "ig_greedy": info_gain(model, belief, g_ig),
                "top5_chosen": one_step_top5(model, belief, q),
                "top5_greedy_top5": one_step_top5(model, belief, g_t5),
            })
        return q

    def pop_log(self):
        out, self.log = self.log, []
        return out


def make_policy(spec: dict, candgen):
    kind = spec["type"]
    if kind == "random":
        return random_policy
    if kind == "static":
        return StaticPolicy()
    if kind == "static_global":
        return StaticGlobalPolicy()
    if kind == "greedy_ig":
        return greedy_ig
    if kind == "greedy_top5":
        return greedy_top5
    if kind == "mcts":
        return MCTSPolicy(candgen, simulations=spec.get("simulations", 150),
                          depth=spec.get("depth", 3),
                          candidate_k=spec.get("candidate_k", 20))
    if kind == "expectimax":
        return Depth2ExpectimaxPolicy(candgen,
                                      candidate_k=spec.get("candidate_k", 20))
    if kind == "logged":
        return LoggingPolicy(make_policy(spec["inner"], candgen))
    raise ValueError(f"unknown policy type {kind!r}")


# --------------------------------------------------------------------------
# Parallel episode runner
# --------------------------------------------------------------------------
_G = {}


def _init_worker(cfg: dict):
    kb = load_or_build_kb()
    model = BayesianBeliefModel(kb, **cfg["agent"])
    candgen = CandidateGenerator(kb, model)
    sim = PatientSimulator(kb, **cfg["sim"])
    pool = split_indices(kb, cfg["split"], banner=False)
    cases = build_cases(sim, pool, cfg["n_cases"], cfg["case_seed"])
    _G.clear()
    _G.update(cfg=cfg, kb=kb, model=model, candgen=candgen, sim=sim,
              cases=cases, policies={})


def _policy(name: str):
    pols = _G["policies"]
    if name not in pols:
        pols[name] = make_policy(_G["cfg"]["policies"][name], _G["candgen"])
    return pols[name]


def _run_task(task):
    name, run_seed, ci = task
    cfg = _G["cfg"]
    case = _G["cases"][ci]
    policy = _policy(name)
    answer_rng, policy_rng, cand_rng = episode_rngs(run_seed, ci)
    _G["candgen"].rng = cand_rng
    _, trace, asked = run_episode(case, _G["model"], policy, _G["candgen"],
                                  _G["sim"], cfg["budget"], answer_rng,
                                  policy_rng, k=cfg["k"])
    rec = {
        "policy": name,
        "run_seed": int(run_seed),
        "case_idx": int(ci),
        "disease_idx": int(case.d),
        "disease_id": case.disease_id,
        "seeds": list(case.seeds),
        "n_questions": len(asked),
        "asked": [[q, r] for q, r in asked],
        "rank_trace": [float(x) for x in trace],
        "final_rank": float(trace[-1]),
    }
    if hasattr(policy, "pop_log"):
        rec["decisions"] = policy.pop_log()
    return rec


def run_parallel(*, policy_specs: dict, agent: dict, sim_params: dict,
                 split: str, n_cases: int, run_seeds, budget: int, k: int = 20,
                 workers: int = 1, case_seed: int = CASE_SEED,
                 heavy: tuple = (), heavy_cases: int | None = None,
                 label: str = "", verbose: bool = True):
    """Run every policy on every case for every run seed.

    heavy / heavy_cases  names of expensive policies (MCTS, expectimax) and
        how many of the first cases they run on. All other policies use all
        n_cases. Paired comparisons must be restricted to the cases both arms
        ran (paired_summary does this).
    Returns the list of episode records, sorted by (policy, run_seed, case).
    """
    cfg = {"policies": policy_specs, "agent": agent, "sim": sim_params,
           "split": split, "n_cases": n_cases, "case_seed": case_seed,
           "budget": budget, "k": k}
    split_indices(load_or_build_kb(), split)         # prints the test banner

    tasks = []
    for name in policy_specs:
        n = heavy_cases if (name in heavy and heavy_cases) else n_cases
        n = min(n, n_cases)
        for rs in run_seeds:
            tasks += [(name, int(rs), ci) for ci in range(n)]
    # Expensive tasks first so workers do not idle on a long tail.
    tasks.sort(key=lambda t: (t[0] not in heavy, t[0], t[1], t[2]))

    t0 = time.perf_counter()
    records = []
    if workers <= 1:
        _init_worker(cfg)
        for i, t in enumerate(tasks, 1):
            records.append(_run_task(t))
            _progress(verbose, label, i, len(tasks), t0)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, initializer=_init_worker, initargs=(cfg,)) as pool:
            for i, rec in enumerate(
                    pool.imap_unordered(_run_task, tasks, chunksize=2), 1):
                records.append(rec)
                _progress(verbose, label, i, len(tasks), t0)
    if verbose:
        print()
    records.sort(key=lambda r: (r["policy"], r["run_seed"], r["case_idx"]))
    return records


def _progress(verbose, label, i, total, t0):
    if verbose and (i % 25 == 0 or i == total):
        el = time.perf_counter() - t0
        eta = el / i * (total - i)
        print(f"\r  {label} {i}/{total} episodes  "
              f"{el / 60:.1f} min elapsed, ~{eta / 60:.1f} min left   ",
              end="", flush=True)


# --------------------------------------------------------------------------
# Metrics, intervals, paired comparisons
# --------------------------------------------------------------------------
METRICS = ("recall@1", "recall@5", "recall@10", "mrr", "questions_to_top5")


def case_table(records, policy: str, budget: int) -> dict:
    """{metric: {case_idx: value averaged over run seeds}} for one policy."""
    per_case = {}
    for r in records:
        if r["policy"] != policy:
            continue
        rank, trace = r["final_rank"], r["rank_trace"]
        vals = {
            "recall@1": float(rank <= 1), "recall@5": float(rank <= 5),
            "recall@10": float(rank <= 10), "mrr": 1.0 / rank,
            "questions_to_top5": questions_to_top5(trace, cap=budget),
        }
        per_case.setdefault(r["case_idx"], []).append(vals)
    out = {m: {} for m in METRICS}
    for ci, lst in per_case.items():
        for m in METRICS:
            out[m][ci] = float(np.mean([v[m] for v in lst]))
    return out


def summarize_policies(records, budget: int, n_boot: int = 2000) -> dict:
    """Pooled summary plus case-bootstrap 95% intervals for each policy."""
    out = {}
    for name in sorted({r["policy"] for r in records}):
        rs = [r for r in records if r["policy"] == name]
        s = summarize([r["final_rank"] for r in rs],
                      [r["rank_trace"] for r in rs])
        tab = case_table(records, name, budget)
        ci = {}
        for m in METRICS:
            vals = np.array([tab[m][c] for c in sorted(tab[m])])
            est, lo, hi = bootstrap_ci(vals, n_boot=n_boot, seed=20261222)
            ci[m] = {"estimate": est, "ci95_low": lo, "ci95_high": hi}
        s["n_cases"] = len(next(iter(tab.values())))
        if all(r["n_questions"] == 0 for r in rs):
            # Seed-only references ask nothing, so question counts are undefined.
            for key in ("questions_to_top5", "top5_censored_frac", "top5_exit_frac"):
                s.pop(key, None)
            ci.pop("questions_to_top5", None)
        s["case_bootstrap_ci95"] = ci
        out[name] = s
    return out


def paired_values(records, a: str, b: str, metric: str, budget: int):
    """Per-case (a - b) over the cases both policies ran, sorted by case."""
    ta, tb = case_table(records, a, budget)[metric], case_table(records, b, budget)[metric]
    cases = sorted(set(ta) & set(tb))
    return np.array([ta[c] - tb[c] for c in cases]), cases


def paired_summary(records, a: str, b: str, budget: int, n_boot: int = 2000):
    """Paired a minus b with a case bootstrap, for every metric."""
    out = {}
    for m in METRICS:
        d, cases = paired_values(records, a, b, m, budget)
        if len(d) == 0:
            continue
        est, lo, hi = paired_delta_ci(d, np.zeros_like(d), n_boot=n_boot,
                                      seed=20261223)
        out[m] = {"a_minus_b": est, "ci95_low": lo, "ci95_high": hi,
                  "n_cases": len(cases),
                  "better_when": "higher" if m != "questions_to_top5" else "lower"}
    return out


def seed_only_and_jaccard(records, kb_cases, kb, model):
    """Seed-only (Bayesian, no questions) and Jaccard-on-seeds baselines.

    Both use only the three seed phenotypes, so they do not depend on the
    policy. Returned in the same record format so summarize_policies works.
    """
    from baselines import jaccard_rank, seed_only
    out = []
    for ci, case in enumerate(kb_cases):
        for name, scores in (("seed_only", seed_only(model, case.seeds)),
                             ("jaccard", jaccard_rank(kb, case.seeds))):
            rk = rank_of(scores, case.d)
            out.append({"policy": name, "run_seed": 0, "case_idx": ci,
                        "disease_idx": int(case.d), "disease_id": case.disease_id,
                        "seeds": list(case.seeds), "n_questions": 0, "asked": [],
                        "rank_trace": [float(rk)], "final_rank": float(rk)})
    return out


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))
    print(f"Saved {path}")


def add_common_args(ap):
    ap.add_argument("--split", choices=["dev", "test"], default="dev",
                    help="dev by default. Use test only for the final frozen run.")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--budget", type=int, default=15, help="questions per case")
    ap.add_argument("--n-cases", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=5, help="number of run seeds")
    ap.add_argument("--sims", type=int, default=150, help="MCTS simulations")
    ap.add_argument("--out", type=str, default=None)
    return ap
