"""Grid search for beta, assumed eps' and assumed u' on development cases.

Fit by held-out predictive log-likelihood of the ANSWERS, not by ranking
accuracy. Ranking accuracy would select parameters that happen to win on the
metric; log-likelihood selects parameters under which the observed answers
are actually probable, which is what calibration measures.

The agent's assumed noise need not equal the simulator's true noise. That gap
is the point of E3, so these are fitted, not copied from the generator.
"""
import itertools
import numpy as np

import information_gain as ig


def episode_loglik(model, gen, case, candgen, n_questions=10):
    """Run one case with greedy questioning, summing log P(answer | belief).
    Each term is scored BEFORE the belief is updated with that answer, so this
    is a genuine one-step-ahead predictive likelihood."""
    b = model.prior()
    for s in case.seeds:
        b = model.belief_update(b, s, "present")
    asked, total = [], 0.0
    for _ in range(n_questions):
        cands = candgen(b, asked, k=20)
        if not cands:
            break
        q = ig.greedy_choice(model, b, cands)
        r = gen.answer(case, q)
        total += model.log_likelihood(b, q, r)
        b = model.belief_update(b, q, r)
        asked.append((q, r))
    return total, b


ONTOLOGY_GRID = {"beta": (0.001, 0.01, 0.05, 0.15),
                 "eps": (0.01, 0.05, 0.10, 0.20),
                 "u": (0.05, 0.10, 0.20, 0.30)}

# Same size and the same u values as ONTOLOGY_GRID, so E2 tunes both models
# with the same effort. p_fa plays the role of eps; p_hit has no ontology
# counterpart because the noisy-OR takes hit rates from annotation frequencies.
FLAT_GRID = {"p_hit": (0.70, 0.80, 0.90, 0.95),
             "p_fa": (0.01, 0.05, 0.10, 0.20),
             "u": (0.05, 0.10, 0.20, 0.30)}


def grid_search(kb, ModelCls, CandCls, gen, cases, grid=None,
                n_questions=10, verbose=True):
    """Returns [(mean LL per case, params dict)], best first. grid maps
    constructor argument names to candidate values; default ONTOLOGY_GRID."""
    grid = ONTOLOGY_GRID if grid is None else grid
    names = list(grid)
    rows = []
    for values in itertools.product(*(grid[n] for n in names)):
        params = dict(zip(names, values))
        model = ModelCls(kb, **params)
        cand = CandCls(kb, model)
        ll = sum(episode_loglik(model, gen, c, cand, n_questions)[0] for c in cases)
        rows.append((ll / len(cases), params))
        if verbose:
            print(f"  {params} mean LL {ll/len(cases):10.4f}")
    rows.sort(key=lambda r: r[0], reverse=True)
    return rows


def reliability(model, gen, cases, candgen_cls, n_questions=10, n_bins=10):
    """Calibration of the top-1 posterior: predicted probability versus
    observed frequency of being right. Expect overconfidence, since the
    conditional independence assumption double counts correlated terms."""
    preds, hits = [], []
    for c in cases:
        cand = candgen_cls(model.kb, model)
        _, b = episode_loglik(model, gen, c, cand, n_questions)
        preds.append(float(b.max()))
        hits.append(int(np.argmax(b)) == c.d)
    preds, hits = np.array(preds), np.array(hits, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (preds >= lo) & (preds < hi)
        if sel.sum():
            out.append((float((lo + hi) / 2), float(preds[sel].mean()),
                        float(hits[sel].mean()), int(sel.sum())))
    brier = float(np.mean((preds - hits) ** 2))
    return out, brier
