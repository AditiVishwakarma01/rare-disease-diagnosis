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


def grid_search(kb, ModelCls, CandCls, gen, cases,
                betas=(0.001, 0.01, 0.05, 0.15),
                epss=(0.01, 0.05, 0.10, 0.20),
                us=(0.05, 0.10, 0.20, 0.30),
                n_questions=10, verbose=True):
    rows = []
    for beta, eps, u in itertools.product(betas, epss, us):
        model = ModelCls(kb, beta=beta, eps=eps, u=u)
        cand = CandCls(kb, model)
        ll = sum(episode_loglik(model, gen, c, cand, n_questions)[0] for c in cases)
        rows.append((ll / len(cases), beta, eps, u))
        if verbose:
            print(f"  beta={beta:<6} eps={eps:<5} u={u:<5} mean LL {ll/len(cases):10.4f}")
    rows.sort(reverse=True)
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
