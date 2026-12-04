"""Evaluation metrics and bootstrap confidence intervals.

Owned by Srujan deliberately: E2 lives or dies on these numbers, so they
should be debuggable by the person defending that result.

Ties matter. Two diseases with identical posteriors should not both count as
rank 1. rank_of uses the pessimistic convention: the true disease is placed
after every disease with a strictly greater score, plus half the ties, which
is the standard competition-rank-with-ties-averaged. Report the convention in
the paper, because it moves Recall@1 by a percentage point or two.
"""
import numpy as np


def rank_of(scores: np.ndarray, true_idx: int) -> float:
    """1-based rank of true_idx, ties averaged."""
    s = scores[true_idx]
    greater = int((scores > s).sum())
    ties = int((scores == s).sum())          # includes itself
    return greater + (ties + 1) / 2.0


def recall_at(ranks, k: int) -> float:
    r = np.asarray(ranks, dtype=float)
    return float((r <= k).mean())


def mrr(ranks) -> float:
    r = np.asarray(ranks, dtype=float)
    return float((1.0 / r).mean())


def questions_to_top5(rank_trace, cap=None) -> float:
    """Number of questions before the true disease first enters the top 5.
    rank_trace[0] is the rank after the seeds, before any question.
    Returns cap (default len(trace)) if it never does, so the metric is
    censored rather than undefined. Report the censoring rate alongside it,
    otherwise the mean is misleading."""
    if cap is None:
        cap = len(rank_trace) - 1
    for i, r in enumerate(rank_trace):
        if r <= 5:
            return float(i)
    return float(cap)


def summarize(ranks, traces=None) -> dict:
    out = {
        "n": len(ranks),
        "recall@1": recall_at(ranks, 1),
        "recall@5": recall_at(ranks, 5),
        "recall@10": recall_at(ranks, 10),
        "mrr": mrr(ranks),
        "median_rank": float(np.median(ranks)),
    }
    if traces:
        q = [questions_to_top5(t) for t in traces]
        # Censored means the true disease NEVER reached the top 5 within the
        # budget, the same event questions_to_top5 censors. A case that
        # reaches the top 5 and later drops out is not censored.
        cens = [all(r > 5 for r in t) for t in traces]
        # Reached the top 5 at some point, then finished outside it. This is
        # real belief-model behaviour (later answers pushing the true disease
        # back down), not a metrics artifact, so it is reported as its own
        # column. Censored and exited are disjoint.
        exited = [any(r <= 5 for r in t) and t[-1] > 5 for t in traces]
        out["questions_to_top5"] = float(np.mean(q))
        out["top5_censored_frac"] = float(np.mean(cens))
        out["top5_exit_frac"] = float(np.mean(exited))
    return out


def bootstrap_ci(values, stat=np.mean, n_boot=2000, alpha=0.05, seed=20261122):
    """Percentile bootstrap over CASES. Resamples cases, not (case, seed)
    pairs: the five random seeds are not independent observations, so pooling
    them would understate the interval."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = np.array([stat(v[i]) for i in idx])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(v)), float(lo), float(hi)


def paired_delta_ci(a, b, n_boot=2000, alpha=0.05, seed=20261122):
    """Bootstrap CI on the PAIRED difference a - b, same cases both arms.
    This is the right test for greedy versus MCTS in E4: the arms share cases,
    so independent intervals on each would be far too wide to see a small
    effect."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_ci(d, np.mean, n_boot, alpha, seed)
