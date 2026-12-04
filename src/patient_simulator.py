"""Throwaway case generator so fitting, calibration and E2 are not blocked
on the real patient simulator.

This lives in tests/ on purpose. patient_simulator.py is Aditi's and is the
one used for every reported result. This exists only so the grid search and
calibration curves can be developed in parallel, and it is replaced the day
her simulator lands.

It is deliberately NOT the agent's model: it samples from annotation
frequencies, closes under ancestors, adds spurious terms, and uses its own
noise rates. Any result produced with it must be labelled as such.
"""
import numpy as np


class ToyCase:
    __slots__ = ("d", "disease_id", "S", "seeds")

    def __init__(self, d, disease_id, S, seeds):
        self.d = d                  # belief index of the true disease
        self.disease_id = disease_id
        self.S = S                  # true phenotype set, ancestor-closed
        self.seeds = seeds


class ToyGenerator:
    def __init__(self, kb, lam=0.15, eps=0.05, u=0.2, n_seeds=3, seed=20261122):
        self.kb = kb
        self.lam = lam              # spurious term rate (fraction of |S|)
        self.eps = eps              # answer flip rate
        self.u = u                  # non-assessment rate
        self.n_seeds = n_seeds
        self.rng = np.random.default_rng(seed)
        self._freq = {}

    def _freqs(self, disease_id):
        """Recover f from the stored log(1-f) row."""
        f = self._freq.get(disease_id)
        if f is None:
            i = self.kb.disease_order.index(disease_id)
            row = self.kb.L[i].toarray().ravel()
            f = {self.kb.term_order[j]: 1.0 - np.exp(row[j])
                 for j in np.nonzero(row)[0]}
            self._freq[disease_id] = f
        return f

    def case(self, d: int) -> ToyCase:
        did = self.kb.disease_order[d]
        freqs = self._freqs(did)
        S = {t for t, f in freqs.items() if self.rng.random() < f}
        if not S and freqs:
            S = {max(freqs, key=freqs.get)}
        S_real = set(self.kb.ont.close_under_ancestors(S))
        # Spurious terms are sampled against the number of DIRECTLY sampled
        # annotations, not the ancestor-closed set. Closure roughly triples
        # the set in a 20k-term DAG, so scaling lambda by |S_real| would make
        # a nominal 15% noise rate add ~17 unrelated findings.
        n_spur = self.rng.poisson(self.lam * max(len(S), 1))
        S_all = set(S_real)
        if n_spur:
            pool = self.kb.term_order
            extra = {pool[i] for i in self.rng.integers(0, len(pool), n_spur)}
            S_all |= set(self.kb.ont.close_under_ancestors(extra))
        # Seeds come from the TRUE profile only. Spurious terms remain in S
        # and still drive answers to questions, which is where a clinician
        # would encounter them. Drawing seeds from the corrupted set instead
        # makes the task hard because the evidence is fabricated, not because
        # diagnosis is hard.
        pool = sorted(S_real & set(self.kb.term_order))
        k = min(self.n_seeds, len(pool))
        seeds = [pool[i] for i in self.rng.choice(len(pool), k, replace=False)] if k else []
        return ToyCase(d, did, S_all, seeds)

    def answer(self, case: ToyCase, q: str) -> str:
        if self.rng.random() < self.u:
            return "unknown"
        truth = "present" if (self.kb.ont.sub(q) & case.S) else "absent"
        if self.rng.random() < self.eps:
            return "absent" if truth == "present" else "present"
        return truth

    def sample(self, disease_idx, n):
        idx = self.rng.choice(np.asarray(disease_idx), size=n, replace=True)
        return [self.case(int(i)) for i in idx]
