"""Simulate patient cases from disease annotations.

For each case, sample annotations using their HPO frequencies, close the
true findings under ancestors, add Poisson-distributed spurious terms, and
draw initial seeds from the true profile. Questions are answered against the
full profile, with non-assessment rate ``u`` and flip rate ``eps``.

With ``spurious_semantics="subsumed"``, spurious terms are also closed under
ancestors. With ``"exact"``, each spurious term is present only when queried
by its own ID; this setting is used for an E1 ablation. Seeds come from the
true profile, while later answers can include spurious findings.

The simulator uses annotation frequencies and its own noise settings. It is
separate from the agent's observation model, whose parameters are fitted
independently.
"""
import numpy as np


class Case:
    __slots__ = (
        "d",
        "disease_id",
        "S",
        "S_true",
        "seeds",
        "n_spurious_draws",
        "spurious_exposure",
    )

    def __init__(self, d, disease_id, S, seeds, S_true=None,  n_spurious_draws=0, spurious_exposure=0):
        self.d = d                  # belief index of the true disease
        self.disease_id = disease_id
        self.S = S                  # full phenotype set, spurious included, ancestor-closed
        # true profile only, ancestor-closed
        self.S_true = S_true if S_true is not None else S
        self.seeds = seeds
        self.n_spurious_draws = int(n_spurious_draws)
        self.spurious_exposure = int(spurious_exposure)


class PatientSimulator:
    def __init__(self, kb, lam=0.15, eps=0.05, u=0.2, n_seeds=3, seed=20261122,
                 spurious_semantics="subsumed"):
        if spurious_semantics not in ("subsumed", "exact"):
            raise ValueError(f"spurious_semantics must be 'subsumed' or 'exact', "
                             f"got {spurious_semantics!r}")
        self.kb = kb
        self.spurious_semantics = spurious_semantics
        # spurious term rate (fraction of directly sampled terms)
        self.lam = lam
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

    def case(self, d: int, rng=None) -> Case:
        rng = self.rng if rng is None else rng
        did = self.kb.disease_order[d]
        freqs = self._freqs(did)
        S = {t for t, f in freqs.items() if rng.random() < f}
        if not S and freqs:
            S = {max(freqs, key=freqs.get)}
        S_real = set(self.kb.ont.close_under_ancestors(S))
        # Spurious terms are sampled against the number of DIRECTLY sampled
        # annotations, not the ancestor-closed set. Closure roughly triples
        # the set in a 20k-term DAG, so scaling lambda by |S_real| would make
        # a nominal 15% noise rate add ~17 unrelated findings.
        spurious_exposure = max(len(S), 1)
        n_spur = rng.poisson(self.lam * spurious_exposure)
        S_all = set(S_real)
        if n_spur:
            pool = self.kb.term_order
            extra = {pool[i] for i in rng.integers(0, len(pool), n_spur)}
            if self.spurious_semantics == "subsumed":
                extra = set(self.kb.ont.close_under_ancestors(extra))
            S_all |= extra
        # Seeds come from the TRUE profile only. See the module docstring.
        pool = sorted(S_real & set(self.kb.term_order))
        k = min(self.n_seeds, len(pool))
        seeds = [pool[i]
                 for i in rng.choice(len(pool), k, replace=False)] if k else []
        return Case(
            d,
            did,
            S_all,
            seeds,
            S_true=S_real,
            n_spurious_draws=n_spur,
            spurious_exposure=spurious_exposure,
        )

    def answer(self, case: Case, q: str, rng=None) -> str:
        rng = self.rng if rng is None else rng
        if rng.random() < self.u:
            return "unknown"
        truth = "present" if self._present(case, q) else "absent"
        if rng.random() < self.eps:
            return "absent" if truth == "present" else "present"
        return truth

    def _present(self, case: Case, q: str) -> bool:
        """Noise-free answer to q under the configured spurious semantics."""
        if self.spurious_semantics == "subsumed":
            return bool(self.kb.ont.sub(q) & case.S)
        return bool(self.kb.ont.sub(q) & case.S_true) or q in (case.S - case.S_true)

    def sample(self, disease_idx, n, rng=None):
        rng = self.rng if rng is None else rng
        idx = rng.choice(np.asarray(disease_idx), size=n, replace=True)
        return [self.case(int(i), rng=rng) for i in idx]

    def validate(self, disease_idx, n=500, n_questions=40, seed=0):
        """Check realised non-assessment, flip and spurious-term rates.

        Questions are sampled from both present and mostly-absent terms. The
        method uses a separate RNG, so it does not change future samples.
        """
        rng = np.random.default_rng(seed)
        cases = self.sample(disease_idx, n, rng=rng)
        terms = self.kb.term_order
        term_set = set(terms)
        n_ans = n_unknown = n_known = n_flip = 0
        sizes, spur, n_seeds, seeds_true = [], [], [], 0
        for c in cases:
            sizes.append(len(c.S))
            spur.append(len(c.S - c.S_true))
            n_seeds.append(len(c.seeds))
            seeds_true += sum(s in c.S_true for s in c.seeds)

            own = sorted(c.S & term_set)
            n_own = min(n_questions // 2, len(own))
            qs = [own[i] for i in rng.choice(
                len(own), n_own, replace=False)] if n_own else []
            qs += [terms[i]
                   for i in rng.integers(0, len(terms), n_questions - n_own)]
            for q in qs:
                sub = self.kb.ont.sub(q)
                if self.spurious_semantics == "subsumed":
                    hit = bool(sub & c.S)
                else:
                    hit = bool(sub & c.S_true) or q in (c.S - c.S_true)
                truth = "present" if hit else "absent"
                r = self.answer(c, q, rng=rng)
                n_ans += 1
                if r == "unknown":
                    n_unknown += 1
                else:
                    n_known += 1
                    n_flip += (r != truth)
        total_spurious_draws = sum(
            c.n_spurious_draws for c in cases
        )

        total_spurious_exposure = sum(
            c.spurious_exposure for c in cases
        )

        lambda_realised = (
            total_spurious_draws / total_spurious_exposure
            if total_spurious_exposure
            else float("nan")
        )

        total_seeds = sum(n_seeds)
        return {
            "n_cases": n,
            "n_answers": n_ans,
            "median_S": float(np.median(sizes)),
            "median_spurious_terms": float(np.median(spur)),
            "mean_seeds": float(np.mean(n_seeds)),
            "frac_seeds_from_true_profile": seeds_true / total_seeds if total_seeds else float("nan"),
            "u_configured": self.u,
            "u_realised": n_unknown / n_ans if n_ans else float("nan"),
            "eps_configured": self.eps,
            "eps_realised": n_flip / n_known if n_known else float("nan"),
            "lambda_configured": self.lam,
            "spurious_semantics": self.spurious_semantics,
            "lambda_realised": float(lambda_realised),
            "spurious_draws_total": int(total_spurious_draws),
            "spurious_exposure_total": int(total_spurious_exposure),
        }
