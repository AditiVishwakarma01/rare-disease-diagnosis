"""Patient simulator used for every reported result.

A case is built in four steps:
  1. Sample each annotation of the true disease with its HPO frequency.
  2. Close the sampled set under ancestors (the true-path rule). This is the
     only place closure is applied. Disease profiles in the belief model are
     not closed.
  3. Add spurious terms: Poisson(lambda * number of directly sampled terms)
     random terms, each closed under ancestors.
  4. Draw seeds from the true, ancestor-closed profile.

Answers to questions come from the full set S, spurious terms included, with
non-assessment at rate u and a symmetric flip at rate eps.

Why seeds come from the true profile only: spurious terms stay in S and
still drive answers to questions, which is where a clinician would meet
them. An earlier version drew seeds from the corrupted set. At lambda=0.15
only 55% of seeds came from the real profile and seed-only recall@10 fell to
0.20, so the task was hard because the evidence was fabricated, not because
diagnosis is hard.

Spurious-term semantics (spurious_semantics):
  "subsumed" (default)  spurious terms are closed under ancestors and answer
                        through sub(q) like real findings. A patient with an
                        incidental limb finding answers yes to "any limb
                        abnormality". This is the faithful setting.
  "exact"               spurious terms are not closed, and a spurious term
                        answers "present" only when asked about by its own id.
                        The true profile still answers through sub(q). This is
                        an E1 ablation only: it measures how much of greedy's
                        advantage over static comes from avoiding broad
                        questions that incidental findings turn present.
Closure consumes no random draws, so both settings produce the same diseases,
seeds and noise draws for the same seed.

This is deliberately NOT the agent's model. It samples from annotation
frequencies, closes under ancestors, adds spurious terms, and uses its own
noise rates. The agent's assumed eps and u are fitted separately (fit.py).
"""
import numpy as np


class Case:
    __slots__ = ("d", "disease_id", "S", "S_true", "seeds")

    def __init__(self, d, disease_id, S, seeds, S_true=None):
        self.d = d                  # belief index of the true disease
        self.disease_id = disease_id
        self.S = S                  # full phenotype set, spurious included, ancestor-closed
        self.S_true = S_true if S_true is not None else S   # true profile only, ancestor-closed
        self.seeds = seeds


class PatientSimulator:
    def __init__(self, kb, lam=0.15, eps=0.05, u=0.2, n_seeds=3, seed=20261122,
                 spurious_semantics="subsumed"):
        if spurious_semantics not in ("subsumed", "exact"):
            raise ValueError(f"spurious_semantics must be 'subsumed' or 'exact', "
                             f"got {spurious_semantics!r}")
        self.kb = kb
        self.spurious_semantics = spurious_semantics
        self.lam = lam              # spurious term rate (fraction of directly sampled terms)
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
        n_spur = rng.poisson(self.lam * max(len(S), 1))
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
        seeds = [pool[i] for i in rng.choice(len(pool), k, replace=False)] if k else []
        return Case(d, did, S_all, seeds, S_true=S_real)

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
        """Generate n cases, ask each n_questions questions, and compare the
        realised noise against the configured settings.

        Questions are half drawn from the case's own S (true answer present)
        and half uniformly from all terms (true answer almost always absent),
        so both branches of the flip are exercised. The true answer is
        recomputed here independently of answer() and compared with what
        answer() returned.

        Realised u = unknowns / all answers.
        Realised eps = answers that disagree with the truth / non-unknown answers.
        Spurious terms = terms in S that are not in the true closed profile.

        validate() uses its own generator, seeded by `seed`, and never touches
        self.rng. Calling it before sample() does not change which cases
        sample() returns afterwards.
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
            qs = [own[i] for i in rng.choice(len(own), n_own, replace=False)] if n_own else []
            qs += [terms[i] for i in rng.integers(0, len(terms), n_questions - n_own)]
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
        }
