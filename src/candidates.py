"""Policy-neutral candidate question generation.

Every policy (random, static, greedy, MCTS) draws from this same set. If the
adaptive policies drew from a filtered set and random drew from all 8969
terms, E1 would measure candidate filtering rather than question selection.

The set is built from QUOTAS over ontology structure, not from a score:

  balanced  terms whose expected present-probability under the current
            belief is nearest 0.5, so they split the mass
  specific  deep terms annotated to the leading diseases. Low information
            gain now, high discrimination later. These are exactly the
            questions lookahead can exploit and one-step ranking discards.
  general   shallow terms. The "ask the parent first" moves.
  random    a sample, so the set is not fully determined by any criterion

Ranking candidates by information gain, as the proposal originally said,
would make the MCTS-versus-greedy comparison vacuous: the planner would only
ever see questions greedy already ranked top.
"""
import numpy as np
from interfaces import Asked


def excluded_terms(ont, asked: Asked) -> set:
    """Terms already asked or implied by earlier answers. An "absent" answer
    rules out the whole subtree of q. A "present" answer implies every
    ancestor of q (true-path rule). "unknown" excludes only q itself.

    This is the single definition of the rule. CandidateGenerator and
    policies.StaticGlobalPolicy both use it, so the two cannot drift."""
    out = set()
    for q, r in asked:
        out.add(q)
        if r == "absent":
            out |= ont.sub(q)          # whole subtree ruled out
        elif r == "present":
            out |= ont.ancestors(q)    # implied by true-path rule
    return out


class CandidateGenerator:
    def __init__(self, kb, model, top_diseases=50,
                 quota=(10, 4, 3, 3), seed=20261122):
        self.kb = kb
        self.model = model
        self.top_diseases = top_diseases
        self.n_bal, self.n_spec, self.n_gen, self.n_rand = quota
        self.rng = np.random.default_rng(seed)
        self._depth = {}

    def depth(self, t: str) -> int:
        d = self._depth.get(t)
        if d is None:
            d = len(self.kb.ont.ancestors(t))
            self._depth[t] = d
        return d

    def _excluded(self, asked: Asked) -> set:
        return excluded_terms(self.kb.ont, asked)

    def _pool(self, b, excluded) -> list:
        k = min(self.top_diseases, self.kb.N)
        lead = np.argpartition(b, -k)[-k:]
        pool = set()
        for i in lead:
            pool |= self.kb.ann[self.kb.disease_order[i]]
        return sorted(pool - excluded)

    def _add(self, chosen, q):
        """Reject a term that is an ancestor or descendant of one already in."""
        sub = self.kb.ont.sub(q)
        anc = self.kb.ont.ancestors(q)
        for c in chosen:
            if c in sub or c in anc:
                return False
        chosen.append(q)
        return True

    def __call__(self, b, asked: Asked, k: int = 20) -> list:
        pool = self._pool(b, self._excluded(asked))
        if not pool:
            return []

        split = np.array([abs(float(b @ self.model.m(q)) - 0.5) for q in pool])
        depth = np.array([self.depth(q) for q in pool])
        chosen = []

        for q in [pool[i] for i in np.argsort(split)]:              # balanced
            if len(chosen) >= self.n_bal: break
            self._add(chosen, q)

        target = self.n_bal + self.n_spec
        for q in [pool[i] for i in np.argsort(-depth)]:             # specific
            if len(chosen) >= target: break
            self._add(chosen, q)

        target += self.n_gen
        for q in [pool[i] for i in np.argsort(depth)]:              # general
            if len(chosen) >= target: break
            self._add(chosen, q)

        target += self.n_rand
        for q in [pool[i] for i in self.rng.permutation(len(pool))]:  # random
            if len(chosen) >= target: break
            self._add(chosen, q)

        for q in [pool[i] for i in np.argsort(split)]:              # top up
            if len(chosen) >= min(k, len(pool)): break
            self._add(chosen, q)

        return chosen
