"""Question-selection policies for E1 to E3.

Every policy has the same signature:

    policy(model, belief, candidates, rng, asked) -> term

and returns one term, or None if it has nothing left to ask. `asked` is the
list of (term, response) pairs so far. The episode loop calls every policy
the same way; a policy that does not need an argument ignores it.

The episode loop builds the candidate set once per step with
CandidateGenerator and passes the same list to whichever policy is running.
No policy here calls the candidate generator.

  random         uniform pick from the candidates, using the episode rng
  static         fixed term order, picks the highest-ranked term that is in
                 the candidate set
  static_global  same fixed term order, but walks it over ALL terms in the
                 knowledge base and ignores the candidate set
  greedy_ig      argmax expected information gain (information_gain.greedy_choice)
  greedy_top5    argmax expected top-5 mass (information_gain.greedy_choice_top5)

Static ordering. Both static policies rank every term by expected
information gain under the UNIFORM prior, highest first, ties broken by term
id. greedy_ig uses the same score and the same tie break, but under the
current belief. So static and greedy_ig pick the same question whenever the
current belief is uniform, by construction. In E1 the first question comes
after the seeds have already moved the belief away from uniform, so the two
generally do NOT agree on the first question there. They agree on it only in
a zero-seed run.

static versus static_global. static draws from the shared candidate pool,
and that pool is built from the current belief (balanced and specific
quotas look at the leading diseases). So static is still steered by the
seeds and answers through its candidates, even though its own order never
changes. static_global does not use the candidate pool at all. Its only use
of earlier answers is to skip terms already asked or implied by them (an
"absent" rules out the whole subtree, a "present" implies every ancestor),
so it never asks a redundant question. It is the genuine non-adaptive floor
for E1. It is also the one policy that does not draw from the shared
candidate set, so its gap to static measures how much the adaptive pool
alone contributes.

Only `random` uses rng.
"""
import numpy as np
from candidates import excluded_terms
from information_gain import greedy_choice, greedy_choice_top5, info_gain


def random_policy(model, belief, candidates, rng, asked):
    if not candidates:
        return None
    return candidates[int(rng.integers(len(candidates)))]


# Parameters that change a model's predictions. BayesianBeliefModel has
# beta, eps, u. FlatNaiveBayes has p_hit, p_fa, u. Whichever exist are recorded.
_PARAM_NAMES = ("beta", "eps", "u", "p_hit", "p_fa")


def _params(model) -> tuple:
    return tuple((n, getattr(model, n)) for n in _PARAM_NAMES if hasattr(model, n))


class _PriorIGOrder:
    """Shared by both static policies: rank all terms by information gain
    under the uniform prior, once, and bind that order to one model.

    The order is only valid for the model it was built against. Calling with
    any other model object raises instead of returning a stale order. E2 runs
    two models, so each needs its own policy instance (make_policies() gives a
    fresh set).

    Two checks run on every call. The model must be the same object, and its
    noise parameters must be unchanged since the order was built. The second
    catches set_params() on the same object, which E3 does when it sweeps eps
    and u. Either failure raises. Build a new policy after changing
    parameters.
    """

    def __init__(self):
        self.order = None
        self._rank = None
        self._model = None
        self._params = None

    def build(self, model):
        if self._model is not None:
            if model is not self._model:
                raise RuntimeError(
                    f"{type(self).__name__} was built against "
                    f"{type(self._model).__name__} at id {id(self._model):#x} "
                    f"and was called with {type(model).__name__} at id "
                    f"{id(model):#x}. Its frozen order is only valid for the "
                    f"first model. Use a separate policy instance per model.")
            now = _params(model)
            if now != self._params:
                raise RuntimeError(
                    f"{type(self).__name__} was built with model parameters "
                    f"{dict(self._params)} but the model now has {dict(now)}. "
                    f"set_params() was called after the order was frozen. "
                    f"Use a new policy instance after changing parameters.")
            return
        prior = model.prior()
        terms = list(model.kb.term_order)
        ig = np.array([info_gain(model, prior, t) for t in terms])
        # IG descending, then term id ascending. Same tie break as greedy_choice.
        idx = sorted(range(len(terms)), key=lambda i: (-ig[i], terms[i]))
        self.order = [terms[i] for i in idx]
        self._rank = {t: r for r, t in enumerate(self.order)}
        self._model = model
        self._params = _params(model)


class StaticPolicy(_PriorIGOrder):
    """Asks the highest-ranked term in the fixed order that is in the
    candidate set. Uses the shared adaptive candidate pool."""

    def __call__(self, model, belief, candidates, rng, asked):
        self.build(model)
        if not candidates:
            return None
        # A candidate outside the term list goes last, by term id.
        worst = len(self.order)
        return min(candidates, key=lambda t: (self._rank.get(t, worst), t))


class StaticGlobalPolicy(_PriorIGOrder):
    """Walks the fixed order over every term in the knowledge base and asks
    the first one not already asked or implied. Ignores `candidates`."""

    def __call__(self, model, belief, candidates, rng, asked):
        self.build(model)
        skip = excluded_terms(model.kb.ont, asked)
        for t in self.order:
            if t not in skip:
                return t
        return None


def greedy_ig(model, belief, candidates, rng, asked):
    if not candidates:
        return None
    return greedy_choice(model, belief, candidates)


def greedy_top5(model, belief, candidates, rng, asked):
    if not candidates:
        return None
    return greedy_choice_top5(model, belief, candidates)


def make_policies():
    """Fresh policy set for one model. The two static policies are new
    instances, so each binds to the first model it is called with. Call this
    once per model."""
    return {
        "random": random_policy,
        "static": StaticPolicy(),
        "static_global": StaticGlobalPolicy(),
        "greedy_ig": greedy_ig,
        "greedy_top5": greedy_top5,
    }
