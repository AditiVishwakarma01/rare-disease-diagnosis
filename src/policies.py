"""Question-selection policies used in the experiments.

All policies receive the same candidate list and use the interface
``policy(model, belief, candidates, rng, asked)``. They return a term or
``None`` when no question is available.

- ``random`` selects uniformly from the candidates.
- ``static`` uses a fixed prior information-gain order within the candidates.
- ``static_global`` uses that order over the full ontology, ignoring candidates.
- ``greedy_ig`` maximises information gain under the current belief.
- ``greedy_top5`` maximises expected top-five posterior mass.

The static order is built under a uniform prior and is tied to one model and
its parameters. Create a new policy instance for another model or after
changing parameters. Only ``random`` uses ``rng``.
"""
import numpy as np
from candidates import excluded_terms
from information_gain import greedy_choice, greedy_choice_top5, info_gain
from mcts import MCTSPolicy
from expectimax import Depth2ExpectimaxPolicy


def random_policy(model, belief, candidates, rng, asked):
    if not candidates:
        return None
    return candidates[int(rng.integers(len(candidates)))]


# Record parameters that affect the model's predictions.
_PARAM_NAMES = ("beta", "eps", "u", "p_hit", "p_fa")


def _params(model) -> tuple:
    return tuple((n, getattr(model, n)) for n in _PARAM_NAMES if hasattr(model, n))


class _PriorIGOrder:
    """Cache a prior information-gain order for one model configuration.

    The order is valid only for the model instance and parameters used to
    build it. Create a new policy after changing either.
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


def make_policies(candidate_generator=None):
    """Create a fresh policy set for one model."""

    policies = {
        "random": random_policy,
        "static": StaticPolicy(),
        "static_global": StaticGlobalPolicy(),
        "greedy_ig": greedy_ig,
        "greedy_top5": greedy_top5,
    }

    if candidate_generator is not None:
        policies["mcts"] = MCTSPolicy(candidate_generator)
        policies["expectimax"] = Depth2ExpectimaxPolicy(
            candidate_generator
        )

    return policies
